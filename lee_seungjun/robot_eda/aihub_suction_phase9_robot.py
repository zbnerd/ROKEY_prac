"""Fixed-architecture PointNet and robot-branch training adapters."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import StandardScaler
import torch
from torch.nn import functional as F

from aihub_cnn_finetune import Transfer, spatial
from aihub_geometry_followup import group_keys
from aihub_state_pairs import JOINTS
from aihub_suction_data import GraspPoseDataset
from aihub_suction_phase8_axis import angular, load, one_model
from aihub_suction_phase8_behavior import state_of, summarize
from aihub_suction_phase9 import folds
from aihub_suction_phase9_rgbd import optimize_epochs, tables
from aihub_suction_pointnet import SurfacePointNet, encode_cloud, load_axis_ensemble
from aihub_suction_surface import neighbor_points


DATA = Path("/workspace/datasets/aihub")
WEIGHTS = Path("/workspace/models/aihub_vision")


class Axis:
    def __init__(self, base, work, budget):
        self.epochs, self.budget = 6, budget
        p8 = base/"suction_phase8"
        cfg = json.loads((p8/"phase8_selected_manifest.json").read_text())
        self.reference = Path(cfg["phase7_axis"][0])
        self.ensemble = [x.cuda() for x in load_axis_ensemble(cfg["phase7_axis"])]
        self.train = load(p8/"rgbd_cache","train")
        self.val = native_clouds(DATA, p8, cfg["product_dataset"], work, budget)
        assert not set(self.train["sample_id"]) & set(self.val["sample_id"])
        screen, confirm = folds(self.val["group_id"])
        self.splits = {"screen":screen, "confirm":confirm}
        pd.DataFrame(dict(sample_id=self.val["sample_id"],group_id=self.val["group_id"],
                          split=np.where(screen,"screen","confirm"))).to_parquet(work/"development.parquet",index=False)
        self.initial = dict(lr=.0007, wd=.01, batch_size=64, radius=23, samples=160, dropout=0., axis_weight=1.)

    def suggest(self,t):
        return dict(lr=t.suggest_float("lr",2e-5,.002,log=True), wd=t.suggest_float("wd",1e-6,.02,log=True),
                    batch_size=t.suggest_categorical("batch_size",[32,64,128]),
                    radius=t.suggest_categorical("radius",[15,23]),
                    samples=t.suggest_categorical("samples",[64,128,160]),
                    dropout=t.suggest_categorical("dropout",[0.,.1,.25]),
                    axis_weight=t.suggest_categorical("axis_weight",[.6,.8,1.]))

    def model(self, path, dropout=0.):
        model = SurfacePointNet(False).cuda()
        model.load_state_dict(state_of(path))
        if dropout:
            model.head[1].register_forward_hook(lambda _, args, result: F.dropout(result, dropout, model.training))
        return model.eval()

    def score(self, models, params, split):
        index = (15,23).index(params["radius"])
        part = np.flatnonzero(self.splits[split])
        cloud = self.val["cloud"][part,index,:params["samples"]]
        support = self.val["cloud_valid"][part,index,:params["samples"]]
        usable = support.any(1)
        error = np.full(len(part), np.nan)
        if usable.any():
            with torch.inference_mode():
                axes = np.stack([one_model(m, cloud[usable], support[usable]).cpu().numpy() for m in models], axis=1)
            vector = np.linalg.eigh(axes.transpose(0,2,1)@axes)[1][:,:,-1]
            error[usable] = angular(vector,self.val["direction"][part][usable])
        exists = error[np.isfinite(error)]
        metrics = dict(mean=float(exists.mean()) if len(exists) else 90., p95=float(np.quantile(exists,.95)) if len(exists) else 90.,
                       median=float(np.median(exists)) if len(exists) else 90.,coverage=float(usable.mean()),samples=int(usable.sum()))
        rows = pd.DataFrame(dict(sample_id=self.val["sample_id"][part],group_id=self.val["group_id"][part],error=error))
        return metrics,rows

    def evaluate(self,path,params,split,dest):
        models = self.ensemble if path == self.reference else [self.model(path)]
        return tables(dest,*self.score(models,params,split))

    def fit(self,params,seed,epochs,dest,trial):
        torch.manual_seed(seed)
        model = self.model(self.reference,params["dropout"])
        opt = torch.optim.AdamW(model.parameters(),lr=params["lr"],weight_decay=params["wd"])
        i = (15,23).index(params["radius"])
        cloud = self.train["cloud"][:,i,:params["samples"]]
        mask = self.train["cloud_valid"][:,i,:params["samples"]]
        active = np.flatnonzero(mask.any(1))
        target = torch.from_numpy(self.train["direction"]).cuda()
        def train(part,rng):
            axes = one_model(model,cloud[part],mask[part]).float()
            dot = (axes*target[part]).sum(1).clamp(-1,1).abs()
            weight = params["axis_weight"]
            return (weight*(1-dot.square())+(1-weight)*(1-dot)).mean()
        path = dest/"selected.pt"
        save = lambda: torch.save(dict(model=model.state_dict(),radii=[params["radius"]],
                                       samples=params["samples"]),path)
        score = lambda: self.score([model],params,"screen")[0]
        result = optimize_epochs(model,opt,epochs,params["batch_size"],active,train,score,
                                 "mean",save,dest,seed,trial,self.budget,maximize=False,
                                 record_loss=params.get("record_loss", False))
        return path,result


def native_clouds(data,p8,manifest,work,budget):
    path = work/"predicted_development.npz"
    if path.is_file():
        with np.load(path,allow_pickle=False) as raw:
            return dict(raw)
    val = pd.read_parquet(p8/"rgbd_cache/val_cohort.parquet").query("grasp_success==1")
    with np.load(p8/"grasp/point_roi_development.npz",allow_pickle=False) as pred:
        uv = dict(zip(pred["sample_id"],pred["uv"][:,0]))
    frame = pd.read_parquet(manifest)
    ds = GraspPoseDataset(data,frame,"val")
    idx = ds.rows.loc[ds.rows.sample_id.isin(val.sample_id)].sort_values(["depth_archive_path","depth_member_id"]).index
    result = []
    try:
        for i in idx:
            budget.check()
            sample = ds[i]
            label = sample["label"]
            position = uv[sample["sample_id"]]
            pose = label["grip_data"]["grip_3d_pose"]
            axis = np.asarray(label["robot_tf"]["rotation_3x3"]).reshape(3,3).T @ [pose["roll"],pose["pitch"],pose["yaw"]]
            if not np.isfinite(axis).all() or np.linalg.norm(axis) <= 0:
                continue
            axis = (axis/np.linalg.norm(axis)).astype(np.float32)
            points = np.zeros((2,160,3), np.float32)
            valid = np.zeros((2,160),dtype=bool)
            if np.isfinite(position).all():
                h,w = sample["depth"].shape
                u,v=np.clip(position*[w,h],[0,0],[w-1,h-1]).astype(int)
                intr=label["camera_info"]["camera_intrinsic_param"]
                for j,radius in enumerate((15,23)):
                    support=neighbor_points(sample["depth"],intr,u,v,radius)
                    encoded=encode_cloud(support[0]) if support is not None else None
                    if encoded is not None:
                        points[j],valid[j]=encoded
            result.append((sample["sample_id"],sample["group_id"],points,valid,axis))
    finally:
        ds.store.close()
    values = {key:np.asarray(items) for key,items in zip(
        ("sample_id","group_id","cloud","cloud_valid","direction"),zip(*result))}
    np.savez_compressed(path,**values)
    return values


class Behavior:
    def __init__(self,base,work,budget):
        self.budget,self.epochs = budget,2
        c6=json.loads((base/"phase6/deploy/manifest.json").read_text())
        action=base/"followup/cnn_full/action"
        self.reference=base/"phase5/domains/mix_random_l1_42.pt"
        self.global_reference=Path(c6["behavior_checkpoint"])
        self.names=json.loads((action/"lock.json").read_text())["classes"]
        self.frame=pd.read_parquet(base/"extension/full_data/frames.parquet")
        frame=self.frame
        self.rgb=np.load(base/"followup/cnn_full/pixels/pixels.npy",mmap_mode="r")
        assert np.array_equal(np.load(base/"followup/cnn_full/pixels/ids.npy"),frame.frame_id.to_numpy(dtype=str))
        self.masks,self.boxes,self.detected=spatial(base/"extension/full_embedding",frame)
        self.labels=pd.Categorical(frame.behavior,categories=self.names).codes.astype(np.int64)
        if self.labels.min()<0:
            raise ValueError("Unexpected action taxonomy")
        self.cr=group_keys(frame)["CR_code"].astype(str).to_numpy()
        groups=pd.read_csv(base/"followup/geometry/holdout_groups.csv",dtype={"value":str})
        held=np.isin(self.cr,groups.loc[groups.type.eq("CR_code"),"value"])
        train=frame.role.eq("train").to_numpy() & ~held
        clean_val=frame.role.eq("val").to_numpy() & ~held
        self.final=np.flatnonzero(frame.role.eq("val").to_numpy() & held)
        self.all_final=np.flatnonzero(frame.role.eq("test").to_numpy())
        fit=[]
        rng=np.random.default_rng(9242)
        for l,name in enumerate(self.names):
            active=np.flatnonzero(train & (self.labels==l))
            fit.extend(rng.choice(active,min(len(active),850 if "실패" in name else 1200),replace=False))
        self.fit_ids=np.asarray(fit)
        available=np.flatnonzero(clean_val)
        screen,confirm=folds(frame.video_id.to_numpy()[available])
        self.ids={"screen":available[screen],"confirm":available[confirm],"held":self.final,"test":self.all_final}
        assert not set(frame.video_id.iloc[self.fit_ids]) & set(frame.video_id.iloc[available])
        assert not set(self.cr[available]) & set(self.cr[self.final])
        q=frame[JOINTS].to_numpy(np.float32)
        scaler=StandardScaler().fit(q[train])
        self.q=scaler.transform(q).astype(np.float32)
        self.global_q=joblib.load(action/"joint_scaler.joblib").transform(q).astype(np.float32)
        self.scaler_path=work/"joint_scaler.joblib"
        joblib.dump(scaler,self.scaler_path)
        self.counts=np.bincount(self.labels[self.fit_ids],minlength=len(self.names))
        self.initial=dict(lr=.00008,wd=.01,dropout=0.,class_power=.35,gamma=0.,mix_prob=.5,mix_alpha=.1)
        for name,idx in (("train",self.fit_ids),("screen",self.ids["screen"]),("confirm",self.ids["confirm"]),
                         ("held",self.ids["held"])):
            frame.iloc[idx][["frame_id","video_id","behavior"]].assign(CR=self.cr[idx]).to_parquet(work/f"{name}.parquet",index=False)

    def suggest(self,t):
        return dict(lr=t.suggest_float("lr",1e-5,3e-4,log=True),wd=t.suggest_float("wd",1e-6,.02,log=True),
                    dropout=t.suggest_categorical("dropout",[0.,.15,.3]),
                    class_power=t.suggest_categorical("class_power",[0.,.35,.6]),
                    gamma=t.suggest_categorical("gamma",[0.,1.,2.]),
                    mix_prob=t.suggest_categorical("mix_prob",[0.,.25,.5,.75]),
                    mix_alpha=t.suggest_categorical("mix_alpha",[.05,.1,.3]))

    def model(self,path):
        mdl=Transfer("resnet18","partial","joints_rgb_mask","action",len(self.names),WEIGHTS).cuda()
        mdl.load_state_dict(state_of(path))
        return mdl.eval()

    def input(self,idx,q):
        rgb=torch.from_numpy(self.rgb[idx].copy()).cuda().permute(0,3,1,2).float()
        mask=torch.from_numpy(np.unpackbits(self.masks[idx],axis=1).reshape(-1,1,80,80)).cuda()
        return rgb, mask,torch.from_numpy(self.boxes[idx]).cuda(),torch.from_numpy(self.detected[idx]).cuda(),torch.from_numpy(q[idx]).cuda()

    def score(self,model,split,q,dest=None):
        idx=self.ids[split]
        guesses=[]
        with torch.inference_mode(), torch.autocast("cuda",dtype=torch.float16):
            for j in np.array_split(idx,int(np.ceil(len(idx)/64))):
                self.budget.check()
                guesses.append(model(*self.input(j,q)).argmax(1).cpu().numpy())
        pred=np.concatenate(guesses)
        detail,metrics=summarize(self.labels[idx],pred,self.names)
        rows=pd.DataFrame(dict(frame_id=self.frame.frame_id.iloc[idx].to_numpy(),group_id=self.frame.video_id.iloc[idx].to_numpy(),
                          CR=self.cr[idx],target=self.labels[idx],prediction=pred))
        domain=[]
        for _, group in rows.groupby("CR"):
            if len(group)>=30:
                domain.append(summarize(group.target,group.prediction,self.names)[1]["macro_f1"])
        metrics["domain_macro_f1"]=float(np.mean(domain)) if domain else metrics["macro_f1"]
        for label in ("상품 파지 실패","파지 실패","상품 이송 실패"):
            chosen=detail.loc[detail.behavior.eq(label),"f1"]
            if len(chosen):
                metrics[label]=float(chosen.iloc[0])
        if dest:
            dest.mkdir(parents=True,exist_ok=True)
            detail.to_csv(dest/"per_behavior.csv",index=False)
            detail.to_parquet(dest/"per_behavior.parquet",index=False)
            matrix=confusion_matrix(rows.target,rows.prediction,labels=np.arange(len(self.names)))
            pd.DataFrame(matrix,index=self.names,columns=self.names).rename_axis("observed").to_csv(dest/"confusion.csv")
        return {k:v.item() if isinstance(v,np.generic) else v for k,v in metrics.items()},rows

    def evaluate(self,path,params,split,dest):
        q=self.global_q if path==self.global_reference else self.q
        return tables(dest,*self.score(self.model(path),split,q,dest))

    def fit(self,params,seed,epochs,dest,trial):
        torch.manual_seed(seed)
        rng=np.random.default_rng(seed)
        mdl=self.model(self.reference)
        for p in mdl.net.layer4.parameters():
            p.requires_grad_(False)
        for p in mdl.net.layer4[-1].parameters():
            p.requires_grad_(True)
        opt=torch.optim.AdamW(filter(lambda p:p.requires_grad,mdl.parameters()),lr=params["lr"],weight_decay=params["wd"])
        counts=np.maximum(1,self.counts)
        weight=torch.as_tensor(np.minimum(3.,(counts.max()/counts)**params["class_power"]),device="cuda",dtype=torch.float32)
        mdl.head[1].register_forward_hook(lambda _,args,output:F.dropout(output,params["dropout"],mdl.training))
        def mixing(_,args,x):
            if not mdl.training or rng.random()>=params["mix_prob"] or len(x)<2:
                return x
            donor=torch.randperm(len(x),device=x.device)
            mean=x.mean((2,3),keepdim=True).detach()
            std=(x.float().var((2,3),keepdim=True,unbiased=False)+1e-6).sqrt().to(x.dtype).detach()
            blend=x.new_tensor(rng.beta(params["mix_alpha"],params["mix_alpha"],len(x))).view(-1,1,1,1)
            return (x-mean)/std*(blend*std+(1-blend)*std[donor])+blend*mean+(1-blend)*mean[donor]
        mdl.net.layer1.register_forward_hook(mixing)
        def train(part,_):
            logits=mdl(*self.input(part,self.q)).float()
            y=torch.as_tensor(self.labels[part],device="cuda")
            ce=F.cross_entropy(logits,y,reduction="none")
            return (ce*weight[y]*(1-ce.neg().exp())**params["gamma"]).sum()/weight[y].sum()
        path=dest/"selected.pt"
        save=lambda:torch.save(dict(model=mdl.state_dict(),scaler=str(self.scaler_path)),path)
        score=lambda:self.score(mdl,"screen",self.q)[0]
        result=optimize_epochs(mdl,opt,epochs,64,self.fit_ids,train,score,"domain_macro_f1",save,dest,seed,trial,
                               self.budget,record_loss=params.get("record_loss", False))
        return path,result
