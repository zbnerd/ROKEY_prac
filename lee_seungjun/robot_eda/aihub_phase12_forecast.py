"""Group-OOF RF residual training for two observed endpoint changes."""
import argparse
import json
from pathlib import Path
from time import monotonic

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.nn import functional as F

from aihub_phase6_baseline import cache_rows, save
from aihub_state_pairs import JOINTS
from aihub_suction_phase9 import Budget, folds, write_json
from runtime.inference.robot import SingleDecodeRobot, camera_forecast


def split_input(base, folder, budget):
    phase = base/"phase6"
    source = base/"extension"
    pairs = pd.read_parquet(source/"pairs/pairs.parquet").reset_index(drop=True)
    assert pairs.groupby("video_id").role.nunique().max() == 1
    pca = joblib.load(phase/"oof/forecast_pca.joblib")
    recorded = np.load(phase/"live/predictions.npz", allow_pickle=False)
    historical = np.load(phase/"deploy/live_endpoint_features.npz", allow_pickle=False)
    fit = pairs.role.eq("train").to_numpy()
    val = pairs.role.eq("val").to_numpy()
    test = pairs.role.eq("test").to_numpy()
    fit_ids = pairs.frame_id_t[fit].to_numpy(str)
    if len(np.unique(fit_ids)) != len(fit_ids):
        raise ValueError("Expected one endpoint per input frame")
    arrays = cache_rows(source/"full_embedding",fit_ids,("rgb",))
    ids = pairs.frame_id_t[val].to_numpy(str)
    assert np.array_equal(historical["frame_id"],ids)
    order = pd.Index(recorded["frame_id"]).get_indexer(ids)
    if (order < 0).any():
        raise ValueError("Missing frozen live pose")
    target = pairs[[f"delta_{j}" for j in JOINTS]].to_numpy(np.float32)
    capture = folder/"test_features.npz"
    paths = pairs.frame_id_t[test].to_numpy(str)
    if not capture.exists():
        budget.check(120)
        engine = SingleDecodeRobot(base, Path("/workspace/models/aihub_vision"))
        images = source/"full_data/images/test"
        poses, features = [], []
        with torch.inference_mode():
            for part in np.array_split(paths,int(np.ceil(len(paths)/32))):
                budget.check(5)
                pose, *_, details = engine.infer([images/f"{i}.jpg" for i in part],details=True)
                poses.append(pose)
                features.append(details["embeddings"])
        np.savez_compressed(capture,frame_id=paths,q=np.concatenate(poses),rgb=np.concatenate(features))
        del engine
        torch.cuda.empty_cache()
    fresh = np.load(capture,allow_pickle=False)
    assert np.array_equal(fresh["frame_id"],paths)
    base_models = [joblib.load(phase/f"oof/forecast_oof_{i}.joblib") for i in (42,43)]
    controls = {"validation":camera_forecast(base_models,pca,recorded["pose"][order],historical["rgb"]),
                "test":camera_forecast(base_models,pca,fresh["q"],fresh["rgb"])}
    train_q = []
    for seed in (42,43):
        q = pd.read_parquet(phase/f"oof/pose_oof_{seed}.parquet").set_index("frame_id")
        train_q.append(q.loc[fit_ids,JOINTS].to_numpy(np.float32))
    return (np.mean(train_q,axis=0), pca.transform(arrays["rgb"].astype(np.float32)), target[fit],
            pairs.video_id[fit].to_numpy()), {
        "validation":(recorded["pose"][order],pca.transform(historical["rgb"]),target[val],pairs.video_id[val].to_numpy()),
        "test":(fresh["q"],pca.transform(fresh["rgb"]),target[test],pairs.video_id[test].to_numpy())}, controls


def forest_oof(train, folder, budget):
    q, rgb, y, group = train
    path = folder/"group_forest.joblib"
    if path.exists():
        return joblib.load(path)
    options = dict(n_estimators=36,max_depth=15,min_samples_leaf=3,n_jobs=4,random_state=1205)
    oof = np.empty_like(y)
    for fit, confirm in GroupKFold(4).split(q, groups=group):
        budget.check(60)
        if set(group[fit]) & set(group[confirm]):
            raise ValueError("Group leakage")
        oof[confirm] = RandomForestRegressor(**options).fit(q[fit],y[fit]).predict(q[confirm])
    model = RandomForestRegressor(**options).fit(q,y)
    sx = StandardScaler().fit(np.c_[q,rgb,oof])
    sy = StandardScaler().fit(y-oof)
    state = model,sx,sy,oof
    joblib.dump(state,path,compress=3)
    return state


def measure(y, prediction):
    diff = prediction - y
    return dict(rmse=float(np.sqrt(np.square(diff).mean())),
                mae=float(np.abs(diff).mean()), joints_rmse=np.sqrt(np.square(diff).mean(0)).tolist())


def network(width, dropout):
    return nn.Sequential(nn.Linear(44,width),nn.GELU(),nn.Dropout(dropout),
                         nn.Linear(width,width//2),nn.GELU(),nn.Linear(width//2,6))


def fit(inputs, valid, tr_idx, dev_idx, seed, width, dropout, loss_name, folder, budget):
    folder.mkdir(exist_ok=True)
    torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    start = monotonic()
    tx, ty = (torch.as_tensor(x,device="cuda",dtype=torch.float32) for x in inputs)
    vx = torch.as_tensor(valid[0],device="cuda",dtype=torch.float32)
    opt_model = network(width,dropout).cuda()
    opt = torch.optim.AdamW(opt_model.parameters(),lr=.001,weight_decay=.006)
    amp = torch.amp.GradScaler("cuda")
    best,stale,curve = float("inf"),0,[]
    path = folder/"best.pt"
    for epoch in range(1,31):
        budget.check(10)
        opt_model.train()
        mean = 0.
        for i in torch.randperm(len(tx),device="cuda").split(512):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.float16):
                p = opt_model(tx[i])
                loss = F.mse_loss(p,ty[i]) if loss_name == "mse" else F.smooth_l1_loss(p,ty[i],beta=.75)
            amp.scale(loss).backward()
            amp.step(opt)
            amp.update()
            mean += float(loss.detach())*len(i)
        opt_model.eval()
        with torch.inference_mode():
            guess = valid[1]+valid[3].inverse_transform(opt_model(vx).cpu().numpy())
        score = measure(valid[2][dev_idx],guess[dev_idx])["rmse"]
        curve.append(dict(epoch=epoch, train_loss=mean/len(tx), development_rmse=score))
        if score < best:
            best,stale=score,0
            torch.save(dict(model=opt_model.state_dict(),width=width,dropout=dropout,seed=seed),path)
        else:
            stale+=1
        if stale>=5:
            break
    pd.DataFrame(curve).to_csv(folder/"curve.csv",index=False)
    state=torch.load(path,map_location="cpu",weights_only=True)
    opt_model.load_state_dict(state["model"])
    with torch.inference_mode():
        guess=valid[1]+valid[3].inverse_transform(opt_model(vx).cpu().numpy())
    return dict(seed=seed,width=width,dropout=dropout,loss=loss_name,checkpoint=str(path),
                screen=measure(valid[2][dev_idx],guess[dev_idx]),confirm=measure(valid[2][tr_idx],guess[tr_idx]),
                gpu_peak_mib=torch.cuda.max_memory_allocated()/2**20, wall_seconds=monotonic()-start)


def paired_interval(y, before, after, groups):
    blocks = [np.flatnonzero(groups == item) for item in np.unique(groups)]
    rng = np.random.default_rng(1250)
    values = []
    for _ in range(500):
        part = np.concatenate([blocks[i] for i in rng.integers(len(blocks),size=len(blocks))])
        values.append(measure(y[part], after[part])["rmse"]-measure(y[part], before[part])["rmse"])
    return np.quantile(values,[.025,.975]).tolist()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--budget",type=Path,required=True)
    args=p.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.set_num_threads(3)
    output=args.output
    output.mkdir(parents=True,exist_ok=True)
    budget=Budget(args.budget)
    train, splits, control=split_input(args.base,output,budget)
    forest,sx,sy,oof=forest_oof(train,output,budget)
    train_x=sx.transform(np.c_[train[0],train[1],oof])
    train_y=sy.transform(train[2]-oof)
    def inputs(part):
        q,rgb,truth,group=splits[part]
        predicted=forest.predict(q)
        return sx.transform(np.c_[q,rgb,predicted]),predicted,truth,sy
    val=inputs("validation")
    screen,confirm=folds(splits["validation"][3],seed=1206)
    records=[]
    for i,(width,dropout,loss) in enumerate(((96,0.,"mse"),(192,.12,"mse"),(192,.12,"huber"))):
        records.append(fit((train_x,train_y),val,confirm,screen,121,width,dropout,loss,output/f"trial_{i}",budget))
    winner=min(records,key=lambda row:row["screen"]["rmse"])
    for seed in (122,123):
        records.append(fit((train_x,train_y),val,confirm,screen,seed,winner["width"],winner["dropout"],winner["loss"],
                           output/f"confirm_{seed}",budget))
    frozen_confirm=measure(val[2][confirm],control["validation"][confirm])
    confirmation=[winner,*records[-2:]]
    adopt=all(r["confirm"]["rmse"] < frozen_confirm["rmse"]-.05 for r in confirmation)
    metrics=[]
    for part in ("validation","test"):
        values, base, y, _ = inputs(part)
        state=torch.load(winner["checkpoint"],map_location="cpu",weights_only=True)
        model=network(state["width"],state["dropout"]).cuda().eval()
        model.load_state_dict(state["model"])
        with torch.inference_mode():
            guess=base+sy.inverse_transform(model(torch.tensor(values,dtype=torch.float32,device="cuda")).cpu().numpy())
        before=control[part]
        metrics.extend([dict(cohort=part,model="frozen",n=len(y),**measure(y,before)),
                        dict(cohort=part,model="phase12",n=len(y),**measure(y,guess),
                             paired_rmse_change_ci=paired_interval(y,before,guess,splits[part][3]))])
    save(metrics,output,"comparison")
    write_json(output/"selection.json",dict(adopted_on_validation=adopt, frozen_confirm=frozen_confirm,
                chosen=winner, trials=records, metrics=metrics, train_rows=len(train[0]),
                validation_groups=len(np.unique(splits["validation"][3])), test_groups=len(np.unique(splits["test"][3]))))
    print(json.dumps(metrics),flush=True)


if __name__ == "__main__":
    main()
