"""Training-only RGB-D HPO with predicted masks on both development partitions."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from aihub_suction_affordance import UNetLite
from aihub_suction_phase8_grasp import ROIHeatmap, batch, load_shards, point_metrics, points, uv_targets, warp
from aihub_suction_phase9 import folds, write_json


def optimize_epochs(model, optimizer, epochs, batch_size, ids, train, evaluate, objective,
                    checkpoint, dest, seed, trial, budget, maximize=True, record_loss=False):
    dest.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    scale = torch.amp.GradScaler("cuda")
    best, stale, history = None, 0, []
    for epoch in range(epochs):
        budget.check(12)
        model.train()
        losses = torch.zeros(2, device="cuda") if record_loss else None
        for part in np.array_split(rng.permutation(ids), int(np.ceil(len(ids) / batch_size))):
            budget.check()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = train(part, rng)
            if loss is not None:
                if losses is not None:
                    losses[0] += loss.detach().float() * len(part)
                    losses[1] += len(part)
                scale.scale(loss).backward()
                scale.step(optimizer)
                scale.update()
        model.eval()
        row = evaluate()
        history.append(dict(epoch=epoch+1, **row))
        if losses is not None:
            history[-1]["train_loss"] = float(losses[0] / losses[1].clamp_min(1))
        pd.DataFrame(history).to_csv(dest / "learning_curve.csv", index=False)
        print(dest.name, history[-1], flush=True)
        value = row[objective]
        if best is None or (value > best[objective] if maximize else value < best[objective]):
            stale, best = 0, row
            checkpoint()
        else:
            stale += 1
        if trial:
            trial.report(value, epoch)
            if trial.should_prune():
                import optuna
                raise optuna.TrialPruned()
        if stale >= 2:
            break
    return best


def tables(folder, metrics, rows):
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / "metrics.json", metrics)
    rows.to_parquet(folder / "predictions.parquet", index=False)
    return metrics


class RGBD:
    def __init__(self, name, base, work, budget):
        self.name, self.work, self.budget = name, work, budget
        p8 = base / "suction_phase8"
        import json
        manifest = json.loads((p8 / "phase8_selected_manifest.json").read_text())
        self.reference = Path(manifest[f"{name}_checkpoint"])
        self.train, self.val = [load_shards(p8 / "rgbd_cache", role) for role in ("train", "val")]
        self.predicted = np.load(p8 / "grasp/val_predicted_masks.npy", allow_pickle=False)
        cohort = pd.read_parquet(p8 / "rgbd_cache/val_cohort.parquet")
        assert not set(cohort.group_id) & set(pd.read_parquet(p8 / "rgbd_cache/train_cohort.parquet").group_id)
        screen, confirm = folds(cohort.group_id)
        self.ids = {k: np.flatnonzero(v) for k, v in {"screen":screen, "confirm":confirm}.items()}
        cohort.assign(partition=np.where(screen, "screen", "confirm")).to_parquet(work/"development.parquet", index=False)
        point = dict(sigma=0., padding=.10, size=192, heat_scale=1., coordinate=0., peak=0., separation=1)
        region = dict(dice=0., gamma=0., positive=4., threshold=.5)
        self.initial = dict(lr=.0005, wd=.01, batch_size=32, **(point if name == "point" else region))
        self.epochs = 4

    def suggest(self, trial):
        p = dict(lr=trial.suggest_float("lr", 3e-5, 1e-3, log=True),
                 wd=trial.suggest_float("wd", 1e-6, .02, log=True),
                 batch_size=trial.suggest_categorical("batch_size", [16,32,64]))
        if self.name == "point":
            p.update(sigma=trial.suggest_categorical("sigma", [0.,1.,2.,3.,5.]),
                     padding=trial.suggest_categorical("padding", [.05,.10,.20]),
                     size=trial.suggest_categorical("size", [160,192,224]),
                     heat_scale=trial.suggest_categorical("heat_scale", [1., 1.25]),
                     coordinate=trial.suggest_categorical("coordinate", [0.,.05,.15]),
                     peak=0., separation=1)
        else:
            p.update(dice=trial.suggest_categorical("dice", [0.,.25,.5,.75]),
                     gamma=trial.suggest_categorical("gamma", [0.,1.,2.]),
                     positive=trial.suggest_categorical("positive", [2.,4.,6.]),
                     threshold=.5)
        return p

    def load(self, path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        model = (ROIHeatmap() if self.name == "point" else UNetLite(5)).cuda()
        model.load_state_dict(state["model"])
        return model.eval(), state

    def make_prediction(self, model, state, params, split):
        points_mode = self.name == "point"
        indices = self.ids[split]
        content = {key: value[indices] for key, value in self.val.items()}
        mask = self.predicted[indices]
        affine = warp(mask, params["padding"]) if points_mode else None
        chunks, predictions, truth = [], [], []
        side = params["size"] if points_mode else 128
        scale = state["depth_scale" if points_mode else "depth_raw_p95"]
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            for part in np.array_split(np.arange(len(indices)), int(np.ceil(len(indices)/32))):
                rgb, depth, obj = batch(content, mask, part, scale, side, affine)
                if points_mode:
                    raw = resize_heatmap(model(torch.cat((rgb, depth, obj), 1)), params)
                    chunks.append(points(raw, obj, params.get("top_k", 5), affine[part].cuda(), threshold=params["peak"],
                                         separation=params["separation"]))
                else:
                    raw = model(torch.cat((rgb, depth), 1)).float().sigmoid() * obj[:,0].gt(0)
                    actual = torch.as_tensor(content["region"][part], device="cuda")[:,None].float()
                    actual = F.interpolate(actual, size=(128,128), mode="nearest")[:,0].bool()
                    predictions.append(raw.cpu().numpy())
                    truth.append(actual.cpu().numpy())
        if points_mode:
            uv = np.concatenate(chunks)
            metrics = point_metrics(content, uv)
            error = np.linalg.norm(uv[:,0]*content["shape"]-content["uv"], axis=1)
            actual = error[content["success"] & np.isfinite(error)]
            metrics["p95_px"] = np.quantile(actual, .95) if len(actual) else 1e6
            rows = pd.DataFrame(dict(sample_id=content["sample_id"], uv=uv.tolist(),
                                     error=np.where(content["success"],error,np.nan), success=content["success"]))
        else:
            prob, true = np.concatenate(predictions), np.concatenate(truth)
            guess = prob >= params["threshold"]
            i, g, t = ((guess & true).sum((1,2)), guess.sum((1,2)), true.sum((1,2)))
            metrics = dict(iou=i.sum()/max(1,(t+g-i).sum()), dice=2*i.sum()/max(1,(t+g).sum()),
                           precision=i.sum()/max(1,g.sum()), recall=i.sum()/max(1,t.sum()),
                           pixel_ap=pixel_ap(prob, true))
            rows = pd.DataFrame(dict(sample_id=content["sample_id"], intersection=i, truth=t, prediction=g))
        return {key:value.item() if isinstance(value,np.generic) else value for key,value in metrics.items()}, rows

    def evaluate(self, path, params, split, dest):
        return tables(dest, *self.make_prediction(*self.load(path), params, split))

    def fit(self, params, seed, epochs, dest, trial):
        torch.manual_seed(seed)
        model, state = self.load(self.reference)
        opt = torch.optim.AdamW(model.parameters(), lr=params["lr"], weight_decay=params["wd"])
        point_mode = self.name == "point"
        idx = np.flatnonzero(self.train["success"]) if point_mode else np.arange(len(self.train["rgb"]))
        obj = self.train["object_mask"]
        aff = warp(obj, params["padding"]) if point_mode else None
        path = dest/"selected.pt"
        def train(part, rng):
            rgb, depth, mask = batch(self.train, obj, part,
                    state["depth_scale" if point_mode else "depth_raw_p95"], params["size"] if point_mode else 128, aff)
            if params.get("rgbd_noise"):
                rgb, depth = corrupt_rgbd(rgb, depth, params["rgbd_noise"])
            if point_mode:
                margin = rng.choice((-1,0,1))
                if margin:
                    mask = F.max_pool2d(mask,3,1,1) if margin > 0 else 1-F.max_pool2d(1-mask,3,1,1)
                target = uv_targets(self.train, part, aff)
                valid = (target >= 0).all(1) & (target < 1).all(1)
                if not valid.any():
                    return None
                logits = resize_heatmap(model(torch.cat((rgb,depth,mask), 1)), params)[valid].float()
                return heat_loss(logits, target[valid], params)
            raw = model(torch.cat((rgb,depth), 1)).float()
            actual = torch.as_tensor(self.train["region"][part], device="cuda")[:,None].float()
            actual = F.interpolate(actual, size=(128,128), mode="nearest")[:,0]
            weight = actual*params["positive"] + (1-actual)*torch.where(mask[:,0].gt(0), .15, .8)
            ce = F.binary_cross_entropy_with_logits(raw, actual, reduction="none")
            prob = raw.sigmoid()
            focal = (1-(actual*prob+(1-actual)*(1-prob)))**params["gamma"]
            dice = (2*(prob*actual).sum((1,2))+1)/(prob.sum((1,2))+actual.sum((1,2))+1)
            return (1-params["dice"])*(ce*weight*focal).mean()+params["dice"]*(1-dice.mean())
        def save():
            payload = dict(state, model=model.state_dict())
            if point_mode:
                payload["size"] = params["size"]
            temp = path.with_suffix(".tmp")
            torch.save(payload,temp)
            temp.replace(path)
        def score():
            return self.make_prediction(model, state, params, "screen")[0]
        result = optimize_epochs(model,opt,epochs,params["batch_size"],idx,train,score,
                                 "pck_50" if point_mode else "iou",save,dest,seed,trial,self.budget,
                                 record_loss=params.get("record_loss", False))
        return path,result


def corrupt_rgbd(rgb, depth, strength):
    """Training-only exposure changes and independent missing depth samples."""
    shape = (len(rgb), 1, 1, 1)
    exposure = 1 + (torch.rand(shape, device=rgb.device) * 2 - 1) * strength
    rgb = rgb * exposure
    depth = depth.masked_fill(torch.rand_like(depth) < strength * .12, 0.)
    return rgb, depth


def resize_heatmap(raw, params):
    side = round(raw.shape[-1]*params["heat_scale"])
    return F.interpolate(raw[:,None],size=(side,side),mode="bilinear",align_corners=False)[:,0] if side != raw.shape[-1] else raw


def heat_loss(raw, target, params):
    side = raw.shape[-1]
    pixels = (target*side).long().clamp(0,side-1)
    if params["sigma"] == 0:
        loss = F.cross_entropy(raw.flatten(1), pixels[:,1]*side+pixels[:,0])
    else:
        grid = torch.arange(side,device=raw.device,dtype=raw.dtype)
        dx = grid[None,None,:]-(target[:,0]*side-.5)[:,None,None]
        dy = grid[None,:,None]-(target[:,1]*side-.5)[:,None,None]
        soft = (-.5*(dx.square()+dy.square())/params["sigma"]**2).flatten(1).softmax(1)
        loss = -(soft*raw.flatten(1).log_softmax(1)).sum(1).mean()
    if params["coordinate"]:
        prob = raw.flatten(1).softmax(1).reshape_as(raw)
        xy = (torch.arange(side,device=raw.device,dtype=raw.dtype)+.5)/side
        pred = torch.stack(((prob.sum(1)*xy).sum(1),(prob.sum(2)*xy).sum(1)), 1)
        loss = loss + params["coordinate"]*F.smooth_l1_loss(pred,target,beta=.05)
    return loss


def pixel_ap(probability, truth):
    # Calculate PR with fixed 512-bin resolution to avoid sorting a full image volume.
    bins = np.minimum(511, (probability.ravel() * 512).astype(np.int16))
    positives = np.bincount(bins, weights=truth.ravel(), minlength=512)[::-1]
    totals = np.bincount(bins, minlength=512)[::-1]
    precision = positives.cumsum() / totals.cumsum().clip(min=1)
    return float((precision * positives).sum() / max(1, positives.sum()))
