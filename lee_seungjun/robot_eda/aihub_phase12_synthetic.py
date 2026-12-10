"""Train and validate a class-agnostic Gazebo mask with disjoint scene seeds."""
import argparse
import csv
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from aihub_suction_phase9 import Budget, write_json
from runtime.inference.synthetic_mask import mask_inputs, SIZE
from runtime.models.product import UNetLite


def load(root, role):
    metadata = json.loads((root / f"{role}.json").read_text())
    rows = []
    for row in metadata:
        if "path" in row:
            with np.load(root / role / row["path"], allow_pickle=False) as data:
                rows.append((data["rgb"], data["depth"], data["target"] > 0))
    if not rows:
        raise ValueError(f"No {role} frames")
    rgb, depth, mask = map(np.stack, zip(*rows))
    targets = F.interpolate(torch.from_numpy(mask).cuda()[:, None].float(), SIZE, mode="nearest")[:, 0]
    return mask_inputs(rgb, depth, "cuda"), targets, {r["seed"] for r in metadata}


def without_channels(data, mode):
    features, targets, seeds = data
    channels = slice(0, 3) if mode == "without_rgb" else slice(3, None)
    values = features.clone()
    values[:, channels] = 0.
    return values, targets, seeds


def objective(logits, truth):
    bce = F.binary_cross_entropy_with_logits(logits, truth, pos_weight=logits.new_tensor(6.))
    probability = logits.sigmoid()
    dice = (2 * (probability * truth).sum((1, 2)) + 1) / ((probability + truth).sum((1, 2)) + 1)
    return .55 * bce + .45 * (1 - dice.mean())


def augment(inputs, targets):
    scale = torch.rand((len(inputs), 3, 1, 1), device=inputs.device) * .50 + .75
    values = inputs.clone()
    values[:, :3] = (values[:, :3] * scale + (torch.rand_like(scale) - .5) * .16).clamp(0, 1)
    holes = torch.rand_like(values[:, 3:4]) < .045
    values[:, 3:] = values[:, 3:].masked_fill(holes, 0.)
    flips = torch.rand(len(inputs), device=inputs.device) < .5
    values[flips] = values[flips].flip(-1)
    targets = targets.clone()
    targets[flips] = targets[flips].flip(-1)
    return values, targets


@torch.inference_mode()
def score(model, features, truth):
    model.eval()
    with torch.autocast("cuda", dtype=torch.float16):
        logits = torch.cat([model(data).float() for data in features.split(8)])
    prob = logits.sigmoid()
    best = {}
    for cut in (.35, .45, .50, .55, .65):
        pred = prob >= cut
        i = (pred & truth.bool()).sum().item()
        union = (pred | truth.bool()).sum().item()
        iou = i / max(1, union)
        row = dict(iou=iou, threshold=cut, precision=i/max(1, pred.sum().item()),
                   recall=i/max(1, truth.sum().item()), validation_loss=float(objective(logits, truth)))
        if not best or iou > best["iou"]:
            best = row
    return best


def fit(train, val, dest, init, seed, epochs, budget, mode="full"):
    if mode in {"without_rgb", "without_depth"}:
        train, val = without_channels(train, mode), without_channels(val, mode)
    dest.mkdir(exist_ok=True)
    torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    start = monotonic()
    model = UNetLite(5).cuda()
    model.load_state_dict(torch.load(init, weights_only=True, map_location="cpu")["model"])
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.001)
    scale = torch.amp.GradScaler("cuda")
    latest = dest / "resume.pt"
    best, first, stale, curve = None, 1, 0, []
    features, truth, _ = train
    if latest.exists():
        state = torch.load(latest, weights_only=True, map_location="cpu")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        scale.load_state_dict(state["scaler"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        first, best, stale, curve = state["epoch"] + 1, state["best"], state["stale"], state["curve"]
    for epoch in range(first, epochs + 1):
        budget.check(25)
        model.train()
        loss_total = 0.
        for pop in torch.randperm(len(features), device="cuda").split(8):
            inputs, target = features[pop], truth[pop]
            if mode != "without_augmentation":
                inputs, target = augment(inputs, target)
                if mode == "without_rgb":
                    inputs[:, :3] = 0.
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = objective(model(inputs).float(), target)
            scale.scale(loss).backward()
            scale.step(opt)
            scale.update()
            loss_total += float(loss.detach()) * len(pop)
        stats = dict(epoch=epoch, train_loss=loss_total/len(features), **score(model, *val[:2]))
        curve.append(stats)
        with (dest / "curve.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(stats))
            writer.writeheader()
            writer.writerows(curve)
        if best is None or stats["iou"] > best["iou"] + .001:
            best, stale = stats, 0
            torch.save(dict(model=model.state_dict(), threshold=best["threshold"], seed=seed,
                            resolution=list(SIZE)), dest / "selected.pt")
        else:
            stale += 1
        temp = latest.with_suffix(".pending")
        torch.save(dict(model=model.state_dict(), optimizer=opt.state_dict(), scaler=scale.state_dict(),
                        rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(),
                        epoch=epoch, best=best, stale=stale, curve=curve), temp)
        temp.replace(latest)
        if stale >= 5:
            break
    return dict(seed=seed, checkpoint=str(dest / "selected.pt"), **best,
                wall_seconds=monotonic()-start, peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("init", type=Path)
    parser.add_argument("--budget", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--ablation", action="store_true", help="Run paired seed-121 input ablations")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Phase 12 continuation")
    torch.set_num_threads(3)
    args.output.mkdir(parents=True, exist_ok=True)
    train, val = load(args.data, "train"), load(args.data, "validation")
    if train[2] & val[2]:
        raise ValueError("Gazebo training and validation seeds overlap")
    budget = Budget(args.budget)
    if args.ablation:
        variants = ("without_rgb", "without_depth", "without_augmentation")
        rows = [dict(mode=mode, **fit(train, val, args.output / mode, args.init, 121, args.epochs, budget, mode))
                for mode in variants]
        write_json(args.output / "ablation.json", rows)
        return
    rows = []
    for seed in (121, 122, 123):
        row = fit(train, val, args.output / str(seed), args.init, seed, args.epochs, budget)
        rows.append(row)
        print(row, flush=True)
    write_json(args.output / "selection.json", dict(selected=rows[0], seeds=rows,
               train_frames=len(train[0]), validation_frames=len(val[0]),
               train_seeds=sorted(train[2]), validation_seeds=sorted(val[2])))


if __name__ == "__main__":
    main()
