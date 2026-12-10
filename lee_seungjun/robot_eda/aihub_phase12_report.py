"""Export Phase 12 evidence and re-execute its notebook from completed runs."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat as nbf
from nbclient import NotebookClient
import numpy as np
import pandas as pd

TASKS = ("point", "region", "axis", "semantic", "segmentation", "behavior")
RUNS = ("geometry", "frozen", "robust", "ablation")
METRICS = dict(point="pck_50", region="iou", axis="mean", semantic="macro_f1",
               segmentation="mask_map", behavior="domain_macro_f1")


def read_json(path):
    return json.loads(path.read_text())


def emit_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def rooted_paths(value, root):
    if isinstance(value, dict):
        return {key.replace(str(root) + "/", ""): rooted_paths(item, root) for key, item in value.items()}
    if isinstance(value, list):
        return [rooted_paths(item, root) for item in value]
    return value.replace(str(root) + "/", "") if isinstance(value, str) else value


def plot(fig, target):
    fig.tight_layout()
    fig.savefig(target, metadata={"Date": None})
    plt.close(fig)


def learning_evidence(root, dest):
    trials = pd.concat([pd.read_csv(root / f"offline/{name}/trials.csv").assign(task=name)
                        for name in TASKS], ignore_index=True)
    for column in trials.select_dtypes(include="str"):
        trials[column] = trials[column].str.replace(str(root) + "/", "phase12/", regex=False)
    trials.to_csv(dest / "optuna_trials.csv", index=False)

    fig, panels = plt.subplots(2, 4, figsize=(13, 6))
    curves = []
    for axis, task in zip(panels.flat, (*TASKS, "gazebo_mask", "forecast")):
        metric = METRICS.get(task, "iou" if task == "gazebo_mask" else "development_rmse")
        if task in TASKS:
            selection = read_json(root / f"offline/{task}/decision.json")
            paths = sorted((root / "offline" / task).glob("*/learning_curve.csv"))
            axis.axhline(selection["frozen"]["screen"][metric], color="#525252", linestyle="--", label="frozen screen")
        else:
            paths = sorted((root / ("adapted" if task == "gazebo_mask" else task)).glob("*/curve.csv"))
        for path in paths:
            frame = pd.read_csv(path)
            curves.append(frame.assign(task=task, run=path.parent.name))
            if "trial" in path.parent.name or task in {"gazebo_mask", "forecast"}:
                axis.plot(frame.epoch, frame[metric], ".-", linewidth=1, label=path.parent.name)
        axis.set(title=f"{task} · {metric}", xlabel="Epoch")
        axis.legend(fontsize=6, loc="best")
    pd.concat(curves, ignore_index=True).to_csv(dest / "learning_curves.csv", index=False)
    timings = [dict(run=str(path.parent.relative_to(root)), **read_json(path))
               for path in sorted((root / "offline").glob("*/*/resources.json"))]
    pd.DataFrame(timings).to_csv(dest / "offline_gpu_timings.csv", index=False)
    plot(fig, dest / "learning_curves.svg")

    losses = []
    for task in ("semantic", "segmentation"):
        for path in sorted((root / "offline" / task).glob("trial_*/fit/results.csv")):
            losses.append(pd.read_csv(path).assign(task=task, run=path.parents[1].name))
    yolo = pd.concat(losses, ignore_index=True)
    yolo.to_csv(dest / "yolo_train_validation_losses.csv", index=False)
    fig, panels = plt.subplots(1, 3, figsize=(12, 3.7))
    for axis, task, key in zip(panels, ("semantic", "segmentation", "gazebo_mask"),
                               ("cls_loss", "seg_loss", "validation_loss")):
        if task == "gazebo_mask":
            first_seed = pd.read_csv(root / "adapted/121/curve.csv")
            axis.plot(first_seed.epoch, first_seed.train_loss, label="train / 121")
            axis.plot(first_seed.epoch, first_seed[key], "--", label="validation / 121")
        else:
            for run, data in yolo[yolo.task.eq(task)].groupby("run"):
                line, = axis.plot(data.epoch, data[f"train/{key}"], ".-", label=f"train / {run}")
                axis.plot(data.epoch, data[f"val/{key}"], ".--", color=line.get_color(), label=f"validation / {run}")
        axis.set(title=f"{task} · {key}", xlabel="Epoch", ylabel="Loss")
        axis.legend(fontsize=6)
    plot(fig, dest / "loss_curves.svg")


def simulation_evidence(root, dest):
    summaries, episodes, resources, stages = [], [], [], []
    for part in RUNS:
        source = root / f"gazebo_{part}"
        if not (source / "summary.json").is_file():
            continue
        summaries.extend(read_json(source / "summary.json"))
        table = pd.read_csv(source / "episodes.csv")
        omit = ["observation_latency", "planning_latency", "position_errors_m", "yaw_errors_deg"]
        episodes.append(table.drop(columns=omit, errors="ignore"))
        usage = pd.read_csv(source / "resources.csv")
        resources.append({"run": part, "sampled_wall_seconds": float(usage.monotonic_seconds.max()-usage.monotonic_seconds.min()),
                          **{name: {"mean": float(usage[name].mean()), "max": float(usage[name].max())}
                             for name in usage if name != "monotonic_seconds" and usage[name].notna().any()}})
        for line in (source / "episodes.jsonl").read_text().splitlines():
            row = json.loads(line)
            for number, detail in enumerate(row["stage_observations"], 1):
                stages.append(dict(**{name: row[name] for name in ("condition", "mode", "seed", "episode")},
                                   observation=number, **detail))
    for name, rows in (("gazebo_summary", summaries), ("system_resources", resources)):
        emit_json(dest / f"{name}.json", rows)
    all_episodes = pd.concat(episodes, ignore_index=True)
    all_episodes.to_csv(dest / "gazebo_episodes.csv", index=False)
    all_episodes.assign(success=all_episodes.status.eq("success")).groupby(
        ["mode", "condition", "seed"], as_index=False).agg(
        episodes=("episode", "size"), successes=("success", "sum")).to_csv(dest / "gazebo_by_seed.csv", index=False)
    pd.DataFrame(stages).to_csv(dest / "gazebo_perception_stages.csv", index=False)
    stage_columns = ("semantic_boxes", "display_instances", "frozen_support_instances", "frozen_heatmap",
                     "frozen_axes", "adapted_instances", "adapted_heatmap", "adapted_axes")
    stage_summary = []
    if stages:
        for (mode, condition), observations in pd.DataFrame(stages).groupby(["mode", "condition"]):
            counts = {column: int(observations[column].gt(0).sum()) for column in stage_columns}
            rejections = {}
            for column in ("frozen_rejects", "adapted_rejects", "hybrid_rejects"):
                total = Counter()
                for causes in observations[column]:
                    total.update(causes)
                rejections[column] = dict(total)
            stage_summary.append(dict(mode=mode, condition=condition, frames=len(observations),
                                      frames_with_stage=counts, rejects=rejections))
    emit_json(dest / "gazebo_perception_summary.json", stage_summary)
    paired_changes(all_episodes, dest)
    temporal = []
    for episode in sorted((root / "gazebo_ablation").glob("*-ml_temporal-*/ml_temporal_events.jsonl")):
        mode, _, seed, number = episode.parent.name.split("-")
        for event in map(json.loads, episode.read_text().splitlines()):
            if event["stage"] == "Temporal_support":
                temporal.append(dict(mode=mode, seed=int(seed), episode=int(number), frames=event["frames"],
                                     stable=event["stable"], window_ms=event["observation_window_ms"]))
    if temporal:
        pd.DataFrame(temporal).to_csv(dest / "gazebo_temporal_windows.csv", index=False)

    fig, axis = plt.subplots(figsize=(10, max(4, len(summaries) / 2.5)))
    for i, row in enumerate(summaries):
        rate = row["success"] / row["episodes"]
        lower, upper = row["success_wilson95"]
        axis.barh(i, rate, color="#11786f" if row["condition"] in ("ml_ranked", "ml_hybrid") else "#5285af")
        axis.errorbar(rate, i, xerr=[[max(0., rate-lower)], [max(0., upper-rate)]], fmt="none", color="#252525")
        axis.text(1.025, i, f'{row["success"]}/{row["episodes"]}', va="center")
    axis.set(yticks=range(len(summaries)), yticklabels=[r["mode"] + " / " + r["condition"] for r in summaries],
             xlim=(0,1.13), xlabel="Pick-and-place success rate (Wilson 95% CI)")
    axis.invert_yaxis()
    plot(fig, dest / "gazebo_success.svg")


def paired_changes(episodes, dest):
    rows = []
    rng = np.random.default_rng(12012)
    for mode, layout in episodes.groupby("mode"):
        cases = layout.assign(ok=layout.status.eq("success")).pivot(
            index=["seed", "episode"], columns="condition", values="ok")
        for baseline, candidate in (("ml", "ml_ranked"), ("ml_localization", "ml_ranked"),
                                    ("geometry", "ml_ranked"), ("ml_adapted", "ml_ranked"),
                                    ("ml_ranked_frozen", "ml_ranked"), ("ml_ranked", "ml_temporal"),
                                    ("ml_ranked", "ml_hybrid")):
            if baseline not in cases or candidate not in cases:
                continue
            pairs = cases[[baseline, candidate]].dropna().astype(float)
            if pairs.empty:
                continue
            differences = pairs[candidate] - pairs[baseline]
            values = [block.to_numpy() for _, block in differences.groupby(level="seed")]
            simulated = [np.concatenate([values[index] for index in rng.integers(len(values), size=len(values))]).mean()
                         for _ in range(2000)]
            low, high = np.quantile(simulated, [.025, .975])
            rows.append(dict(mode=mode, baseline=baseline, candidate=candidate, n=len(pairs), seeds=len(values),
                             difference=float(differences.mean()), bootstrap95_low=low, bootstrap95_high=high,
                             gains=int(differences.gt(0).sum()), regressions=int(differences.lt(0).sum())))
    pd.DataFrame(rows).to_csv(dest / "gazebo_paired_changes.csv", index=False)


def offline_evidence(root, dest):
    phase9 = root.parent / "suction_phase9/final_evaluation"
    behavior = root / "offline/behavior"
    for source, name in (
        (phase9 / "semantic_phase9_per_product.csv", "products_name_frozen"),
        (phase9 / "localization_phase9_per_product.csv", "products_location_frozen"),
        (phase9 / "segmentation_phase9_per_product.csv", "products_mask_frozen"),
        (phase9 / "semantic_phase9_confusion.csv", "product_confusion_frozen"),
        (root / "semantic_calibration/classwise_held_classes.csv", "products_name_hpo_candidate"),
        (root / "semantic_calibration/classwise_confusion.csv", "product_confusion_hpo_candidate"),
        (behavior / "ordinary_test/per_behavior.csv", "behavior_frozen_ordinary"),
        (behavior / "selected_test/per_behavior.csv", "behavior_candidate_ordinary"),
        (root / "behavior_cr_baseline/held/per_behavior.csv", "behavior_frozen_cr"),
        (behavior / "selected_held/per_behavior.csv", "behavior_candidate_cr"),
        (behavior / "ordinary_test/confusion.csv", "behavior_frozen_confusion"),
        (behavior / "selected_test/confusion.csv", "behavior_candidate_confusion"),
        (root / "forecast/comparison.csv", "forecast_comparison"),
        (root / "grasp_comparison.csv", "grasp_comparison"),
        (root / "grasp_bootstrap.csv", "grasp_bootstrap"),
    ):
        shutil.copyfile(source, dest / f"{name}.csv")
    product = pd.read_csv(dest / "products_name_frozen.csv").nsmallest(10, "f1")
    alternative = pd.read_csv(dest / "products_name_hpo_candidate.csv")[["class_id", "f1"]]
    product.merge(alternative.rename(columns={"f1": "classwise_threshold_f1"}), on="class_id"
                  ).to_csv(dest / "product_name_bottom10.csv", index=False)
    for name, path in (
        ("offline_attempts", "offline/attempts.json"),
        ("semantic_calibration", "semantic_calibration/decision.json"),
        ("forecast_selection", "forecast/selection.json"),
        ("gazebo_mask_selection", "adapted/selection.json"),
        ("recording", "bag_verified/summary.json"),
        ("frozen_before", "offline/frozen_before.json"),
        ("frozen_after", "frozen_final.json"),
        ("new_checkpoint_hashes", "new_checkpoint_hashes.json"),
    ):
        emit_json(dest / f"{name}.json", rooted_paths(read_json(root / path), root.parent))
    for name, path in (("synthetic_input_ablation", "adapted/ablation.json"),
                       ("environment", "environment.json"),
                       ("partition_audit", "offline/partition_audit.json"),
                       ("frozen_phase11_replay", "frozen_phase11_replay.json"),
                       ("frozen_phase11_replay_summary", "frozen_phase11_replay_summary.json"),
                       ("real_inference_latency", "real_inference_latency.json")):
        if (root / path).is_file():
            emit_json(dest / f"{name}.json", rooted_paths(read_json(root / path), root.parent))
    decisions = [read_json(root / f"offline/{name}/decision.json") for name in TASKS]
    emit_json(dest / "development_decisions.json", rooted_paths(decisions, root.parent))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    cm = pd.read_csv(dest / "product_confusion_frozen.csv", index_col=0)
    matrix = cm.to_numpy()
    matrices = [(matrix, "Frozen product names · all matrix entries")]
    cm = pd.read_csv(dest / "behavior_frozen_confusion.csv", index_col=0)
    matrices.append((cm.to_numpy(), "Frozen behavior · ordinary historical Test"))
    for axis, (values, title) in zip(axes, matrices):
        view = axis.imshow(values, cmap="Blues", norm=matplotlib.colors.SymLogNorm(linthresh=1.0))
        axis.set(title=title, xlabel="Predicted class index", ylabel="True class index")
        fig.colorbar(view, ax=axis)
    plot(fig, dest / "confusion.svg")

    fig, axes = plt.subplots(1, 3, figsize=(12,3.4))
    axis_summary = []
    products = []
    for split in ("holdout", "test"):
        for source, tag in ((phase9 / ("grasp_replay" if split=="holdout" else "grasp_test_phase9"), "9"),
                            (root / f"grasp_{split}", "12")):
            frame = pd.read_parquet(source / "grasp_selection/holdout_details.parquet")
            frame["region_iou"] = frame.intersection / frame.union.where(frame.union > 0)
            aligned = frame[["pointnet_degrees", "pca_matched_degrees"]].dropna()
            for metric in aligned:
                axis_summary.append(dict(split=split, model=tag, estimator=metric, n=len(aligned),
                                         mean=aligned[metric].mean(), median=aligned[metric].median(),
                                         p95=aligned[metric].quantile(.95)))
            for name, group in frame.groupby("product_class"):
                selected = group[group["success"]]
                products.append(dict(split=split, model=tag, product=name, groups=len(group),
                                     annotated_successes=len(selected),
                                     region_iou=group.intersection.sum()/max(1, group.union.sum()),
                                     point_mean_px=selected.point_error_px.mean(),
                                     pck50=selected.point_error_px.le(50).mean(),
                                     axis_mean_deg=selected.pointnet_degrees.mean()))
            for axis, metric, label in zip(axes, ("region_iou", "point_error_px", "pointnet_degrees"),
                                           ("Suction area IoU", "Point error (px)", "Axis error (deg)")):
                axis.ecdf(frame[metric].dropna(), label=f"{split} / {tag}")
                axis.set(xlabel=label, ylabel="Cumulative share")
    pd.DataFrame(axis_summary).to_csv(dest / "matched_axis_estimators.csv", index=False)
    pd.DataFrame(products).to_csv(dest / "grasp_per_product.csv", index=False)
    for axis in axes:
        if axis.lines:
            axis.legend(fontsize=6)
    plot(fig, dest / "grasp_distributions.svg")


def notebook(dest):
    nb = nbf.v4.new_notebook(cells=[
        nbf.v4.new_markdown_cell("# 12차 실측 결과\n\n보존된 집계에서 표를 재현한다. 모델 학습이나 시뮬레이터가 필요 없이 이 노트북을 실행할 수 있다."),
        nbf.v4.new_code_cell("""from pathlib import Path
import json
import pandas as pd
from IPython.display import display

artifacts = Path('aihub_phase12_results')
display(pd.read_csv(artifacts / 'grasp_comparison.csv').round(4))
display(pd.read_csv(artifacts / 'forecast_comparison.csv').drop(columns='joints_rmse').round(4))"""),
        nbf.v4.new_code_cell("""results = pd.read_json(artifacts / 'gazebo_summary.json')
display(results[['mode', 'condition', 'episodes', 'detected', 'with_candidates', 'attached', 'placed', 'success']])
print('Recording:', {k: v['completeness'] for k, v in json.loads((artifacts / 'recording.json').read_text()).items()})
print('Frozen assets:', json.loads((artifacts / 'frozen_after.json').read_text())['count'])"""),
        nbf.v4.new_code_cell("""trials = pd.read_csv(artifacts / 'optuna_trials.csv')
display(trials.groupby(['task', 'state']).size().rename('trials'))
print('Full per-class tables and confusion matrices: see the artifact directory.')"""),
    ], metadata={"kernelspec": {"display_name":"Python 3", "language":"python", "name":"python3"}})
    NotebookClient(nb, timeout=180, resources={"metadata": {"path": str(dest.parent)}}).execute()
    for cell in nb.cells:
        for output in cell.get("outputs", []):
            output.get("metadata", {}).pop("transient", None)
    nbf.write(nb, dest.parent / "AIHUB_PHASE12_RESULTS.ipynb")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    root, dest = args.root.resolve(), args.destination.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("SOURCE_DATE_EPOCH", "0")
    matplotlib.rcParams["svg.hashsalt"] = "phase12"
    matplotlib.rcParams["svg.fonttype"] = "none"
    learning_evidence(root, dest)
    offline_evidence(root, dest)
    simulation_evidence(root, dest)
    notebook(dest)


if __name__ == "__main__":
    main()
