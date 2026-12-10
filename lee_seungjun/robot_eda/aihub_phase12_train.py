"""Bounded frozen-checkpoint continuation on existing group-held development cohorts."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import time

import optuna
import pandas as pd
import torch

from aihub_suction_phase9 import Budget, BudgetEnded, TARGETS, gain, guarded, resources, write_json
from aihub_suction_phase9_models import task

ORDER = ("point", "region", "axis", "semantic", "segmentation", "behavior")
CONFIRM_SEEDS = (121, 122, 123)
EPOCHS = {"point": 4, "region": 4, "axis": 5, "semantic": 2, "segmentation": 2, "behavior": 3}


def defaults(adapter, name, manifest, phase9):
    params = {**adapter.initial}
    if name in ("point", "region", "axis"):
        params.update(phase9[name]["training"] or {})
        adapter.reference = Path(manifest[f"{name}_checkpoint"])
    if name == "axis":
        adapter.ensemble = [adapter.model(adapter.reference)]
    if name == "point":
        params.update(manifest["point_operating"])
    if name == "region":
        params.update(manifest["region_operating"])
    if name in ("semantic", "segmentation"):
        params.update(lr=.00025, optimizer="AdamW", warmup=.5, mosaic=.35)
    return dict(params, record_loss=True)


def tune(trial, name, base):
    params = {**base, "lr": trial.suggest_float("lr", base["lr"] / 2, base["lr"] * 2, log=True)}
    if name in ("point", "region"):
        params["rgbd_noise"] = trial.suggest_categorical("rgbd_noise", [0., .20, .35])
    if name == "point":
        params.update(sigma=trial.suggest_categorical("sigma", [0., 1., 2.]),
                      coordinate=trial.suggest_categorical("coordinate", [0., .1]))
    if name == "region":
        params["dice"] = trial.suggest_categorical("dice", [.25, .5, .65])
    if name == "axis":
        params["axis_weight"] = trial.suggest_categorical("axis_weight", [.8, .9, 1.])
    if name in ("semantic", "segmentation"):
        params["mosaic"] = trial.suggest_categorical("mosaic", [.10, .35, .60])
        params["resolution"] = trial.suggest_categorical("resolution", [512, 640])
        if params["resolution"] == 640:
            params["batch_size"] = 12
    if name == "behavior":
        params["mix_prob"] = trial.suggest_categorical("mix_prob", [.25, .5, .7])
        params["dropout"] = trial.suggest_categorical("dropout", [0., .10, .2])
    return params


def evaluate(adapter, path, params, split, directory):
    cached = directory / "metrics.json"
    if cached.exists():
        return json.loads(cached.read_text())
    return resources(lambda: adapter.evaluate(path, params, split, directory), directory)


def audit_frozen(base, dest):
    p10 = base / "suction_phase10"
    record = {}
    for name in ("frozen_models_after.json", "additional_runtime_hashes.json"):
        for artifact in json.loads((p10 / name).read_text()).values():
            path = Path(artifact["path"])
            with path.open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != artifact["sha256"]:
                raise ValueError(f"Frozen checkpoint SHA-256 mismatch: {path.name}")
            record[str(path)] = actual
    write_json(dest, dict(count=len(record), resources=record))


def run_task(name, base, output, budget, manifest, phase9, trials):
    work = output / name
    work.mkdir(exist_ok=True)
    decision = work / "decision.json"
    if decision.exists():
        return json.loads(decision.read_text())
    if name == "axis":
        frozen_cloud = base / "suction_phase9/axis/predicted_development.npz"
        cache = work / frozen_cloud.name
        if frozen_cloud.is_file() and not cache.exists():
            cache.symlink_to(frozen_cloud)
    adapter = task(name, base, work, budget)
    initial = defaults(adapter, name, manifest, phase9)
    metric = TARGETS[name]
    reference = adapter.reference
    frozen = {part: evaluate(adapter, reference, initial, part, work / f"frozen_{part}")
              for part in ("screen", "confirm")}
    result = dict(task=name, reference=str(reference), frozen=frozen, metric=metric, adopted=False,
                  hyperparameters=initial, checkpoint=str(reference))
    study = optuna.create_study(study_name=f"phase12_{name}", storage=f"sqlite:///{output / 'trials.sqlite3'}",
        load_if_exists=True, direction="minimize" if name == "axis" else "maximize",
        sampler=optuna.samplers.TPESampler(seed=12000 + ORDER.index(name), n_startup_trials=2),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=2, n_warmup_steps=1))
    for trial in study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.RUNNING,)):
        study.tell(trial.number, state=optuna.trial.TrialState.FAIL)
    if not study.trials:
        control = dict(lr=initial["lr"])
        variants = {"point": ("sigma", "coordinate"), "region": ("dice",), "axis": ("axis_weight",),
                    "semantic": ("mosaic", "resolution"), "segmentation": ("mosaic", "resolution"),
                    "behavior": ("mix_prob", "dropout")}
        control.update({key: initial[key] for key in variants[name]})
        if name in ("point", "region"):
            control["rgbd_noise"] = 0.
        study.enqueue_trial(control, user_attrs={"control": True})

    def objective(trial):
        budget.check(210)
        params = tune(trial, name, initial)
        folder = work / f"trial_{trial.number:02d}"
        path, scores = resources(lambda: adapter.fit(params, CONFIRM_SEEDS[0], EPOCHS[name], folder, trial), folder)
        trial.set_user_attr("params_full", params)
        trial.set_user_attr("checkpoint", str(path))
        trial.set_user_attr("screen", scores)
        return scores[metric]

    try:
        study.optimize(objective, n_trials=max(0, trials - len([t for t in study.trials if t.state.is_finished()])),
                       catch=(RuntimeError, ValueError, OSError))
    except BudgetEnded:
        pass
    study.trials_dataframe().to_csv(work / "trials.csv", index=False)
    inspected = [t for t in study.get_trials(states=(optuna.trial.TrialState.COMPLETE,))
                 if guarded(t.user_attrs["screen"], frozen["screen"], name)]
    margin = .30 if name == "axis" else .0025
    better = [t for t in inspected if gain(t.user_attrs["screen"], frozen["screen"], name) >= margin]
    if better:
        best = max(better, key=lambda t: gain(t.user_attrs["screen"], frozen["screen"], name))
        params = best.user_attrs["params_full"]
        confirmed = []
        for i, seed in enumerate(CONFIRM_SEEDS):
            try:
                budget.check(240)
                folder = work / f"confirm_{seed}"
                folder.mkdir(exist_ok=True)
                path = folder / "selected.pt"
                if i == 0:
                    if not path.exists():
                        shutil.copy2(best.user_attrs["checkpoint"], path)
                elif not (folder / "complete.json").exists():
                    path, _ = resources(lambda: adapter.fit(params, seed, EPOCHS[name], folder, None), folder)
                    write_json(folder / "complete.json", dict(seed=seed, checkpoint=str(path)))
                scores = evaluate(adapter, path, params, "confirm", folder / "audit")
                passed = guarded(scores, frozen["confirm"], name) and gain(scores, frozen["confirm"], name) >= margin
                confirmed.append(dict(seed=seed, checkpoint=str(path), metrics=scores, passed=passed))
            except BudgetEnded:
                break
        result.update(trial=best.number, trial_screen=best.user_attrs["screen"], confirmation=confirmed)
        if len(confirmed) == len(CONFIRM_SEEDS) and all(row["passed"] for row in confirmed):
            result.update(adopted=True, checkpoint=confirmed[0]["checkpoint"], hyperparameters=params)
    result["reason"] = ("all_three_seeds_confirmed" if result["adopted"] else
                        "confirmation_or_guardrail" if better else "no_screen_gain")
    if name == "behavior":
        # The CR-excluded training route needs its own scaler. The ordinary frozen model
        # remains a separate baseline across the same held and test examples.
        result["ordinary_frozen"] = {part: evaluate(adapter, adapter.global_reference, {}, part,
                                      work / f"ordinary_{part}") for part in ("held", "test")}
        if result["adopted"]:
            selected = Path(result["checkpoint"])
            result["historical_evaluation"] = {part: evaluate(adapter, selected, {}, part,
                                                work / f"selected_{part}") for part in ("held", "test")}
            result["robot_action_scaler"] = str(adapter.scaler_path)
    write_json(decision, result)
    print(name, result["reason"], flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--task", choices=ORDER, action="append")
    parser.add_argument("--trials", type=int, choices=range(1, 9), default=3)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    budget = Budget(args.output)
    if not torch.cuda.is_available():
        raise RuntimeError("Phase twelve training requires CUDA")
    torch.set_num_threads(3)
    reference = args.base / "suction_phase9/phase9_final_manifest.json"
    manifest = json.loads(reference.read_text())
    phase9 = json.loads((reference.parent / "best_hyperparameters.json").read_text())
    audit_frozen(args.base, args.output / "frozen_before.json")
    timings = []
    for name in args.task or ORDER:
        start = time.monotonic()
        utc = datetime.now(timezone.utc).isoformat()
        try:
            budget.check(240)
            result = run_task(name, args.base, args.output, budget, manifest, phase9, args.trials)
            status = result["reason"]
        except BudgetEnded:
            print("GPU deadline reached", flush=True)
            break
        except (RuntimeError, ValueError, OSError, KeyError, AssertionError) as error:
            import traceback
            traceback.print_exc()
            status = f"{type(error).__name__}: {error}"
        timings.append(dict(task=name, started=utc, status=status, seconds=time.monotonic() - start))
        write_json(args.output / "attempts.json", timings)
    audit_frozen(args.base, args.output / "frozen_after_training.json")
    print("Phase twelve offline training pass finished", flush=True)


if __name__ == "__main__":
    main()
