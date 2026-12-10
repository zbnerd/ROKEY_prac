"""Locked historical replay and deployment artifact selection for Phase 12."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from aihub_suction_phase8_grasp_eval import held
from aihub_suction_phase8_product_selection import cohort, confusion, match_all, report
from aihub_suction_phase9 import Budget, folds, resources, write_json
from aihub_suction_phase9_release import audit_partitions, benchmark, grasp_ci, grasp_metrics
from aihub_suction_phase9_robot import Behavior
from aihub_suction_phase9_yolo import predict_boxes


def load(path):
    return json.loads(path.read_text())


def semantic(base, output, cfg, budget):
    p7, p8 = base/"suction_phase7", base/"suction_phase8"
    p9 = base/"suction_phase9"
    corner = output/"semantic_calibration"
    corner.mkdir(exist_ok=True)
    cache = corner/"development.parquet"
    val, images = cohort(p7,p8,"development")
    classes = load(p7/"product_taxonomy/dataset.yaml")["names"]
    if not cache.exists():
        proposal = predict_boxes(cfg["product_categories"]["checkpoint"][0],val,images,budget,nms=.4)
        proposal.to_parquet(cache,index=False)
    else:
        proposal = pd.read_parquet(cache)
    screen, confirm = folds(val.group_id)
    def match(rows, raw):
        return match_all(rows,raw.loc[raw.position.isin(rows.index)],classes)

    tuning = match(val.loc[screen],proposal)
    cuts = (.15,.20,.25,.30,.35,.40,.50)
    data = []
    for cut in cuts:
        per_class,_ = report(classes,tuning,cut)
        data.append(per_class.assign(cut=cut))
    score = pd.concat(data)
    score["criterion"] = score.f1 - (.08 + 2 / score.support.clip(lower=1)) * np.abs(score["cut"]-.30)
    best = score.sort_values(["criterion","support"],ascending=False).drop_duplicates("class_id")
    cutoffs = np.full(len(classes),.30)
    for row in best.itertuples():
        if row.support >= 8:
            cutoffs[row.class_id] = row.cut
    confirmation = match(val.loc[confirm],proposal)
    labels=confirmation[0]
    baseline=report(classes,confirmation,.30)[1]
    candidate=report(classes,confirmation,cutoffs[labels])[1]
    candidate.pop("confidence")
    promoted = bool(candidate["macro_f1"] > baseline["macro_f1"] + .0025 and
                    candidate["micro_f1"] >= baseline["micro_f1"] - .003 and
                    candidate["zero_f1"] <= baseline["zero_f1"])
    eval_rows, _ = cohort(p7,p8,"holdout")
    cached = pd.read_parquet(p9/"final_evaluation/final_semantic_40_predictions.parquet")
    exact = match(eval_rows,cached)
    held_scores = {}
    for name,threshold in (("base",.30),("classwise",cutoffs[exact[0]])):
        per_class,stats=report(classes,exact,threshold)
        stats.pop("confidence")
        held_scores[name]=stats
        per_class.to_csv(corner/f"{name}_held_classes.csv",index=False)
        if name=="base":
            confusion(classes,exact,.30).to_csv(corner/"base_confusion.csv")
        if name=="classwise":
            matrix=exact[-1]
            accepted=(*exact[:-1],[(labels,scores-cutoffs[labels],flags,iou,truth)
                                    for labels,scores,flags,iou,truth in matrix])
            confusion(classes,accepted,0.).to_csv(corner/"classwise_confusion.csv")
    write_json(corner/"decision.json",dict(promoted_on_confirmation=promoted, baseline=baseline,
              confirmation=candidate,historical_holdout=held_scores,thresholds=cutoffs.tolist()))
    if promoted:
        cfg["product_categories"]["class_confidence"] = cutoffs.tolist()


def grasp(base, output, cfg, decision, budget):
    if not decision["adopted"]:
        return
    p9=base/"suction_phase9/final_evaluation"
    cfg["region_checkpoint"]=decision["checkpoint"]
    result=[]
    ci=[]
    for part,desc in (("holdout","grasp_replay"),("test","grasp_test_phase9")):
        target=output/f"grasp_{part}"
        (target/"grasp_selection").mkdir(parents=True,exist_ok=True)
        artifact=target/"grasp_selection/holdout_details.parquet"
        if not artifact.exists():
            budget.check(240)
            resources(lambda:held(Path("/workspace/datasets/aihub"),base/"suction_phase7",target,cfg,
                                  split=part,label="phase12"),target)
        before=pd.read_parquet(p9/desc/"grasp_selection/holdout_details.parquet")
        after=pd.read_parquet(artifact)
        for label,frame in (("phase9",before),("phase12",after)):
            result.append(dict(split=part,model=label,**grasp_metrics(frame)))
        grasp_ci(before,after,ci,scope=f"historical_{part}")
    pd.DataFrame(result).to_csv(output/"grasp_comparison.csv",index=False)
    pd.DataFrame(ci).to_csv(output/"grasp_bootstrap.csv",index=False)


def execute(base, output, only):
    output.mkdir(exist_ok=True)
    budget=Budget(output/"offline")
    reference = base / "suction_phase9/phase9_final_manifest.json"
    if only == "latency":
        work = output / "api_latency"
        work.mkdir(exist_ok=True)
        benchmark(base, work, output / "phase12_real_candidate.json", budget,
                  reference=reference, labels=("phase9", "phase12"))
        rows = pd.read_csv(work / "inference_benchmark.csv").to_dict(orient="records")
        write_json(output / "real_inference_latency.json", rows)
        return
    if only == "all":
        audit_partitions(base, output / "offline")
    cfg=load(reference)
    decisions={key:load(output/f"offline/{key}/decision.json") for key in ("region","behavior")}
    if only in ("all","behavior"):
        work=output/"behavior_cr_baseline"
        work.mkdir(exist_ok=True)
        missing = [part for part in ("held", "test") if not (work/part/"metrics.json").is_file()]
        if missing:
            adapter=Behavior(base,work,budget)
            for part in missing:
                dest=work/part
                resources(lambda: adapter.evaluate(adapter.reference,{},part,dest),dest)
    if only in ("all","grasp"):
        grasp(base,output,cfg,decisions["region"],budget)
    if only in ("all","semantic"):
        semantic(base,output,cfg,budget)
    if only=="all":
        # The CR-specific candidate must also protect ordinary behavior test performance.
        action=decisions["behavior"]
        if action["adopted"]:
            ordinary=action["ordinary_frozen"]["test"]["macro_f1"]
            candidate=action["historical_evaluation"]["test"]["macro_f1"]
            if candidate>=ordinary-.01:
                cfg.update(robot_action_checkpoint=action["checkpoint"],
                           robot_action_scaler=action["robot_action_scaler"])
        cfg["schema"]="phase12-offline-observations-v1"
        write_json(output/"phase12_real_candidate.json",cfg)
        adapted=load(output/"adapted/selection.json")["selected"]
        entries={}
        for key,path in (("gazebo_mask",adapted["checkpoint"]),("region",cfg["region_checkpoint"])):
            with open(path,"rb") as stream:
                entries[key]=dict(path=path,sha256=hashlib.file_digest(stream,"sha256").hexdigest())
        write_json(output/"new_checkpoint_hashes.json",entries)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--only",choices=("all","behavior","grasp","semantic","latency"),default="all")
    args=p.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.set_num_threads(3)
    execute(**vars(args))
