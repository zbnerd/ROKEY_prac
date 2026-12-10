"""Lock phase-nine inference, evaluate final variants once, and export evidence."""
import gc
import hashlib
import json
from pathlib import Path
from time import perf_counter, time

import numpy as np
import pandas as pd
import torch
import optuna

from aihub_suction_phase9 import LIMITS, TARGETS, BudgetEnded, resources, write_json
from aihub_suction_phase9_robot import DATA
from aihub_suction_phase9_operating import tune
from aihub_suction_phase8_product_selection import cohort, confusion, match_all, report
from aihub_suction_phase9_yolo import predict_boxes
from aihub_suction_data import GraspPoseDataset, RobotImageDataset
from aihub_suction_phase8_inference import Phase8Observations
from aihub_suction_phase8_grasp_eval import held as grasp_held


def pair(frame, name):
    frame.to_csv(name.with_suffix(".csv"),index=False)
    frame.to_parquet(name.with_suffix(".parquet"),index=False)


def frozen(base,output,budget):
    manifest=output/"phase9_final_manifest.json"
    status=output/"decisions.json"
    if manifest.is_file() and status.is_file():
        return manifest,json.loads(status.read_text())
    p8=base/"suction_phase8"
    cfg=json.loads((p8/"phase8_selected_manifest.json").read_text())
    cfg["schema"]="phase9-offline-observations-v1"
    decisions={}
    for name in LIMITS:
        path=output/name/"selected.json"
        if path.is_file():
            choice=json.loads(path.read_text())
        else:
            choice=dict(name=name,promoted=False,reason="no_completed_selection",params={})
        decisions[name]=choice
        if choice["promoted"] and name=="behavior":
            from aihub_suction_phase9_robot import Behavior
            action=Behavior(base,output/"behavior",budget)
            folder=output/"behavior"/"phase6_matched_confirmation"
            ordinary=resources(lambda:action.evaluate(action.global_reference,{},"confirm",folder),folder)
            choice["phase6_matched_confirmation"]=ordinary
            if any(run["metrics"]["macro_f1"] < ordinary["macro_f1"] - .01 or
                   run["metrics"]["normal_f1"] < ordinary["normal_f1"] - .01 for run in choice["confirmations"]):
                choice.update(promoted=False,reason="global_phase6_behavior_guardrail")
            if choice["promoted"]:
                cfg.update(robot_action_checkpoint=choice["checkpoint"],robot_action_scaler=str(action.scaler_path),
                           robot_action_promotion="phase9_confirmation")
        if choice["promoted"]:
            if name in ("point","region","axis"):
                cfg[f"{name}_checkpoint"]=choice["checkpoint"]
            if name=="segmentation":
                cfg["display_segmentation"]=choice["checkpoint"]
            if name=="semantic":
                cfg["product_categories"]["checkpoint"]=[choice["checkpoint"]]
    for name in ("semantic","point","region"):
        choice=decisions[name]
        if not choice.get("baseline"):
            continue
        try:
            point=tune(name,base,output,budget,choice)
        except BudgetEnded as error:
            choice["operating"]=dict(promoted=False,reason=str(error), trials=0)
            continue
        choice["operating"]=point
        if name=="semantic":
            cfg["product_categories"].update(point["parameters"])
        elif name=="point":
            cfg["point_operating"]={**{k:choice["params"][k] for k in ("padding","heat_scale")},**point["parameters"]}
        else:
            cfg["region_operating"]=point["parameters"]
    category=cfg["product_categories"]
    cfg["product_categories"]={key:category[key] for key in ("method","checkpoint","confidence","nms") if key in category}
    cfg["product_categories"]["selected_on"]="development_screen_then_confirmation"
    assert cfg["point_segmentation"]==json.loads((p8/"phase8_selected_manifest.json").read_text())["point_segmentation"]
    write_json(status,decisions)
    write_parameters(output,cfg,decisions)
    write_json(manifest,cfg)
    return manifest,decisions


def write_parameters(output, cfg, decisions):
    files=dict(semantic=cfg["product_categories"]["checkpoint"][0],segmentation=cfg["display_segmentation"],
               point=cfg["point_checkpoint"],region=cfg["region_checkpoint"],
               axis=cfg.get("axis_checkpoint",cfg["phase7_axis"]),
               behavior=cfg.get("robot_action_checkpoint") or json.loads(Path(cfg["robot_manifest"]).read_text())["behavior_checkpoint"])
    write_json(output/"best_hyperparameters.json",{k:dict(checkpoint=files[k],
        training=v.get("params") if v["promoted"] else None, search_control=v.get("params",{}) if not v["promoted"] else None,
        operating=v.get("operating",{}).get("parameters"),
        changed=v["promoted"] or v.get("operating",{}).get("promoted",False)) for k,v in decisions.items()})


def checkpoint_hashes(output, manifest):
    cfg=json.loads(manifest.read_text())
    files={key:cfg[key] for key in ("display_segmentation","point_segmentation","point_checkpoint",
                                    "region_checkpoint","robot_manifest")}
    files["semantic"]=cfg["product_categories"]["checkpoint"][0]
    if cfg.get("axis_checkpoint"):
        files["axis_checkpoint"]=cfg["axis_checkpoint"]
    else:
        files.update({f"axis_checkpoint_{i}":v for i,v in enumerate(cfg["phase7_axis"])})
    robot=json.loads(Path(cfg["robot_manifest"]).read_text())
    files.update({k:robot[k] for k in ("behavior_checkpoint","pose_checkpoint","measured_forecaster")})
    files.update({f"camera_forecast_{i}":v for i,v in enumerate(robot["camera_forecasters"])})
    for name in ("robot_action_checkpoint","robot_action_scaler"):
        if cfg.get(name):
            files[name]=cfg[name]
    hashes={}
    for label,name in files.items():
        path=Path(name).resolve()
        with path.open("rb") as handle:
            hashes[label]=dict(path=str(path),bytes=path.stat().st_size,sha256=hashlib.file_digest(handle,"sha256").hexdigest())
    write_json(output/"checkpoint_hashes.json",hashes)


def bootstrap_semantic(rows, before, after, cuts, classes, out):
    unique, group=np.unique(rows.group_id,return_inverse=True)
    observed=np.zeros((len(unique),classes),np.int32)
    counts=[np.zeros((len(unique),classes,2),np.int32) for _ in range(2)]
    for i,g in enumerate(group):
        truth=before[-1][i][-1]
        np.add.at(observed[g],truth,1)
        for fitted,cut,count in zip((before,after),cuts,counts):
            kind,score,correct,_,_=fitted[-1][i]
            active=score>=cut
            np.add.at(count[g,:,0],kind[active],1)
            np.add.at(count[g,:,1],kind[active&correct[:,0]],1)
    def score(weights, count):
        actual=weights @ observed
        detected=weights @ count[:,:,0]
        hit=weights @ count[:,:,1]
        mask=actual>0
        return (2*hit[mask]/(actual[mask]+detected[mask])).mean()
    rng=np.random.default_rng(9978)
    estimates=[]
    for _ in range(300):
        draw=rng.integers(0,len(unique),len(unique))
        w=np.bincount(draw,minlength=len(unique))
        estimates.append(score(w,counts[1])-score(w,counts[0]))
    interval=np.quantile(estimates,[.025,.975])
    w=np.ones(len(unique),dtype=int)
    out.append(dict(metric="semantic_macro_f1",groups=len(unique),estimate=score(w,counts[1])-score(w,counts[0]),
                    lo=interval[0],hi=interval[1],repeats=300,scope="historical_holdout"))


def grasp_metrics(frame):
    matched=frame.point_error_px.dropna()
    valid=frame.success.sum()
    axes=frame.pointnet_degrees.dropna()
    return dict(groups=len(frame),success=int(valid),mean_px=matched.mean(),rmse_px=np.sqrt(matched.pow(2).mean()),
        p95_px=matched.quantile(.95),**{f"pck_{cut}":(matched<=cut).sum()/max(1,valid) for cut in (25,50,100)},
        region_top1=frame.human_region_hit.mean(),region_top3=frame.top3_region.mean(),region_top5=frame.top5_region.mean(),
        position_3d_rmse=np.sqrt(frame.position_error.dropna().pow(2).mean()),
        region_iou=frame.intersection.sum()/max(1,frame.union.sum()),
        region_dice=2*frame.intersection.sum()/max(1,frame.proposed_pixels.sum()+frame.human_pixels.sum()),
        region_precision=frame.intersection.sum()/max(1,frame.proposed_pixels.sum()),
        region_recall=frame.intersection.sum()/max(1,frame.human_pixels.sum()),
        axis_mean=axes.mean(),axis_median=axes.median(),axis_p95=axes.quantile(.95),axis_evaluated=len(axes))


def grasp_ci(a,b,out,scope="historical_holdout"):
    ordered=b.set_index("sample_id").reindex(a.sample_id)
    assert (a.group_id.to_numpy()==ordered.group_id.to_numpy()).all()
    groups, group=np.unique(a.group_id,return_inverse=True)
    buckets = [np.flatnonzero(group==g) for g in range(len(groups))]
    rng=np.random.default_rng(2484)
    terms=("pck_50","region_iou","axis_mean")
    samples=[]
    for _ in range(300):
        idx=np.concatenate([buckets[i] for i in rng.integers(0,len(buckets),len(buckets))])
        simple=[]
        for frame in (a,ordered):
            t=frame.iloc[idx]
            simple.append(((t.point_error_px<=50).sum()/max(1,t.success.sum()),
                         t.intersection.sum()/max(1,t.union.sum()),t.pointnet_degrees.mean()))
        samples.append(np.subtract(*simple[::-1]))
    lower,upper=np.quantile(samples,[.025,.975],axis=0)
    before,after=grasp_metrics(a),grasp_metrics(ordered)
    out.extend(dict(metric=key,groups=len(groups),estimate=after[key]-before[key],lo=lo,hi=hi,repeats=300,
                    scope=scope) for key,lo,hi in zip(terms,lower,upper))


def fixed_evaluation(base,output,manifest,decisions,budget):
    folder=output/"final_evaluation"
    folder.mkdir(exist_ok=True)
    if (folder/"summary.csv").is_file():
        return
    p7,p8=base/"suction_phase7",base/"suction_phase8"
    old=json.loads((p8/"phase8_selected_manifest.json").read_text())
    cfg=json.loads(manifest.read_text())
    rows,images=cohort(p7,p8,"holdout")
    names=json.loads((p7/"product_taxonomy/dataset.yaml").read_text())["names"]
    p8held=p8/"product_selection/holdout"
    base_predictions=p8held/"expanded_multiclass_predictions.parquet"
    before=match_all(rows,pd.read_parquet(base_predictions),names)
    same_weights = old["product_categories"]["checkpoint"]==cfg["product_categories"]["checkpoint"]
    category=cfg["product_categories"]
    def matched_at(nms):
        if same_weights and nms==.7:
            return before,base_predictions
        pred_path=folder/f"final_semantic_{int(round(100*nms))}_predictions.parquet"
        if pred_path.is_file():
            pred=pd.read_parquet(pred_path)
        else:
            pred=resources(lambda:predict_boxes(category["checkpoint"][0],rows,images,budget,nms=nms),
                           folder/f"semantic_nms_{int(round(100*nms))}")
            pred.to_parquet(pred_path,index=False)
        return match_all(rows,pred,names),pred_path
    fixed,fixed_path=matched_at(.7)
    inferred_nms=category.get("nms",.7)
    after,after_path=(fixed,fixed_path) if inferred_nms==.7 else matched_at(inferred_nms)
    cut=category["confidence"]
    before_cut=old["product_categories"]["confidence"]
    summary,ci=[],[]
    for label,pred,threshold in (("phase8",before,before_cut),("phase9_fixed",fixed,.25),("phase9",after,cut)):
        detail,stats=report(names,pred,threshold)
        stats["lowest10"]=detail.nsmallest(10,"f1").f1.mean()
        pair(detail,folder/f"semantic_{label}_per_product")
        confusion(names,pred,threshold).to_csv(folder/f"semantic_{label}_confusion.csv")
        summary.append(dict(task="semantic",model=label,**stats))
    bootstrap_semantic(rows,before,after,[before_cut,cut],len(names),ci)
    from aihub_suction_phase8_detection_cohorts import run as detection_audit
    cohort_stage=folder/"product_selection"/"holdout"
    cohort_stage.mkdir(parents=True,exist_ok=True)
    for name, source in (("phase8",base_predictions),("phase9",after_path)):
        link=cohort_stage/f"{name}_predictions.parquet"
        if not link.is_file():
            link.symlink_to(source)
    write_json(cohort_stage.parent/"selected.json",dict(method="phase9",confidence=cut))
    detection_audit(p7,folder,reference="phase8",reference_confidence=before_cut,source_output=p8)
    # An identical checkpoint and operating point reuse the immutable held predictions.
    original=pd.read_parquet(p8/"grasp_selection/holdout_details.parquet")
    grasp_keys=("point_checkpoint","region_checkpoint","axis_checkpoint","point_operating","region_operating")
    default=dict(point_operating={"padding":.10,"heat_scale":1.,"top_k":5,"peak":0.,"separation":1},
                 region_operating={"threshold":.5})
    different=any(cfg.get(k,default.get(k))!=old.get(k,default.get(k)) for k in grasp_keys)
    if different:
        replay=folder/"grasp_replay"
        (replay/"grasp_selection").mkdir(parents=True,exist_ok=True)
        if not (replay/"grasp_selection/holdout_details.parquet").is_file():
            budget.check(180)
            resources(lambda:grasp_held(DATA,p7,replay,cfg,label="phase9"),replay)
        upgraded=pd.read_parquet(replay/"grasp_selection/holdout_details.parquet")
    else:
        upgraded=original
    grasp_ci(original,upgraded,ci)
    for label,f in (("phase8",original),("phase9",upgraded)):
        summary.append(dict(task="grasp",model=label,**grasp_metrics(f)))
        for group in ("product_class","CR_code"):
            detailed=pd.DataFrame([dict(**{group:key},**grasp_metrics(part)) for key,part in f.groupby(group)])
            pair(detailed,folder/f"grasp_{label}_by_{group}")
    test_results=[]
    for label,config in (("phase8",old),("phase9",cfg)) if different else (("phase8",old),):
        target=folder/f"grasp_test_{label}"
        details=target/"grasp_selection/holdout_details.parquet"
        if not details.is_file():
            budget.check(180)
            details.parent.mkdir(parents=True,exist_ok=True)
            resources(lambda:grasp_held(DATA,p7,target,config,split="test",label=label),target)
        test_results.append(pd.read_parquet(details))
    if len(test_results)==1:
        test_results.append(test_results[0])
    grasp_ci(test_results[0],test_results[1],ci,scope="historical_test")
    for label,test in zip(("phase8","phase9"),test_results):
        summary.append(dict(task="grasp_historical_test",model=label,**grasp_metrics(test)))
    if decisions["segmentation"]["promoted"]:
        from aihub_suction_phase8_mask_audit import run as mask_eval
        from aihub_suction_phase8_seg_reference import run as box_eval

        replay=folder/"segmentation_replay"
        (replay/"segmentation_extended").mkdir(parents=True,exist_ok=True)
        write_json(replay/"segmentation_extended/selected.json",dict(checkpoint=cfg["display_segmentation"]))
        if not (replay/"mask_selected_full/metrics.parquet").is_file():
            budget.check(600)
            resources(lambda:mask_eval(p7,replay,selected=True),replay/"mask_gpu")
        if not (replay/"segmentation_selected_full/aggregate.parquet").is_file():
            budget.check(400)
            resources(lambda:box_eval(p7,replay,selected=True),replay/"boxes_gpu")
    else:
        replay=p8
    for label,run in (("phase8",p8),("phase9",replay)):
        for study,sub,stats,detail in (
            ("segmentation","mask_selected_full","metrics","mask_per_product"),
            ("localization","segmentation_selected_full","aggregate","class_agnostic_per_product")):
            numbers=pd.read_parquet(run/sub/f"{stats}.parquet").iloc[0].to_dict()
            pair(pd.read_parquet(run/sub/f"{detail}.parquet"),folder/f"{study}_{label}_per_product")
            summary.append(dict(numbers,task=study,model=label))
    for label in ("phase8","phase9"):
        if label=="phase9" and decisions["behavior"]["promoted"]:
            from aihub_suction_phase9_robot import Behavior
            model=Behavior(base,output/"behavior",budget)
            for split in ("held","test"):
                target=folder/f"behavior_phase9_{split}"
                stats=resources(lambda:model.evaluate(Path(cfg["robot_action_checkpoint"]),{},split,target),target)
                summary.append(dict(task=f"behavior_{split}",model=label,**stats))
        else:
            levels=pd.read_csv(p8/"robot_baseline/behavior_summary.csv")
            levels.insert(0,"task","behavior")
            levels.insert(1,"model",label)
            summary.extend(levels.to_dict("records"))
            if label=="phase9":
                pair(pd.read_parquet(p8/"robot_baseline/behavior_classes.parquet"),folder/"behavior_final_classes")
                for path in (p8/"robot_baseline").glob("confusion_*.csv"):
                    (folder/f"behavior_{path.name}").write_bytes(path.read_bytes())
            cr=pd.read_csv(p8/"behavior_cr/historical_cr.csv").query("candidate=='baseline'").iloc[0].to_dict()
            summary.append(dict(task="behavior_historical_cr",model=label,**cr))
    pair(pd.DataFrame(ci),folder/"bootstrap")
    pair(pd.DataFrame(summary),folder/"summary")


def benchmark(base, output, manifest, budget, *, reference=None, labels=("phase8", "phase9")):
    old=base/"suction_phase8/phase8_selected_manifest.json"
    p8=old.parent
    cfg=json.loads(manifest.read_text())
    if (output/"inference_benchmark.csv").is_file():
        return
    ds=GraspPoseDataset(DATA,cfg["product_dataset"],"val")
    selected=set(pd.read_parquet(p8/"rgbd_cache/val_cohort.parquet").sample(n=18,random_state=287).sample_id)
    indices=ds.rows.loc[ds.rows.sample_id.isin(selected)].index
    try:
        inputs=[(s["rgb"],s["depth"],s["label"]["camera_info"]["camera_intrinsic_param"]) for s in (ds[i] for i in indices)]
    finally:
        ds.store.close()
    robots=RobotImageDataset(DATA,cfg["product_dataset"],"val")
    try:
        from PIL import Image
        robot_path=output/"robot_benchmark_sample.jpg"
        Image.fromarray(robots[0]["rgb"]).save(robot_path)
    finally:
        robots.store.close()
    result=[]
    for label, path in zip(labels, (old if reference is None else reference, manifest)):
        runtime=Phase8Observations(path)
        for name,robot in (("product",None),("product_and_robot",robot_path)):
            for sample in inputs[:4]:
                runtime.predict(*sample,robot_image=robot)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            ms=[]
            for _ in range(3):
                for sample in inputs[4:]:
                    budget.check()
                    torch.cuda.synchronize()
                    tick=perf_counter()
                    response=runtime.predict(*sample,robot_image=robot)
                    torch.cuda.synchronize()
                    ms.append(1000*(perf_counter()-tick))
                    assert response["product_observation"]["success_probability"] is None
            p50,p95,p99=np.quantile(ms,[.50,.95,.99])
            result.append(dict(system=label,mode=name,batch=1,items=len(ms),gpu=torch.cuda.get_device_name(),
                               p50_ms=p50,p95_ms=p95,p99_ms=p99,
                               peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20))
        if label == labels[-1]:
            write_json(output/"example_inference.json",response)
        del runtime
        gc.collect()
        torch.cuda.empty_cache()
    pair(pd.DataFrame(result),output/"inference_benchmark")


def audit_partitions(base, output):
    p7, p8 = base/"suction_phase7", base/"suction_phase8"
    product_held=pd.read_parquet(p7/"product_taxonomy/held/cohort.parquet").query("scored_image")
    grasp_held=pd.read_parquet(p8/"grasp_selection/holdout_details.parquet")
    audit={}
    for name in ("semantic","segmentation","point","region","axis","behavior"):
        root=output/name
        dev=root/"development.parquet"
        if name=="behavior":
            parts={tag:pd.read_parquet(root/f"{tag}.parquet") for tag in ("train","screen","confirm","held")
                   if (root/f"{tag}.parquet").is_file()}
            if len(parts)==4:
                sets={k:set(v.video_id) for k,v in parts.items()}
                overlap=all(not sets[a]&sets[b] for a in sets for b in sets if a!=b)
                disjoint=set(parts["held"].CR).isdisjoint(set(parts["train"].CR)|set(parts["screen"].CR)|set(parts["confirm"].CR))
                assert overlap and disjoint
                audit[name]=dict(group_counts={key:len(val) for key,val in sets.items()},
                                 final_cr_disjoint=disjoint, group_overlap=0)
            continue
        if not dev.is_file():
            continue
        d=pd.read_parquet(dev)
        field="split" if name=="axis" else "partition"
        held=product_held if name in ("semantic","segmentation") else grasp_held
        tpath=root/"training.parquet" if name in ("semantic","segmentation") else p8/"rgbd_cache/train_cohort.parquet"
        train=pd.read_parquet(tpath,columns=["group_id"])
        sets=dict(train=set(train.group_id),held=set(held.group_id))
        sets.update({k:set(v.group_id) for k,v in d.groupby(field)})
        for a in sets:
            for b in sets:
                if a!=b and sets[a] & sets[b]:
                    raise ValueError(f"Overlapping evaluation groups: {name} {a} {b}")
        audit[name]=dict(group_counts={key:len(val) for key,val in sets.items()},group_overlap=0)
    upstream=pd.read_parquet(p7/"yolo_verified_scale/train_100pct/training_cohort.parquet",columns=["group_id"])
    rgbd_fit=pd.read_parquet(p8/"rgbd_cache/train_cohort.parquet",columns=["group_id"])
    rgbd_dev=pd.read_parquet(p8/"rgbd_cache/val_cohort.parquet",columns=["group_id"])
    audit["upstream_mask"] = dict(shared_training_groups=len(set(upstream.group_id)&set(rgbd_fit.group_id)),
                                  development_overlap=len(set(upstream.group_id)&set(rgbd_dev.group_id)),
                                  held_overlap=len(set(upstream.group_id)&set(grasp_held.group_id)),
                                  train_inputs="annotation (limited erosion/dilation for heatmap)",
                                  eval_inputs="frozen predicted masks")
    assert audit["upstream_mask"]["development_overlap"] == audit["upstream_mask"]["held_overlap"] == 0
    write_json(output/"partition_audit.json",audit)


def release(base,output,budget):
    from aihub_suction_phase9_report import export, render
    audit_partitions(base,output)
    try:
        manifest,decisions=frozen(base,output,budget)
        checkpoint_hashes(output,manifest)
        fixed_evaluation(base,output,manifest,decisions,budget)
        resources(lambda:benchmark(base,output,manifest,budget),output/"benchmark")
    except BudgetEnded as error:
        write_json(output/"budget_stop.json",dict(reason=str(error),stop_unix=time()))
    export(output)
    render(output)
