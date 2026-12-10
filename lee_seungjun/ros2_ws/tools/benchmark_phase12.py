"""Run fixed-seed Phase 12 episode comparisons on an isolated, running Gazebo cell."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import shutil
import signal
import statistics
import subprocess
from threading import Event, Thread
from time import monotonic

import numpy as np
import rclpy
from rclpy.node import Node
from ros_gz_interfaces.srv import SetEntityPose

from benchmark_dynamic_cell import RESET
from capture_phase12_synthetic import TEST_SEEDS, TRAIN_SEEDS, DEV_SEEDS
from suction_sim.cell_contract import TOP, WORLD_Z
from suction_sim.dynamic_episode import OBJECTS, SIZES
from suction_sim.motion import pose
from suction_sim.robust import ROUTES

BASELINES = ("oracle", "geometry", "ml", "ml_localization")
DEV_EPISODE_SEEDS = (12211, 12212)


def audited_current_layout(seed, episode):
    rng = np.random.default_rng(np.random.SeedSequence((seed, episode)))
    anchors = np.array(((.515, -.047), (.49, -.265), (.36, -.13)))
    for name, center in zip(OBJECTS, anchors):
        x, y = center + rng.uniform(-.025, .025, 2)
        yaw = rng.uniform(-math.pi, math.pi)
        z = WORLD_Z + TOP + SIZES[name][2]/2 + .002
        yield dict(name=name, position=[x, y, z], quaternion=[0., 0., math.sin(yaw/2), math.cos(yaw/2)])


def fixture(node, client, seed, episode):
    rows = list(audited_current_layout(seed, episode))
    if not client.wait_for_service(timeout_sec=8.):
        raise RuntimeError("Missing simulation set_pose service")
    for row in rows:
        request = SetEntityPose.Request()
        request.entity.name, request.entity.type = row["name"], request.entity.MODEL
        request.pose = pose(row["position"], row["quaternion"])
        job = client.call_async(request)
        rclpy.spin_until_future_complete(node, job, timeout_sec=6.)
        if not job.done() or not job.result().success:
            raise RuntimeError("Gazebo rejected the current-mode fixture")
    return rows


def run_command(command, file, timeout):
    with file.open("w") as stream:
        with subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True) as job:
            try:
                return job.wait(timeout)
            except subprocess.TimeoutExpired:
                stop(job)
                return 124


def stop(job):
    import os
    if job.poll() is None:
        for sig, seconds in ((signal.SIGINT, 5), (signal.SIGTERM, 3), (signal.SIGKILL, 2)):
            try:
                os.killpg(job.pid, sig)
                job.wait(seconds)
                return
            except subprocess.TimeoutExpired:
                continue
            except ProcessLookupError:
                return


def recover(directory):
    if run_command(RESET, directory / "reset.log", 8):
        raise RuntimeError("World reset failed")
    if run_command(["ros2","run","suction_sim","smoke",str(directory / "smoke"),"--timeout","24"],
                   directory / "recovery.log", 30):
        raise RuntimeError("World reset recovery failed")


def evaluate_trial(directory, condition, mode, seed, number):
    cmd = ["ros2", "run", "suction_sim", "episode", condition, str(directory), "--mode", mode,
           "--seed", str(seed), "--offset", str(number-1), "--objects", "3"]
    status = run_command(cmd, directory/"episode.log", 95)
    path = directory/f"{condition}_events.jsonl"
    events = [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []
    outcome = next((row["outcome"] for row in reversed(events) if row["stage"]=="Outcome"), None)
    result = dict(outcome) if outcome else dict(status="failed", failure=f"runner_exit:{status}")
    result["observation_latency"] = [r["inference_latency_ms"] for r in events if "inference_latency_ms" in r]
    result["planning_latency"] = [r["planning_ms"] for r in events if "planning_ms" in r]
    result["stage_observations"] = [r["candidate_diagnostics"] for r in events if r.get("candidate_diagnostics")]
    result["holding_after_failure"] = any(r["stage"] == "Holding_after_failure" for r in events)
    return result


def utilization(output, stop_sampling):
    previous = None
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("monotonic_seconds", "cpu_system_pct", "ram_used_mib", "gpu_pct", "gpu_used_mib"))
        while not stop_sampling.is_set():
            time = monotonic()
            stat = list(map(int, Path("/proc/stat").read_text().splitlines()[0].split()[1:]))
            current = sum(stat[:8]), stat[3] + stat[4]
            cpu = (100*(1-(current[1]-previous[1])/max(1,current[0]-previous[0])) if previous else None)
            previous = current
            mem = {k: int(v.split()[0]) for k, v in
                   (line.split(":",1) for line in Path("/proc/meminfo").read_text().splitlines())}
            try:
                raw = subprocess.check_output(["nvidia-smi","--query-gpu=utilization.gpu,memory.used",
                      "--format=csv,noheader,nounits"], text=True, timeout=3).splitlines()[0].split(",")
                gpu, vram = (int(value.strip()) for value in raw)
            except (IndexError, ValueError, OSError, subprocess.SubprocessError):
                gpu, vram = None, None
            writer.writerow((time, cpu, (mem["MemTotal"]-mem["MemAvailable"])/1024, gpu, vram))
            stream.flush()
            stop_sampling.wait(1.5)


def assess(rows):
    result = []
    for condition, mode in dict.fromkeys((row["condition"], row["mode"]) for row in rows):
        subset = [r for r in rows if (r["condition"],r["mode"]) == (condition,mode)]
        n = len(subset)
        successes = sum(r["status"] == "success" for r in subset)
        proportion = successes/n
        z = 1.96
        denominator = 1 + z*z/n
        center = (proportion + z*z/(2*n))/denominator
        width = z*math.sqrt((proportion*(1-proportion)+z*z/(4*n))/n)/denominator
        item = dict(condition=condition,mode=mode,episodes=n,success=successes,
                    success_wilson95=[max(0.,center-width),min(1.,center+width)],
                    detected=sum(bool(r.get("detected")) for r in subset),
                    with_candidates=sum(bool(r.get("valid_candidates")) for r in subset),
                    attached=sum(bool(r.get("attached")) for r in subset),
                    placed=sum(bool(r.get("placed")) for r in subset),
                    collision_or_constraint=sum(bool(r.get("collision_or_constraint")) for r in subset),
                    failure_reasons=Counter(r["failure"] for r in subset if r.get("failure")),
                    success_by_source=Counter(r.get("selected_source") for r in subset if r["status"] == "success"),
                    success_by_axis=Counter(r.get("selected_axis") for r in subset if r["status"] == "success"))
        for field in ("observation_latency","planning_latency","position_errors_m","yaw_errors_deg"):
            observations = [v for r in subset for v in r.get(field,[])]
            item[field] = dict(n=len(observations), p50=float(np.quantile(observations,.50)) if observations else None,
                               p95=float(np.quantile(observations,.95)) if observations else None)
        for field in ("wall_seconds","candidate_attempts","pca_disagreement_deg"):
            observations = [r[field] for r in subset if r.get(field) is not None]
            item[field] = dict(n=len(observations), mean=statistics.mean(observations) if observations else None,
                               sd=statistics.stdev(observations) if len(observations)>1 else None)
        result.append(item)
    return result


def publish(path, rows):
    fields = sorted({key for row in rows for key in row} - {"stage_observations"})
    with (path/"episodes.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows({k:json.dumps(v) if isinstance(v,(dict,list)) else v for k,v in row.items()} for row in rows)
    pending = path/"summary.tmp"
    pending.write_text(json.dumps(assess(rows),indent=2,ensure_ascii=False)+"\n")
    pending.replace(path/"summary.json")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--condition", choices=(*BASELINES,*ROUTES), action="append", required=True)
    p.add_argument("--mode", choices=("current","randomized"), action="append", required=True)
    p.add_argument("--partition",choices=("development","test"),default="test")
    p.add_argument("--per-seed",type=int,default=5,choices=range(1,9))
    p.add_argument("--deadline",type=float,required=True,help="Absolute UNIX deadline from the shared study budget")
    args = p.parse_args()
    from time import time
    cohort = TEST_SEEDS if args.partition=="test" else DEV_EPISODE_SEEDS
    assert not set(cohort) & (set(TRAIN_SEEDS)|set(DEV_SEEDS))
    path = args.output.resolve()
    path.mkdir(parents=True,exist_ok=True)
    journal = path/"episodes.jsonl"
    rows = [json.loads(line) for line in journal.read_text().splitlines()] if journal.exists() else []
    completed = {(r["condition"],r["mode"],r["seed"],r["episode"]) for r in rows}
    recovery_needed = bool(rows and rows[-1].get("holding_after_failure"))
    done = Event()
    monitor = Thread(target=utilization,args=(path/"resources.csv",done),daemon=True)
    monitor.start()
    rclpy.init()
    node = Node("phase12_fixture")
    client = node.create_client(SetEntityPose, "/world/suction_cell/set_pose")
    try:
        for mode in args.mode:
            for condition in args.condition:
                for seed in cohort:
                    for number in range(1,args.per_seed+1):
                        if (condition,mode,seed,number) in completed:
                            continue
                        if time()+120 >= args.deadline or shutil.disk_usage(path).free < 50*2**30:
                            print("Reached the shared time or storage budget",flush=True)
                            return
                        directory = path/f"{mode}-{condition}-{seed}-{number:02d}"
                        directory.mkdir(exist_ok=False)
                        row = dict(condition=condition,mode=mode,seed=seed,episode=number)
                        try:
                            if recovery_needed:
                                recover(directory)
                                recovery_needed = False
                            if mode=="current":
                                row["fixture"] = fixture(node,client,seed,number)
                            row.update(evaluate_trial(directory,condition,mode,seed,number))
                            recovery_needed = row.get("holding_after_failure",False) or row.get("failure")=="runner_exit:124"
                        except (RuntimeError,OSError,ValueError) as error:
                            row.update(status="failed",failure=str(error))
                            recovery_needed = True
                        with journal.open("a") as stream:
                            stream.write(json.dumps(row,allow_nan=False)+"\n")
                        rows.append(row)
                        publish(path,rows)
                        print(mode,condition,seed,number,row["status"],row.get("failure",""),flush=True)
    finally:
        done.set()
        monitor.join(timeout=4)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__=="__main__":
    main()
