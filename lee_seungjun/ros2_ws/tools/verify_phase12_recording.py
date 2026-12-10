"""Reproduce late-join loss and verify the acknowledged suction-cell recording path."""
import argparse
import json
from pathlib import Path
import subprocess
import time

from audit_phase12_bag import audit
from benchmark_phase12 import stop


TOPICS = ("/clock", "/cell/issued_trajectory", "/cell/episode_events",
          "/joint_states", "/tf", "/tf_static", "/cell/contact", "/cell/suction/state")


def episode(root, *, late):
    root.mkdir(parents=True, exist_ok=False)
    attempt = root/"episode"
    journal = attempt/"geometry_events.jsonl"
    bag = root/"bag"
    record_path = root/"record.log"
    record_args = ["ros2","bag","record","-s","mcap","--use-sim-time","-o",str(bag),*TOPICS]
    # Launching after the first accepted command deliberately produces the control failure.
    episode_args = ["ros2","run","suction_sim","episode","geometry",str(attempt),
                    "--mode","randomized","--objects","3","--seed","12221"]
    if not late:
        episode_args += ["--require-recording"]
    record, task = None, None
    with record_path.open("w") as recorder_log, (root/"episode.log").open("w") as episode_log:
        try:
            if not late:
                record = subprocess.Popen(record_args,stdout=recorder_log,stderr=subprocess.STDOUT,start_new_session=True)
            task = subprocess.Popen(episode_args,stdout=episode_log,stderr=subprocess.STDOUT,start_new_session=True)
            if late:
                until=time.monotonic()+35
                accepted = False
                while time.monotonic()<until and task.poll() is None:
                    if journal.exists() and '"controller_accepted": true' in journal.read_text():
                        accepted = True
                        break
                    time.sleep(.06)
                if not accepted or task.poll() is not None:
                    raise RuntimeError("The baseline did not issue a trajectory")
                record = subprocess.Popen(record_args,stdout=recorder_log,stderr=subprocess.STDOUT,start_new_session=True)
            if task.wait(95) != 0:
                raise RuntimeError("Episode runner failed")
            time.sleep(.4)
        finally:
            if task:
                stop(task)
            if record:
                stop(record)
    return audit(bag,[journal])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    rows = {}
    for mode in ("late_join","ready_and_acknowledged"):
        rows[mode] = episode(args.output/mode,late=mode=="late_join")
        (args.output/"summary.json").write_text(json.dumps(rows,indent=2)+"\n")
        print(mode,json.dumps(rows[mode]),flush=True)


if __name__ == "__main__":
    main()
