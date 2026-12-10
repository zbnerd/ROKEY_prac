"""Verify recorded trajectories against the accepted-command journal using content digests."""
import argparse
from collections import Counter
import json
from pathlib import Path

from rclpy.serialization import deserialize_message
import rosbag2_py
from trajectory_msgs.msg import JointTrajectory
from suction_sim.recording import trajectory_digest


def audit(bag, journals):
    expected = Counter()
    for journal in journals:
        for line in journal.read_text().splitlines():
            row = json.loads(line)
            if row.get("controller_accepted"):
                expected[row["trajectory_sha256"]] += 1
    recorded = Counter()
    topics = Counter()
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(bag), storage_id="mcap"), rosbag2_py.ConverterOptions("", ""))
    while reader.has_next():
        topic, raw, _ = reader.read_next()
        topics[topic] += 1
        if topic == "/cell/issued_trajectory":
            decoded = deserialize_message(raw, JointTrajectory)
            recorded[trajectory_digest(decoded)] += 1
    accepted = expected.total()
    matched = (expected & recorded).total()
    return dict(accepted=accepted, recorded=recorded.total(), matched=matched,
                expected_unrecorded=(expected-recorded).total(), extra=(recorded-expected).total(),
                completeness=matched/accepted if accepted else None, topic_counts=dict(topics))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bag", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("journals", type=Path, nargs="+")
    args = parser.parse_args()
    report = audit(args.bag, args.journals)
    with args.output.open("x") as output:
        output.write(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
