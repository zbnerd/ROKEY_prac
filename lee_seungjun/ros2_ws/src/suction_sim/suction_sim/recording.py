"""Content identity for issued ROS trajectories, independent of CDR padding bytes."""
import hashlib
import json


def trajectory_digest(message):
    fields = [
        message.header.frame_id,
        message.header.stamp.sec,
        message.header.stamp.nanosec,
        list(message.joint_names),
        [[list(point.positions), list(point.velocities), list(point.accelerations), list(point.effort),
          point.time_from_start.sec, point.time_from_start.nanosec] for point in message.points],
    ]
    payload = json.dumps(fields, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(payload).hexdigest()
