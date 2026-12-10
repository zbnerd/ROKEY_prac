"""Capture registered Gazebo RGB-D and label visible CAD top surfaces for training only."""
import argparse
import json
import math
from pathlib import Path
import shutil

import numpy as np
import rclpy
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from ros_gz_interfaces.srv import SetEntityPose
from sensor_msgs.msg import CameraInfo, Image

from suction_sim.dynamic_episode import DynamicCell, OBJECTS, OBSERVE_HOME, SIZES, random_layout
from suction_sim.geometry import Camera, depth_meters, image_array, rotation, stamp_ns, valid_depth
from suction_sim.motion import pose, xyz
from suction_sim.observation import OPTICAL
from suction_sim.perception import camera_transform


TRAIN_SEEDS = (12101, 12102, 12103, 12104)
DEV_SEEDS = (12201, 12202)
TEST_SEEDS = (12301, 12302, 12303, 12304)


def top_labels(depth, camera, optical_to_world, offset, objects):
    rows, cols = np.indices(depth.shape)
    points = np.moveaxis(camera.pixel_to_point(cols, rows, np.where(valid_depth(depth), depth, 0.)), 0, -1)
    points = points @ optical_to_world.T + offset
    label = np.zeros(depth.shape, dtype=np.uint8)
    for i, name in enumerate(OBJECTS, 1):
        obj = objects[name]
        q = obj.orientation
        world_to_body = rotation((q.x, q.y, q.z, q.w))
        x, y, z = np.moveaxis((points - xyz(obj.position)) @ world_to_body, -1, 0)
        width, length, height = SIZES[name]
        flat_top = np.abs(z - height / 2) <= .004
        inside = ((x / (width / 2)) ** 2 + (y / (length / 2)) ** 2 <= 1.012
                  if name == "sample_b"
                  else (np.abs(x) <= width / 2 + .001) & (np.abs(y) <= length / 2 + .001))
        label[valid_depth(depth) & flat_top & inside] = i
    return label


class Capture(DynamicCell):
    def __init__(self, output):
        super().__init__(output / "capture_events.jsonl", "current", 0, object_limit=3)
        self.sensors = {}
        for channel, topic, kind in (
            ("rgb", "/product_camera/image_raw", Image),
            ("depth", "/product_camera/depth/image_raw", Image),
            ("camera", "/product_camera/camera_info", CameraInfo),
        ):
            self.create_subscription(kind, topic, lambda msg, key=channel: self.sensors.update({key: msg}),
                                     qos_profile_sensor_data)

    def capture(self, seed, episode):
        requested_poses = list(random_layout(seed, episode, 3))
        for name, position, quaternion in requested_poses:
            req = SetEntityPose.Request()
            req.entity.name, req.entity.type = name, req.entity.MODEL
            req.pose = pose(position, quaternion)
            if not self.request(self.reset_obj, req).success:
                raise RuntimeError(f"Gazebo rejected fixture {name}")
        start = self.get_clock().now().nanoseconds + 250_000_000

        def synchronized():
            if len(self.sensors) < 3 or len(self.truth) < 3:
                return False
            rgb, depth, camera = (self.sensors[k] for k in ("rgb", "depth", "camera"))
            stamp = stamp_ns(rgb.header.stamp)
            return (stamp >= start and all(x.header.frame_id == OPTICAL for x in (rgb, depth, camera))
                    and abs(stamp - stamp_ns(depth.header.stamp)) <= 55_000_000
                    and abs(stamp - stamp_ns(camera.header.stamp)) <= 120_000_000)

        self.until(synchronized, 4, "unsynchronized_capture")
        rgb, depth, camera = (self.sensors[k] for k in ("rgb", "depth", "camera"))
        tf = self.tf.lookup_transform("world", OPTICAL, Time.from_msg(rgb.header.stamp))
        rot, shift = camera_transform(tf)
        image, metric = image_array(rgb), depth_meters(depth)
        mask = top_labels(metric, Camera.from_info(camera), rot, shift, self.truth)
        hdr = dict(seed=seed, episode=episode, stamp_ns=stamp_ns(rgb.header.stamp),
                   skew_ns=stamp_ns(depth.header.stamp) - stamp_ns(rgb.header.stamp),
                   pixel_counts=np.bincount(mask.ravel(), minlength=4)[1:].tolist())
        if sum(n >= 30 for n in hdr["pixel_counts"]) < 2:
            raise RuntimeError(f"Fixture visibility gate failed: {hdr}")
        return image[::2, ::2], metric[::2, ::2], mask[::2, ::2], hdr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--samples-per-seed", type=int, default=12, choices=range(1, 31))
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    rclpy.init()
    node = Capture(root)
    try:
        node.ready()
        node.motion.move(OBSERVE_HOME, "Capture_observe")
        for role, seeds in (("train", TRAIN_SEEDS), ("validation", DEV_SEEDS)):
            dest = root / role
            dest.mkdir()
            records = []
            for seed in seeds:
                for episode in range(1, args.samples_per_seed + 1):
                    if shutil.disk_usage(root).free < 50 * 2**30:
                        raise RuntimeError("Workspace is below the 50 GiB reserve")
                    try:
                        rgb, depth, mask, hdr = node.capture(seed, episode)
                    except RuntimeError as error:
                        records.append(dict(seed=seed, episode=episode, error=str(error)))
                        continue
                    path = dest / f"{seed}-{episode:02d}.npz"
                    np.savez_compressed(path, rgb=rgb, depth=depth, target=mask)
                    records.append(dict(path=path.name, **hdr))
            (root / f"{role}.json").write_text(json.dumps(records, indent=2))
            print(role, sum("path" in row for row in records), "/", len(records), flush=True)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
