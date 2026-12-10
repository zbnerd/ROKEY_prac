"""Operate on observed tabletop instances using the existing MoveIt transport."""
import math
import statistics
import time

import numpy as np
from geometry_msgs.msg import Pose
from rclpy.time import Time
from ros_gz_interfaces.srv import SetEntityPose
from tf2_ros import TransformException

from .cell_contract import EpisodeError, HOME, INPUT_MAX_AGE_NS, TOP, WORLD_Z
from .episode import Cell
from .geometry import matrix_quaternion, rotation
from .motion import pose, xyz
from .robust import ROUTES, stable_frames
from .tabletop import PLACE_SLOTS, inside_xy


OBJECTS = ("sample_a", "sample_b", "sample_c")
SIZES = {"sample_a": (.088, .072, .07), "sample_b": (.08, .08, .072), "sample_c": (.046, .035, .04)}
DOWN = np.array((0., 0., -1.))
MAX_ATTEMPTS = 5
OBSERVE_HOME = (1.20, *HOME[1:])


def random_layout(seed, number, count):
    """Separate the initial objects in bounded tabletop cells with reproducible jitter."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, number]))
    anchor = np.array([(.42, -.22), (.53, -.26), (.46, -.065)])
    for name, xy in zip(OBJECTS[:count], anchor):
        x, y = xy + rng.uniform(-.033, .033, 2)
        yaw = rng.uniform(-math.pi, math.pi)
        z = WORLD_Z + TOP + SIZES[name][2] / 2 + .002
        yield name, (x, y, z), (0., 0., math.sin(yaw / 2), math.cos(yaw / 2))


def pose_errors(objects, references):
    """Match measured and simulator centers for reporting after target generation."""
    pairs = sorted((float(np.linalg.norm(np.asarray(obj["center"]) - center)), obj["id"], name)
                   for obj in objects for name, (center, _) in references.items())
    found_ids, found_names, distance, yaw = set(), set(), [], []
    by_id = {obj["id"]: obj for obj in objects}
    for distance_m, object_id, name in pairs:
        if distance_m > .09 or object_id in found_ids or name in found_names:
            continue
        found_ids.add(object_id)
        found_names.add(name)
        distance.append(distance_m)
        estimate = by_id[object_id]["yaw_rad"]
        if estimate is not None and name != "sample_b":
            delta = (estimate - references[name][1] + math.pi / 2) % math.pi - math.pi / 2
            yaw.append(math.degrees(abs(delta)))
    return distance, yaw


class DynamicCell(Cell):
    def __init__(self, journal, mode, seed, *, object_limit):
        super().__init__(journal, track_default_pose=False)
        self.mode, self.seed, self.object_limit = mode, seed, object_limit
        self.truth = {}
        self.last_clock = None
        self.guard_clock = False
        for name in OBJECTS:
            self.create_subscription(Pose, f"/cell/object/{name}/pose",
                                     lambda msg, key=name: self.truth.update({key: msg}), 10)

    def until(self, predicate, timeout, reason):
        def check():
            if self.guard_clock:
                now = self.get_clock().now().nanoseconds
                if now < self.last_clock:
                    raise EpisodeError("world_reset_during_episode")
                self.last_clock = now
            return predicate()
        super().until(check, timeout, reason)

    def ready(self):
        self.until(lambda: "joints" in self.samples and "suction" in self.samples,
                   25., "missing_joint_or_suction_state")
        if not self.motion.action.wait_for_server(timeout_sec=10.):
            raise EpisodeError("controller_action_unavailable")
        self.until(lambda: self.tf.can_transform("base_link", "suction_tip", Time()), 5., "tcp_tf_unavailable")
        self.scene.install_static_scene(dynamic=True)

    def fresh_observation(self, *, after=0, ml=False, timeout=12.):
        def fresh():
            message = self.samples.get("perception", {})
            stamp = message.get("stamp_ns", -1)
            return (message.get("valid") and "dynamic" in message and stamp >= after
                    and 0 <= self.get_clock().now().nanoseconds - stamp <= INPUT_MAX_AGE_NS
                    and (not ml or message.get("inference") is not None))
        self.until(fresh, timeout, "dynamic_observation_missing" if not ml else "dynamic_ml_observation_missing")
        return self.samples["perception"]

    def references(self):
        result = {}
        for name, obj in self.truth.items():
            q = obj.orientation
            yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
            result[name] = xyz(obj.position) - [0, 0, WORLD_Z], yaw
        return result

    def prepare(self, number):
        if self.samples.get("suction", "").startswith("attached:"):
            raise EpisodeError("previous_payload_requires_world_reset")
        self.vacuum.set(False)
        self.until(self.detached, 2.5, "reset_detach_timeout")
        self.scene.carrying(False)
        self.scene.replace_obstacles(self.fresh_observation()["dynamic"]["objects"])
        self.motion.move(OBSERVE_HOME, "Home")
        if self.mode == "randomized":
            for name, position, quaternion in random_layout(self.seed, number, self.object_limit):
                request = SetEntityPose.Request()
                request.entity.name, request.entity.type = name, request.entity.MODEL
                request.pose = pose(position, quaternion)
                if not self.request(self.reset_obj, request).success:
                    raise EpisodeError("randomized_pose_rejected")
        start = self.get_clock().now().nanoseconds
        settle = start + (350_000_000 if self.mode == "randomized" else 160_000_000)
        self.until(lambda: self.get_clock().now().nanoseconds >= settle, 4., "clock_did_not_advance")
        return settle

    def detached(self):
        state = self.samples.get("suction", "")
        return state == "detached" or state.startswith("contact:")

    def select(self, message, condition):
        data = message["dynamic"]
        product = (message.get("inference") or {}).get("product_observation", {})
        self.event("Perception", inference_latency_ms=data["processing_ms"],
                   observation_stamp=message["stamp_ns"], product_detections=len(product.get("product_categories", [])),
                   model_masks=len(product.get("instance_polygons", [])), instances=len(data["objects"]),
                   tf_chain_error=data["tf_chain_error"], candidate_diagnostics=data.get("phase12"))
        objects = {obj["id"]: obj for obj in data["objects"]}
        if condition == "oracle":
            # Simulator transforms may supply the target only in this explicit control condition.
            item = self.references().get("sample_a")
            if item is None:
                raise EpisodeError("oracle_pose_missing")
            center, yaw = item
            length, width, height = SIZES["sample_a"]
            extent = abs(math.cos(yaw)) * length / 2 + abs(math.sin(yaw)) * width / 2
            lateral = abs(math.sin(yaw)) * length / 2 + abs(math.cos(yaw)) * width / 2
            close = next((obj["id"] for obj in objects.values()
                          if np.linalg.norm(np.asarray(obj["center"]) - center) < .035), None)
            if close is not None:
                objects.pop(close)
            # The benchmark must generate and track only the real observed obstacles.
            objects[-1] = dict(id=-1, center=center.tolist(), yaw_rad=yaw, height_m=height,
                               size_m=[length, width, height], in_drop_area=False,
                               bounds_xyxy=[center[0]-extent, center[1]-lateral, center[0]+extent, center[1]+lateral])
            return [dict(xyz=(center + [0, 0, height / 2]).tolist(), axis=DOWN.tolist(),
                         object_id=-1, source="oracle")], objects
        if condition.startswith("ml") and (message.get("inference") or {}).get("error"):
            raise EpisodeError("frozen_worker_error:" + message["inference"]["error"])
        if condition not in data:
            raise EpisodeError("perception_route_unavailable:" + condition)
        candidates = [c for c in data[condition] if c["object_id"] in objects
                      and not objects[c["object_id"]]["in_drop_area"]]
        if condition == "geometry":
            # Prefer a centrally reachable object, then its most interior suction point.
            candidates.sort(key=lambda c: (abs(objects[c["object_id"]]["center"][0] - .48)
                                          + .25 * abs(objects[c["object_id"]]["center"][1]),
                                          -c["clearance_px"]))
        elif condition == "ml":
            candidates.sort(key=lambda c: -c["score"])
        return candidates, objects

    def selection(self, after, condition):
        wait_start = time.monotonic()
        message = self.fresh_observation(after=after, ml=condition.startswith("ml"))
        candidates, objects = self.select(message, condition)
        if condition != "ml_temporal":
            return message, candidates, objects
        frames = [candidates]
        maximum = time.monotonic() + 1.25
        for _ in range(3):
            remain = maximum - time.monotonic()
            if remain <= 0:
                break
            try:
                message = self.fresh_observation(after=message["stamp_ns"] + 1, ml=True, timeout=remain)
            except EpisodeError as error:
                if str(error) != "dynamic_ml_observation_missing":
                    raise
                break
            candidates, objects = self.select(message, condition)
            frames.append(candidates)
            stable = stable_frames(frames)
            if stable:
                self.event("Temporal_support", frames=len(frames), stable=len(stable),
                           observation_window_ms=(time.monotonic()-wait_start)*1000)
                return message, stable, objects
        self.event("Temporal_support", frames=len(frames), stable=0,
                   observation_window_ms=(time.monotonic()-wait_start)*1000)
        return message, [], objects

    def available_slots(self, objects, obj):
        placed = [obj for obj in objects if obj["in_drop_area"]]
        # Reserve the middle of the tray for the wider footprints.
        slots = PLACE_SLOTS[2:] + PLACE_SLOTS[:2] if max(obj["size_m"][:2]) < .060 else PLACE_SLOTS
        available = [xy for xy in slots
                     if all(np.linalg.norm(np.asarray(xy) - other["center"][:2]) >= .080 for other in placed)]
        if not available:
            raise EpisodeError("place_area_full")
        return available

    def attempt(self, candidate, obj, objects, condition):
        point = np.asarray(candidate["xyz"])
        direction = np.asarray(candidate["axis"])
        if (not np.isfinite(point).all() or not np.isfinite(direction).all()
                or not inside_xy(*point[:2]) or direction[2] > -.87):
            raise EpisodeError("candidate_workspace_or_direction_invalid")
        self.vacuum.select("sample_a" if condition == "oracle" else "auto")
        self.scene.replace_obstacles(objects, selected=obj["id"])
        self.scene.dynamic_target(obj)
        self.motion.move_pose(point - direction * .105, direction, "Approach")
        self.scene.dynamic_target(obj, allow=True)
        self.motion.move_pose(point - direction * .004, direction, "Descend_pick")
        self.vacuum.set(True)
        self.motion.move_pose(point + direction * .004, direction, "Seat_cup")
        self.event("Contact_verification")
        self.until(lambda: self.samples.get("suction", "").startswith("attached:"),
                   2.5, "contact_or_attachment_unverified")
        name = self.samples["suction"].split(":", 1)[1]
        self.event("Attached", object=name)
        return name

    def place(self, name, candidate, obj, slots):
        point, direction = np.asarray(candidate["xyz"]), np.asarray(candidate["axis"])
        _, _, height = obj["size_m"]
        self.scene.carrying(True, payload=self.payload_in_cup(obj))
        self.motion.move_pose(point - direction * .13, direction, "Lift")
        self.scene.change_scene(acm=self.scene.matrix(False))
        # Simulator readback is used only to verify the result of the chosen action.
        def lifted():
            reached = self.truth.get(name)
            return (reached is not None and reached.position.z > WORLD_Z + TOP + height / 2 + .065
                    and self.samples.get("suction") == "attached:" + name)
        self.until(lifted, 1., "payload_not_lifted")
        self.event("Lift_verified", object=name)
        self.motion.move_pose(np.array((.53, .03, .12)), DOWN, "Transfer")
        last_rejection = "place_area_full"
        for slot in slots:
            drop = np.array((*slot, TOP + height))
            try:
                self.motion.move_pose(drop + [0, 0, .085], DOWN, "Pre_place")
                self.motion.move_pose(drop + [0, 0, .014], DOWN, "Descend_place")
            except EpisodeError as error:
                last_rejection = str(error)
                if not last_rejection.startswith(("ik_failed:", "goal_collision_or_constraint:", "planning_failed:")):
                    raise
                self.event("Place_slot_rejected", slot=list(slot), reason=last_rejection)
                continue
            break
        else:
            raise EpisodeError(last_rejection)
        self.vacuum.set(False)
        self.until(self.detached, 2.5, "release_failed")
        self.scene.carrying(False)
        self.motion.move_pose(drop + [0, 0, .085], DOWN, "Retreat")

        def settled():
            msg = self.truth.get(name)
            return (msg is not None
                    and math.hypot(msg.position.x - slot[0], msg.position.y - slot[1]) < .055
                    and abs(msg.position.z - (WORLD_Z + TOP + height / 2)) < .019)
        self.until(settled, 3., "placement_position_outside_tolerance")
        self.event("Verify_placement", object_world_xyz=xyz(self.truth[name].position).tolist())
        self.motion.move(OBSERVE_HOME, "Final_home")

    def payload_in_cup(self, obj):
        try:
            tf = self.tf.lookup_transform("base_link", "suction_tip", Time()).transform
        except TransformException as error:
            raise EpisodeError("payload_tf_unavailable") from error
        q = tf.rotation
        tcp_to_base = rotation((q.x, q.y, q.z, q.w))
        if obj["yaw_rad"] is None:
            x1, y1, x2, y2 = obj["bounds_xyxy"]
            center = np.array(((x1 + x2) / 2, (y1 + y2) / 2, obj["center"][2]))
            dimensions = (x2 - x1 + .008, y2 - y1 + .008, obj["height_m"] + .004)
            box_to_base = np.eye(3)
        else:
            center = np.asarray(obj["center"])
            dimensions = np.asarray(obj["size_m"]) + .004
            angle = obj["yaw_rad"] / 2
            box_to_base = rotation((0., 0., math.sin(angle), math.cos(angle)))
        return (dimensions, tcp_to_base.T @ (center - xyz(tf.translation)),
                matrix_quaternion(tcp_to_base.T @ box_to_base))

    def episode(self, number, condition):
        self.index, self.condition = number, condition
        self.journal.logs.clear()
        self.candidate_count = 0
        begin = time.monotonic()
        failure, name = "", None
        detected = False
        valid_candidates = 0
        selected_source, selected_axis, axial_disagreement = None, None, None
        count, references_count = 0, 0
        distances, yaw = [], []
        self.last_clock = self.get_clock().now().nanoseconds
        self.guard_clock = True
        try:
            ready_at = self.prepare(number)
            self.motion.fk_check()
            planned = set()
            for _ in range(MAX_ATTEMPTS):
                message, candidates, objects = self.selection(ready_at, condition)
                valid_candidates = max(valid_candidates, len(candidates))
                inferred = message.get("inference") or {}
                if condition.startswith("ml"):
                    observed_ids = {c["object_id"] for c in candidates}
                    observed = [obj for obj in message["dynamic"]["objects"] if obj["id"] in observed_ids]
                    if condition in ROUTES:
                        diagnostic = message["dynamic"].get("phase12", {})
                        key = "frozen_support_instances" if condition == "ml_ranked_frozen" else "adapted_instances"
                        detected = diagnostic.get(key, 0) > 0
                    else:
                        key = "product_categories" if condition == "ml" else "instance_polygons"
                        detected = bool(inferred.get("product_observation", {}).get(key))
                else:
                    observed = message["dynamic"]["objects"]
                    detected = bool(observed)
                if not planned:
                    references = self.references()
                    references_count = len(references)
                    distances, yaw = pose_errors(observed, references)
                    count = len(observed)
                if not candidates:
                    if not detected and condition.startswith("ml"):
                        raise EpisodeError("product_detection_missing" if condition == "ml" else "model_mask_missing")
                    raise EpisodeError("no_valid_dynamic_candidate")
                remaining = [c for c in candidates if tuple(np.round(c["xyz"], 2)) not in planned]
                if not remaining:
                    raise EpisodeError(failure or "dynamic_candidates_exhausted")
                candidate = remaining[0]
                selected_source = candidate["source"]
                selected_axis = candidate.get("axis_source")
                axial_disagreement = candidate.get("pca_disagreement_deg")
                obj = objects[candidate["object_id"]]
                slots = self.available_slots(objects.values(), obj)
                planned.add(tuple(np.round(candidate["xyz"], 2)))
                self.candidate_count += 1
                self.event("Select_grasp_candidate", candidate=self.candidate_count, source=candidate["source"],
                           candidate_xyz=candidate["xyz"], product=candidate.get("product"),
                           score=candidate.get("score"))
                try:
                    name = self.attempt(candidate, obj, list(objects.values()), condition)
                except EpisodeError as error:
                    failure = str(error)
                    self.event("Candidate_rejected", reason=failure, candidate=self.candidate_count)
                    self.motion.cancel_pending(wait=True)
                    self.vacuum.set(False)
                    if failure.startswith(("contact_", "tcp_target_not_reached:Descend")):
                        self.motion.move_pose(np.asarray(candidate["xyz"]) - np.asarray(candidate["axis"]) * .105,
                                              np.asarray(candidate["axis"]), "Candidate_retreat")
                    ready_at = self.get_clock().now().nanoseconds
                    continue
                self.place(name, candidate, obj, slots)
                failure = ""
                break
            else:
                raise EpisodeError(failure or "dynamic_candidates_exhausted")
        except EpisodeError as error:
            failure = str(error)
            self.motion.cancel_pending()
            if self.samples.get("suction", "").startswith("attached:"):
                self.event("Holding_after_failure", object=self.samples["suction"].split(":", 1)[1])
            else:
                self.vacuum.set(False)
            self.event("Failed", reason=failure)
        finally:
            self.guard_clock = False
        logs = self.journal.logs
        planning = [row["planning_ms"] for row in logs if "planning_ms" in row]
        latencies = [row["inference_latency_ms"] for row in logs if "inference_latency_ms" in row]
        metrics = dict(episode=number, seed=self.seed, mode=self.mode, condition=condition,
                       status="failed" if failure else "success", failure=failure,
                       detected=detected, detected_objects=count, ground_truth_objects=references_count,
                       pose_matches=len(distances), position_errors_m=distances, yaw_errors_deg=yaw,
                       candidate_attempts=self.candidate_count, object=name, attached=name is not None,
                       lifted=any(row["stage"] == "Lift_verified" for row in logs),
                       placed=any(row["stage"] == "Verify_placement" for row in logs),
                       collision_or_constraint=any("collision" in row.get("reason", "") for row in logs),
                       issued_trajectories=len(planning), wall_seconds=time.monotonic() - begin,
                       inference_p50_ms=statistics.median(latencies) if latencies else None,
                       inference_p95_ms=float(np.quantile(latencies,.95)) if latencies else None,
                       planning_p50_ms=statistics.median(planning) if planning else None,
                       planning_p95_ms=float(np.quantile(planning,.95)) if planning else None,
                       valid_candidates=valid_candidates, selected_source=selected_source,
                       selected_axis=selected_axis, pca_disagreement_deg=axial_disagreement)
        self.event("Outcome", outcome=metrics)
        return metrics
