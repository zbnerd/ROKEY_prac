"""Bounded headless Pick-and-Place runner for the simulation namespace."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.duration import Duration
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from geometry_msgs.msg import Pose
from ros_gz_interfaces.srv import SetEntityPose
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener

from .cell_contract import EpisodeError, HEIGHT, HOME, INPUT_MAX_AGE_NS, OBJECT, ORIGIN, PLACE, WORLD_Z
from .journal import EpisodeJournal
from .motion import Motion, pose, xyz
from .planning_scene import CollisionScene
from .suction import Vacuum
from .robust import ROUTES


class Cell(Node):
    def __init__(self, journal, *, track_default_pose=True):
        super().__init__("suction_episode",parameter_overrides=[
            rclpy.parameter.Parameter("use_sim_time",rclpy.Parameter.Type.BOOL,True)])
        self.samples={}
        self.tf=Buffer()
        self.listener=TransformListener(self.tf,self)
        self.create_subscription(JointState,"/joint_states",lambda x:self.samples.update(joints=x),qos_profile_sensor_data)
        if track_default_pose:
            self.create_subscription(Pose,f"/cell/object/{OBJECT}/pose",lambda x:self.samples.update(object=x),10)
        self.create_subscription(String,"/cell/suction/state",lambda x:self.samples.update(suction=x.data),10)
        self.create_subscription(String,"/cell/perception",lambda x:self.samples.update(perception=json.loads(x.data)),10)
        self.motion = Motion(self)
        self.scene = CollisionScene(self)
        self.reset_obj=self.create_client(SetEntityPose,"/world/suction_cell/set_pose")
        self.vacuum = Vacuum(self)
        self.journal = EpisodeJournal(self, journal)
        self.event = self.journal.record
        self.index=0
        self.condition=""
        self.phase=""
        self.candidate_count=0

    def until(self, predicate, timeout, reason):
        stop=time.monotonic()+timeout
        while time.monotonic()<stop:
            if predicate():
                return
            rclpy.spin_once(self,timeout_sec=.04)
        if not predicate():
            raise EpisodeError(reason)

    def await_future(self,future,timeout,reason):
        self.until(future.done,timeout,reason)
        result=future.result()
        if result is None:
            raise EpisodeError(reason)
        return result

    def request(self,client,msg,timeout=5.):
        if not client.wait_for_service(timeout_sec=2.5):
            raise EpisodeError(f"service_missing:{client.srv_name}")
        return self.await_future(client.call_async(msg),timeout,f"service_timeout:{client.srv_name}")

    def ready(self):
        self.until(lambda: "joints" in self.samples and "object" in self.samples and
                   "suction" in self.samples,25.,"missing_joint_pose_or_suction_state")
        if not self.motion.action.wait_for_server(timeout_sec=10.):
            raise EpisodeError("controller_action_unavailable")
        self.until(lambda:self.tf.can_transform("base_link","suction_tip",Time()),5.,
                   "tcp_tf_unavailable")
        self.scene.install_static_scene()

    def reset(self):
        self.vacuum.set(False)
        self.until(lambda: not self.samples.get("suction","").startswith("attached:"),2.,"reset_detach_timeout")
        # The target and vacuum commands cross separate Gazebo topics. Select
        # while the cup is off, before sending any activation command.
        self.vacuum.select(OBJECT)
        self.scene.carrying(False)
        self.motion.move(HOME,"Home")
        req=SetEntityPose.Request()
        req.entity.name=OBJECT
        req.entity.type=req.entity.MODEL
        req.pose=pose(ORIGIN)
        if not self.request(self.reset_obj,req).success:
            raise EpisodeError("scene_reset_rejected")
        self.vacuum.set(True, record=False)
        stop=self.get_clock().now().nanoseconds+250_000_000
        self.until(lambda: self.get_clock().now().nanoseconds>=stop,3.,"clock_did_not_advance")
        if self.samples.get("suction")!="detached":
            raise EpisodeError("empty_air_suction_gate_failed")
        self.vacuum.set(False, record=False)
        self.event("Empty_air_gate_verified")
        start_ns=self.get_clock().now().nanoseconds
        self.until(lambda: self.get_clock().now().nanoseconds-start_ns>=220_000_000,4.,"clock_did_not_advance")

    def observe(self, condition):
        self.event("Observe")
        if condition=="oracle":
            base=xyz(self.samples["object"].position)-[0,0,WORLD_Z]
            point=base+[0,0,HEIGHT/2]
            return [dict(xyz=point.tolist(),axis=[0.,0.,-1.],source="oracle")]
        def fresh():
            data=self.samples.get("perception",{})
            stamp=data.get("stamp_ns",-100_000_000_000)
            return data.get("valid") and 0<=self.get_clock().now().nanoseconds-stamp<INPUT_MAX_AGE_NS
        self.until(fresh,8.,"synchronized_observation_missing")
        if condition=="ml":
            self.until(lambda: fresh() and self.samples["perception"].get("inference") is not None,
                       15.,"frozen_inference_result_missing")
        latest=self.samples["perception"]
        inferred=latest.get("inference") or {}
        if condition=="ml" and inferred.get("error"):
            raise EpisodeError("frozen_worker_error:"+inferred["error"])
        product=inferred.get("product_observation",{})
        self.event("Perception",inference_latency_ms=latest["latency_ms"],observation_stamp=latest["stamp_ns"],
                   product_detections=len(product.get("product_categories",[])))
        candidates=latest["ml" if condition=="ml" else "geometry"]
        if not candidates:
            why=("product_detection_missing" if not product.get("product_categories") else "no_valid_ml_candidate") if condition=="ml" else "no_geometric_candidate"
            raise EpisodeError(why)
        return candidates[:5]

    def episode(self, number, condition):
        self.index,self.condition=number,condition
        self.journal.logs.clear()
        self.candidate_count=0
        start=time.monotonic()
        status="failed"
        failure=""
        placed=False
        attach=False
        lifted=False
        try:
            self.reset()
            self.motion.fk_check()
            self.event("Select_target",selection_protocol=condition)
            candidates=self.observe(condition)
            last=""
            for index,c in enumerate(candidates):
                self.candidate_count=index+1
                p=np.asarray(c["xyz"])
                direction=np.asarray(c["axis"])
                if not (np.isfinite(p).all() and direction[2]<-.80):
                    last="candidate_workspace_or_direction_invalid"
                    continue
                self.event("Select_grasp_candidate",candidate=index+1,candidate_xyz=p.tolist(),source=c["source"])
                try:
                    self.scene.set_target_collision(p)
                    self.motion.move_pose(p-direction*.105,direction,"Approach")
                    self.scene.set_target_collision(p,allow=True)
                    self.motion.move_pose(p-direction*.004,direction,"Descend_pick")
                    self.vacuum.set(True)
                    self.motion.move_pose(p+direction*.004,direction,"Seat_cup")
                    self.event("Contact_verification")
                    self.until(lambda:self.samples.get("suction")=="attached:"+OBJECT,2.5,
                               "contact_or_attachment_unverified")
                    attach=True
                    self.event("Attached",object=OBJECT)
                    break
                except EpisodeError as exc:
                    last=str(exc)
                    self.event("Candidate_rejected",candidate=index+1,reason=last)
                    self.vacuum.set(False)
                    # Retreat along the verified approach direction before moving to another candidate.
                    self.motion.cancel_pending(wait=True)
                    if last.startswith(("contact_", "tcp_target_not_reached:Descend")):
                        self.motion.move_pose(p-direction*.105,direction,"Candidate_retreat")
            if not attach:
                raise EpisodeError(last or "all_candidates_invalid")
            self.scene.carrying(True)
            self.motion.move_pose(p-direction*.13,direction,"Lift")
            self.scene.change_scene(acm=self.scene.matrix(False))
            lifted=self.samples["object"].position.z>ORIGIN[2]+.07
            if not lifted or self.samples.get("suction")!="attached:"+OBJECT:
                raise EpisodeError("payload_not_lifted")
            drop=np.array((*PLACE,.46+HEIGHT-WORLD_Z))
            self.motion.move_pose(np.array((.53,.03,.10)),np.array((0.,0.,-1.)),"Transfer")
            self.motion.move_pose(drop+[0,0,.085],np.array((0.,0.,-1.)),"Pre_place")
            self.motion.move_pose(drop+[0,0,.014],np.array((0.,0.,-1.)),"Descend_place")
            self.vacuum.set(False)
            self.until(lambda:self.samples.get("suction")=="detached",2.5,"release_failed")
            self.scene.carrying(False)
            self.motion.move_pose(drop+[0,0,.08],np.array((0.,0.,-1.)),"Retreat")
            def placed_correctly():
                p=self.samples["object"].position
                return math.hypot(p.x-PLACE[0],p.y-PLACE[1])<.065 and abs(p.z-(.46+HEIGHT/2))<.018
            self.until(placed_correctly,3.,"placement_position_outside_tolerance")
            placed=True
            self.event("Verify_placement",object_world_xyz=xyz(self.samples["object"].position).tolist())
            self.motion.move(HOME,"Final_home")
            status="success"
        except EpisodeError as exc:
            failure=str(exc)
            self.motion.cancel_pending()
            self.vacuum.set(False)
            self.event("Failed",reason=failure)
        metrics=dict(episode=number,condition=condition,status=status,failure=failure,candidate_attempts=self.candidate_count,
                     attached=attach,lifted=lifted,placed=placed,wall_seconds=time.monotonic()-start,
                     ik_solutions=sum(x["stage"]=="IK_verified" for x in self.journal.logs),
                     issued_trajectories=sum("planning_ms" in x for x in self.journal.logs),
                     detected=any(x.get("product_detections",0)>0 for x in self.journal.logs),
                     collision_or_constraint=any("collision" in x.get("reason","") for x in self.journal.logs),
                     object_end_world_xyz=xyz(self.samples["object"].position).tolist())
        timings=[row["planning_ms"] for row in self.journal.logs if "planning_ms" in row]
        if timings:
            metrics["planning_p50_ms"]=statistics.median(timings)
            metrics["planning_p95_ms"]=float(np.percentile(timings,95))
        self.event("Outcome",outcome=metrics)
        return metrics


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("condition",choices=["oracle","geometry","ml","ml_localization",*ROUTES])
    p.add_argument("output",type=Path)
    p.add_argument("--mode", choices=["fixed", "randomized", "current"], default="fixed")
    p.add_argument("--seed", type=int, default=410)
    p.add_argument("--objects", type=int, choices=(1, 2, 3), default=1)
    p.add_argument("--episodes",type=int,default=1)
    p.add_argument("--offset",type=int,default=0)
    p.add_argument("--require-recording", action="store_true",
                   help="Require DDS subscriptions and acknowledgement for trajectory and episode topics")
    args=p.parse_args()
    if not 1<=args.episodes<=30 or not 0<=args.offset<=29 or args.offset+args.episodes>30:
        p.error("The condition limit is 30 episodes")
    if args.mode == "fixed" and (args.objects != 1 or args.condition not in ("oracle","geometry","ml")):
        p.error("The fixed baseline uses one object and supports oracle, geometry and ml")
    args.output.mkdir(parents=True,exist_ok=True)
    rclpy.init()
    if args.mode == "fixed":
        node = Cell(args.output / f"{args.condition}_events.jsonl")
    else:
        from .dynamic_episode import DynamicCell

        node = DynamicCell(args.output / f"{args.condition}_events.jsonl", args.mode, args.seed,
                           object_limit=args.objects)
    try:
        node.ready()
        publishers = (node.motion.issued, node.journal.events)
        if args.require_recording:
            node.until(lambda: all(p.get_subscription_count() for p in publishers), 8.,
                       "recorder_subscriptions_missing")
        rows=[node.episode(args.offset+i+1,args.condition) for i in range(args.episodes)]
        if args.require_recording:
            for publisher in publishers:
                if not publisher.wait_for_all_acked(Duration(seconds=3)):
                    raise EpisodeError("recorder_ack_timeout:" + publisher.topic_name)
        keys=sorted(set().union(*(r.keys() for r in rows)))
        with (args.output/f"{args.condition}_{args.offset}_results.csv").open("w",newline="") as file:
            writer=csv.DictWriter(file,fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)
        print(json.dumps(rows,indent=2))
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
