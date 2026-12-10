"""MoveIt planning, kinematics checks, and trajectory execution for one cell."""
import math
import time

import numpy as np
from rclpy.action import ActionClient
from rclpy.time import Time
from action_msgs.msg import GoalStatus
from builtin_interfaces.msg import Duration as DurationMsg
from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import Pose, PoseStamped
from moveit_msgs.msg import Constraints, JointConstraint, MoveItErrorCodes, RobotState
from moveit_msgs.srv import GetMotionPlan, GetPositionFK, GetPositionIK, GetStateValidity
from tf2_ros import TransformException
from trajectory_msgs.msg import JointTrajectory
from visualization_msgs.msg import Marker, MarkerArray

from .cell_contract import EpisodeError, JOINTS
from .geometry import suction_pose
from .recording import trajectory_digest


def pose(p, q=(0.,0.,0.,1.)):
    m=Pose()
    m.position.x,m.position.y,m.position.z=map(float,p)
    m.orientation.x,m.orientation.y,m.orientation.z,m.orientation.w=map(float,q)
    return m

def xyz(position):
    return np.array((position.x,position.y,position.z))

def analytic_seed(point, axis):
    """Planar seed for a near-vertical wrist. MoveIt still solves and validates IK."""
    r=math.hypot(*point[:2])
    a=.25
    b=.34
    reach=r-.22*math.hypot(*axis[:2])
    height=.13+.22*axis[2]-point[2]
    c=np.clip((reach*reach+height*height-a*a-b*b)/(2*a*b),-.999,.999)
    q3=math.acos(c)
    q2=math.atan2(height,reach)-math.atan2(b*math.sin(q3),a+b*math.cos(q3))
    return (math.atan2(point[1],point[0]),q2,q3,0.,math.pi/2-q2-q3,0.)


class Motion:
    def __init__(self, cell):
        self.cell = cell
        self.action = ActionClient(cell, FollowJointTrajectory, "/arm_controller/follow_joint_trajectory")
        self.fk = cell.create_client(GetPositionFK, "/compute_fk")
        self.ik = cell.create_client(GetPositionIK, "/compute_ik")
        self.valid = cell.create_client(GetStateValidity, "/check_state_validity")
        self.planner = cell.create_client(GetMotionPlan, "/plan_kinematic_path")
        self.issued = cell.create_publisher(JointTrajectory, "/cell/issued_trajectory", 10)
        self.path_markers = cell.create_publisher(MarkerArray, "/cell/tcp_path_markers", 10)
        self.last_goal = None

    def cancel_pending(self, *, wait=False):
        if self.last_goal is not None:
            future = self.last_goal.cancel_goal_async()
            if wait:
                self.cell.await_future(future, 2., "cancel_timeout")
            self.last_goal = None

    def state(self, values=None):
        s=RobotState()
        s.joint_state.name=list(JOINTS)
        q=dict(zip(self.cell.samples["joints"].name,self.cell.samples["joints"].position))
        s.joint_state.position=[float(q[x]) for x in JOINTS] if values is None else list(map(float,values))
        s.is_diff=True
        return s

    def positions(self):
        state=self.cell.samples.get("joints")
        return dict(zip(state.name,state.position)) if state else {}

    def tcp(self):
        try:
            tf=self.cell.tf.lookup_transform("base_link","suction_tip",Time()).transform
        except TransformException as error:
            raise EpisodeError("tcp_tf_unavailable") from error
        return xyz(tf.translation)

    def fk_check(self):
        request=GetPositionFK.Request()
        request.header.frame_id="base_link"
        request.fk_link_names=["suction_tip"]
        request.robot_state=self.state()
        res=self.cell.request(self.fk,request)
        if res.error_code.val!=MoveItErrorCodes.SUCCESS:
            raise EpisodeError("fk_failed")
        target=xyz(res.pose_stamped[0].pose.position)
        check=float(np.linalg.norm(target-self.tcp()))
        if check>.004:
            raise EpisodeError(f"fk_tf_discrepancy:{check:.5f}m")
        self.cell.event("FK_verified",fk_to_tf_m=check)

    def move_pose(self, position, axis, label):
        if not np.isfinite(position).all() or not (.20<float(position[0])<.77 and
            abs(float(position[1]))<.42 and -.18<float(position[2])<.49):
            raise EpisodeError("pose_outside_workspace")
        q=suction_pose(axis,math.atan2(position[1],position[0]))
        target=PoseStamped(pose=pose(position,q))
        target.header.frame_id="base_link"
        target.header.stamp=self.cell.get_clock().now().to_msg()
        request=GetPositionIK.Request()
        ik=request.ik_request
        ik.group_name="arm"
        ik.ik_link_name="suction_tip"
        ik.avoid_collisions=True
        ik.pose_stamped=target
        ik.robot_state=self.state(analytic_seed(position,axis))
        ik.timeout=DurationMsg(sec=0,nanosec=700_000_000)
        started=time.perf_counter()
        solution=self.cell.request(self.ik,request,timeout=3.)
        if solution.error_code.val!=MoveItErrorCodes.SUCCESS:
            raise EpisodeError(f"ik_failed:{label}:{solution.error_code.val}")
        found=dict(zip(solution.solution.joint_state.name,solution.solution.joint_state.position))
        self.cell.event("IK_verified",goal_phase=label,ik_ms=(time.perf_counter()-started)*1000,
                   target_xyz=position.tolist(),target_quaternion=q.tolist())
        self.move(tuple(found[j] for j in JOINTS),label)
        self.cell.until(lambda: np.linalg.norm(self.tcp()-position)<=.018,1.5,
                   "tcp_target_not_reached:"+label)

    def move(self, values, label):
        if not all(np.isfinite(values)) or max(map(abs,values))>3.14:
            raise EpisodeError("joint_limits_exceeded")
        current=self.cell.request(self.valid,GetStateValidity.Request(robot_state=self.state(),group_name="arm"))
        if not current.valid:
            pairs=",".join(f"{c.contact_body_1}/{c.contact_body_2}" for c in current.contacts)
            raise EpisodeError(f"start_collision_or_constraint:{label}:{pairs}")
        check=self.cell.request(self.valid,GetStateValidity.Request(robot_state=self.state(values),group_name="arm"))
        if not check.valid:
            raise EpisodeError(f"goal_collision_or_constraint:{label}")
        req=GetMotionPlan.Request()
        m=req.motion_plan_request
        m.group_name="arm"
        m.pipeline_id="ompl"
        m.planner_id="RRTConnectkConfigDefault"
        m.start_state=self.state()
        m.num_planning_attempts=1
        m.allowed_planning_time=2.0
        m.max_velocity_scaling_factor=.45
        m.max_acceleration_scaling_factor=.40
        m.goal_constraints=[Constraints(joint_constraints=[
            JointConstraint(joint_name=k,position=float(x),tolerance_above=.002,tolerance_below=.002,weight=1.)
            for k,x in zip(JOINTS,values)])]
        begin=time.perf_counter()
        res=self.cell.request(self.planner,req,timeout=5.).motion_plan_response
        plan_ms=(time.perf_counter()-begin)*1000
        if res.error_code.val!=MoveItErrorCodes.SUCCESS or not res.trajectory.joint_trajectory.points:
            raise EpisodeError(f"planning_failed:{label}:{res.error_code.val}")
        trajectory=res.trajectory.joint_trajectory
        self.publish_tcp_path(trajectory)
        duration=trajectory.points[-1].time_from_start
        goal=FollowJointTrajectory.Goal(trajectory=trajectory)
        self.last_goal=self.cell.await_future(self.action.send_goal_async(goal),4.,"trajectory_accept_timeout")
        if not self.last_goal.accepted:
            raise EpisodeError("trajectory_rejected:"+label)
        self.issued.publish(trajectory)
        source=self.positions()
        self.cell.event(label,command="FollowJointTrajectory",planning_ms=plan_ms,
                   controller_accepted=True,points=len(trajectory.points),start_joint_rad=source,
                   trajectory_sha256=trajectory_digest(trajectory),
                   target_joint_rad=dict(zip(trajectory.joint_names,trajectory.points[-1].positions)),
                   target_joint_vel_rad_s=dict(zip(trajectory.joint_names,trajectory.points[-1].velocities)))
        limit=min(45.,15.+4.*(duration.sec+duration.nanosec/1e9))
        done=self.cell.await_future(self.last_goal.get_result_async(),limit,"controller_timeout:"+label)
        self.last_goal=None
        if done.status!=GoalStatus.STATUS_SUCCEEDED or done.result.error_code:
            raise EpisodeError(f"controller_failed:{label}:{done.status}:{done.result.error_code}")

    def publish_tcp_path(self, trajectory):
        line=Marker(ns="planned_tcp",id=0,type=Marker.LINE_STRIP)
        line.header.frame_id="base_link"
        line.header.stamp=self.cell.get_clock().now().to_msg()
        line.scale.x=.007
        line.color.b=1.
        line.color.a=1.
        for idx in np.unique(np.linspace(0,len(trajectory.points)-1,min(7,len(trajectory.points))).astype(int)):
            values=dict(zip(trajectory.joint_names,trajectory.points[idx].positions))
            request=GetPositionFK.Request()
            request.header.frame_id="base_link"
            request.fk_link_names=["suction_tip"]
            request.robot_state=self.state([values[j] for j in JOINTS])
            solution=self.cell.request(self.fk,request)
            if solution.error_code.val==MoveItErrorCodes.SUCCESS:
                line.points.append(solution.pose_stamped[0].pose.position)
        markers=[line]
        for idx,position in enumerate([self.tcp(),xyz(line.points[-1])] if line.points else [self.tcp()]):
            m=Marker(ns="tcp",id=idx,type=Marker.SPHERE)
            m.header=line.header
            m.pose=pose(position)
            m.scale.x=m.scale.y=m.scale.z=.024
            m.color.r=float(idx)
            m.color.g=float(1-idx)
            m.color.a=1.
            markers.append(m)
        self.path_markers.publish(MarkerArray(markers=markers))
