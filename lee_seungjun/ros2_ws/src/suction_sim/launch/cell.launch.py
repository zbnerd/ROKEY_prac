"""Bring up one isolated headless cell with a controller and MoveIt planning services."""
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import yaml
import xacro
from ament_index_python.packages import get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction, RegisterEventHandler, SetEnvironmentVariable, TimerAction
from launch.conditions import IfCondition
from launch.event_handlers import OnShutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def static_tf(parent, child, x=0., y=0., z=0., roll=0., pitch=0., yaw=0.):
    return Node(package="tf2_ros", executable="static_transform_publisher", name=f"tf_{child}", arguments=[
        "--x", str(x), "--y", str(y), "--z", str(z), "--roll", str(roll), "--pitch", str(pitch), "--yaw", str(yaw),
        "--frame-id", parent, "--child-frame-id", child], parameters=[{"use_sim_time": True}])


def start(context):
    share = Path(get_package_share_directory("suction_sim"))
    lib = Path(get_package_prefix("suction_sim")) / "lib"
    controller_file = share / "config/controllers.yaml"
    urdf = xacro.process_file(str(share / "description/arm.urdf.xacro"),
                             mappings={"controllers": str(controller_file)}).toxml()
    srdf = (share / "config/arm.srdf").read_text()
    description = {"robot_description": urdf, "robot_description_semantic": srdf, "use_sim_time": True}
    planning = yaml.safe_load((share / "config/moveit.yaml").read_text())
    world = share / "worlds/suction_cell.sdf"
    persistent = LaunchConfiguration("persistent_robot").perform(context).lower() == "true"
    if persistent:
        workspace = TemporaryDirectory(prefix="rokey_cell_")
        working = Path(workspace.name)
        robot = working / "robot.urdf"
        robot.write_text(urdf)
        # Use the same SDFormat conversion as ros_gz_sim create, retaining the robot in
        # the world's initial state so the native GUI Reset can recover it.
        model_xml = subprocess.run(["gz", "sdf", "-p", str(robot)], check=True,
                                   capture_output=True, text=True, timeout=15).stdout
        model = ElementTree.fromstring(model_xml).find("model")
        if model is None:
            raise ValueError("SDFormat conversion did not produce a robot model")
        model.set("name", "suction_surrogate")
        world_tree = ElementTree.parse(world)
        root = world_tree.getroot().find("world")
        # Harmonic's Contact system registers only new sensor entities. Read the
        # same physics contact component through the reset-aware cup system.
        root.remove(root.find("plugin[@name='gz::sim::systems::Contact']"))
        suction = model.find("plugin[@name='suction_sim::ContactSuction']")
        if suction is None:
            raise ValueError("SDFormat conversion did not retain the suction system")
        ElementTree.SubElement(suction, "direct_physics_contact").text = "true"
        root.append(model)
        world = working / "suction_cell.sdf"
        world_tree.write(world, encoding="utf-8", xml_declaration=True)
        lifecycle = [
            RegisterEventHandler(OnShutdown(on_shutdown=[
                OpaqueFunction(function=lambda _context: workspace.cleanup()),
            ])),
            Node(package="suction_sim", executable="controller_recovery"),
        ]
    else:
        lifecycle = [
            TimerAction(period=3., actions=[
                Node(package="ros_gz_sim", executable="create", arguments=["-world", "suction_cell", "-name",
                    "suction_surrogate", "-param", "robot_description"], parameters=[description])]),
            TimerAction(period=5., actions=[
                Node(package="controller_manager", executable="spawner", arguments=[
                    "joint_state_broadcaster", "arm_controller", "--controller-manager-timeout", "45"])]),
        ]
    gz = ["gz", "sim", "-s", "-r", "-v", "3", "--seed", LaunchConfiguration("seed").perform(context)]
    if LaunchConfiguration("egl").perform(context).lower() == "true":
        gz.append("--headless-rendering")
    gz.append(str(world))
    prefixes = [str(lib), os.environ.get("GZ_SIM_SYSTEM_PLUGIN_PATH", "")]
    perception = []
    if LaunchConfiguration("perception").perform(context) == "true":
        perception = [Node(package="suction_sim", executable="perception_node", output="screen", parameters=[{
            "dynamic_geometry": True,
            "use_sim_time": True,
            "enable_ml": LaunchConfiguration("enable_ml").perform(context) == "true",
            "phase12_robust": LaunchConfiguration("phase12_robust").perform(context) == "true",
            "manifest": LaunchConfiguration("manifest").perform(context),
            "worker": LaunchConfiguration("worker").perform(context),
            "worker_python": LaunchConfiguration("worker_python").perform(context),
            "worker_pythonpath": LaunchConfiguration("worker_pythonpath").perform(context),
        }])]
    return [
        SetEnvironmentVariable("GZ_SIM_SYSTEM_PLUGIN_PATH", os.pathsep.join(prefixes)),
        ExecuteProcess(cmd=gz, output="screen", name="gazebo_cell"),
        Node(package="robot_state_publisher", executable="robot_state_publisher", parameters=[description]),
        Node(package="ros_gz_bridge", executable="parameter_bridge",
             parameters=[{"config_file": str(share / "config/bridges.yaml"), "use_sim_time": True}]),
        static_tf("world", "product_camera_link", .49, 0., 1.32, pitch=1.57079632679),
        static_tf("product_camera_link", "product_camera_optical_frame", roll=-1.57079632679, yaw=-1.57079632679),
        static_tf("world", "robot_camera_link", .95, -1.07, .93, pitch=.19, yaw=2.10),
        static_tf("robot_camera_link", "robot_camera_optical_frame", roll=-1.57079632679, yaw=-1.57079632679),
        *lifecycle,
        Node(package="moveit_ros_move_group", executable="move_group", output="screen", parameters=[description, planning]),
        *perception,
        Node(package="suction_sim", executable="task_services", output="screen",
             parameters=[{"output": LaunchConfiguration("task_output"),
                          "enable_ml": LaunchConfiguration("enable_ml")}],
             condition=IfCondition(LaunchConfiguration("task_services"))),
        Node(package="rviz2", executable="rviz2", arguments=["-d", str(share / "rviz/cell.rviz")],
             parameters=[description], condition=IfCondition(LaunchConfiguration("rviz"))),
    ]


def generate_launch_description():
    return LaunchDescription([DeclareLaunchArgument("seed", default_value="410"),
                              DeclareLaunchArgument("egl", default_value="true"),
                              DeclareLaunchArgument("rviz", default_value="false"),
                              DeclareLaunchArgument("persistent_robot", default_value="true"),
                              DeclareLaunchArgument("perception", default_value="false"),
                              DeclareLaunchArgument("enable_ml", default_value="false"),
                              DeclareLaunchArgument("phase12_robust", default_value="false"),
                              DeclareLaunchArgument("manifest", default_value=""),
                              DeclareLaunchArgument("worker", default_value=""),
                              DeclareLaunchArgument("worker_python", default_value="python3"),
                              DeclareLaunchArgument("worker_pythonpath", default_value=""),
                              DeclareLaunchArgument("task_services", default_value="false"),
                              DeclareLaunchArgument("task_output", default_value="suction_tasks"),
                              OpaqueFunction(function=start)])
