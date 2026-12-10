"""Launch Gazebo Fortress + robot + ros_gz_bridge + EKF + Wheel PID for data collection."""

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    OpaqueFunction,
    RegisterEventHandler,
)
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def _launch_setup(context):
    extra_mass = LaunchConfiguration("extra_mass_kg").perform(context)
    surface = LaunchConfiguration("surface").perform(context)
    drive_type = LaunchConfiguration("drive_type").perform(context)
    gui = LaunchConfiguration("gui").perform(context).lower() == "true"
    auto_traj = LaunchConfiguration("auto_traj").perform(context).lower() == "true"
    traj_name = LaunchConfiguration("trajectory").perform(context)

    desc_pkg = get_package_share_directory("robot_description")
    gz_pkg = get_package_share_directory("robot_gazebo")
    ros_gz_sim_pkg = get_package_share_directory("ros_gz_sim")

    xacro_file = os.path.join(desc_pkg, "urdf", "mecanum_robot.urdf.xacro")
    ekf_yaml = os.path.join(desc_pkg, "config", "ekf.yaml")
    world_file = os.path.join(gz_pkg, "worlds", f"world_{surface}.sdf")

    robot_desc = ParameterValue(
        Command([
            "xacro ", xacro_file,
            f" extra_mass_kg:={extra_mass}",
            f" drive_type:={drive_type}",
        ]),
        value_type=str,
    )

    gz_flags = "-r " if gui else "-r -s "
    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(ros_gz_sim_pkg, "launch", "gz_sim.launch.py")
        ),
        launch_arguments={"gz_args": f"{gz_flags}{world_file}"}.items(),
    )

    rsp = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        output="screen",
        parameters=[{"robot_description": robot_desc, "use_sim_time": True}],
    )

    spawn_entity = Node(
        package="ros_gz_sim",
        executable="create",
        output="screen",
        arguments=[
            "-topic", "robot_description",
            "-name", "mecanum_robot",
            "-x", "0.0",
            "-y", "0.0",
            "-z", "0.02",
        ],
    )

    bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        output="screen",
        parameters=[{"use_sim_time": True}],
        arguments=[
            "/clock@rosgraph_msgs/msg/Clock[ignition.msgs.Clock",
            "/imu@sensor_msgs/msg/Imu[ignition.msgs.IMU",
            "/model/mecanum_robot/odometry@nav_msgs/msg/Odometry[ignition.msgs.Odometry",
        ],
        remappings=[
            ("/imu", "/imu/data"),
            ("/model/mecanum_robot/odometry", "/ground_truth/odom"),
        ],
    )

    js_spawner = Node(
        package="controller_manager",
        executable="spawner",
        arguments=["joint_state_broadcaster", "--controller-manager", "/controller_manager"],
        output="screen",
    )

    effort_spawner = Node(
        package="controller_manager",
        executable="spawner",
        arguments=["wheel_effort_controller", "--controller-manager", "/controller_manager"],
        output="screen",
    )

    load_controllers = RegisterEventHandler(
        OnProcessExit(
            target_action=spawn_entity,
            on_exit=[js_spawner, effort_spawner],
        )
    )

    ekf_node = Node(
        package="robot_localization",
        executable="ekf_node",
        name="ekf_filter_node",
        output="screen",
        parameters=[ekf_yaml],
    )

    wheel_pid = Node(
        package="robot_control",
        executable="wheel_pid_node",
        output="screen",
        parameters=[{"use_sim_time": True, "drive_type": drive_type}],
    )

    nodes = [gazebo, rsp, spawn_entity, bridge, load_controllers, ekf_node, wheel_pid]

    if auto_traj:
        nodes.append(
            Node(
                package="robot_control",
                executable="pid_trajectory_node",
                output="screen",
                parameters=[{"use_sim_time": True, "trajectory": traj_name}],
            )
        )

    return nodes


def generate_launch_description() -> LaunchDescription:
    return LaunchDescription([
        DeclareLaunchArgument("extra_mass_kg", default_value="0.0"),
        DeclareLaunchArgument("surface", default_value="dry", description="dry | one_side | all_slick"),
        DeclareLaunchArgument("drive_type", default_value="mecanum", description="mecanum | diff"),
        DeclareLaunchArgument("gui", default_value="true"),
        DeclareLaunchArgument("auto_traj", default_value="false"),
        DeclareLaunchArgument("trajectory", default_value="figure8"),
        OpaqueFunction(function=_launch_setup),
    ])
