"""Launch Gazebo Classic + robot + EKF + Wheel PID for data collection."""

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
    gui = LaunchConfiguration("gui").perform(context).lower()
    auto_traj = LaunchConfiguration("auto_traj").perform(context).lower() == "true"
    traj_name = LaunchConfiguration("trajectory").perform(context)

    desc_pkg = get_package_share_directory("robot_description")
    gz_pkg = get_package_share_directory("robot_gazebo")
    gazebo_ros_pkg = get_package_share_directory("gazebo_ros")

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

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(gazebo_ros_pkg, "launch", "gazebo.launch.py")
        ),
        launch_arguments={
            "world": world_file,
            "gui": gui,
            "pause": "false",
        }.items(),
    )

    rsp = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        output="screen",
        parameters=[{"robot_description": robot_desc, "use_sim_time": True}],
    )

    spawn_entity = Node(
        package="gazebo_ros",
        executable="spawn_entity.py",
        output="screen",
        arguments=[
            "-topic", "robot_description",
            "-entity", "mecanum_robot",
            "-x", "0.0",
            "-y", "0.0",
            "-z", "0.02",
        ],
    )

    js_spawner = Node(
        package="controller_manager",
        executable="spawner",
        arguments=[
            "joint_state_broadcaster",
            "--controller-manager", "/controller_manager",
            "--controller-manager-timeout", "60.0",
        ],
        output="screen",
    )

    effort_spawner = Node(
        package="controller_manager",
        executable="spawner",
        arguments=[
            "wheel_effort_controller",
            "--controller-manager", "/controller_manager",
            "--controller-manager-timeout", "60.0",
        ],
        output="screen",
    )

    # Load controllers sequentially: the effort controller depends on the
    # controller manager and hardware interfaces being ready after the robot
    # has been inserted into Gazebo.
    load_effort_controller = RegisterEventHandler(
        OnProcessExit(
            target_action=js_spawner,
            on_exit=[effort_spawner],
        )
    )

    load_controllers = RegisterEventHandler(
        OnProcessExit(
            target_action=spawn_entity,
            on_exit=[js_spawner],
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

    nodes = [
        gazebo, rsp, spawn_entity, load_controllers,
        load_effort_controller, ekf_node, wheel_pid,
    ]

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
