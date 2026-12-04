"""Camera, perception, MoveIt + RViz and the stacking task (like Lab 5's bringup).

After `ros2 run ur7e_utils enable_comms` and `ros2 run ur7e_utils tuck`:
    ros2 launch cup_manipulation bringup.launch.py phase:=one_upright
    ros2 launch cup_manipulation bringup.launch.py phase:=plan_only table_z:=-0.158
    ros2 launch cup_manipulation bringup.launch.py task:=false      # perception + MoveIt only
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _nodes(context):
    params = os.path.join(get_package_share_directory('cup_manipulation'), 'config', 'params.yaml')
    overrides = {'phase': LaunchConfiguration('phase').perform(context)}
    tz = LaunchConfiguration('table_z').perform(context)
    if tz:
        overrides['table_z'] = float(tz)
    if LaunchConfiguration('dry_run').perform(context).lower() == 'true':
        overrides['dry_run'] = True
    ctrl = LaunchConfiguration('trajectory_controller').perform(context)
    if ctrl:
        overrides['trajectory_controller'] = ctrl
    dump = LaunchConfiguration('dump_dir').perform(context)
    if dump:
        overrides['dump_dir'] = dump
    p = [params, overrides]

    actions = [
        Node(package='cup_manipulation', executable='camera_tf', name='camera_tf',
             parameters=p, output='screen'),
        Node(package='cup_perception', executable='perception', name='cup_perception',
             parameters=p, output='screen'),
    ]
    if LaunchConfiguration('task').perform(context).lower() == 'true':
        actions.append(Node(package='cup_manipulation', executable='stack_task',
                            name='stack_task', parameters=p, output='screen'))
    return actions


def generate_launch_description():
    realsense = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('realsense2_camera'), 'launch', 'rs_launch.py')),
        # publish_tf false: camera_tf already parents camera_depth_optical_frame to wrist_3_link.
        # With the driver's own camera_link chain on, that frame has two parents and whichever
        # static transform arrives last wins (random "No TF ... -> base_link").
        launch_arguments={'pointcloud.enable': 'true',
                          'publish_tf': 'false',
                          'rgb_camera.color_profile': '1920x1080x30',
                          'depth_module.depth_profile': '848x480x30',
                          'depth_module.visual_preset': '3'}.items(),
        condition=IfCondition(LaunchConfiguration('realsense')),
    )
    moveit = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('ur_moveit_config'), 'launch', 'ur_moveit.launch.py')),
        launch_arguments={'ur_type': 'ur7e',
                          'launch_rviz': LaunchConfiguration('rviz')}.items(),
        condition=IfCondition(LaunchConfiguration('moveit')),
    )
    return LaunchDescription([
        DeclareLaunchArgument('phase', default_value='plan_only',
                              description='one_upright | all_upright | plan_only | '
                                          'one_toppled | all_cups (or 1-5)'),
        DeclareLaunchArgument('table_z', default_value='', description='TABLE_Z override'),
        DeclareLaunchArgument('dry_run', default_value='false'),
        DeclareLaunchArgument('task', default_value='true', description='start stack_task'),
        DeclareLaunchArgument('realsense', default_value='true'),
        DeclareLaunchArgument('moveit', default_value='true'),
        DeclareLaunchArgument('rviz', default_value='true'),
        DeclareLaunchArgument('dump_dir', default_value=''),
        DeclareLaunchArgument('trajectory_controller', default_value='',
                              description='joint_trajectory_controller for fake hardware'),
        realsense,
        moveit,
        OpaqueFunction(function=_nodes),
    ])
