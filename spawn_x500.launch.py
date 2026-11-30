import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, DeclareLaunchArgument, AppendEnvironmentVariable, SetEnvironmentVariable, ExecuteProcess
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration

from launch_ros.actions import Node
import xacro

def generate_launch_description():

    # ── Local path resolution (no ROS2 package needed) ──
    project_dir = os.path.dirname(os.path.abspath(__file__))
    xacro_file = os.path.join(project_dir, 'description', 'x500_drone.urdf.xacro')
    robot_description_raw = xacro.process_file(xacro_file).toxml()

    # Fix package:// URIs → absolute file:// paths so Gazebo can find meshes
    # without needing the imav_indoor_2026 ROS2 package installed
    robot_description_raw = robot_description_raw.replace(
        'package://imav_indoor_2026/description/',
        f'file://{project_dir}/description/'
    )

    # ── Gazebo resource paths ──
    # imav/ folder  → world assets  (model://materials/..., model://models/...)
    # description/  → drone meshes  (model://x500_base/...)
    imav_dir = os.path.join(project_dir, 'imav')
    description_dir = os.path.join(project_dir, 'description')

    set_resource_path = AppendEnvironmentVariable(
        name='GZ_SIM_RESOURCE_PATH',
        value=f"{imav_dir}:{description_dir}"
    )

    set_env = SetEnvironmentVariable('GZ_SIM_RENDER_ENGINE', 'ogre')
    
    set_plugin_path = AppendEnvironmentVariable(
        name='GZ_SIM_SYSTEM_PLUGIN_PATH',
        value=os.path.join(
            os.path.expanduser('~'),
            'PX4-Autopilot', 'build', 'px4_sitl_default',
            'src', 'modules', 'simulation', 'gz_plugins'
        )
    )

    node_robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        output='screen',
        parameters=[{'robot_description': robot_description_raw, 'use_sim_time': True}]
    )

    default_world = os.path.join(project_dir, 'imav', 'imav2026_scaled.sdf')

    world = LaunchConfiguration('world')

    world_arg = DeclareLaunchArgument(
        'world',
        default_value=default_world,
        description='Full path to the world model file to load'
    )

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([os.path.join(
            get_package_share_directory('ros_gz_sim'), 'launch', 'gz_sim.launch.py')]),
            # HEADLESS=1 → server only (sensors still render offscreen)
            launch_arguments={'gz_args': ['-r -s --headless-rendering -v2 ' if os.environ.get('HEADLESS') else '-r -v4 ', world], 'on_exit_shutdown': 'true'}.items()
        )

    spawn_entity = Node(package='ros_gz_sim', executable='create', 
                        arguments=['-name', 'x500_drone', 
                                   '-topic', 'robot_description',
                                   '-x', '-4.4',
                                   '-y', '-14.3',
                                   '-z', '0.5'], 
                        output='screen')
    
    LIDAR_GZ_TOPIC = ('/world/imav2026_scaled/model/x500_drone/link/'
                      'lidar_sensor_link/sensor/lidar/scan')
    FLOW_GZ_TOPIC = ('/world/imav2026_scaled/model/x500_drone/link/'
                     'flow_link/sensor/flow_camera/image')

    bridge_node = Node(package='ros_gz_bridge',
                       executable='parameter_bridge',
                       arguments=[
                            '/joint_states@sensor_msgs/msg/JointState[gz.msgs.Model',
                            '/tf@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V',
                            '/camera/rgb/image_raw@sensor_msgs/msg/Image[gz.msgs.Image',
                            '/camera/rgb/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo',
                            '/camera/depth/image_raw@sensor_msgs/msg/Image[gz.msgs.Image',
                            '/camera/depth/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo',
                            '/camera/depth/image_raw/points@sensor_msgs/msg/PointCloud2[gz.msgs.PointCloudPacked',
                            FLOW_GZ_TOPIC + '@sensor_msgs/msg/Image[gz.msgs.Image',
                            '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock',
                            LIDAR_GZ_TOPIC + '@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan',
                       ],
                       remappings=[(LIDAR_GZ_TOPIC, '/lidar/scan'),
                                   (FLOW_GZ_TOPIC, '/flow_camera/image')],
                       output='screen')
    
    px4_dir = os.path.expanduser('~/PX4-Autopilot')

    # GPS-denied estimation (optical flow + downward rangefinder).
    # Set GPS_DENIED=0 in the environment to fly with GPS instead.
    if os.environ.get('GPS_DENIED', '1') == '1':
        px4_params = {
            'EKF2_GPS_CTRL': 0,   # no GNSS fusion
            'EKF2_OF_CTRL': 1,    # fuse optical flow
            'EKF2_RNG_CTRL': 1,   # range aiding (conditional, low alt)
            'EKF2_HGT_REF': 0,    # baro height reference (floor has bars/boxes)
            'COM_ARM_WO_GPS': 1,
        }
    else:
        px4_params = {}
    px4_param_exports = ''.join(f'export PX4_PARAM_{k}={v}; ' for k, v in px4_params.items())

    launch_px4 = ExecuteProcess(
        cmd=[
            'gnome-terminal', '--', 'bash', '-c',
            f'export GZ_IP=127.0.0.1; '  # gnome-terminal doesn't inherit launch env
            f'export PX4_GZ_WORLD=imav2026_scaled; '
            f'export PX4_GZ_STANDALONE=1; '
            f'export PX4_SYS_AUTOSTART=4001; '
            f'export PX4_GZ_MODEL_NAME=x500_drone; '
            f'{px4_param_exports}'
            f'cd {px4_dir} && build/px4_sitl_default/bin/px4; exec bash'
        ],
        output='screen'
    )

    launch_microxrce = ExecuteProcess(
        cmd=['MicroXRCEAgent', 'udp4', '-p', '8888'],
        output='screen'
    )

    teleop_node = Node(
        package='teleop_twist_keyboard',
        executable='teleop_twist_keyboard',
        name='teleop_twist_keyboard',
        output='screen',
        prefix='xterm -e',
        parameters=[{'use_sim_time': True,
                     'cmd_vel_topic': '/cmd_vel',
                     'linear_scale': 1.0,
                     'angular_scale': 1.0,}]
    )


    return LaunchDescription([
        set_resource_path,  
        set_env,
        set_plugin_path,
        node_robot_state_publisher,
        world_arg,
        gazebo,
        spawn_entity,
        bridge_node,
        launch_px4,
        launch_microxrce,
        teleop_node,
    ])