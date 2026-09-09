from setuptools import find_packages, setup
from glob import glob
import os

package_name = 'g1pilot'

def expand(patterns):
    files = []
    for p in patterns:
        files.extend(glob(p, recursive=True))
    return files

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', [f'resource/{package_name}']),
        (f'share/{package_name}', ['package.xml']),

        # Launch Files
        (f'share/{package_name}/launch', [
            'launch/navigation_demo.launch.py',
            'launch/navigation_walk.launch.py',
            'launch/navigation_mapping.launch.py',
            'launch/navigation_hardware.launch.py',
            'launch/navigation_sonic.launch.py',
            'launch/navigation_sonic_sim.launch.py',
            'launch/navigation_fastlio.launch.py',
            'launch/fastlio_g1pilot.launch.py',
            'launch/fastlio_mapping_g1.launch.py',
        ]),

        # URDF / XML
        (f'share/{package_name}/description_files/urdf',
         ['description_files/urdf/g1_29dof.urdf']),

        # Meshes
        (f'share/{package_name}/description_files/meshes',
         expand([
            'description_files/meshes/**/*.STL',
         ])),

        # Configuration Files
        (f'share/{package_name}/config', [
            'config/slam_toolbox.yaml',
            'config/slam_toolbox_hardware.yaml',
            'config/cartographer_g1.lua',
        ]),

        # RViz
        (f'share/{package_name}/rviz',
         glob('config/*.rviz')),

    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='G1 Navigation Team',
    maintainer_email='shuobao214@users.noreply.github.com',
    description='ROS 2 and SONIC navigation runtime for Unitree G1',
    license='BSD-3-Clause',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            # Navigation Nodes
            'dijkstra_planner = g1pilot.navigation.dijkstra_planner:main',
            'nav2point = g1pilot.navigation.nav2point:main',
            'create_map = g1pilot.navigation.create_map:main',
            'navigation_sim = g1pilot.navigation.navigation_sim:main',
            'g1_hardware_bridge = g1pilot.navigation.g1_hardware_bridge:main',
            'g1_sensor_bridge = g1pilot.navigation.g1_sensor_bridge:main',
            'pointcloud_to_occupancy = g1pilot.navigation.pointcloud_to_occupancy:main',
            'sonic_sim_odometry = g1pilot.navigation.sonic_sim_odometry:main',
            'sim_sensor_bridge = g1pilot.navigation.sim_sensor_bridge:main',
            'operator_console = g1pilot.operator_console:main',
        ],
    },
)
