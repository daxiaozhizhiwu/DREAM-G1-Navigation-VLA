from glob import glob
import os
from setuptools import find_packages, setup

package_name = 'g1_hybrid_localization'

setup(
    name=package_name,
    version='1.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
        ('share/' + package_name + '/rviz', glob('rviz/*.rviz')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='G1 navigation team',
    maintainer_email='g1-navigation@example.com',
    description='Standalone G1 FAST-LIO plus static 2-D hybrid localization.',
    license='BSD-3-Clause',
    tests_require=['pytest'],
    entry_points={'console_scripts': [
        'hybrid_2d_localizer = g1_hybrid_localization.hybrid_localizer:main',
        'g1_sensor_bridge = g1_hybrid_localization.g1_sensor_bridge:main',
    ]},
)
