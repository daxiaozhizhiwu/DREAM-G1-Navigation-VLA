from glob import glob
import os

from setuptools import find_packages, setup


package_name = 'g1_external_navigation'


setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        (
            'share/ament_index/resource_index/packages',
            [os.path.join('resource', package_name)],
        ),
        (os.path.join('share', package_name), ['package.xml']),
        (
            os.path.join('share', package_name, 'launch'),
            glob(os.path.join('launch', '*.launch.py')),
        ),
        (
            os.path.join('share', package_name, 'config'),
            glob(os.path.join('config', '*.yaml')),
        ),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='G1 navigation team',
    maintainer_email='g1-navigation@example.com',
    description=(
        'Independent validated map/localization/goal inputs for the existing '
        'G1Pilot operator console and SONIC motion stack.'
    ),
    license='BSD-3-Clause',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'map_localization_gateway = '
            'g1_external_navigation.gateway:main',
            # Compatibility name retained for the first development build.
            'external_navigation_gateway = '
            'g1_external_navigation.gateway:main',
            'perception_navigation_gateway = '
            'g1_external_navigation.perception_gateway:main',
        ],
    },
)
