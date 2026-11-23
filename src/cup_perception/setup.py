from setuptools import find_packages, setup

package_name = 'cup_perception'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Pranav Amarnath',
    maintainer_email='pranavamarnath@berkeley.edu',
    description='Cup detection from the RealSense point cloud',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'perception = cup_perception.perception_node:main',
            'fake_cups = cup_perception.fake_cups:main',
        ],
    },
)
