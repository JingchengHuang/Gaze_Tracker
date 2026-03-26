from setuptools import find_packages, setup

package_name = 'gaze_tracker'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='hjc',
    maintainer_email='hjc@todo.todo',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'camera_node = gaze_tracker.camera_node:main',
            'mediapipe_node = gaze_tracker.mediapipe_node:main',
            'gaze_decision_node = gaze_tracker.gaze_decision_node:main',
            'servo_driver_node = gaze_tracker.servo_driver_node:main',
        ],
    },
)
