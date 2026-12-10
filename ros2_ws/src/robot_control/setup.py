from glob import glob
from setuptools import find_packages, setup

package_name = "robot_control"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/config", glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="ME6615 Team",
    maintainer_email="team@example.com",
    description="Wheel PID, trajectory PID baseline, and OSQP MPC nodes.",
    license="MIT",
    entry_points={
        "console_scripts": [
            "wheel_pid_node = robot_control.wheel_pid_node:main",
            "pid_trajectory_node = robot_control.pid_trajectory_node:main",
        ],
    },
)
