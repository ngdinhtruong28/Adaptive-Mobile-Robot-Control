from glob import glob
from setuptools import find_packages, setup

package_name = "robot_ai"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/config", glob("config/*.yaml")),
        (f"share/{package_name}/weights", glob("weights/*.pt") + glob("weights/*.json")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="ME6615 Team",
    maintainer_email="team@example.com",
    description="Residual dynamics MLP and slip detector inference nodes.",
    license="MIT",
    entry_points={
        "console_scripts": [
            "slip_detector_node = robot_ai.slip_detector_node:main",
            "residual_node = robot_ai.residual_predictor:main",
        ],
    },
)
