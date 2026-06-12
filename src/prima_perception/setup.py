import os
from glob import glob
from setuptools import setup

package_name = "prima_perception"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="PRIMA Team",
    maintainer_email="prima-team@example.com",
    description="OAK-D Pro camera and RTAB-Map SLAM for the PRIMA system.",
    license="Apache-2.0",
    entry_points={
        "console_scripts": ['system_health_logger = prima_perception.system_health_logger:main',],
    },
)
