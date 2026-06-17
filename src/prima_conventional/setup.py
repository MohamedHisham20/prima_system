from glob import glob
import os
from setuptools import setup, find_packages

package_name = "prima_conventional"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="PRIMA Team",
    maintainer_email="prima-team@example.com",
    description="Conventional edge-detection phosphene pipeline (no YOLO/translator).",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "edge_pipeline_node = prima_conventional.edge_pipeline_node:main",
        ],
    },
)
