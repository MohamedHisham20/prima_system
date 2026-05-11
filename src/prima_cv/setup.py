import os
from glob import glob
from setuptools import setup

package_name = "prima_cv"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        # Only include the launch/config entries when files actually exist;
        # an empty glob passed to --symlink-install causes a build failure.
        *(
            [(os.path.join("share", package_name, "launch"), glob("launch/*.launch.py"))]
            if glob("launch/*.launch.py") else []
        ),
        *(
            [(os.path.join("share", package_name, "config"), glob("config/*.yaml"))]
            if glob("config/*.yaml") else []
        ),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="PRIMA Team",
    maintainer_email="prima-team@example.com",
    description="YOLOv8 obstacle detection for the PRIMA system.",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            # "yolo_detector = prima_cv.yolo_detector:main",
        ],
    },
)
