import os
from glob import glob
from setuptools import setup

package_name = "prima_cv"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name, f"{package_name}.tracking"],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
        (os.path.join("share", package_name, "models"), glob("models/*.pt")),
        (os.path.join("share", package_name, "models"), glob("models/*.engine")),
        (os.path.join("share", package_name, "models"), glob("models/*.onnx")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="PRIMA Team",
    maintainer_email="prima-team@example.com",
    description="YOLOv8 obstacle detection for the PRIMA system.",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "yolo_detector = prima_cv.yolo_detector_node:main",
            "oak_yolo_detector = prima_cv.oak_yolo_detector_node:main",
        ],
    },
)
