import os
from glob import glob
from setuptools import setup, find_packages

package_name = "prima_translator"

setup(
    name=package_name,
    version="0.1.0",
    # find_packages() discovers prima_translator AND prima_translator.Translator
    # (requires __init__.py in each directory – see Translator/__init__.py)
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
        (os.path.join("share", package_name, "config"),  glob("config/*.yaml")),
        # Bundle JSON assets that the Translator modules load at runtime
        (
            os.path.join("share", package_name, "Translator"),
            glob("prima_translator/Translator/*.json"),
        ),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="PRIMA Team",
    maintainer_email="prima-team@example.com",
    description="Translate Nav2 path and YOLO detections into phosphene percepts.",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            # Legacy translator node
            "translator_node  = prima_translator.translator_node:main",
            # Full phosphene pipeline (Layer 4 + 5 + pulse2percept)
            # Subscribes to /yolo/detections (JSON String from prima_cv),
            # /plan (nav_msgs/Path from Nav2), /oak/stereo/image_raw (depth).
            "pipeline_node    = prima_translator.pipeline_node:main",
            # Dummy data generator for pipeline testing (no hardware required)
            "dummy_pipeline_publisher = prima_translator.dummy_pipeline_publisher:main",
            # Percept → ROS web stream bridge (mono8 → CompressedImage/jpeg)
            "percept_streamer_node = prima_translator.percept_streamer_node:main",
        ],
    },
)
