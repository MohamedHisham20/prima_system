import os
from glob import glob
from setuptools import setup

package_name = "prima_deeplab"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join('share', package_name, 'launch'), glob(os.path.join('launch', '*launch.[pxy][yma]*'))),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="PRIMA Team",
    maintainer_email="prima-team@example.com",
    description=(
        "DeepLab V3 freepath detection node — hot-swap fallback for prima_system "
        "when SLAM/nvblox are disabled."
    ),
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            # Standalone node: subscribes to RGB camera, publishes freepath centerline
            "deeplab_node = prima_deeplab.deeplab_node:main",
        ],
    },
)
