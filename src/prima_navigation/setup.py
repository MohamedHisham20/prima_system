import os
from glob import glob
from setuptools import setup

package_name = "prima_navigation"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        # (os.path.join("share", package_name, "launch"), glob("launch/*.py")),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
        # (os.path.join('share', package_name, 'map'), glob('map/*')),
    ],

    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="PRIMA Team",
    maintainer_email="prima-team@example.com",
    description="Nav2 navigation stack and goal setter for the PRIMA system.",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "startup_goal_setter = prima_navigation.startup_goal_setter:main",
            # "odom_integrator = prima_navigation.odom_integrator:main",
            "bionic_projection = prima_navigation.bionicProjection:main",
        ],
    },
)
