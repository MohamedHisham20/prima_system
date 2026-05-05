# PRIMA Workspace Migration — Summary

## What Was Done

Migrated the monolithic `initial_test/` package into a professional, modular ROS 2 workspace at `prima_system/`.

## Final Structure

```
prima_system/
├── docker/
│   ├── Dockerfile                  # ROS 2 Humble + Nav2 + RTAB-Map + depthai + rosbridge
│   └── docker-compose.yml          # Dev container: live src mount, USB, X11
├── src/
│   ├── prima_bringup/              # Master launch + RViz config
│   │   ├── launch/system.launch.py
│   │   ├── rviz/prima.rviz
│   │   ├── package.xml, setup.py, setup.cfg
│   │   └── prima_bringup/__init__.py
│   ├── prima_perception/           # Camera + SLAM
│   │   ├── launch/camera_slam.launch.py
│   │   ├── config/oak_params.yaml
│   │   ├── package.xml, setup.py, setup.cfg
│   │   └── prima_perception/__init__.py
│   ├── prima_navigation/           # Nav2 + goal setter
│   │   ├── launch/navigation.launch.py
│   │   ├── config/nav2_params.yaml
│   │   ├── prima_navigation/startup_goal_setter.py
│   │   ├── package.xml, setup.py, setup.cfg
│   │   └── prima_navigation/__init__.py
│   ├── prima_cv/                   # [PLACEHOLDER] YOLOv8
│   │   ├── package.xml, setup.py, setup.cfg
│   │   └── prima_cv/__init__.py    # TODO instructions included
│   └── prima_interfaces/           # [PLACEHOLDER] Custom msgs
│       ├── CMakeLists.txt          # rosidl template ready
│       ├── package.xml
│       └── msg/Detection.msg       # Template message definition
└── README.md                       # Full team documentation
```

## File Migration Map

| Original File | New Location |
|---|---|
| `startup_goal_setter.py` | `src/prima_navigation/prima_navigation/startup_goal_setter.py` |
| `test_navigation.launch.py` | Split into `camera_slam.launch.py` + `navigation.launch.py` + `system.launch.py` |
| `nav2_params.yaml` | `src/prima_navigation/config/nav2_params.yaml` |
| `oak_params.yaml` | `src/prima_perception/config/oak_params.yaml` |
| `nav_test.rviz` | `src/prima_bringup/rviz/prima.rviz` |

## Key Design Decisions

1. **Split the monolithic launch file** into 3 levels: `camera_slam.launch.py` → `navigation.launch.py` → `system.launch.py`. This allows independent debugging of each subsystem.

2. **`prima_interfaces` uses CMake** (not Python) because `rosidl_generate_interfaces` requires `ament_cmake`. The message template is commented out and ready to uncomment.

3. **Entry points updated**: `startup_goal_setter` is now registered under `prima_navigation` (was `nav_test`).

4. **Docker uses `--symlink-install` workflow** — Python file changes don't require a rebuild, only a launch restart.

5. **Rosbridge is optional** — controlled via `use_rosbridge:=true` launch argument, off by default.

## Next Steps

- [ ] `cd docker && docker compose build` to verify the Docker image builds
- [ ] `colcon build --symlink-install` inside the container to verify compilation
- [ ] Record a first ROS 2 bag with the OAK-D camera
- [ ] Assign team members to their packages
