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

---

### 🚀 How to Run the PRIMA System

Follow these steps exactly to build the Docker environment, compile the ROS 2 workspace, and launch the navigation stack with RViz.

#### Step 1: Host Machine Preparation (Permissions)
Open a terminal on your Ubuntu laptop. Before doing anything, you need to apply your Docker user permissions and unlock your screen so the container can open the RViz UI.

```bash
# Navigate to the docker folder
cd /media/hisham/Volume/Eng/SBE/gp/ROS/prima_system/docker

# 1. Apply your Docker group permissions to this terminal window
newgrp docker

# 2. Grant Docker permission to open graphical windows (for RViz)
xhost +local:docker
```

#### Step 2: Build and Start the Environment
Tear down any old containers, build the fresh image (with the Luxonis ROS 2 Testing packages), and start it in the background.

```bash
# 1. Clean up any previous broken containers
docker compose down

# 2. Build the ROS 2 image (this uses the cached layers if already built)
docker compose build

# 3. Start the container in the background with USB and Network privileges
docker compose up -d
```

#### Step 3: Enter the Container and Compile
Drop into the isolated ROS 2 environment to compile your team's custom packages.

```bash
# 1. Open an interactive shell inside the container
docker compose exec prima bash

# 2. Compile the workspace (this skips building if files haven't changed)
colcon build --symlink-install

# 3. Source the newly built packages so ROS 2 can find them
source install/setup.bash
```

#### Step 4: Plug in Hardware and Launch
**⚠️ IMPORTANT:** Plug the OAK-D Pro camera into a high-speed blue USB 3.0 port on your laptop *before* running this command. Point the camera at the middle of your room so it can find visual tracking features.

```bash
# Launch the master orchestrator!
ros2 launch prima_bringup system.launch.py
```

### Expected Behavior
1. The terminal will print the PRIMA banner.
2. The OAK-D Pro's red IR lasers will turn on.
3. The Visual SLAM algorithm will lock onto the room (Quality score > 100).
4. After an 8-second delay, the Nav2 behavior servers will activate.
5. RViz2 will pop up on your screen showing the 3D point cloud, the robot's footprint, and the global costmap!

#### Troubleshooting: if RViz2 didn't open, try this command:

```bash
ros2 launch prima_bringup system.launch.py use_rviz:=false
```
and in another terminal on host:
```bash
xhost +local:docker
cd <path_to_prima_system>/docker
docker compose exec prima bash
source install/setup.bash
rviz2 -d <path_to_prima_system>/src/prima_bringup/rviz/prima.rviz
```

---

## Next Steps

- [ ] `cd docker && docker compose build` to verify the Docker image builds
- [ ] `colcon build --symlink-install` inside the container to verify compilation
- [ ] Record a first ROS 2 bag with the OAK-D camera
- [ ] Assign team members to their packages
