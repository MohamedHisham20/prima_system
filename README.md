<p align="center">
  <strong>🔬 PRIMA — Prosthetic Real-time Intelligent Mapping & Assistance</strong>
</p>

<p align="center">
  <em>A wearable visual prosthetic navigation system for the visually impaired</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/ROS%202-Humble-blue" alt="ROS 2 Humble"/>
  <img src="https://img.shields.io/badge/Camera-OAK--D%20Pro-green" alt="OAK-D Pro"/>
  <img src="https://img.shields.io/badge/Platform-Jetson%20Orin%20Nano-orange" alt="Jetson Orin Nano"/>
  <img src="https://img.shields.io/badge/Sprint-14%20days-red" alt="14-day sprint"/>
</p>

---

## 📋 Project Overview

PRIMA is a minimum viable product (MVP) wearable navigation system designed to assist visually impaired users by converting camera-based spatial data into intuitive navigation guidance. The system uses an **OAK-D Pro** stereo camera for real-time SLAM (Simultaneous Localization and Mapping), **Nav2** for path planning, and a **React/VR frontend** connected via rosbridge for user-facing output.

### Architecture

```
┌──────────────────────────────────────────────────────────────────────────┐
│                         PRIMA System                                     │
│                                                                          │
│  ┌──────────────┐   ┌──────────────────┐   ┌────────────────────────┐  │
│  │ OAK-D Pro    │──▶│ prima_perception │──▶│  RTAB-Map SLAM         │  │
│  │ (depthai v3) │   │ • oak_params     │   │  • /map, /odom, /tf    │  │
│  └──────────────┘   │ • depth→laserscan│   └───────────┬────────────┘  │
│                     └──────────────────┘               │               │
│                                                        ▼               │
│  ┌──────────────┐   ┌──────────────────┐   ┌──────────────────────┐   │
│  │ prima_cv     │──▶│ /yolo/detections │   │  prima_navigation    │   │
│  │ (YOLOv8)    │   │ (JSON over ws)   │   │  • Nav2 stack        │   │
│  └──────────────┘   └───────┬──────────┘   │  • /plan (Path)      │   │
│                             │              │  • goal_setter       │   │
│                             ▼              └───────────┬──────────┘   │
│                     ┌──────────────────┐               │              │
│                     │   rosbridge      │◀──────────────┘              │
│                     │   (port 9090)    │                              │
│                     └───────┬──────────┘                              │
│                             │                                         │
└─────────────────────────────┼─────────────────────────────────────────┘
                              ▼
                     ┌──────────────────┐
                     │  React / VR UI   │
                     │  (Web Frontend)  │
                     └──────────────────┘
```

### Workspace Structure

```
prima_system/
├── docker/
│   ├── Dockerfile              # ROS 2 Humble + all dependencies
│   └── docker-compose.yml      # Dev container with live code mount
├── src/
│   ├── prima_bringup/          # Master system.launch.py + RViz config
│   ├── prima_perception/       # OAK-D camera + RTAB-Map SLAM
│   ├── prima_navigation/       # Nav2 config + startup_goal_setter
│   ├── prima_cv/               # [PLACEHOLDER] YOLOv8 detection node
│   └── prima_interfaces/       # [PLACEHOLDER] Custom .msg definitions
└── README.md                   # ← You are here
```

---

## 🏛️ Team Workflow — The Golden Rules

> **These are non-negotiable for the 14-day sprint. Violations waste everyone's time.**

### Rule 1: Never Push Directly to `main`

```
main (protected) ◀── PR only, requires 1 approval
  └── feature/your-name/description ◀── your working branch
```

**Branch naming:** `feature/<name>/<module>-<description>`
Example: `feature/ahmed/perception-imu-fusion`

### Rule 2: Stay in Your Lane

Each team member owns **one package directory**. Do not modify files outside your assigned package without coordination.

| Team Member | Package | Responsibility |
|---|---|---|
| Person 1 | `prima_perception/` | Camera driver, SLAM tuning |
| Person 2 | `prima_navigation/` | Nav2 config, path planning |
| Person 3 | `prima_cv/` | YOLOv8 detection node |
| Person 4 | `prima_bringup/` | System integration, launch orchestration |
| Person 5 | React Frontend | Web/VR UI via rosbridge |

### Rule 3: Use ROS 2 Bags for Offline Development

**You do NOT need the physical camera to develop.** Record a bag once, replay it forever:

```bash
# ── Record (one person, with the camera) ──
ros2 bag record /oak/rgb/image_raw /oak/rgb/camera_info \
                /oak/stereo/image_raw /oak/stereo/camera_info \
                /tf /tf_static /odom /scan \
                -o bags/hallway_walk_01

# ── Replay (anyone, no camera needed) ──
ros2 bag play bags/hallway_walk_01 --clock
```

> **Upload recorded bags to the shared drive.** Everyone should be able to develop without waiting for hardware.

---

## 🤝 The Interface Contract

> **This table defines exactly how the ROS backend communicates with the React/VR frontend via rosbridge (WebSocket on port 9090).**

| Topic | Message Type | Direction | Description | Consumer |
|---|---|---|---|---|
| `/plan` | `nav_msgs/Path` | ROS → Web | Ordered waypoints of the planned free path. The frontend renders this as the **guiding ball/arrow**. | React UI |
| `/yolo/detections` | `std_msgs/String` (JSON) | ROS → Web | JSON array of detected obstacles: `[{"label": "chair", "confidence": 0.92, "bbox": [x1,y1,x2,y2], "depth_m": 2.3}]` | React UI |
| `/tf` | `tf2_msgs/TFMessage` | ROS → Web | Full TF tree. Frontend extracts `map → base_link` for the user's **current position and heading**. | React UI |
| `/map` | `nav_msgs/OccupancyGrid` | ROS → Web | 2D occupancy grid from RTAB-Map for optional minimap display. | React UI |
| `/goal_pose` | `geometry_msgs/PoseStamped` | Web → ROS | User taps the UI to set a new navigation destination. | Nav2 |

### JSON Schema for `/yolo/detections`

```json
{
  "timestamp": 1714900000.123,
  "frame_id": "oak_rgb_camera_optical_frame",
  "detections": [
    {
      "label": "person",
      "confidence": 0.95,
      "bbox": [120, 80, 340, 400],
      "depth_m": 3.2,
      "position_3d": {"x": 1.2, "y": -0.3, "z": 3.2}
    }
  ]
}
```

---

## 🐳 Docker Setup (New Team Member Onboarding)

### Prerequisites (installing docker)


## 🐳 Docker Installation Guide (Ubuntu), if you dont have docker installed

**⚠️ CRITICAL WARNING:** Do NOT install Docker using `sudo snap install docker` or the default Ubuntu `docker.io` package. The Snap version uses strict sandboxing that will block the container from accessing your hard drive files and the USB OAK-D camera. You MUST install the Official Docker Engine using the steps below.

### Step 1: Add Docker's Official GPG Key
Open your terminal and run these commands to securely add the official Docker repository to your computer:

```bash
sudo apt-get update
sudo apt-get install ca-certificates curl
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL [https://download.docker.com/linux/ubuntu/gpg](https://download.docker.com/linux/ubuntu/gpg) -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc

echo \
  "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] [https://download.docker.com/linux/ubuntu](https://download.docker.com/linux/ubuntu) \
  $(. /etc/os-release && echo "$VERSION_CODENAME") stable" | \
  sudo tee /etc/apt/sources.list.d/docker.list > /dev/null
sudo apt-get update
```

### Step 2: Install Docker Engine & Compose
Install the latest official packages:

```bash
sudo apt-get install docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
```

### Step 3: The Linux "Sudo" Fix
By default, Docker requires you to type `sudo` before every command. This will mess up our file permissions when compiling ROS 2. Run this to give your user account native Docker permissions:
- do this in the repo terminal after you clone the repo

```bash
cd docker
sudo usermod -aG docker $USER
```

**To apply this fix immediately, run:**
```bash
newgrp docker
```
*(Note: You may need to completely log out of your computer and log back in, or restart your laptop, for this permission change to become permanent across all terminal windows and VS Code).*

### Step 4: Verify Installation
Test that Docker and Compose v2 are installed correctly without using `sudo`:

```bash
docker compose version
```
*(You should see an output like `Docker Compose version v2.24.x`)*



- Docker Engine 20.10+ and Docker Compose v2
- `git`
- X11 forwarding support (for RViz — Linux native or XQuartz on macOS)

### Step 1: Clone the Repository

```bash
git clone https://github.com/MohamedHisham20/prima_system

cd prima_system
```

### Step 2: Build the Docker Image

```bash
cd docker
docker compose build
```

> ☕ First build takes ~10 minutes (downloads ROS 2 Humble + Nav2 + RTAB-Map + depthai).

### Step 3: Start the Container

```bash
# Allow X11 forwarding (for RViz)
xhost +local:docker

# Start the container
docker compose up -d
```

### Step 4: Drop into the ROS 2 Shell

```bash
docker compose exec prima bash
```

You should see:
```
🟢  PRIMA ROS 2 container ready.  Run: colcon build && source install/setup.bash
```

### Step 5: Build the Workspace

```bash
# Inside the container:
cd /ros2_ws
colcon build --symlink-install
source install/setup.bash
```

> **`--symlink-install`** means Python file changes are instant — no rebuild needed for `.py` edits.

### Stopping & Restarting

```bash
# Stop:
docker compose down

# Restart (no rebuild needed):
docker compose up -d
docker compose exec prima bash
```

---

## 🚀 Build & Launch Instructions

### Full System Launch

```bash
# Inside the container:
cd /ros2_ws
colcon build --symlink-install
source install/setup.bash

# Launch everything (camera + SLAM + Nav2 + RViz)
ros2 launch prima_bringup system.launch.py
```

### Launch Options

```bash
# Without RViz (headless / Jetson deployment)
ros2 launch prima_bringup system.launch.py use_rviz:=false

# With rosbridge for the React frontend
ros2 launch prima_bringup system.launch.py use_rosbridge:=true

# Both
ros2 launch prima_bringup system.launch.py use_rviz:=false use_rosbridge:=true
```

### Launch Individual Subsystems (for debugging)

```bash
# Camera + SLAM only
ros2 launch prima_perception camera_slam.launch.py

# Navigation only (requires perception to be running)
ros2 launch prima_navigation navigation.launch.py
```

### Rebuild After Changes

```bash
# Python changes with --symlink-install: NO rebuild needed, just restart the launch.
# YAML/launch file changes: rebuild required:
colcon build --symlink-install --packages-select prima_navigation
source install/setup.bash
```

---

## 📦 Package Reference

### `prima_bringup`
- **`system.launch.py`** — Master orchestrator. Launches perception → navigation → RViz → rosbridge.
- **`prima.rviz`** — Pre-configured RViz layout showing map, costmaps, path, camera feed, and TF tree.

### `prima_perception`
- **`camera_slam.launch.py`** — Boots OAK-D Pro driver, RTAB-Map odometry, RTAB-Map SLAM, and depth-to-laserscan.
- **`oak_params.yaml`** — Camera hardware config (IR projector, FPS, depth alignment, IMU).

### `prima_navigation`
- **`navigation.launch.py`** — Launches Nav2 stack and the delayed goal setter.
- **`nav2_params.yaml`** — Nav2 config tuned for handheld walking (1.2 m/s, 0.5 m goal tolerance, allow_unknown=true).
- **`startup_goal_setter.py`** — One-shot node that pins a 10 m forward goal once SLAM initialises.

### `prima_cv` *(placeholder)*
- Future home of the YOLOv8 detection node.
- Subscribes to `/oak/rgb/image_raw`, publishes JSON detections to `/yolo/detections`.

### `prima_interfaces` *(placeholder)*
- CMake package for custom `.msg` / `.srv` definitions.
- Template `Detection.msg` included as a starting point.

---

## 🔍 Useful Commands

```bash
# Check all active topics
ros2 topic list

# Monitor the TF tree
ros2 run tf2_tools view_frames

# Echo the navigation plan
ros2 topic echo /plan

# Check if Nav2 is running
ros2 lifecycle list /bt_navigator

# Record a bag for offline dev
ros2 bag record -a -o bags/session_$(date +%Y%m%d_%H%M%S)
```

---

## 📅 Sprint Timeline (14 Days)

| Day | Milestone |
|---|---|
| 1–2 | ✅ Workspace setup, Docker, team onboarding |
| 3–5 | Camera + SLAM stable, record first bags |
| 6–8 | Nav2 path planning verified, YOLOv8 prototype |
| 9–11 | React frontend connected via rosbridge |
| 12–13 | Integration testing, Jetson deployment |
| 14 | Demo day |

---

<p align="center"><em>Built with ❤️ by the PRIMA team — SBE Graduation Project 2026</em></p>
