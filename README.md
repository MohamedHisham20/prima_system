<div align="center">

# PRIMA: End-to-End Wearable Smart Navigation & Priority-Based Scene Translation for Bionic Vision Prosthetics

[![Journal](https://img.shields.io/badge/Journal-Image%20and%20Vision%20Computing%20(VP--NAV)-007398)](https://www.sciencedirect.com/special-issue/335697/visual-perception-enabling-autonomous-navigation-vp-nav)
[![ROS 2](https://img.shields.io/badge/ROS%202-Humble-22314E?logo=ros&logoColor=white)](https://docs.ros.org/en/humble/)
[![Platform](https://img.shields.io/badge/Edge%20Platform-Jetson%20Orin%20Nano%208GB-76B900?logo=nvidia&logoColor=white)](https://www.nvidia.com/)
[![Camera](https://img.shields.io/badge/RGB--D-Luxonis%20OAK--D%20Pro-1E88E5)](https://shop.luxonis.com/products/oak-d-pro)
[![Phosphene Sim](https://img.shields.io/badge/Simulator-pulse2percept%20%2B%20PyTorch-EE4C2C)](https://pulse2percept.readthedocs.io/)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)

**Official ROS 2 Implementation accompanying our submission to *Image and Vision Computing* (Special Issue: *Visual Perception enabling Autonomous Navigation — VP-NAV*)**

[Paper Overview](#-overview) • [System Architecture](#-system-architecture) • [Methodology](#-methodology--pipeline-stages) • [Installation](#-hardware--docker-setup) • [Reproducing Experiments](#-reproducing-experiments) • [Citation](#-citation)

</div>

---

## 📋 Overview

Visual prostheses such as the **PRIMA subretinal photovoltaic implant** (378 electrodes, ~7° native visual field) offer partial restoration of sight for individuals with outer retinal degeneration (e.g., retinitis pigmentosa and age-related macular degeneration). However, translating dense, unconstrained real-world environments directly onto low-resolution electrode arrays causes severe visual clutter ("white-out" saturation) and high cognitive load.

Building upon our VR simulation study (*Smart Navigation for Visual Prostheses in Virtual Reality*, evaluated with $N = 12$ participants at 98.9% task success rate in the companion [**Dawn-Pilot / AfterDawn**](https://github.com/TalalEmara/Dawn-Pilot--AfterDawn) platform), **`prima_system`** implements the **sim-to-real transition** onto a real-time, wearable embedded robotic stack running on **ROS 2 Humble** and an **NVIDIA Jetson Orin Nano (8 GB, JetPack 6.2)** with a **Luxonis OAK-D Pro** RGB-D stereo camera.

### Key Capabilities

1. **Real-Time Embedded Perception & Mapping (`prima_perception`):** GPU-accelerated stereo visual SLAM (**NVIDIA Isaac ROS cuVSLAM**) paired with volumetric 3D TSDF/2D ESDF reconstruction (**Isaac ROS nvblox**) and a 30 Hz `depthimage_to_laserscan` safety layer.
2. **Dynamic Obstacle Detection, Depth & Tracking (`prima_cv`):** On-device YOLO inference with metric depth extraction and **DeepSORT** multi-object tracking to estimate obstacle velocity in real time.
3. **Autonomous Pedestrian Path Planning & Bionic Projection (`prima_navigation`):** **Nav2** (`NavFnPlanner` A\* global + `DWB` local planner tuned for human walking speeds) feeding a pinhole **Bionic Projection** node that projects the next safe lookahead waypoint into the implant's 17° operational field of view.
4. **Priority-Based Scene Translation & GPU Phosphene Simulation (`prima_translator`):** Ranks obstacles by proximity, semantic risk, detection confidence, and velocity; abstracts top-$K$ threats into canonical geometric primitives; and simulates the resulting subretinal percept via a differentiable PyTorch `ScoreboardModel` (`pulse2percept`) streamed to a head-mounted VR viewer.
5. **Comparative & Fallback Modes (`prima_conventional`, `prima_deeplab`):** Includes the conventional Canny edge-detection prosthetic baseline (`prima_conventional`) for controlled ablation/pilot comparison, plus a hot-swappable **DeepLabV3** visual sidewalk-segmentation fallback (`prima_deeplab`).

---

## 👥 Authors & Affiliations

**Department of Systems and Biomedical Engineering, Faculty of Engineering, Cairo University, Giza, Egypt**  
**School of Information Technology, New Giza University, Giza, Egypt**

- **Mohamed H. Abdellatif\***, **Fatma S. Elsharkawy\***, **Nouran H. Qassem\***, **Talal M. Emara**, **Nada K. Kotb**, **Muhammad Rushdi**, and **Reham H. Elnabawy**  
  *(\*Equal contribution)*

---

## 🏗️ System Architecture

The software stack is organized as a modular ROS 2 Humble graph inside an Isaac ROS container, supporting three operational configurations from a unified hardware setup:

```mermaid
flowchart LR
    subgraph Sensing["1. Sensing & GPU SLAM (prima_perception)"]
        OAK["OAK-D Pro<br/>depthai_ros_driver_v3<br/>RGB 20Hz | Stereo+Mono 40Hz"]
        CONV["isaac_ros_image_proc<br/>bgr8 → mono8"]
        VSLAM["Isaac ROS cuVSLAM<br/>odom → base_link<br/>map → odom"]
        NVBLOX["Isaac ROS nvblox<br/>5cm TSDF & 2D ESDF Slice"]
        LSCAN["depthimage_to_laserscan<br/>30Hz /scan"]
        OAK --> CONV --> VSLAM
        OAK --> NVBLOX
        VSLAM --> NVBLOX
        OAK --> LSCAN
    end

    subgraph Nav["2. Planning & Guidance (prima_navigation)"]
        NAV2["Nav2 Stack<br/>NavFn (A*) + DWB<br/>NvbloxCostmapLayer"]
        BIONIC["bionic_projection<br/>17° FOV Pinhole + EMA<br/>/bionic_frame (Int32)"]
        NVBLOX --> NAV2
        LSCAN --> NAV2
        VSLAM --> NAV2
        NAV2 -->|/local_plan| BIONIC
    end

    subgraph CV["3. Semantic Perception (prima_cv)"]
        YOLO["YOLO Detector<br/>(yolo26n / yolov8n)"]
        DSORT["DeepSORT Tracker<br/>3D Speed & Velocity"]
        OAK -->|/oak/rgb + stereo| YOLO
        YOLO --> DSORT
    end

    subgraph Trans["4. Scene Translation & SPV (prima_translator)"]
        SEL["Stage 1: SceneSelector<br/>Proximity + Semantic + Conf + Vel"]
        PAINT["Stage 2: Painter<br/>128×128 Canonical Shapes<br/>+ Freepath Ball"]
        P2P["Stage 3: TorchScoreboardModel<br/>PRIMA 378-Electrode Simulation<br/>(29×29 Phosphene Percept)"]
        STREAM["percept_streamer_node<br/>+ web_video_server + VR Viewer"]
        YOLO -->|/yolo/detections| SEL
        DSORT -->|/deepsort/tracked_objects| SEL
        SEL --> PAINT
        BIONIC -->|/bionic_frame| PAINT
        PAINT -->|/phosphene/canvas| P2P -->|/phosphene/percept| STREAM
    end

    subgraph Alt["Alternative Modes"]
        EDGE["prima_conventional<br/>FoV Crop → Canny → ScoreboardModel"]
        DLAB["prima_deeplab (Hot-Swap Fallback)<br/>DeepLabV3-ResNet50 → /deeplab/freepath_centerline"]
    end

    OAK -.->|Conventional Baseline| EDGE -.->|/phosphene/percept| STREAM
    OAK -.->|Fallback Mode| DLAB -.->|Overrides /bionic_frame| PAINT
```

---

## 🧠 Methodology & Pipeline Stages

### 1. Perception, SLAM & Volumetric Mapping (`prima_perception`)
- **Sensor Acquisition:** [`oak_params.yaml`](src/prima_perception/config/oak_params.yaml) configures the OAK-D Pro via `depthai_ros_driver_v3` with hardware-synchronized left/right monochrome streams (40 Hz), `640×400` `16UC1` stereo depth (40 Hz, left-right consistency check and subpixel disparity enabled), and `400P` RGB (20 Hz), with ROS-clock re-stamping (`i_update_ros_base_time_on_ros_msg: true`) and IR projection disabled for outdoor robustness.
- **Visual SLAM:** [`camera_slam.launch.py`](src/prima_perception/launch/camera_slam.launch.py) loads `ImageFormatConverterNode` (`bgr8 → mono8`) and `VisualSlamNode` into a shared `visual_slam_container` for zero-copy intra-process memory sharing, publishing `odom → base_link`, `map → odom` (with loop closure enabled), and `/visual_slam/tracking/odometry`.
- **3D ESDF Mapping:** [`nvblox_params.yaml`](src/prima_perception/config/nvblox_params.yaml) integrates depth at `10.0 Hz` (`5 cm` voxel resolution, max range `5.0 m`) and extracts a 2D Euclidean Signed Distance Field slice at `esdf_slice_height: 0.2 m` (`4.0 Hz`) to capture low pedestrian hazards while feeding Nav2 costmaps alongside a `30 Hz` `/scan` layer.

### 2. Autonomous Path Planning & Bionic Projection (`prima_navigation`)
- **Human-Tuned Nav2:** [`nav2_params.yaml`](src/prima_navigation/config/nav2_params.yaml) configures `NavFnPlanner` (A\*, `allow_unknown: true`) and `DWBLocalPlanner` for pedestrian walking dynamics (up to `2.0 m/s` forward, `1.5 m/s` lateral, `2.0 rad/s` yaw; progress checker disabled so natural user pauses do not trigger recovery aborts).
- **Directional Goal & Telemetry:** [`startup_goal_setter.py`](src/prima_navigation/prima_navigation/startup_goal_setter.py) submits configurable directional goals (`straight`, `forward_left`, `forward_right`), while [`actual_path_recorder.py`](src/prima_navigation/prima_navigation/actual_path_recorder.py) and [`visualize_historical_path.py`](src/prima_navigation/prima_navigation/visualize_historical_path.py) record and render executed 2D trajectories.
- **Pinhole Bionic Projection:** [`bionic_projection.py`](src/prima_navigation/prima_navigation/bionic_projection.py) selects a `0.5 m` lookahead pose along `/local_plan`, transforms it into the wearer's body frame, projects it onto a `W = 128 px` horizontal axis for a $\text{FOV} = 17^\circ$ operational field ($f = 64 / \tan(8.5^\circ) \approx 428.3\text{ px}$), and applies exponential moving average smoothing ($\alpha = 0.85$) before publishing `/bionic_frame`.

### 3. Dynamic Object Detection & Tracking (`prima_cv`)
- [`yolo_detector_node.py`](src/prima_cv/prima_cv/yolo_detector_node.py) runs YOLO detection (`640×640`, GPU `cuda:0`, optional TensorRT `.engine`), computes per-object metric depth (`depth_m`) from aligned stereo depth, and pairs detections with **DeepSORT** (`deep-sort-realtime`) to publish tracked IDs, 2D pixel velocities, and 3D speeds (`speed_m_s`) on `/deepsort/tracked_objects`.
- An optional direct on-VPU OAK inference node ([`oak_yolo_detector_node.py`](src/prima_cv/prima_cv/oak_yolo_detector_node.py)) is also included.

### 4. Priority-Based Scene Translation & Phosphene Simulation (`prima_translator`)
Implemented in [`pipeline_node.py`](src/prima_translator/prima_translator/pipeline_node.py) and the [`Translator/`](src/prima_translator/prima_translator/Translator/) module:

1. **Priority Scoring ([`scene_selector.py`](src/prima_translator/prima_translator/Translator/scene_selector.py)):**  
   Each detected obstacle $O_i$ within the `0–2 m` proximity horizon ($\text{proximity} = \text{clip}(1 - d_i / 2.0,\, 0,\, 1)$) receives a composite safety priority score:
   $$S(O_i) = \frac{w_{\text{dist}}\cdot I_{\text{depth}}(O_i) + w_{\text{sem}}\cdot \hat{w}_{\text{class}}(O_i) + w_{\text{conf}}\cdot c(O_i) + w_{\text{vel}}\cdot \hat{v}(O_i)}{w_{\text{dist}} + w_{\text{sem}} + w_{\text{conf}} + w_{\text{vel}}}$$
   with default weights in [`selection_params.json`](src/prima_translator/prima_translator/Translator/selection_params.json): $w_{\text{dist}} = 0.55$, $w_{\text{sem}} = 0.25$, $w_{\text{conf}} = 0.10$, $w_{\text{vel}} = 0.10$ ($v_{\max} = 5.0\text{ m/s}$), minimum score threshold $T_{\min} = 0.3$, and capacity bounds $K_{\min} = 1, K_{\max} = 2$ (suppressing visual saturation). Semantic priorities weight hazards such as `person` (`1.0`), `car` (`0.95`), `stairs` (`0.90`), `curb` (`0.85`), `bicycle` (`0.80`), `door` (`0.75`), `doorway` (`0.70`), and `pole` (`0.45`).
2. **Visual Abstraction ([`mapper.py`](src/prima_translator/prima_translator/Translator/mapper.py), [`painter.py`](src/prima_translator/prima_translator/Translator/painter.py)):**  
   Selected objects are mapped to canonical geometric primitives defined in [`canonical_shapes.json`](src/prima_translator/prima_translator/Translator/canonical_shapes.json) (filled ovals, boxes, thin rectangles, wedges, or outlines) on a `128×128` `mono8` canvas (`/phosphene/canvas`) alongside a padded/optionally flashing **free-path guidance ball** driven by `/bionic_frame` (or `/deeplab/freepath_centerline` in fallback mode).
3. **GPU-Accelerated Phosphene Simulation ([`optimized_p2p.py`](src/prima_translator/prima_translator/optimized_p2p.py)):**  
   To meet real-time edge latency budgets, `TorchScoreboardSpatial` / `TorchScoreboardModel` reimplements the `pulse2percept` `ScoreboardModel` spatial Gaussian spread in PyTorch ($\rho = 50\,\mu\text{m}$, visual field $[-3.5^\circ, 3.5^\circ]^2$, $\Delta xy = 0.25^\circ$), bilinearly sampling the `128×128` canvas onto the **378-electrode `PRIMA` implant** ($z = 300\,\mu\text{m}$) to produce the `29×29` `mono8` percept on `/phosphene/percept`.
4. **Wearable VR Headset Streaming:**  
   [`percept_streamer_node.py`](src/prima_translator/prima_translator/percept_streamer_node.py) upscales and JPEG-encodes `/phosphene/percept` to `/phosphene/web_stream/compressed` for `web_video_server` (port `8080`), rendered on a smartphone inside a Cardboard-style headset via [`prima_vr_viewer.html`](src/prima_translator/prima_translator/prima_vr_viewer.html) (monocular right-eye 17° FOV scaling over pure black background).

---

## 📦 Repository Structure

```text
prima_system/
├── docker/
│   ├── Dockerfile.jetson          # ARM64 NVIDIA Isaac ROS Humble + CUDA PyTorch + pulse2percept + TEB
│   ├── Dockerfile.laptop          # x86_64 ROS 2 Humble development container
│   ├── Dockerfile                 # Base ROS 2 Humble image
│   └── docker-compose.yml         # Privileged USB (/dev), host networking, X11 & live src mount
├── src/
│   ├── prima_bringup/             # Master launch (system.launch.py), fallback.launch.py, system_logger, RViz
│   ├── prima_perception/          # OAK-D Pro driver, Isaac ROS cuVSLAM, nvblox ESDF, depthimage_to_laserscan
│   ├── prima_navigation/          # Nav2 config, startup_goal_setter, bionic_projection, trajectory recorder/plotter
│   ├── prima_cv/                  # YOLO obstacle detector, stereo depth fusion, DeepSORT multi-object tracker
│   ├── prima_translator/          # SceneSelector, Painter, TorchScoreboardModel (p2p), MJPEG streamer & VR viewer
│   ├── prima_conventional/        # Conventional Canny edge-detection SPV baseline (edge_pipeline_node)
│   ├── prima_deeplab/             # Hot-swap DeepLabV3-ResNet50 sidewalk segmentation fallback node
│   └── prima_interfaces/          # Custom ROS 2 message definitions (Detection.msg)
├── Makefile                       # Container lifecycle, colcon build, launch, RViz, and diagnostic shortcuts
├── DEEPLAB_FALLBACK.md            # Runbook for runtime hot-swap between SLAM/Nav2 and DeepLab modes
└── README.md
```

---

## ⚙️ Hardware & Docker Setup

### Target Hardware
- **Compute:** NVIDIA Jetson Orin Nano (8 GB, ARM64, JetPack 6.2)
- **Camera:** Luxonis OAK-D Pro (USB 3.0 SuperSpeed)
- **Head-Mounted Display:** Smartphone in Cardboard-style VR headset tethered/connected on the local network running [`prima_vr_viewer.html`](src/prima_translator/prima_translator/prima_vr_viewer.html)

### 1. Prerequisites
- Ubuntu 22.04 (or Jetson JetPack 6.2) with **Official Docker Engine** (`docker-ce`) and **Docker Compose v2** (avoid Snap Docker, which restricts USB passthrough).
- Ensure your user is in the `docker` group (`sudo usermod -aG docker $USER && newgrp docker`).

### 2. Clone & Build the Container

```bash
git clone https://github.com/MohamedHisham20/prima_system.git
cd prima_system

# Build and start the container (uses docker/Dockerfile.jetson by default in docker-compose.yml;
# switch dockerfile to Dockerfile.laptop for x86_64 development)
make build
make up
```

### 3. Build the ROS 2 Workspace

```bash
make shell
# Inside the container (/ros2_ws):
colcon build --symlink-install
source install/setup.bash
```

---

## 🚀 Reproducing Experiments

### Mode A: Full Smart Navigation Pipeline (Proposed System)
Runs staggered startup inside [`system.launch.py`](src/prima_bringup/launch/system.launch.py) to prevent unified-memory OOM on the Jetson Orin Nano (`t=0s` logger + camera/cuVSLAM/nvblox, `t=10s` YOLO + DeepSORT, `t=20s` Nav2 + `bionic_projection` + `startup_goal_setter` + `actual_path_recorder`, `t=50s` `prima_translator`):

```bash
# Inside the container:
ros2 launch prima_bringup system.launch.py
```

### Mode B: Conventional Edge-Detection Baseline
Launches the conventional Canny edge-based prosthetic vision baseline ([`edge_pipeline.launch.py`](src/prima_conventional/launch/edge_pipeline.launch.py)) using the same `pulse2percept` `PRIMA` `ScoreboardModel`:

```bash
ros2 launch prima_conventional edge_pipeline.launch.py
# Optional tuning: fov_degrees:=30.0 canny_thresh1:=170 canny_thresh2:=255 dilation_iterations:=3
```

### Mode C: DeepLab Visual Sidewalk Fallback (Hot-Swap)
If SLAM/nvblox loses tracking or GPU memory needs to be reclaimed outdoors, run [`fallback.launch.py`](src/prima_bringup/launch/fallback.launch.py) in a second terminal while `system.launch.py` is active (see [`DEEPLAB_FALLBACK.md`](DEEPLAB_FALLBACK.md) for details):

```bash
ros2 launch prima_bringup fallback.launch.py model_path:=/path/to/final_deeplabv3_footpath.pth
```

### Viewing the Phosphene Stream in the VR Headset
Start `percept_streamer_node`, `web_video_server`, and an HTTP static server for [`prima_vr_viewer.html`](src/prima_translator/prima_translator/prima_vr_viewer.html):

```bash
# Terminal 1 (container):
ros2 run prima_translator percept_streamer_node --ros-args -p stream.jpeg_quality:=85 -p stream.scale_factor:=4.0

# Terminal 2 (container):
ros2 run web_video_server web_video_server

# Terminal 3 (host or container, inside src/prima_translator/prima_translator/):
python3 -m http.server 8000
```
Open `http://<jetson-ip>:8000/prima_vr_viewer.html` on the headset phone browser, tap to enter the host IP, and switch to VR view.

### Offline / Synthetic Pipeline Testing (No Camera Required)
Use [`dummy_pipeline_publisher.py`](src/prima_translator/prima_translator/dummy_pipeline_publisher.py) to test the translator and phosphene streamer without hardware (see [`STREAMER_TEST_RUNBOOK.md`](src/prima_translator/STREAMER_TEST_RUNBOOK.md)):

```bash
ros2 run prima_translator dummy_pipeline_publisher --ros-args -p rate_hz:=40.0 -p width:=128 -p height:=128
ros2 run prima_translator pipeline_node
```

### Trajectory Evaluation & Visualization
Recorded trajectories from `actual_path_recorder` (saved under `src/prima_navigation/prima_trajectories/`) can be rendered into publication figures offline using [`visualize_historical_path.py`](src/prima_navigation/prima_navigation/visualize_historical_path.py):

```bash
python3 src/prima_navigation/prima_navigation/visualize_historical_path.py path/to/trajectory.json --output trajectory.pdf --dpi 300
```

---

## 📡 Key ROS 2 Topics & Interfaces

| Topic | Type | Publisher | Consumer(s) | Purpose |
|---|---|---|---|---|
| `/oak/rgb/image_raw` | `sensor_msgs/Image` | `depthai_ros_driver_v3` | `prima_cv`, `prima_conventional`, `prima_deeplab` | 20 Hz 400P RGB stream |
| `/oak/stereo/image_raw` | `sensor_msgs/Image` (`16UC1`) | `depthai_ros_driver_v3` | `nvblox_node`, `depthimage_to_laserscan`, `prima_cv` | 40 Hz stereo depth (mm) |
| `/visual_slam/tracking/odometry` | `nav_msgs/Odometry` | `visual_slam_node` (`cuVSLAM`) | `nav2`, `actual_path_recorder` | 20–40 Hz map-frame pose |
| `/nvblox_node/static_map_slice` | `nvblox_msgs/DistanceMapSlice` | `nvblox_node` | `Nav2` costmaps | 2D ESDF slice (`0.2 m` height) |
| `/local_plan` | `nav_msgs/Path` | `nav2_controller` (DWB) | `bionic_projection` | Reactive obstacle-free local path |
| `/bionic_frame` | `std_msgs/Int32` | `bionic_projection` | `pipeline_node` | 17° FOV horizontal guidance pixel (`0..127`, or `-1`) |
| `/yolo/detections` | `std_msgs/String` (JSON) | `yolo_detector` | `pipeline_node` | Bounding boxes, class labels, confidence, `depth_m` |
| `/deepsort/tracked_objects` | `std_msgs/String` (JSON) | `yolo_detector` | `pipeline_node` | Track IDs and 3D obstacle speed (`speed_m_s`) |
| `/deeplab/freepath_centerline` | `std_msgs/String` (JSON) | `prima_deeplab_node` | `pipeline_node` | Fallback sidewalk centerline (`[[x,y], ...]`) |
| `/phosphene/canvas` | `sensor_msgs/Image` (`mono8`) | `pipeline_node` / `edge_pipeline_node` | Debug / RViz2 | `128×128` simplified geometric scene |
| `/phosphene/percept` | `sensor_msgs/Image` (`mono8`) | `pipeline_node` / `edge_pipeline_node` | `percept_streamer_node` | `29×29` simulated PRIMA phosphene output |
| `/phosphene/web_stream/compressed` | `sensor_msgs/CompressedImage` | `percept_streamer_node` | `web_video_server` | JPEG stream for headset VR display |

---

## 📚 Citation

If you find this repository or our research useful in your work, please cite our papers:

```bibtex
@article{abdellatif2026prima_sim2real,
  title   = {From Simulation to Reality: An AI and Autonomous Smart Navigation Wearable System for Bionic Vision Prosthetics -- A Pilot Study},
  author  = {Abdellatif, Mohamed H. and Elsharkawy, Fatma S. and Qassem, Nouran H. and Emara, Talal M. and Kotb, Nada K. and Rushdi, Muhammad and Elnabawy, Reham H.},
  journal = {Image and Vision Computing},
  note    = {Special Issue: Visual Perception enabling Autonomous Navigation (VP-NAV)},
  year    = {2026}
}

@article{abdellatif2026prima_vr,
  title   = {Smart Navigation for Visual Prostheses in Virtual Reality: An End-to-End Framework for Priority-Based Scene Translation and Path Guidance},
  author  = {Abdellatif, Mohamed H. and Elsharkawy, Fatma S. and Qassem, Nouran H. and Emara, Talal M. and Kotb, Nada K. and Rushdi, Muhammad and Elnabawy, Reham H.},
  year    = {2026}
}
```

---

## 🙏 Acknowledgments & Funding

This work was supported by the **Information Technology Industry Development Agency (ITIDA)**, the **Academy of Scientific Research & Technology (ASRT)** in Egypt, and **Misr El Kheir**.  
We thank **Dialogue in the Dark – Egypt**, **Dr. M. Hassib** (fortiss Research Institute, Munich), **Dr. J. Granley** (UC Santa Barbara), **Prof. A. Rehan** (Cairo University), and all study volunteers.

---

## 📄 License

This project is released under the **Apache License 2.0** (matching all ROS 2 package manifests under `src/*/package.xml`).
