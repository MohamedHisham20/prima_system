# PRIMA — DeepLab Fallback Mode Runbook

## Overview

The PRIMA system supports two **freepath detection modes** that can be hot-swapped at runtime without restarting the main system.

| Mode | Source | When |
|---|---|---|
| **Primary** (default) | `/bionic_frame` from Nav2 / BionicProjectionNode | SLAM + nvblox running |
| **Fallback** | `/deeplab/freepath_centerline` from DeepLab V3 | SLAM + nvblox killed, DeepLab started |

`pipeline_node` always subscribes to **both** topics. It automatically uses whichever is active — no restart ever needed.

---

## Architecture

```
system.launch.py (always running)
│
├── OAK-D camera driver          (/oak/rgb/image_raw, /oak/stereo/image_raw, ...)
├── cuVSLAM (visual_slam_node)   (odometry + SLAM)
├── nvblox (nvblox_node)         (3D ESDF mapping)
├── Nav2 + BionicProjectionNode  (/bionic_frame  ← Int32 horizontal pixel)
├── YOLO detector                (/yolo/detections ← JSON String)
└── pipeline_node (phosphene)    (subscribes to both /bionic_frame AND
                                  /deeplab/freepath_centerline)

Freepath ball priority inside pipeline_node:
  1. DeepLab centerline   ← wins when prima_deeplab_node is publishing
  2. /bionic_frame pixel  ← used in primary/SLAM mode (default)
```

---

## Step 0 — Build (run once after code changes)

```bash
cd /home/talalemara/Documents/GitHub/prima_system

colcon build \
    --packages-select prima_deeplab prima_translator prima_bringup \
    --symlink-install

source install/setup.bash
```

---

## Primary Mode (default — SLAM + nvblox)

**Terminal A:**

```bash
ros2 launch prima_bringup system.launch.py
```

### Startup sequence

| Time | What starts |
|---|---|
| t = 0 s | OAK-D camera driver |
| t = 5 s | cuVSLAM (visual_slam_node) loaded into camera container |
| t = 8 s | Nav2 + BionicProjectionNode |
| t = 10 s | YOLO detector |
| t = 15 s | nvblox |
| t = 25 s | pipeline_node (phosphene) + percept_streamer |

In this mode `pipeline_node` uses `/bionic_frame` as the freepath ball source.  
`/deeplab/freepath_centerline` is subscribed but silent — zero overhead.

---

## Fallback Mode — activate DeepLab (while Terminal A is running)

**Terminal B:**

```bash
ros2 launch prima_bringup fallback.launch.py \
    model_path:=/ros2_ws/src/prima_deeplab/final_deeplabv3_footpath.pth

```

### What happens

| Step | Action |
|---|---|
| Immediately | `pkill -f visual_slam_node` — kills cuVSLAM, frees GPU |
| Immediately | `pkill -f nvblox_node` — kills nvblox, frees GPU |
| After 2 s | `prima_deeplab_node` starts, subscribes to `/oak/rgb/image_raw` |
| Automatic | `pipeline_node` detects topic is live, switches to DeepLab centerline |

Camera driver, YOLO, Nav2, and pipeline_node **all stay running** from Terminal A.

### Optional arguments

```bash
ros2 launch prima_bringup fallback.launch.py \
    model_path:=/path/to/model.pth \   # REQUIRED — path to .pth weights file
    rgb_topic:=/oak/rgb/image_raw \    # default, OAK-D colour topic
    input_size:=256 \                  # DeepLab inference resize (H×W)
    rate_hz:=10.0                      # max inference rate (Hz)
```

---

## Revert to Primary Mode

```bash
# Ctrl+C in Terminal B
```

`pipeline_node` automatically falls back to `/bionic_frame` as soon as  
`/deeplab/freepath_centerline` goes silent (cache empties on next YOLO trigger).

To bring SLAM and nvblox back, restart system.launch.py or launch them individually.

---

## Verify Which Source Is Active

```bash
# Check pipeline performance log (look for [Freepath] lines):
ros2 topic echo /prima/pipeline_log

# Check if DeepLab is publishing:
ros2 topic hz /deeplab/freepath_centerline
# → ~10 Hz  : fallback mode active
# → no output: primary mode (bionic_frame in use)

# Peek at a centerline message:
ros2 topic echo /deeplab/freepath_centerline --once
```

Expected fallback-mode log output from `pipeline_node`:

```
[Freepath] source=DeepLab  centerline_pts=312
```

Expected primary-mode log output:

```
[Freepath] source=bionic_frame  x=320
```

---

## DeepLab Node — Topic Reference

| Direction | Topic | Type | Description |
|---|---|---|---|
| Subscribes | `/oak/rgb/image_raw` (configurable) | `sensor_msgs/Image` (bgr8) | OAK-D colour frame |
| Publishes | `/deeplab/freepath_centerline` | `std_msgs/String` (JSON) | Freepath centerline |

### JSON schema (`/deeplab/freepath_centerline`)

```json
{
  "centerline":   [[x, y], [x, y], ...],
  "image_width":  640,
  "image_height": 400
}
```

`centerline` is a list of `[x, y]` pixel coordinates in source image space,  
ordered from top to bottom of the detected walkable path.

---

## Package Structure

```
prima_system/src/
│
├── prima_deeplab/                       ← NEW package
│   ├── prima_deeplab/
│   │   ├── __init__.py
│   │   └── deeplab_node.py              ← ROS 2 node (FreepathDetector logic)
│   ├── resource/prima_deeplab
│   ├── package.xml
│   ├── setup.py
│   └── setup.cfg
│
├── prima_bringup/
│   └── launch/
│       ├── system.launch.py             ← unchanged (primary bringup)
│       └── fallback.launch.py           ← NEW (hot-swap to DeepLab)
│
└── prima_translator/
    └── prima_translator/
        └── pipeline_node.py             ← modified (dual freepath source)
```

---

## Troubleshooting

| Problem | Check |
|---|---|
| `deeplab_node` exits immediately | `model_path` parameter not provided or file missing |
| DeepLab publishes empty centerlines | No free path visible in frame, or model loaded on CPU (no CUDA) |
| `pipeline_node` not switching | Check `ros2 topic hz /deeplab/freepath_centerline` — must be >0 |
| SLAM killed but nvblox still running | Run `pkill -f nvblox_node` manually |
| GPU OOM after fallback launch | Wait 3–5 s for SLAM/nvblox processes to fully exit before DeepLab loads |
