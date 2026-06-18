# PRIMA Streamer Test — Terminal Session Summary

## Architecture

```
Terminal 1 (Docker setup)
Terminal 2 (dummy_pipeline_publisher)
Terminal 3 (pipeline_node)
Terminal 4 (percept_streamer_node)
Terminal 5 (web_video_server)
Terminal 6 (optional — verification / param tuning)
Host Browser (phosphene_viewer.html)
```

---

## Terminal 0 — Host machine (run once per boot)

```bash
# Allow Docker to use your X display (for rqt/rviz2)
xhost +local:docker

# Go to the project
cd /home/talalemara/Documents/GitHub/prima_system
```

---

## Terminal 1 — Docker container setup & workspace build

```bash
# Start the container in the background
docker compose -f docker/docker-compose.yml up -d

# Enter the container
docker compose -f docker/docker-compose.yml exec prima bash

# ── Inside container ──────────────────────────────────────────────────
# Install web_video_server (only needed once, already in Dockerfile.laptop)
apt-get update && apt-get install -y ros-humble-web-video-server

# Build the workspace (only needed after source code changes)
cd /ros2_ws
colcon build --symlink-install --packages-select prima_translator prima_interfaces

# Source the workspace
source /opt/ros/humble/setup.bash
source /ros2_ws/install/setup.bash
```

---

## Terminal 2 — Dummy data publisher (fake sensors)

```bash
# Enter the container
docker compose -f docker/docker-compose.yml exec prima bash

# Inside container
source /opt/ros/humble/setup.bash && source /ros2_ws/install/setup.bash

ros2 run prima_translator dummy_pipeline_publisher \
  --ros-args \
  -p rate_hz:=40.0 \
  -p width:=128 \
  -p height:=128
```

**Publishes:**
- `/oak/stereo/image_raw` — synthetic depth (16UC1, 128×128)
- `/ai/detections` — 3 animated bounding boxes (person, car, bicycle)
- `/plan` — sinusoidal path of 20 poses

---

## Terminal 3 — Pipeline node (pulse2percept phosphene simulation)

```bash
docker compose -f docker/docker-compose.yml exec prima bash

source /opt/ros/humble/setup.bash && source /ros2_ws/install/setup.bash

ros2 run prima_translator pipeline_node \
  --ros-args \
  -p painter.flashing:=true \
  -p painter.flash_period:=20
```

**Subscribes to:** `/oak/stereo/image_raw`, `/ai/detections`, `/plan`  
**Publishes:** `/phosphene/canvas`, `/phosphene/percept`

> ⚠️ First frame takes 2–5 seconds while pulse2percept initialises.

---

## Terminal 4 — Percept streamer node (mono8 → web stream)

```bash
docker compose -f docker/docker-compose.yml exec prima bash

source /opt/ros/humble/setup.bash && source /ros2_ws/install/setup.bash

ros2 run prima_translator percept_streamer_node \
  --ros-args \
  -p stream.jpeg_quality:=85 \
  -p stream.scale_factor:=4.0
```

**Subscribes to:** `/phosphene/percept`  
**Publishes:**
- `/phosphene/web_stream` — raw BGR8 Image (for web_video_server)
- `/phosphene/web_stream/compressed` — JPEG CompressedImage (for rviz2/rqt)

---

## Terminal 5 — web_video_server (HTTP MJPEG stream)

```bash
docker compose -f docker/docker-compose.yml exec prima bash

source /opt/ros/humble/setup.bash && source /ros2_ws/install/setup.bash

ros2 run web_video_server web_video_server
# → Waiting For connections on 0.0.0.0:8080
```

**Browser URL:**
```
http://localhost:8080/stream?topic=/phosphene/web_stream
```

---

## Terminal 6 — Verification & live tuning (any free terminal)

```bash
docker compose -f docker/docker-compose.yml exec prima bash
source /opt/ros/humble/setup.bash && source /ros2_ws/install/setup.bash

# ── Verify all nodes are running ──────────────────────────────────────
ros2 node list
# Expected:
#   /dummy_pipeline_publisher
#   /phosphene_pipeline_node
#   /percept_streamer_node
#   /web_video_server

# ── Check data is flowing ─────────────────────────────────────────────
ros2 topic hz /oak/stereo/image_raw          # ~40 Hz
ros2 topic hz /phosphene/percept             # ~40 Hz
ros2 topic hz /phosphene/web_stream          # ~40 Hz
ros2 topic hz /phosphene/web_stream/compressed  # ~40 Hz

# ── View in rqt_image_view ────────────────────────────────────────────
ros2 run rqt_image_view rqt_image_view
# Select topic from dropdown: /phosphene/web_stream

# ── Live parameter tuning (no restart needed) ─────────────────────────

# Streamer — scale & quality
ros2 param set /percept_streamer_node stream.scale_factor 8.0
ros2 param set /percept_streamer_node stream.jpeg_quality 95

# Painter — flashing ball
ros2 param set /phosphene_pipeline_node painter.flashing true
ros2 param set /phosphene_pipeline_node painter.flash_period 20
ros2 param set /phosphene_pipeline_node painter.flashing false
ros2 param set /phosphene_pipeline_node painter.padding false

# ── Inspect a message ─────────────────────────────────────────────────
ros2 topic echo /phosphene/web_stream/compressed --once
ros2 topic echo /ai/detections --once
ros2 topic echo /phosphene/percept --once --no-arr   # metadata only
```

---

## Host Browser — Phosphene Viewer

Open the HTML viewer (no server needed, open directly from filesystem):

```bash
firefox /home/talalemara/Documents/GitHub/prima_system/src/prima_translator/prima_translator/phosphene_viewer.html
```

**Controls:**
- Press **`F`** — fullscreen
- **Pixelated / Smooth** toggle — sharp blobs vs anti-aliased
- **Contain / Cover / Stretch** — display fit mode
- **Scale / Quality sliders** — shows the `ros2 param set` command to run

---

## Quick Start Order (copy-paste)

```
Boot order:
  T0 (host)  →  xhost +local:docker
  T1         →  docker up + build + source
  T2         →  dummy_pipeline_publisher
  T3         →  pipeline_node
  T4         →  percept_streamer_node
  T5         →  web_video_server
  Browser    →  http://localhost:8080/stream?topic=/phosphene/web_stream
  T6         →  ros2 node list  (verify everything is alive)
```

---
cd ~/workspace/prima_system/src/prima_translator/prima_translator/
python3 -m http.server 8081

## Files Changed This Session

| File | What changed |
|---|---|
| `percept_streamer_node.py` | Added raw BGR8 publisher on `/phosphene/web_stream`; reverted QoS to RELIABLE |
| `pipeline_node.py` | Painter params re-read every frame → `ros2 param set` works live |
| `docker-compose.yml` | Changed dockerfile from `Dockerfile.jetson` → `Dockerfile.laptop` |
| `phosphene_viewer.html` | Full rewrite — MJPEG `<img>` tag, fullscreen, display controls |
| `PIPELINE_INTERFACE.md` | New — developer interface contract for all 3 pipeline inputs |
