# PRIMA Pipeline Node — Publisher Interface Contract

> **Package:** `prima_translator`  
> **Node:** `phosphene_pipeline_node`  
> **File:** `pipeline_node.py`

This document describes the **exact format every upstream publisher must follow** to feed the phosphene pipeline correctly.
The pipeline subscribes to three topics simultaneously. A new phosphene frame is produced on every depth image received.

---

## Topic Overview

| Topic | Message Type | Direction | Required |
|---|---|---|---|
| `/oak/stereo/image_raw` | `sensor_msgs/Image` | IN | ✅ Yes (drives the pipeline) |
| `/ai/detections` | `vision_msgs/Detection2DArray` | IN | ✅ Yes (can be empty array) |
| `/plan` | `nav_msgs/Path` | IN | ✅ Yes (can be empty path) |
| `/phosphene/canvas` | `sensor_msgs/Image` | OUT | — |
| `/phosphene/percept` | `sensor_msgs/Image` | OUT | — |

---

## Input 1 — `/oak/stereo/image_raw` (Depth Image)

This topic **drives the pipeline**. A new phosphene frame is produced for every message received here.

### Message type
```
sensor_msgs/Image
```

### Required fields

| Field | Value | Notes |
|---|---|---|
| `header.stamp` | `rclpy.clock.Clock().now().to_msg()` | Used for output timestamp synchronisation |
| `header.frame_id` | `"oak_depth_frame"` | Any non-empty string is accepted |
| `encoding` | `"16UC1"` | **Must be 16-bit unsigned, 1 channel** |
| `height` | any positive int | Typically `128` or `480` |
| `width` | any positive int | Typically `128` or `640` |
| `data` | raw bytes | `height × width × 2` bytes |

### Pixel value semantics

```
uint16 pixel value = depth in millimetres

0       →  invalid / no reading
300     →  0.3 m  (minimum useful range)
1500    →  1.5 m
4000    →  4.0 m
6000    →  6.0 m  (practical maximum)
65535   →  sensor max / out-of-range
```

### Python example (how to publish)

```python
import numpy as np
from cv_bridge import CvBridge
from sensor_msgs.msg import Image

bridge = CvBridge()

# Create a 128×128 depth image (all at 2 metres)
depth = np.full((128, 128), fill_value=2000, dtype=np.uint16)

msg = bridge.cv2_to_imgmsg(depth, encoding='16UC1')
msg.header.stamp    = node.get_clock().now().to_msg()
msg.header.frame_id = 'oak_depth_frame'
publisher.publish(msg)
```

---

## Input 2 — `/ai/detections` (Object Detections)

Carries the list of objects detected in the current frame. **Can be an empty array** — the pipeline will produce a phosphene with only the freepath ball.

### Message type
```
vision_msgs/Detection2DArray
```

### Required fields per detection

```
Detection2DArray
  header.stamp          ← timestamp (match depth frame stamp)
  header.frame_id       ← "oak_depth_frame"
  detections[]:
    bbox:
      center.position.x ← float  centre X in PIXELS (0 → image width)
      center.position.y ← float  centre Y in PIXELS (0 → image height)
      size_x            ← float  bounding box WIDTH  in pixels
      size_y            ← float  bounding box HEIGHT in pixels
    results[0]:
      hypothesis.class_id ← string  object class name  (see table below)
      hypothesis.score    ← float   confidence 0.0–1.0
```

> ⚠️ `results` must have **at least one entry**. Detections with an empty `results` list are silently skipped.

### Bbox coordinate system

```
(0,0) ─────────────────────► X  (= image width)
  │
  │   ┌──────────┐
  │   │          │
  │   │  object  │  ← bbox.center = centre of this box
  │   │          │
  │   └──────────┘
  ▼
  Y  (= image height)

bbox.center.position.x  =  left edge + (size_x / 2)
bbox.center.position.y  =  top  edge + (size_y / 2)
```

### Supported class names

The `class_id` string is used by `canonical_shapes.json` to pick the phosphene shape.
Any class name is accepted, but these have defined shapes:

| `class_id` | Phosphene shape | Render style |
|---|---|---|
| `person` | vertical oval | filled |
| `car` | box | filled |
| `truck` | box | filled |
| `bicycle` | box | outline |
| `motorcycle` | box | outline |
| `bus` | box | filled |
| *(anything else)* | box | filled |

### Python example

```python
from vision_msgs.msg import Detection2DArray, Detection2D, ObjectHypothesisWithPose

msg = Detection2DArray()
msg.header.stamp    = node.get_clock().now().to_msg()
msg.header.frame_id = 'oak_depth_frame'

det = Detection2D()
det.bbox.center.position.x = 64.0   # centre of image (128px wide)
det.bbox.center.position.y = 40.0
det.bbox.size_x             = 30.0
det.bbox.size_y             = 60.0

hyp = ObjectHypothesisWithPose()
hyp.hypothesis.class_id = 'person'
hyp.hypothesis.score    = 0.92
det.results.append(hyp)

msg.detections.append(det)
publisher.publish(msg)
```

---

## Input 3 — `/plan` (Navigation Path / Freepath Centerline)

Used to draw the **freepath ball** — a white dot showing the safe walking direction. **Can be an empty path** — the ball will simply not be drawn.

### Message type
```
nav_msgs/Path
```

### Required fields

```
Path
  header.stamp      ← timestamp
  header.frame_id   ← "map"
  poses[]:
    header.stamp      ← same timestamp
    header.frame_id   ← "map"
    pose.position.x   ← float  X position in PIXELS on the depth image plane
    pose.position.y   ← float  Y position in PIXELS on the depth image plane
    pose.position.z   ← 0.0    (ignored)
    pose.orientation.w ← 1.0   (identity quaternion)
```

### How much of the path to send

**Send the full Nav2 global path — all poses, no pre-filtering.**

The pipeline (`mapper.build_freepath_ball`) handles everything internally:

```
Full Nav2 path (N poses, world/pixel coords)
        │
        ▼  map_point_to_target() — clips to camera FOV crop bounds
        │  Points outside the visible frame are silently discarded.
        ▼
Visible path points only (M ≤ N points)
        │
        ▼  Pick the point with the MAXIMUM Y value
        │  (bottom of image = closest to the robot in camera view)
        ▼
Freepath ball centre = nearest visible safe waypoint

```

This means:
- You do **not** need to project or filter the path yourself
- As the robot moves and the path shifts out of frame, the ball moves automatically
- If **no** path point falls within the camera FOV, the ball is not drawn at all

### Path coordinate system

```
Poses use PIXEL coordinates on the depth image plane.
Origin (0, 0) = top-left corner of the depth image.

          (0,0) ──────────────────► X  (= image width)
            │
            │   path[0]  path[1]  path[2]  ...  path[N]
            │     •────────•────────•────────────•
            │         (walking direction →)
            ▼
            Y  (= image height)

HIGH Y value = bottom of image = closest to the robot (next step)
LOW  Y value = top of image   = far ahead (future path)

The BALL is placed at the path point with the HIGHEST Y
(i.e. the nearest visible waypoint in the frame).
```


Example — straight horizontal path through the centre:
  poses[0]  → x=0,    y=64
  poses[10] → x=64,   y=64
  poses[19] → x=128,  y=64
```

> The **midpoint** of the path is used to place the freepath ball centre. The ball radius scales with the spacing between path points.

### Python example

```python
import math
from nav_msgs.msg import Path
from geometry_msgs.msg import PoseStamped

msg = Path()
msg.header.stamp    = node.get_clock().now().to_msg()
msg.header.frame_id = 'map'

# 20-point sinusoidal path (sweeps left → right, slight curve)
for i in range(20):
    x = 128.0 * (i / 19.0)
    y = 64.0 + 10.0 * math.sin(i * 0.3)   # gentle S-curve

    ps = PoseStamped()
    ps.header.stamp    = msg.header.stamp
    ps.header.frame_id = 'map'
    ps.pose.position.x = float(x)
    ps.pose.position.y = float(y)
    ps.pose.position.z = 0.0
    ps.pose.orientation.w = 1.0
    msg.poses.append(ps)

publisher.publish(msg)
```

---

## Output Topics

| Topic | Encoding | Shape | Description |
|---|---|---|---|
| `/phosphene/canvas` | `mono8` | `128 × 128` | Raw geometric canvas from the Painter (white shapes on black) |
| `/phosphene/percept` | `mono8` | `~29 × 29` | Simulated phosphene image from pulse2percept ScoreboardModel |

> `/phosphene/percept` resolution is driven by `xystep=0.25` in the model. At ±3.5° visual field → **~29×29 pixels**.

---

## Timing & QoS

| Property | Value |
|---|---|
| QoS reliability | `RELIABLE` (default) |
| QoS depth | `10` |
| Pipeline trigger | Every `/oak/stereo/image_raw` message |
| Detections / path | Cached — the latest received value is used |
| Recommended publish rate | 10–40 Hz on all three topics |

> Detections and path are **cached independently**. You do not need to publish them in sync with the depth image — the pipeline always uses the most recent value available.

---

## Minimal Working Publisher Checklist

- [ ] `/oak/stereo/image_raw` — `16UC1` encoding, pixel values in **millimetres**
- [ ] `/ai/detections` — `bbox` in **pixel coordinates** matching the depth image size, `results` non-empty
- [ ] `/plan` — `pose.position.x/y` in **pixel coordinates** matching the depth image size
- [ ] All three topics publishing at the same rate (or detections/plan at a lower rate is fine)
- [ ] QoS: `RELIABLE`, depth `10` on all publishers

See `dummy_pipeline_publisher.py` in this package for a complete working example.
