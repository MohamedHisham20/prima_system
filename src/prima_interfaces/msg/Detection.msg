# ──────────────────────────────────────────────────────────────────────────────
# prima_interfaces/msg/Detection.msg
# ──────────────────────────────────────────────────────────────────────────────
# Placeholder message for a single YOLO detection with depth.
# Uncomment in CMakeLists.txt to compile.
#
# string label                     # e.g. "person", "chair"
# float32 confidence               # 0.0 – 1.0
# int32 x_min                      # bounding box (pixels)
# int32 y_min
# int32 x_max
# int32 y_max
# float32 depth_m                  # centre-pixel depth in metres
# geometry_msgs/Point position_3d  # 3D position in camera frame
