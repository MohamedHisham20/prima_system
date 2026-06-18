"""
yolo_bridge_node.py  — DEPRECATED / NOT USED
────────────────────────────────────────────────────────────────────────────
This file is no longer part of the pipeline.  The YOLO JSON → internal dict
conversion is now handled directly inside pipeline_node.py.

See: prima_translator/pipeline_node.py  →  _detections_callback()
"""
raise ImportError(
    "yolo_bridge_node is deprecated. "
    "YOLO JSON conversion is built into pipeline_node._detections_callback()."
)
