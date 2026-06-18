"""Optional object-tracking backends for prima_cv.

The DeepsortTracker class is imported lazily at runtime so that a missing
``deep-sort-realtime`` installation does not crash the package on import.
When ``enable_tracking`` is False (default), this module is never imported.
"""

# Lazy-import guard: do NOT import DeepsortTracker here so that the package
# can be successfully loaded even if deep-sort-realtime is not installed.
# The actual import happens inside yolo_detector_node._init_tracker().

__all__ = ["DeepsortTracker"]


def __getattr__(name: str):
    if name == "DeepsortTracker":
        from .deepsort_wrapper import DeepsortTracker  # noqa: PLC0415
        return DeepsortTracker
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
