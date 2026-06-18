#!/usr/bin/env python3
"""
Depth processing utilities for YOLO detections.
Samples depth at bounding box center with median filtering for robustness.
"""

import numpy as np
from typing import Tuple, Optional


class DepthProcessor:
    """
    Extracts depth and 3D position from aligned depth images using bounding boxes.
    """

    def __init__(
        self,
        sample_radius: int = 5,
        median_filter_size: int = 5,
        min_valid_depth: float = 0.1,
        max_valid_depth: float = 15.0,
    ):
        """
        Args:
            sample_radius: Radius around bbox center to sample depth (pixels)
            median_filter_size: Kernel size for median noise reduction
            min_valid_depth: Minimum valid depth in meters
            max_valid_depth: Maximum valid depth in meters
        """
        self.sample_radius = sample_radius
        self.median_filter_size = median_filter_size
        self.min_valid_depth = min_valid_depth
        self.max_valid_depth = max_valid_depth

    def get_depth_at_bbox(
        self,
        depth_image: np.ndarray,
        bbox: Tuple[int, int, int, int],
        camera_info: Optional[dict] = None,
    ) -> Tuple[Optional[float], Optional[Tuple[float, float, float]]]:
        """
        Extract depth and 3D position from a bounding box.

        Args:
            depth_image: HxW float32 or uint16 depth image (meters or mm)
            bbox: (x1, y1, x2, y2) in pixel coordinates
            camera_info: Dict with 'K' (3x3 intrinsics matrix) and 'D' (dist coeffs)

        Returns:
            (depth_m, (x, y, z)) or (None, None) if invalid
        """
        x1, y1, x2, y2 = [int(c) for c in bbox]
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2

        h, w = depth_image.shape[:2]

        # Define sampling window around center
        r = self.sample_radius
        x_start = max(0, cx - r)
        x_end = min(w, cx + r + 1)
        y_start = max(0, cy - r)
        y_end = min(h, cy + r + 1)

        depth_patch = depth_image[y_start:y_end, x_start:x_end]

        if depth_patch.size == 0:
            return None, None

        # Handle uint16 (mm) vs float32 (m)
        if depth_image.dtype == np.uint16:
            depth_patch = depth_patch.astype(np.float32) / 1000.0

        # Filter out invalid depths
        valid_mask = (depth_patch >= self.min_valid_depth) & (
            depth_patch <= self.max_valid_depth
        )
        valid_depths = depth_patch[valid_mask]

        print("Depth dtype:", depth_image.dtype)
        print("Patch min:", np.min(depth_patch))
        print("Patch max:", np.max(depth_patch))
        print("Valid count:", valid_depths.size)

        if valid_depths.size == 0:
            return None, None

        # Use median for robustness against edges/noise
        depth_m = float(np.median(valid_depths))

        # Compute 3D position if camera intrinsics available
        position_3d = None
        if camera_info is not None:
            position_3d = self._deproject_pixel(
                cx, cy, depth_m, camera_info
            )

        return depth_m, position_3d

    def _deproject_pixel(
        self,
        u: int,
        v: int,
        depth: float,
        camera_info: dict,
    ) -> Tuple[float, float, float]:
        """
        Deproject pixel to 3D point using camera intrinsics.
        """
        K = np.array(camera_info["K"]).reshape(3, 3)
        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]

        x = (u - cx) * depth / fx
        y = (v - cy) * depth / fy
        z = depth

        return (x, y, z)

    def get_depth_for_detections(
        self,
        depth_image: np.ndarray,
        detections: list,
        camera_info: Optional[dict] = None,
    ) -> list:
        """
        Enrich detection dicts with depth and 3D position.

        Args:
            detections: List of dicts with 'bbox' key [x1,y1,x2,y2]
            depth_image: Aligned depth image
            camera_info: Optional camera intrinsics

        Returns:
            List of enriched detection dicts
        """
        enriched = []
        for det in detections:
            bbox = det.get("bbox", [0, 0, 0, 0])
            depth_m, pos_3d = self.get_depth_at_bbox(
                depth_image, bbox, camera_info
            )

            det_copy = det.copy()
            det_copy["depth_m"] = depth_m
            if pos_3d is not None:
                det_copy["position_3d"] = {
                    "x": round(pos_3d[0], 3),
                    "y": round(pos_3d[1], 3),
                    "z": round(pos_3d[2], 3),
                }
            enriched.append(det_copy)

        return enriched