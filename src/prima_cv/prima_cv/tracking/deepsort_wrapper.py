#!/usr/bin/env python3
"""
DeepSORT tracker wrapper using deep-sort-realtime (pretrained MobileNet embedder).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def _bbox_iou(a: List[int], b: List[int]) -> float:
    """IoU between two [x1, y1, x2, y2] boxes."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area == 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0 else 0.0


def _bbox_center(bbox: List[int]) -> Tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def _xyxy_to_ltwh(bbox: List[int]) -> List[int]:
    x1, y1, x2, y2 = bbox
    return [int(x1), int(y1), int(x2 - x1), int(y2 - y1)]


def _match_detection(
    track_bbox: List[int], detections: List[dict], min_iou: float = 0.1
) -> Optional[dict]:
    best_det = None
    best_iou = min_iou
    for det in detections:
        iou = _bbox_iou(track_bbox, det["bbox"])
        if iou > best_iou:
            best_iou = iou
            best_det = det
    return best_det


class DeepsortTracker:
    """Thin wrapper around deep-sort-realtime with velocity estimation."""

    def __init__(
        self,
        logger: Any,
        max_age: int = 30,
        n_init: int = 3,
        embedder_gpu: bool = True,
        velocity_smoothing: float = 0.3,
        max_cosine_distance: float = 0.3,
    ):
        self._logger = logger
        self._velocity_smoothing = velocity_smoothing
        self._track_state: Dict[int, dict] = {}
        self._max_age = max_age
        self._n_init = n_init
        self._embedder_gpu = embedder_gpu
        self._max_cosine_distance = max_cosine_distance
        self._tracker = self._create_tracker(
            max_age=max_age,
            n_init=n_init,
            embedder_gpu=embedder_gpu,
            max_cosine_distance=max_cosine_distance,
        )

    @staticmethod
    def _create_tracker(
        max_age: int,
        n_init: int,
        embedder_gpu: bool,
        max_cosine_distance: float,
    ):
        try:
            from deep_sort_realtime.deepsort_tracker import DeepSort
        except ImportError as exc:
            raise ImportError(
                "deep-sort-realtime is not installed. "
                "Run: pip install deep-sort-realtime"
            ) from exc

        return DeepSort(
            max_age=max_age,
            n_init=n_init,
            max_cosine_distance=max_cosine_distance,
            embedder="mobilenet",
            half=True,
            bgr=True,
            embedder_gpu=embedder_gpu,
        )

    def reset(self) -> None:
        """Drop track history (e.g. when tracking is disabled at runtime)."""
        self._track_state.clear()
        self._tracker = self._create_tracker(
            max_age=self._max_age,
            n_init=self._n_init,
            embedder_gpu=self._embedder_gpu,
            max_cosine_distance=self._max_cosine_distance,
        )

    def update(
        self,
        frame: np.ndarray,
        detections: List[dict],
        timestamp: float,
    ) -> List[dict]:
        """
        Run DeepSORT on YOLO detections and return confirmed tracks with velocity.

        Args:
            frame: BGR image (HxWx3).
            detections: YOLO detection dicts with bbox, label, confidence, etc.
            timestamp: Frame timestamp in seconds (ROS header time).
        """
        raw_dets = [
            (_xyxy_to_ltwh(det["bbox"]), det["confidence"], det["label"])
            for det in detections
        ]

        tracks = self._tracker.update_tracks(raw_dets, frame=frame)
        output: List[dict] = []
        active_ids = set()

        for track in tracks:
            if not track.is_confirmed():
                continue

            track_id = int(track.track_id)
            active_ids.add(track_id)
            ltrb = track.to_ltrb(orig=True)
            if ltrb is None:
                continue
            l, t, r, b = ltrb
            bbox = [int(l), int(t), int(r), int(b)]
            cx, cy = _bbox_center(bbox)

            matched = _match_detection(bbox, detections)
            get_class = getattr(track, "get_det_class", None)
            get_conf = getattr(track, "get_det_conf", None)
            fallback_label = get_class() if callable(get_class) else "unknown"
            fallback_conf = float(get_conf() or 0.0) if callable(get_conf) else 0.0
            label = matched["label"] if matched else fallback_label
            confidence = matched["confidence"] if matched else fallback_conf
            class_id = matched.get("class_id") if matched else None
            depth_m = matched.get("depth_m") if matched else None
            position_3d = matched.get("position_3d") if matched else None

            velocity_2d, velocity_3d, speed_m_s = self._update_velocity(
                track_id=track_id,
                timestamp=timestamp,
                cx=cx,
                cy=cy,
                position_3d=position_3d,
            )

            age_frames = int(getattr(track, "age", 0) or 0)
            track_dict: dict = {
                "track_id": track_id,
                "label": label,
                "confidence": round(confidence, 3),
                "bbox": bbox,
                "velocity_2d": velocity_2d,
                "age_frames": age_frames,
                "state": "confirmed",
            }
            if class_id is not None:
                track_dict["class_id"] = class_id
            if depth_m is not None:
                track_dict["depth_m"] = depth_m
            if position_3d is not None:
                track_dict["position_3d"] = position_3d
            if velocity_3d is not None:
                track_dict["velocity_3d"] = velocity_3d
                track_dict["speed_m_s"] = speed_m_s

            output.append(track_dict)

        self._prune_stale_state(active_ids)
        return output

    def _update_velocity(
        self,
        track_id: int,
        timestamp: float,
        cx: float,
        cy: float,
        position_3d: Optional[dict],
    ) -> Tuple[dict, Optional[dict], Optional[float]]:
        prev = self._track_state.get(track_id)
        alpha = self._velocity_smoothing

        velocity_2d = {"vx_px": 0.0, "vy_px": 0.0}
        velocity_3d = None
        speed_m_s = None

        if prev is not None:
            dt = timestamp - prev["timestamp"]
            if dt > 1e-6:
                raw_vx = (cx - prev["cx"]) / dt
                raw_vy = (cy - prev["cy"]) / dt
                velocity_2d = {
                    "vx_px": round(
                        alpha * raw_vx + (1 - alpha) * prev["velocity_2d"]["vx_px"], 2
                    ),
                    "vy_px": round(
                        alpha * raw_vy + (1 - alpha) * prev["velocity_2d"]["vy_px"], 2
                    ),
                }

                if position_3d is not None and prev.get("position_3d") is not None:
                    p0 = prev["position_3d"]
                    raw_v3 = {
                        "vx": (position_3d["x"] - p0["x"]) / dt,
                        "vy": (position_3d["y"] - p0["y"]) / dt,
                        "vz": (position_3d["z"] - p0["z"]) / dt,
                    }
                    prev_v3 = prev.get("velocity_3d") or raw_v3
                    velocity_3d = {
                        "vx": round(alpha * raw_v3["vx"] + (1 - alpha) * prev_v3["vx"], 3),
                        "vy": round(alpha * raw_v3["vy"] + (1 - alpha) * prev_v3["vy"], 3),
                        "vz": round(alpha * raw_v3["vz"] + (1 - alpha) * prev_v3["vz"], 3),
                    }
                    speed_m_s = round(
                        math.sqrt(
                            velocity_3d["vx"] ** 2
                            + velocity_3d["vy"] ** 2
                            + velocity_3d["vz"] ** 2
                        ),
                        3,
                    )

        self._track_state[track_id] = {
            "timestamp": timestamp,
            "cx": cx,
            "cy": cy,
            "position_3d": dict(position_3d) if position_3d else None,
            "velocity_2d": velocity_2d,
            "velocity_3d": velocity_3d,
        }

        return velocity_2d, velocity_3d, speed_m_s

    def _prune_stale_state(self, active_ids: set) -> None:
        stale = [tid for tid in self._track_state if tid not in active_ids]
        for tid in stale:
            del self._track_state[tid]
