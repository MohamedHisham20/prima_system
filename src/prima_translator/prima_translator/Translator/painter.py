from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


class Painter:
    """Layer 5 painter scaffold.

    This class is intentionally simple for now. It consumes translator output
    (already filtered/ranked/mapped to 128x128) and paints canonical shapes.

    Parameters
    ----------
    canvas_size : (W, H)
        Output canvas dimensions in pixels.
    padding : bool
        If True (default), a filled black circle larger than the freepath ball
        is drawn first, creating a dark "padding ring" around the white ball.
        Set to False to draw the white ball with no surrounding ring.
    flashing : bool
        If True, the freepath ball alternates between visible and invisible
        every ``flash_period`` frames, producing a flashing effect.
        Set to False (default) to keep the ball always visible.
    flash_period : int
        Number of frames for one full on/off cycle when ``flashing=True``.
        The ball is ON for the first half and OFF for the second half.
        Default is 6 (3 frames on, 3 frames off at 40 Hz ≈ 7 Hz flash).
    """

    def __init__(
        self,
        canvas_size: Tuple[int, int] = (128, 128),
        *,
        padding: bool = True,
        flashing: bool = True,
        flash_period: int = 50,
    ) -> None:
        self.canvas_size  = (int(canvas_size[0]), int(canvas_size[1]))
        self.padding      = padding
        self.flashing     = flashing
        self.flash_period = max(2, int(flash_period))
        self._frame_count = 0   # incremented on every paint() call

    def paint(
        self,
        selected_objects: List[Dict[str, Any]],
        freepath_ball: Optional[Dict[str, Any]] = None,
    ) -> np.ndarray:
        w, h = self.canvas_size
        canvas = np.zeros((h, w), dtype=np.uint8)

        # ── Obstacle shapes ───────────────────────────────────────────────────
        for obj in selected_objects:
            bbox = obj.get("bbox_128")
            if not bbox or len(bbox) != 4:
                continue

            x, y, bw, bh = [int(v) for v in bbox]
            shape = str(obj.get("shape", "box")).lower()
            style = str(obj.get("render_style", "filled")).lower()
            thickness = -1 if style == "filled" else 2

            if shape in ("disk", "circle"):
                cx = x + bw // 2
                cy = y + bh // 2
                radius = max(1, min(bw, bh) // 2)
                cv2.circle(canvas, (cx, cy), radius, 255, thickness)
            elif shape in ("oval", "ellipse", "vertical_oval"):
                cx = x + bw // 2
                cy = y + bh // 2
                ax = max(1, bw // 2)
                ay = max(1, bh // 2)
                cv2.ellipse(canvas, (cx, cy), (ax, ay), 0, 0, 360, 255, thickness)
            else:
                cv2.rectangle(
                    canvas,
                    (x, y),
                    (x + max(1, bw) - 1, y + max(1, bh) - 1),
                    255,
                    thickness,
                )

        # ── Freepath ball ─────────────────────────────────────────────────────
        if freepath_ball:
            center = freepath_ball.get("center")
            radius = int(freepath_ball.get("radius", 8))

            if isinstance(center, list) and len(center) >= 2:
                # Determine whether to draw this frame (flashing logic)
                draw_ball = True
                if self.flashing:
                    # ON for the first half of each cycle, OFF for the second half
                    phase = self._frame_count % self.flash_period
                    draw_ball = phase < (self.flash_period // 2)

                if draw_ball:
                    cx_px = int(center[0])
                    cy_px = int(center[1])

                    # Optional black padding ring (drawn first, underneath)
                    if self.padding:
                        pad_radius = max(2, int(radius * 3))
                        cv2.circle(canvas, (cx_px, cy_px), pad_radius, 0, -1)

                    # White ball
                    cv2.circle(canvas, (cx_px, cy_px), max(1, radius), 255, -1)

        self._frame_count += 1
        return canvas
