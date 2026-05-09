#!/usr/bin/env python3

import cv2
import depthai as dai
import time


# Create pipeline
pipeline = dai.Pipeline()

cam = pipeline.create(dai.node.Camera).build()

xout = cam.requestOutput((1280, 720))
qRgb = xout.createOutputQueue(maxSize=4, blocking=False)

pipeline.start()

print("Press 'q' to quit")

# FPS variables
start_time = time.monotonic()
frame_count = 0
fps = 0.0

# Main loop
while pipeline.isRunning():

    inRgb = qRgb.tryGet()

    if inRgb is None:
        continue

    frame = inRgb.getCvFrame()
    frame_count += 1

    # Update FPS every second
    elapsed = time.monotonic() - start_time
    if elapsed >= 1.0:
        fps = frame_count / elapsed
        frame_count = 0
        start_time = time.monotonic()

    # Draw FPS (bottom-left)
    cv2.putText(
        frame,
        f"FPS: {fps:.2f}",
        (10, frame.shape[0] - 10),
        cv2.FONT_HERSHEY_TRIPLEX,
        0.6,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    cv2.imshow("RGB Camera", frame)

    if cv2.waitKey(1) == ord("q"):
        pipeline.stop()
        break

cv2.destroyAllWindows()