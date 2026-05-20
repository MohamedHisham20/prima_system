#!/usr/bin/env python3

from pathlib import Path
import cv2
import depthai as dai
import numpy as np
import time


# Create pipeline
with dai.Pipeline() as pipeline:

    cameraNode = pipeline.create(dai.node.Camera).build()

    detectionNetwork = pipeline.create(
        dai.node.DetectionNetwork
    ).build(cameraNode, dai.NNModelDescription("yolov6-nano"))

    labelMap = detectionNetwork.getClasses()

    qRgb = detectionNetwork.passthrough.createOutputQueue()
    qDet = detectionNetwork.out.createOutputQueue()

    pipeline.start()

    # Runtime variables
    frame = None
    detections = []

    startTime = time.monotonic()
    counter = 0

    # NN timing
    last_device_ts = None
    nn_latency_ms = 0.0
    nn_fps = 0.0

    color2 = (255, 255, 255)

    # Helpers
    def frameNorm(frame, bbox):
        normVals = np.full(len(bbox), frame.shape[0])
        normVals[::2] = frame.shape[1]
        return (np.clip(np.array(bbox), 0, 1) * normVals).astype(int)

    def displayFrame(name, frame):
        color = (255, 0, 0)

        for detection in detections:
            bbox = frameNorm(
                frame,
                (
                    detection.xmin,
                    detection.ymin,
                    detection.xmax,
                    detection.ymax,
                ),
            )

            cv2.putText(
                frame,
                labelMap[detection.label],
                (bbox[0] + 10, bbox[1] + 20),
                cv2.FONT_HERSHEY_TRIPLEX,
                0.5,
                255,
            )

            cv2.putText(
                frame,
                f"{int(detection.confidence * 100)}%",
                (bbox[0] + 10, bbox[1] + 40),
                cv2.FONT_HERSHEY_TRIPLEX,
                0.5,
                255,
            )

            cv2.rectangle(
                frame,
                (bbox[0], bbox[1]),
                (bbox[2], bbox[3]),
                color,
                2,
            )

        # Overlay performance info
        cv2.putText(
            frame,
            f"Pipeline FPS: {counter / (time.monotonic()-startTime):.2f}",
            (10, frame.shape[0] - 40),
            cv2.FONT_HERSHEY_TRIPLEX,
            0.5,
            color2,
        )

        cv2.putText(
            frame,
            f"NN latency: {nn_latency_ms:.2f} ms",
            (10, frame.shape[0] - 25),
            cv2.FONT_HERSHEY_TRIPLEX,
            0.5,
            color2,
        )

        cv2.putText(
            frame,
            f"NN FPS: {nn_fps:.2f}",
            (10, frame.shape[0] - 10),
            cv2.FONT_HERSHEY_TRIPLEX,
            0.5,
            color2,
        )

        cv2.imshow(name, frame)

    # Main loop
    while pipeline.isRunning():

        inRgb = qRgb.get()
        inDet = qDet.get()

        # Frame
        if inRgb is not None:
            frame = inRgb.getCvFrame()

        # Detection + Timing
        if inDet is not None:

            # DEVICE timestamp (most accurate)
            device_ts = inDet.getTimestampDevice().total_seconds()

            if last_device_ts is not None:
                dt = device_ts - last_device_ts
                nn_latency_ms = dt * 1000.0
                nn_fps = 1.0 / dt if dt > 0 else 0

            last_device_ts = device_ts

            detections = inDet.detections
            counter += 1

            print(
                f"Inference: {nn_latency_ms:.2f} ms | NN FPS: {nn_fps:.2f}"
            )

        # Display
        if frame is not None:
            displayFrame("rgb", frame)

        if cv2.waitKey(1) == ord("q"):
            pipeline.stop()
            break