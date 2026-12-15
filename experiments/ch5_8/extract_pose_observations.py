"""Extract one subject's COCO-17 coordinates and YOLOv8m-Pose confidences."""
import argparse
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


def extract(model, source, target):
    cap = cv2.VideoCapture(str(source))
    points, confidence = [], []
    previous = None
    try:
        while (pair := cap.read())[0]:
            result = model.predict(pair[1], imgsz=640, conf=.25, device=0, verbose=False)[0]
            boxes = result.boxes.xyxy.cpu().numpy()
            if not len(boxes):
                points.append(np.full((17, 2), np.nan))
                confidence.append(np.zeros(17))
                continue
            size = np.maximum(boxes[:, 2:] - boxes[:, :2], 1)
            centers = (boxes[:, 2:] + boxes[:, :2]) / 2
            if previous is None:
                chosen = np.argmax(size.prod(axis=1))
            else:
                overlap = np.maximum(np.minimum(boxes[:, 2:], previous[2:]) -
                                     np.maximum(boxes[:, :2], previous[:2]), 0).prod(axis=1)
                iou = overlap / (size.prod(axis=1) + np.prod(previous[2:] - previous[:2]) - overlap)
                distance = np.linalg.norm(centers - (previous[2:] + previous[:2]) / 2, axis=1)
                chosen = np.argmax(iou - .25 * distance / max(previous[3] - previous[1], 1))
            previous = boxes[chosen]
            points.append(result.keypoints.xy[chosen].cpu().numpy())
            confidence.append(result.keypoints.conf[chosen].cpu().numpy())
    finally:
        cap.release()
    if not points:
        raise ValueError(f"No frames decoded from {source.name}")
    np.savez_compressed(target, points=points, confidence=confidence)
    print(f"{source.name}: {len(points)} frames")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("videos", type=Path, nargs="+")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    model = YOLO(args.weights)
    for video in args.videos:
        extract(model, video, args.output / f"{video.stem}_observations.npz")


if __name__ == "__main__":
    main()
