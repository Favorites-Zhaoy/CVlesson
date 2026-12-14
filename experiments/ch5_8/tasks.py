"""Independent first-pass experiments. Keep source material and full outputs in the run directory."""
import argparse
import json
import sys
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np


def read_video(path, limit, step=1):
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open video {path.name}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            raise ValueError(f"Cannot determine frame rate for {path.name}")
        frames = []
        for index in range(limit):
            if not capture.grab():
                break
            if index % step == 0:
                ok, frame = capture.retrieve()
                if not ok:
                    raise ValueError(f"Cannot decode frame {index}")
                frames.append(frame)
        if not frames:
            raise ValueError(f"No video frames in {path.name}")
        return frames, fps / step
    finally:
        capture.release()


def save_json(path, data):
    temporary = path.with_suffix(".json.next")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def model_device():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested for this run")
    torch.set_num_threads(4)
    return "cuda:0"


def ch5_tiles(root, output):
    from skimage.data import chelsea
    from torchvision.ops import box_iou
    import torch
    from advanced import detection_model, infer_detection

    # This controlled scene uses the cat photograph from scikit-image, with fixed placements.
    crop = cv2.cvtColor(chelsea(), cv2.COLOR_RGB2BGR)
    photo_height, photo_width = crop.shape[:2]
    scene = np.full((1080, 1440, 3), (216, 216, 216), dtype=np.uint8)
    placements = [(55, 75, 360), (595, 92, 165), (1104, 404, 100), (345, 771, 68), (853, 816, 47)]
    truth = []
    for x, y, width in placements:
        height = round(photo_height * width / photo_width)
        scene[y:y + height, x:x + width] = cv2.resize(crop, (width, height), interpolation=cv2.INTER_AREA)
        # The object box occupies the central crop region, excluding padding outside the cat.
        truth.append([x + 0.22 * width, y + 0.02 * height, x + 0.87 * width, y + height])
    if not cv2.imwrite(str(output / "scene.jpg"), scene):
        raise RuntimeError("Could not write the detection input")

    device = model_device()
    model = detection_model(root / "models/yolov8n.pt")
    results = {}
    for mode in ("full", "tiles"):
        infer_detection(model, scene, 0.25, mode, device)
        repetitions = [infer_detection(model, scene, 0.25, mode, device) for _ in range(5)]
        result = repetitions[0]
        cats = sorted((box for box in result["boxes"] if box["label"] == "cat"), key=lambda row: -row["score"])
        unmatched = set(range(len(truth)))
        matches = []
        for row in cats:
            if not unmatched:
                break
            targets = sorted(unmatched)
            scores = box_iou(torch.tensor([row["box"]]), torch.tensor([truth[index] for index in targets]))[0]
            index = int(scores.argmax())
            if scores[index] >= 0.5:
                unmatched.remove(targets[index])
                matches.append({"truth_index": targets[index], "iou": float(scores[index])})
        timings = [run["elapsed_ms"] for run in repetitions]
        result.update(tp=len(matches), fp=len(cats) - len(matches), fn=len(unmatched), matches=matches,
                      p50_ms=round(float(np.percentile(timings, 50)), 2), p95_ms=round(float(np.percentile(timings, 95)), 2),
                      timings_ms=timings)
        results[mode] = result
    return {"source": "scikit-image Chelsea photograph in a controlled scale sweep", "sample_count": 1,
            "image": "scene.jpg", "truth": truth, "confidence_threshold": 0.25, "match_iou": 0.5, "results": results}


def ch6_face(root, _output):
    from matplotlib.cbook import get_sample_data
    from skimage.data import astronaut
    from advanced import extract_faces

    paths = (root / "models/face_detection_yunet_2023mar.onnx", root / "models/face_recognition_sface_2021dec.onnx")
    source_a = cv2.cvtColor(astronaut(), cv2.COLOR_RGB2BGR)
    source_b = cv2.imread(get_sample_data("grace_hopper.jpg", asfileobj=False))
    variants = {
        "A": source_a,
        "A-adjusted": cv2.convertScaleAbs(cv2.flip(source_a, 1), alpha=0.78, beta=17),
        "B": source_b,
        "B-adjusted": cv2.convertScaleAbs(cv2.flip(source_b, 1), alpha=0.8, beta=10),
    }
    features = {}
    for name, image in variants.items():
        faces = extract_faces(image, paths)
        if len(faces) != 1:
            raise ValueError(f"Expected one face for {name}, found {len(faces)}")
        features[name] = np.asarray(faces[0]["embedding"])
    samples = []
    for label, first, second in [("same", "A", "A-adjusted"), ("same", "B", "B-adjusted"),
                                 ("different", "A", "B"), ("different", "A-adjusted", "B-adjusted")]:
        samples.append({"pair": [first, second], "truth": label, "score": round(float(features[first] @ features[second]), 6)})
    return {"model": "YuNet + SFace", "device": "cpu", "reference_threshold": 0.363,
            "source": "scikit-image astronaut and Matplotlib Grace Hopper sample images, with mirrored brightness variants",
            "samples": samples}


def ch7_flow(root, output):
    frames, fps = read_video(root / "course/04_optical_flow/images/vtest.mp4", 100)
    previous = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)
    dense_speed, sparse_count = [], []
    for index, frame in enumerate(frames[1:]):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        displacement = cv2.calcOpticalFlowFarneback(previous, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        magnitude, angle = cv2.cartToPolar(displacement[:, :, 0], displacement[:, :, 1])
        magnitude = np.nan_to_num(magnitude, nan=0, posinf=0, neginf=0)
        dense_speed.append(float(np.percentile(magnitude, 95)))
        start = cv2.goodFeaturesToTrack(previous, 140, 0.01, 7)
        count = 0
        if start is not None:
            end, status, _ = cv2.calcOpticalFlowPyrLK(previous, gray, start, None)
            if end is not None:
                count = int((status == 1).sum())
        sparse_count.append(count)
        if index in {24, 49, 74}:
            hsv = np.zeros_like(frame)
            hsv[:, :, 0] = np.mod(np.rad2deg(angle) // 2, 180).astype(np.uint8)
            hsv[:, :, 1] = 255
            hsv[:, :, 2] = np.clip(magnitude * 18, 0, 255).astype(np.uint8)
            cv2.imwrite(str(output / f"flow-{index + 1}.png"), cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))
        previous = gray
    return {"source": "OpenCV vtest, course experiment 7-4", "fps": fps, "frame_pairs": len(dense_speed),
            "farneback_p95_px_per_frame": dense_speed, "lk_valid_pairs_by_frame": sparse_count,
            "median_lk_valid": float(np.median(sparse_count))}


def kalman_matrix(dt=1.0, measure_variance=9.0):
    model = cv2.KalmanFilter(4, 2, 0, cv2.CV_64F)
    model.transitionMatrix = np.array([[1., 0., dt, 0.], [0., 1., 0., dt], [0., 0., 1., 0.], [0., 0., 0., 1.]])
    model.measurementMatrix = np.eye(2, 4)
    model.processNoiseCov = np.diag([0.08, 0.08, 0.03, 0.03])
    model.measurementNoiseCov = np.eye(2) * measure_variance
    model.errorCovPost = np.eye(4) * measure_variance
    return model


def ch7_kalman(_root, _output):
    rng = np.random.default_rng(42)
    frame = np.arange(100, dtype=float)
    truth = np.column_stack([20 + 2 * frame, 25 + frame])
    observed = truth + rng.normal(0, 3, truth.shape)
    model = kalman_matrix()
    model.statePost = np.r_[observed[0], 0., 0.].reshape(4, 1)
    gap = range(40, 55)
    filtered = []
    for index, row in enumerate(observed):
        prediction = model.predict() if index else model.statePost
        state = model.correct(row.reshape(2, 1)) if index and index not in gap else prediction
        filtered.append(state[:2, 0].copy())
    estimates = np.asarray(filtered)
    valid = [index for index in range(len(frame)) if index not in gap]

    def rmse(values):
        return float(np.sqrt(np.mean(np.sum(values ** 2, axis=1))))

    return {"source": "Controlled constant-velocity simulation, course experiment 7-5", "seed": 42,
            "gap_frames": list(gap), "truth": truth.tolist(),
            "observed": [row.tolist() if i in valid else None for i, row in enumerate(observed)],
            "filtered": estimates.tolist(), "observation_rmse": rmse(observed[valid] - truth[valid]),
            "filter_rmse": rmse(estimates[valid] - truth[valid]), "gap_rmse": rmse(estimates[list(gap)] - truth[list(gap)])}


def ch7_track(root, output):
    from deep_sort_realtime.deepsort_tracker import DeepSort
    from ultralytics import YOLO
    from ultralytics.trackers.byte_tracker import BYTETracker

    frames, fps = read_video(root / "course/04_optical_flow/images/vtest.mp4", 200, step=2)
    width, height = frames[0].shape[1], frames[0].shape[0]
    device = model_device()
    model = YOLO(str(root / "models/yolov8n.pt"), task="detect")
    deep_sort = DeepSort(max_age=20, n_init=2, half=False, embedder_gpu=True)
    byte_track = BYTETracker(SimpleNamespace(track_high_thresh=.25, track_low_thresh=.10,
                                           new_track_thresh=.25, track_buffer=20, match_thresh=.80,
                                           fuse_score=True), frame_rate=round(fps))
    all_frames = []
    for index, frame in enumerate(frames):
        result = model.predict(frame, conf=.10, classes=[0], imgsz=640, device=device, verbose=False)[0].cpu()
        boxes = result.boxes
        candidates = []
        for x1, y1, x2, y2, score, _ in boxes.data.tolist():
            if x2 > x1 and y2 > y1:
                candidates.append(([x1, y1, x2 - x1, y2 - y1], score, "person"))
        deep = [dict(id=int(track.track_id), box=track.to_ltrb().tolist()) for track in
                deep_sort.update_tracks(candidates, frame=frame) if track.is_confirmed() and track.time_since_update == 0]
        byte = [dict(id=int(row[4]), box=row[:4].tolist()) for row in byte_track.update(boxes.numpy(), frame)]
        all_frames.append({"time": round(index / fps, 5), "detections": boxes.data.tolist(),
                           "deep_sort": deep, "byte_track": byte})
    save_json(output / "tracks.json", {"fps": fps, "width": width, "height": height, "frames": all_frames})
    return {"source": "OpenCV vtest, shared YOLOv8n person detections", "frame_count": len(all_frames), "fps": fps,
            "detector_confidence": .10, "tracks": "tracks.json", "device": device,
            "unique_ids": {name: len({row["id"] for frame in all_frames for row in frame[name]}) for name in ("deep_sort", "byte_track")}}


def ch8_alphapose(root, output):
    sys.path.insert(0, str(root / "course/support"))
    from engine import estimate_pose

    device = model_device()
    frames, fps = read_video(root / "course/01_alphapose/images/pose.mp4", 150, step=3)
    samples = []
    for index, frame in enumerate(frames):
        samples.append({"time": round(index / fps, 5), "people": estimate_pose(frame, "cuda")})
    save_json(output / "poses.json", {"width": frames[0].shape[1], "height": frames[0].shape[0], "fps": fps, "frames": samples})
    return {"source": "Course pose.mp4", "model": "YOLOv5s + AlphaPose FastPose ResNet50", "device": device,
            "frame_count": len(samples), "frames_with_detections": sum(bool(frame["people"]) for frame in samples), "poses": "poses.json"}


def ch8_openpose(root, output):
    from pose_association import estimate_body25

    paths = root / "course/02_openpose/pretrained/pose/body_25"
    model = cv2.dnn.readNetFromCaffe(str(paths / "pose_deploy.prototxt"), str(paths / "pose_iter_584000.caffemodel"))
    frames, fps = read_video(root / "course/01_alphapose/images/pose.mp4", 150, step=3)
    height, width = frames[0].shape[:2]
    estimate_body25(model, frames[0])
    samples = []
    timings = []
    for index, frame in enumerate(frames):
        started = time.perf_counter()
        people = estimate_body25(model, frame)
        timings.append((time.perf_counter() - started) * 1000)
        samples.append({"time": round(index / fps, 5), "people": people})
    detected = [len(sample["people"]) for sample in samples]
    if not any(detected):
        raise RuntimeError("PAF association did not produce a skeleton")
    save_json(output / "poses.json", {"width": width, "height": height, "fps": fps, "frames": samples})
    return {"source": "Course pose.mp4", "model": "OpenPose BODY_25 + PAF association", "device": "cpu",
            "frames": len(samples), "frames_with_detections": sum(count > 0 for count in detected),
            "multiperson_frames": sum(count > 1 for count in detected), "poses": "poses.json",
            "latency_ms": {"p50": float(np.percentile(timings, 50)), "p95": float(np.percentile(timings, 95))}}


def ch8_i3d(root, _output):
    import torch

    upstream = root / "course/support/upstream/i3d"
    sys.path.insert(0, str(upstream))
    from pytorch_i3d import InceptionI3d

    device = model_device()
    model = InceptionI3d(400, in_channels=3)
    model.load_state_dict(torch.load(root / "course/03_i3d/pretrained/rgb_imagenet.pt", map_location="cpu", weights_only=True))
    model = model.eval().to(device)
    labels = (upstream / "label_map.txt").read_text().splitlines()
    cases = []
    for filename in ("archery.mp4", "basketball.mp4"):
        frames, fps = read_video(root / "course/03_i3d/images" / filename, 96)
        crops = []
        for frame in frames:
            h, w = frame.shape[:2]
            scale = 256 / min(h, w)
            frame = cv2.resize(frame, (round(w * scale), round(h * scale)))
            h, w = frame.shape[:2]
            center = frame[(h - 224) // 2:(h - 224) // 2 + 224, (w - 224) // 2:(w - 224) // 2 + 224]
            crops.append(cv2.cvtColor(center, cv2.COLOR_BGR2RGB))
        scores = []
        with torch.inference_mode():
            for start in np.unique(np.linspace(0, max(0, len(crops) - 64), 3).astype(int)):
                indices = np.minimum(np.arange(start, start + 64), len(crops) - 1)
                array = np.stack([crops[i] for i in indices]).astype(np.float32) / 127.5 - 1
                tensor = torch.from_numpy(array.transpose(3, 0, 1, 2).copy())[None].to(device)
                scores.append(model(tensor).mean(2).softmax(1).cpu()[0])
        top_scores, indices = torch.stack(scores).mean(0).topk(5)
        cases.append({"sample": filename, "frames": len(frames), "fps": fps, "windows": len(scores),
                      "top5": [{"label": labels[index], "probability": score} for score, index in zip(top_scores.tolist(), indices.tolist())]})
    return {"model": "Inception-I3D RGB Kinetics-400", "device": device, "cases": cases}


def ch8_joint_kalman(root, output):
    path = root / "course/06_body_joint_kalman/images/keypoints.json"
    records = json.loads(path.read_text(encoding="utf-8"))["frames"][:250]
    rows = []
    filters = [None] * 17
    center = None
    for row in records:
        candidates = [np.asarray(person["keypoints"], dtype=float) for person in row["people"]]
        candidates = [point for point in candidates if np.count_nonzero(point[:, 2] >= .25) >= 4]

        def pose_center(pose):
            return pose[pose[:, 2] >= .25, :2].mean(0)

        raw = None
        if candidates:
            raw = (min(candidates, key=lambda pose: np.linalg.norm(pose_center(pose) - center))
                   if center is not None else max(candidates, key=lambda pose: pose[:, 2].sum()))
            center = pose_center(raw)
        smoothed = []
        observed = []
        for index, model in enumerate(filters):
            position = raw[index, :2] if raw is not None and raw[index, 2] >= .25 else None
            observed.append(position.tolist() if position is not None else None)
            if model is None:
                if position is not None:
                    model = filters[index] = kalman_matrix(measure_variance=100.0)
                    model.statePost = np.r_[position, 0., 0.].reshape(4, 1)
                smoothed.append(None if position is None else position.tolist())
                continue
            state = model.predict()
            if position is not None:
                state = model.correct(position.reshape(2, 1))
            smoothed.append(state[:2, 0].tolist())
        rows.append({"frame": row["frame"], "raw": observed, "filtered": smoothed})
    raw_accel, smooth_accel = [], []
    for selected in zip(rows, rows[1:], rows[2:]):
        for index in range(17):
            if not all(row["raw"][index] is not None for row in selected):
                continue
            for key, group in (("raw", raw_accel), ("filtered", smooth_accel)):
                points = np.asarray([row[key][index] for row in selected])
                group.append(float(np.sum(np.diff(points, n=2, axis=0) ** 2)))
    if not raw_accel:
        raise ValueError("No valid consecutive joint measurements")
    save_json(output / "joints.json", rows)
    return {"source": "Course OpenPose-derived COCO-17 measurements", "frame_count": len(rows),
            "matched_joint_triplets": len(raw_accel), "confidence_threshold": .25, "joints": "joints.json",
            "raw_accel_rms_px_frame2": float(np.sqrt(np.mean(raw_accel))),
            "filtered_accel_rms_px_frame2": float(np.sqrt(np.mean(smooth_accel)))}


from benchmarks import ch5_coco, ch5_twostage, ch6_lfw, ch7_mot


TASKS = {function.__name__: function for function in (
    ch5_tiles, ch6_face, ch7_flow, ch7_kalman, ch7_track, ch8_alphapose, ch8_openpose, ch8_i3d, ch8_joint_kalman,
    ch5_coco, ch5_twostage, ch6_lfw, ch7_mot,
)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("--root", type=Path, required=True)
    options = parser.parse_args()
    output = options.root / "results" / options.task
    output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(4)
    started = time.perf_counter()
    result = TASKS[options.task](options.root, output)
    packages = {}
    for package in ("numpy", "torch", "torchvision", "opencv-python", "opencv-python-headless",
                    "ultralytics", "deep-sort-realtime", "pycocotools", "trackeval", "scikit-learn"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            continue
    result.update(task=options.task, elapsed_seconds=round(time.perf_counter() - started, 3), packages=packages)
    save_json(output / "metrics.json", result)


if __name__ == "__main__":
    main()
