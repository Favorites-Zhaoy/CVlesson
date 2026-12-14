"""Analyze short sequences from the browser without keeping uploaded files."""
import time
from collections import OrderedDict
from functools import lru_cache
from importlib.util import find_spec
from threading import Lock
from types import SimpleNamespace
from typing import Annotated

import cv2
import numpy as np
import torch
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from advanced import decode_upload, detection_model, weight_path

router = APIRouter(prefix="/api")
LOCK = Lock()


def tracker_engine():
    """Use the course trackers when their optional packages exist, otherwise the built-in NumPy trackers."""
    if find_spec("deep_sort_realtime") is not None and find_spec("lap") is not None:
        return "deep_sort_realtime"
    return "builtin"


def sequence_capabilities():
    yolo = find_spec("ultralytics") is not None
    return {
        "ch7_track": yolo and weight_path("CV_DETECTION_WEIGHTS", "yolov8n.pt").is_file(),
        "ch8_pose": pose_configuration(yolo) is not None,
    }


def pose_configuration(yolo=True):
    weights = weight_path("CV_POSE_WEIGHTS", "yolov8n-pose.pt")
    if yolo and weights.is_file():
        return "YOLOv8n Pose", weights
    proto = weight_path("CV_OPENPOSE_PROTO", "pose_deploy.prototxt")
    caffe = weight_path("CV_OPENPOSE_WEIGHTS", "pose_iter_584000.caffemodel")
    if hasattr(cv2.dnn, "readNetFromCaffe") and proto.is_file() and caffe.is_file():
        return "OpenPose BODY_25", (proto, caffe)
    return None


EncodedFrame = Annotated[str, Field(max_length=300_000)]


class SequenceRequest(BaseModel):
    frames: list[EncodedFrame] = Field(min_length=1, max_length=75)
    fps: float = Field(5, ge=2, le=10)


def frames_from(request):
    dimensions = None
    for value in request.frames:
        image = decode_upload(value)
        shape = image.shape[:2]
        if max(shape) > 640 or min(shape) < 16 or dimensions is not None and dimensions != shape:
            raise HTTPException(400, "视频采样帧需尺寸一致，长边不超过 640 像素")
        dimensions = shape
        yield image


@router.post("/ch7/track_frames")
def track_sequence(request: SequenceRequest):
    from advanced import DETECT_LOCK

    if not sequence_capabilities()["ch7_track"]:
        raise HTTPException(503, "本机未安装 ultralytics 或缺少 yolov8n.pt 检测权重")
    engine = tracker_engine()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    response = []
    # ByteTrack resets its global ID counter when created. Serialize complete clips.
    with LOCK, DETECT_LOCK:
        detector = detection_model(weight_path("CV_DETECTION_WEIGHTS", "yolov8n.pt"))
        if engine == "deep_sort_realtime":
            from deep_sort_realtime.deepsort_tracker import DeepSort
            from ultralytics.trackers.byte_tracker import BYTETracker

            deep_sort = DeepSort(max_age=20, n_init=2, half=False, embedder_gpu=device.startswith("cuda"))
            byte_track = BYTETracker(SimpleNamespace(track_high_thresh=.25, track_low_thresh=.10, new_track_thresh=.25,
                                                     track_buffer=20, match_thresh=.80, fuse_score=True),
                                     frame_rate=round(request.fps))
            names = {"deep_sort": "Deep SORT", "byte_track": "ByteTrack"}
        else:
            from trackers import ByteTrackLite, SortTracker

            deep_sort, byte_track = SortTracker(max_age=20, min_hits=2), ByteTrackLite(buffer=20)
            names = {"deep_sort": SortTracker.name, "byte_track": ByteTrackLite.name}
        for index, image in enumerate(frames_from(request)):
            boxes = detector.predict(image, conf=.10, classes=[0], imgsz=640, device=device, verbose=False)[0].boxes.cpu()
            if engine == "deep_sort_realtime":
                candidates = [([x1, y1, x2 - x1, y2 - y1], score, "person")
                              for x1, y1, x2, y2, score, _ in boxes.data.tolist() if x2 > x1 and y2 > y1]
                deep = [{"id": int(track.track_id), "box": track.to_ltrb().tolist()}
                        for track in deep_sort.update_tracks(candidates, frame=image)
                        if track.is_confirmed() and track.time_since_update == 0]
                byte = [{"id": int(row[4]), "box": row[:4].tolist()} for row in byte_track.update(boxes.numpy(), image)]
            else:
                detections = boxes.data[:, :5].numpy()
                deep = [{"id": row["id"], "box": row["box"]} for row in deep_sort.update(detections)]
                byte = [{"id": row["id"], "box": row["box"]} for row in byte_track.update(detections)]
            response.append({"time": index / request.fps, "deep_sort": deep, "byte_track": byte})
    return {"width": image.shape[1], "height": image.shape[0], "fps": request.fps, "frames": response,
            "engine": engine, "trackers": names}


@lru_cache(maxsize=1)
def pose_model(path):
    from ultralytics import YOLO

    return YOLO(str(path), task="pose")


@lru_cache(maxsize=1)
def openpose_model(paths):
    proto, weights = paths
    if (str(proto) + str(weights)).isascii():
        return cv2.dnn.readNetFromCaffe(str(proto), str(weights))
    return cv2.dnn.readNetFromCaffe(np.frombuffer(proto.read_bytes(), np.uint8),
                                   np.frombuffer(weights.read_bytes(), np.uint8))


def poses_on_frame(model, image, name, device, imgsz=640):
    if name == "OpenPose BODY_25":
        from pose_association import estimate_body25

        options = []
        for person in estimate_body25(model, image):
            joints = person["coco17"]
            valid = [point for point in joints if point and point[2] >= .15]
            if valid:
                center = np.mean([p[:2] for p in valid], axis=0)
                raw = [point[:2] if point and point[2] >= .15 else None for point in joints]
                xs, ys = [p[0] for p in valid], [p[1] for p in valid]
                options.append((center, float(np.mean([p[2] for p in valid])), raw, [min(xs), min(ys), max(xs), max(ys)]))
        return options
    result = model.predict(image, conf=.25, imgsz=imgsz, device=device, verbose=False)[0].cpu()
    return [(center, float(conf), [[float(x), float(y)] if score >= .25 and (x != 0 or y != 0) else None
                                  for x, y, score in joints.tolist()], box)
            for center, conf, joints, box in zip(result.boxes.xywh[:, :2].numpy(), result.boxes.conf, result.keypoints.data,
                                                 result.boxes.xyxy.tolist())]


class JointKalman:
    """Per-joint constant-velocity Kalman filters with at most two missed predictions."""

    def __init__(self):
        self.filters = [None] * 17
        self.misses = [0] * 17

    def step(self, raw):
        filtered = []
        for index, point in enumerate(raw):
            kalman = self.filters[index]
            if point is None:
                self.misses[index] += 1
                if kalman is None or self.misses[index] > 2:
                    self.filters[index] = None
                    filtered.append(None)
                    continue
            else:
                self.misses[index] = 0
                if kalman is None:
                    kalman = cv2.KalmanFilter(4, 2)
                    kalman.transitionMatrix = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
                    kalman.measurementMatrix = np.eye(2, 4, dtype=np.float32)
                    kalman.processNoiseCov = np.eye(4, dtype=np.float32) * 16
                    kalman.measurementNoiseCov = np.eye(2, dtype=np.float32) * 36
                    kalman.errorCovPost = np.eye(4, dtype=np.float32) * 36
                    kalman.statePost = np.array([[point[0]], [point[1]], [0], [0]], np.float32)
                    self.filters[index] = kalman
                    filtered.append(point)
                    continue
            state = kalman.predict()
            if point is not None:
                state = kalman.correct(np.array(point, np.float32).reshape(2, 1))
            filtered.append(state[:2, 0].astype(float).tolist())
        return filtered


def filter_joints(rows):
    kalman = JointKalman()
    for row in rows:
        row["filtered"] = kalman.step(row["raw"])


@router.post("/ch8/pose_frames")
def pose_sequence(request: SequenceRequest):
    configuration = pose_configuration(find_spec("ultralytics") is not None)
    if configuration is None:
        raise HTTPException(503, "本机未配置 YOLO Pose 或 OpenPose 权重")
    name, asset = configuration
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    rows = []
    reference = None
    with LOCK:
        model = openpose_model(asset) if name == "OpenPose BODY_25" else pose_model(asset)
        for index, image in enumerate(frames_from(request)):
            options = poses_on_frame(model, image, name, device)
            raw = [None] * 17
            if options:
                if reference is None:
                    chosen = max(options, key=lambda option: option[1])
                else:
                    chosen = min(options, key=lambda option: np.linalg.norm(option[0] - reference))
                    if np.linalg.norm(chosen[0] - reference) > .20 * max(image.shape[:2]):
                        chosen = None
                if chosen is not None:
                    reference, _, raw, _ = chosen
            rows.append({"frame": index, "raw": raw})
    filter_joints(rows)
    return {"width": image.shape[1], "height": image.shape[0], "fps": request.fps, "frames": rows, "model": name}


# ---------------------------------------------------------------- 实时摄像头单帧姿态（会话级卡尔曼）

SESSIONS = OrderedDict()
MAX_SESSIONS = 16


class PoseFrameRequest(BaseModel):
    image: str = Field(max_length=2_000_000)
    session_id: str | None = Field(None, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    reset: bool = False


def torso_angle(points):
    """Angle in degrees between the hip-mid -> shoulder-mid vector and the upward vertical (0 = upright)."""
    if not all(points[index] for index in (5, 6, 11, 12)):
        return None
    shoulder = (np.array(points[5]) + np.array(points[6])) / 2
    hip = (np.array(points[11]) + np.array(points[12])) / 2
    dx, dy = shoulder - hip
    length = float(np.hypot(dx, dy))
    if length < 1e-6:
        return None
    return float(np.degrees(np.arccos(np.clip(-dy / length, -1, 1))))


def pose_session(session_id, reset):
    """LRU store of per-client joint filters; at most 16 webcam sessions are kept."""
    key = session_id or "default"
    if reset or key not in SESSIONS:
        SESSIONS[key] = {"kalman": JointKalman(), "reference": None, "frames": 0}
    SESSIONS.move_to_end(key)
    while len(SESSIONS) > MAX_SESSIONS:
        SESSIONS.popitem(last=False)
    return SESSIONS[key]


@router.post("/ch8/pose_frame")
def pose_frame(request: PoseFrameRequest):
    configuration = pose_configuration(find_spec("ultralytics") is not None)
    if configuration is None:
        raise HTTPException(503, "本机未配置 YOLO Pose 或 OpenPose 权重")
    name, asset = configuration
    image = decode_upload(request.image)
    scale = min(1.0, 480 / max(image.shape[:2]))
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    started = time.perf_counter()
    with LOCK:
        session = pose_session(request.session_id, request.reset)
        model = openpose_model(asset) if name == "OpenPose BODY_25" else pose_model(asset)
        options = poses_on_frame(model, image, name, device, imgsz=480)
        chosen = None
        if options:
            reference = session["reference"]
            if reference is not None:
                near = min(options, key=lambda option: np.linalg.norm(option[0] - reference))
                if np.linalg.norm(near[0] - reference) <= .25 * max(image.shape[:2]):
                    chosen = near
            if chosen is None:
                # In front of a webcam the subject is the largest person, not necessarily the most confident one.
                chosen = max(options, key=lambda option: option[1] * max(1.0, (option[3][2] - option[3][0]) * (option[3][3] - option[3][1])))
        raw = chosen[2] if chosen else [None] * 17
        session["reference"] = chosen[0] if chosen else session["reference"]
        filtered = session["kalman"].step(raw)
        session["frames"] += 1
        frame_index = session["frames"]
    angle = torso_angle(filtered)
    return {
        "raw": raw, "filtered": filtered, "box": [round(float(v), 1) for v in chosen[3]] if chosen else None,
        "detected": chosen is not None, "persons": len(options),
        "torso_angle_deg": None if angle is None else round(angle, 1),
        "torso_angle_raw_deg": None if torso_angle(raw) is None else round(torso_angle(raw), 1),
        "width": image.shape[1], "height": image.shape[0], "frame": frame_index, "model": name,
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
    }
