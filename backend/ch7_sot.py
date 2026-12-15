"""Single-object tracking for webcam sessions and sampled clips."""
import math
import shutil
import tempfile
from collections import OrderedDict, deque
from functools import lru_cache
from pathlib import Path
from statistics import median
from threading import Lock
from time import monotonic, perf_counter
from typing import Annotated

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, model_validator

from advanced import WEIGHTS, decode_upload
from ch4_mobilesam import PromptPoint, SegmentPrompt, mobilesam_available, predict_mask
from sequence_labs import EncodedFrame

router = APIRouter(prefix="/api/ch7")
WEIGHT = WEIGHTS / "object_tracking_vittrack_2023sep.onnx"
WEIGHT_LOCK = Lock()
SESSION_LOCK = Lock()
SESSION_TTL = 600
MAX_SESSIONS = 16
MIN_SCORE = 0.25

Coordinate = Annotated[float, Field(ge=0, le=1)]
SessionID = Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")]


class Selection(BaseModel):
    point: tuple[Coordinate, Coordinate] | None = None
    box: tuple[Coordinate, Coordinate, Coordinate, Coordinate] | None = None
    use_sam: bool = True

    @model_validator(mode="after")
    def validate_selection(self):
        if self.box is not None:
            x1, y1, x2, y2 = self.box
            if x1 == x2 or y1 == y2:
                raise ValueError("请拉出有宽度和高度的目标框")
        elif self.point is None:
            raise ValueError("请点选或框选目标")
        return self


class FrameRequest(BaseModel):
    image: str = Field(max_length=2_000_000)
    session_id: SessionID


class InitRequest(FrameRequest, Selection):
    pass


class VideoRequest(Selection):
    frames: list[EncodedFrame] = Field(min_length=1, max_length=120)
    fps: float = Field(5, gt=0, le=120)


def vit_tracker():
    with WEIGHT_LOCK:
        # Windows OpenCV DNN cannot open an ONNX path containing non-ASCII characters.
        target = Path(tempfile.gettempdir()) / "cv_atlas_vittrack.onnx"
        if not str(target).isascii():
            raise OSError("ViTTrack requires an ASCII temporary directory")
        size = WEIGHT.stat().st_size
        if not size:
            raise OSError("ViTTrack weights are empty")
        if not target.is_file() or target.stat().st_size != size:
            with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".onnx", delete=False) as staging:
                with WEIGHT.open("rb") as source:
                    shutil.copyfileobj(source, staging)
            staging_path = Path(staging.name)
            if staging_path.stat().st_size != size:
                raise OSError("ViTTrack weights copy is incomplete")
            staging_path.replace(target)
        params = cv2.TrackerVit_Params()
        params.net = str(target)
        return cv2.TrackerVit_create(params)


@lru_cache(maxsize=1)
def sot_engine():
    try:
        vit_tracker()
    except (AttributeError, OSError, cv2.error):
        return "mil"
    return "vittrack"


def start_tracker(image, box):
    try:
        tracker = vit_tracker()
        if tracker.init(image, box) is not False:
            return tracker, "ViTTrack"
    except (AttributeError, OSError, cv2.error):
        pass
    try:
        tracker = cv2.TrackerMIL_create()
        if tracker.init(image, box) is not False:
            return tracker, "MIL"
    except (AttributeError, cv2.error) as error:
        raise HTTPException(503, "本机无法初始化单目标跟踪器") from error
    raise HTTPException(400, "跟踪器无法锁定这个框，请重新选择")


def pixel_box(x1, y1, x2, y2, width, height):
    x = max(0, min(width - 2, round(min(x1, x2) * width)))
    y = max(0, min(height - 2, round(min(y1, y2) * height)))
    right = min(width, max(x + 2, round(max(x1, x2) * width)))
    bottom = min(height, max(y + 2, round(max(y1, y2) * height)))
    return x, y, right - x, bottom - y


def select_target(request, image, encoded):
    height, width = image.shape[:2]
    if request.box is not None:
        return pixel_box(*request.box, width, height), [], "box", 0.0
    px, py = request.point
    sam_ms = 0.0
    if request.use_sam and mobilesam_available():
        started = perf_counter()
        try:
            prompt = SegmentPrompt(image=encoded, points=[PromptPoint(x=px, y=py, label=1)])
            _, mask, *_ = predict_mask(prompt)
        except (HTTPException, RuntimeError, OSError, cv2.error):
            mask = None
        sam_ms = round((perf_counter() - started) * 1000, 2)
        if mask is not None and 12 <= mask.sum() <= .55 * mask.size:
            count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
            component = labels[round(py * (height - 1)), round(px * (width - 1))]
            if 0 < component < count:
                x, y, w, h, area = map(int, stats[component])
                if area >= 12 and min(w, h) >= 2:
                    contours, _ = cv2.findContours((labels == component).astype(np.uint8),
                                                   cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    contour = max(contours, key=cv2.contourArea)
                    polygon = cv2.approxPolyDP(contour, max(0.5, .012 * cv2.arcLength(contour, True)), True)
                    if len(polygon) >= 3:
                        points = [[round(float(a) / width, 5), round(float(b) / height, 5)]
                                  for a, b in polygon[:, 0]]
                        return (x, y, w, h), points, "sam", sam_ms
    left, top = min(.84, max(0, px - .08)), min(.84, max(0, py - .08))
    return pixel_box(left, top, left + .16, top + .16, width, height), [], "point", sam_ms


class SotSession:
    def __init__(self, image, box):
        self.tracker, self.engine = start_tracker(image, box)
        self.height, self.width = image.shape[:2]
        self.box = box
        self.size = np.array(box[2:], dtype=float)
        center = self.center(box)
        self.history = deque([center], maxlen=120)
        self.misses = 0
        self.lock = Lock()
        self.touched = monotonic()
        self.kalman = cv2.KalmanFilter(4, 2)
        self.kalman.transitionMatrix = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
        self.kalman.measurementMatrix = np.eye(2, 4, dtype=np.float32)
        self.kalman.processNoiseCov = np.diag([1, 1, .5, .5]).astype(np.float32)
        self.kalman.measurementNoiseCov = np.eye(2, dtype=np.float32) * 12
        self.kalman.errorCovPost = np.eye(4, dtype=np.float32) * 25
        self.kalman.statePost = np.array([*center, 0, 0], np.float32).reshape(4, 1)

    @staticmethod
    def center(box):
        x, y, w, h = box
        return x + w / 2, y + h / 2

    def update(self, image):
        if image.shape[:2] != (self.height, self.width):
            raise HTTPException(400, "跟踪帧尺寸与首帧不一致，请重新选定目标")
        started = perf_counter()
        ok, candidate = self.tracker.update(image)
        score = float(self.tracker.getTrackingScore()) if self.engine == "ViTTrack" else float(ok)
        score = max(0.0, min(1.0, score)) if math.isfinite(score) else 0.0
        raw = list(map(float, candidate)) if ok and min(candidate[2:]) > 0 else None
        accepted = raw is not None and score >= MIN_SCORE
        state = self.kalman.predict()
        if accepted:
            self.misses = 0
            state = self.kalman.correct(np.array(self.center(raw), np.float32).reshape(2, 1))
            self.size = .75 * self.size + .25 * np.array(raw[2:])
        else:
            self.misses += 1
        cx, cy, vx, vy = map(float, state[:, 0])
        label = "tracking" if accepted else "predicted" if self.misses <= 10 else "lost"
        filtered = None
        if label != "lost":
            w, h = np.minimum(self.size, [self.width, self.height])
            x = np.clip(cx - w / 2, 0, self.width - w)
            y = np.clip(cy - h / 2, 0, self.height - h)
            filtered = [round(float(value), 2) for value in (x, y, w, h)]
            self.box = filtered
            self.history.append(self.center(filtered))
        return {"engine": self.engine, "ok": accepted, "state": label, "score": round(score, 4),
                "raw_box": raw, "filtered_box": filtered, "velocity": [round(vx, 2), round(vy, 2)],
                "elapsed_ms": round((perf_counter() - started) * 1000, 2)}


SESSIONS: OrderedDict[str, SotSession] = OrderedDict()


def expire_sessions(now):
    while SESSIONS and now - next(iter(SESSIONS.values())).touched >= SESSION_TTL:
        SESSIONS.popitem(last=False)


def decode_frame(encoded):
    image = decode_upload(encoded)
    if min(image.shape[:2]) < 16:
        raise HTTPException(400, "跟踪图像的宽和高至少需要 16 像素")
    return image


@router.post("/sot_init")
def sot_init(request: InitRequest):
    started = perf_counter()
    image = decode_frame(request.image)
    box, polygon, method, sam_ms = select_target(request, image, request.image)
    session = SotSession(image, box)
    with SESSION_LOCK:
        session.touched = monotonic()
        expire_sessions(session.touched)
        SESSIONS[request.session_id] = session
        SESSIONS.move_to_end(request.session_id)
        if len(SESSIONS) > MAX_SESSIONS:
            SESSIONS.popitem(last=False)
    return {"session_id": request.session_id, "engine": session.engine, "init_method": method,
            "width": session.width, "height": session.height, "box": box, "polygon": polygon,
            "sam_ms": sam_ms, "total_ms": round((perf_counter() - started) * 1000, 2)}


@router.post("/sot_step")
def sot_step(request: FrameRequest):
    image = decode_frame(request.image)
    with SESSION_LOCK:
        now = monotonic()
        expire_sessions(now)
        session = SESSIONS.get(request.session_id)
        if session is None:
            raise HTTPException(404, "锁定已过期，请重新选择目标")
        session.touched = now
        SESSIONS.move_to_end(request.session_id)
    with session.lock:
        return {"session_id": request.session_id, **session.update(image)}


@router.post("/sot_video")
def sot_video(request: VideoRequest):
    image = decode_frame(request.frames[0])
    if max(image.shape[:2]) > 640:
        raise HTTPException(400, "视频采样帧长边不超过 640 像素")
    box, polygon, method, sam_ms = select_target(request, image, request.frames[0])
    session = SotSession(image, box)
    rows = [{"frame": 0, "time": 0, "raw": box, "filtered": box, "score": 1.0, "state": "tracking"}]
    times = []
    for index, encoded in enumerate(request.frames[1:], 1):
        result = session.update(decode_frame(encoded))
        rows.append({"frame": index, "time": index / request.fps, "raw": result["raw_box"],
                     "filtered": result["filtered_box"], "score": result["score"], "state": result["state"]})
        times.append(result["elapsed_ms"])
    return {"tracker": session.engine, "width": session.width, "height": session.height, "fps": request.fps,
            "init_method": method, "init_box": box, "init_polygon": polygon, "sam_ms": sam_ms,
            "track_p50_ms": round(median(times), 2) if times else None,
            "tracked_frames": sum(row["state"] == "tracking" for row in rows), "frames": rows}
