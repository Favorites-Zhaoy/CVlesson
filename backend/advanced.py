"""Optional inference endpoints for the detection and recognition labs."""
import base64
import binascii
import io
import os
import time
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
import torch
from fastapi import APIRouter, HTTPException
from PIL import Image, ImageOps
from pydantic import BaseModel, Field

router = APIRouter(prefix="/api")
WEIGHTS = Path(__file__).resolve().parent / "weights"
MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_IMAGE_PIXELS = 16_000_000
DETECT_LOCK = Lock()
FACE_LOCK = Lock()


def weight_path(variable, filename):
    return Path(os.environ.get(variable, str(WEIGHTS / filename))).expanduser()


def inference_capabilities():
    return {
        "ch5_detect": find_spec("ultralytics") is not None and weight_path("CV_DETECTION_WEIGHTS", "yolov8n.pt").is_file(),
        "ch6_embed": all(path.is_file() for path in face_weight_paths()),
    }


def decode_upload(value):
    try:
        prefix, separator, data = value.partition(",")
        if not separator or not prefix.startswith("data:image/") or not prefix.endswith(";base64"):
            raise ValueError("需要使用图片文件")
        if len(data) > 4 * ((MAX_IMAGE_BYTES + 2) // 3):
            raise ValueError("图片超过 8 MiB")
        content = base64.b64decode(data, validate=True)
        if len(content) > MAX_IMAGE_BYTES:
            raise ValueError("图片超过 8 MiB")
        with Image.open(io.BytesIO(content)) as image:
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise ValueError("原图超过 1600 万像素")
            if image.format not in {"JPEG", "PNG", "WEBP", "BMP"}:
                raise ValueError("请使用 JPEG、PNG、WebP 或 BMP 图片")
            image = ImageOps.exif_transpose(image).convert("RGB")
            image.thumbnail((1920, 1920))
            return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    except (OSError, ValueError, binascii.Error, Image.DecompressionBombError) as error:
        raise HTTPException(400, str(error)) from error


def format_boxes(result, offset_x=0, offset_y=0):
    return [
        {"box": [x1 + offset_x, y1 + offset_y, x2 + offset_x, y2 + offset_y],
         "score": float(score), "class_id": int(label), "label": result.names[int(label)]}
        for x1, y1, x2, y2, score, label in result.boxes.data[:, :6].cpu().tolist()
    ]


def tile_starts(length, size, stride):
    last = max(0, length - size)
    return sorted(set(range(0, last + 1, stride)) | {last})


def infer_detection(model, image, threshold, mode, device, *, maximum=300, nms_iou=None):
    height, width = image.shape[:2]
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    options = {"imgsz": 640, "conf": threshold, "device": device, "verbose": False, "max_det": maximum}
    if nms_iou is not None:
        options["iou"] = nms_iou
    if mode == "full":
        boxes = format_boxes(model.predict(image, **options)[0])
        tiles = 1
    else:
        size, stride = 480, 336
        windows = [(x, y) for y in tile_starts(height, size, stride) for x in tile_starts(width, size, stride)]
        boxes = []
        for x, y in windows:
            tile = image[y:y + size, x:x + size]
            result = model.predict(tile, **options)[0]
            boxes.extend(format_boxes(result, x, y))
        # Tile boxes share the source image coordinates. Suppress duplicates within each class.
        if boxes:
            from torchvision.ops import batched_nms

            keep = batched_nms(torch.tensor([row["box"] for row in boxes]),
                               torch.tensor([row["score"] for row in boxes]),
                               torch.tensor([row["class_id"] for row in boxes]), nms_iou if nms_iou is not None else 0.45)
            boxes = [boxes[index] for index in keep[:maximum].tolist()]
        tiles = len(windows)
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
    return {
        "boxes": boxes, "width": width, "height": height, "tiles": tiles,
        "model": Path(model.ckpt_path).name, "device": device,
        "mode": mode, "elapsed_ms": round((time.perf_counter() - start) * 1000, 2),
    }


@lru_cache(maxsize=1)
def detection_model(path):
    from ultralytics import YOLO

    return YOLO(str(path), task="detect")


class DetectionRequest(BaseModel):
    image: str = Field(max_length=12_000_000)
    threshold: float = Field(0.25, ge=0.05, le=0.95)
    nms_iou: float | None = Field(None, ge=0.1, le=0.9)
    mode: str = Field("full", pattern=r"^(full|tiles)$")


@router.post("/ch5/detect")
def detect(request: DetectionRequest):
    path = weight_path("CV_DETECTION_WEIGHTS", "yolov8n.pt")
    if not path.is_file():
        raise HTTPException(503, "本机尚未配置 YOLO 检测权重")
    image = decode_upload(request.image)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    with DETECT_LOCK:
        try:
            model = detection_model(path)
        except ImportError as error:
            raise HTTPException(503, "本机尚未安装 ultralytics") from error
        return infer_detection(model, image, request.threshold, request.mode, device, nms_iou=request.nms_iou)


def face_weight_paths():
    return (weight_path("CV_YUNET_WEIGHTS", "face_detection_yunet_2023mar.onnx"),
            weight_path("CV_SFACE_WEIGHTS", "face_recognition_sface_2021dec.onnx"))


@lru_cache(maxsize=1)
def face_models(detector_path, recognizer_path):
    if os.name == "nt" and not (str(detector_path) + str(recognizer_path)).isascii():
        # OpenCV's Windows path overload cannot open ONNX models in some non-ASCII paths.
        detector = cv2.FaceDetectorYN.create("onnx", np.frombuffer(detector_path.read_bytes(), np.uint8), [],
                                             (320, 320), score_threshold=0.8)
        recognizer = cv2.FaceRecognizerSF.create("onnx", np.frombuffer(recognizer_path.read_bytes(), np.uint8), [])
    else:
        detector = cv2.FaceDetectorYN.create(str(detector_path), "", (320, 320), score_threshold=0.8)
        recognizer = cv2.FaceRecognizerSF.create(str(recognizer_path), "")
    return detector, recognizer


def extract_faces(image, paths):
    """Return normalized descriptors and image-space boxes. Caller holds FACE_LOCK."""
    detector, recognizer = face_models(*paths)
    height, width = image.shape[:2]
    detector.setInputSize((width, height))
    _, faces = detector.detect(image)
    embeddings = []
    if faces is None:
        return embeddings
    for face in sorted(faces, key=lambda row: row[-1], reverse=True)[:24]:
        aligned = recognizer.alignCrop(image, face)
        feature = recognizer.feature(aligned).astype(np.float64).ravel()
        length = np.linalg.norm(feature)
        if not np.isfinite(length) or length <= 0:
            continue
        x, y, w, h = (float(value) for value in face[:4])
        embeddings.append({"box": [max(0, x), max(0, y), min(width, x + w), min(height, y + h)],
                           "embedding": (feature / length).tolist(), "confidence": float(face[-1])})
    return embeddings


class FaceRequest(BaseModel):
    image: str = Field(max_length=12_000_000)


@router.post("/ch6/embeddings")
def embeddings(request: FaceRequest):
    paths = face_weight_paths()
    if not all(path.is_file() for path in paths):
        raise HTTPException(503, "本机尚未配置 YuNet 和 SFace 权重")
    image = decode_upload(request.image)
    with FACE_LOCK:
        try:
            faces = extract_faces(image, paths)
        except (cv2.error, OSError) as error:
            raise HTTPException(503, "本机 OpenCV 无法读取模型或处理此图像，请检查 ONNX 权重和 OpenCV 版本") from error
    return {"faces": faces, "width": image.shape[1], "height": image.shape[0]}
