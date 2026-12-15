"""Optional inference endpoints for the detection and recognition labs."""
import base64
import binascii
import io
import os
import socket
import time
from collections import Counter
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
from threading import Lock
from urllib.parse import urlparse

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
FASTER_RCNN_URL = "https://download.pytorch.org/models/fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth"
HAAR_FACE = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"


def weight_path(variable, filename):
    return Path(os.environ.get(variable, str(WEIGHTS / filename))).expanduser()


def cached_torch_weight(url):
    """True when torchvision would load this checkpoint from the local hub cache without downloading."""
    return (Path(torch.hub.get_dir()) / "checkpoints" / Path(urlparse(url).path).name).is_file()


def inference_capabilities():
    return {
        "ch5_detect": find_spec("ultralytics") is not None and weight_path("CV_DETECTION_WEIGHTS", "yolov8n.pt").is_file(),
        "ch5_viola_jones": Path(HAAR_FACE).is_file(),
        "ch5_faster_rcnn": cached_torch_weight(FASTER_RCNN_URL),
        "ch6_embed": all(path.is_file() for path in face_weight_paths()),
    }


def upload_bytes(value):
    try:
        prefix, separator, data = value.partition(",")
        if not separator or not prefix.startswith("data:image/") or not prefix.endswith(";base64"):
            raise ValueError("需要使用图片文件")
        if len(data) > 4 * ((MAX_IMAGE_BYTES + 2) // 3):
            raise ValueError("图片超过 8 MiB")
        content = base64.b64decode(data, validate=True)
        if len(content) > MAX_IMAGE_BYTES:
            raise ValueError("图片超过 8 MiB")
        return content
    except (ValueError, binascii.Error) as error:
        raise HTTPException(400, str(error)) from error


def decode_image_rgb(content):
    try:
        with Image.open(io.BytesIO(content)) as image:
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise ValueError("原图超过 1600 万像素")
            if image.format not in {"JPEG", "PNG", "WEBP", "BMP"}:
                raise ValueError("请使用 JPEG、PNG、WebP 或 BMP 图片")
            image = ImageOps.exif_transpose(image).convert("RGB")
            image.thumbnail((1920, 1920))
            return np.asarray(image)
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        raise HTTPException(400, str(error)) from error


def decode_upload(value):
    return cv2.cvtColor(decode_image_rgb(upload_bytes(value)), cv2.COLOR_RGB2BGR)


def encode_jpeg(image, quality=85):
    ok, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(buffer.tobytes()).decode("ascii") if ok else None


def format_boxes(result, offset_x=0, offset_y=0):
    return [
        {"box": [x1 + offset_x, y1 + offset_y, x2 + offset_x, y2 + offset_y],
         "score": float(score), "class_id": int(label), "label": result.names[int(label)]}
        for x1, y1, x2, y2, score, label in result.boxes.data[:, :6].cpu().tolist()
    ]


def tile_starts(length, size, stride):
    last = max(0, length - size)
    return sorted(set(range(0, last + 1, stride)) | {last})


def suppress(boxes, nms_iou, maximum=300):
    """Class-wise NMS over boxes that share one image coordinate system."""
    if not boxes:
        return boxes
    from torchvision.ops import batched_nms

    keep = batched_nms(torch.tensor([row["box"] for row in boxes], dtype=torch.float32),
                       torch.tensor([row["score"] for row in boxes], dtype=torch.float32),
                       torch.tensor([row["class_id"] for row in boxes]), nms_iou)
    return [boxes[index] for index in keep[:maximum].tolist()]


def run_tiled(predict, image, mode, nms_iou, maximum=300):
    """Apply `predict(image) -> boxes` to the full image or to 480 px tiles with stride 336."""
    if mode == "full":
        return predict(image), 1
    height, width = image.shape[:2]
    size, stride = 480, 336
    windows = [(x, y) for y in tile_starts(height, size, stride) for x in tile_starts(width, size, stride)]
    boxes = []
    for x, y in windows:
        for row in predict(image[y:y + size, x:x + size]):
            x1, y1, x2, y2 = row["box"]
            boxes.append({**row, "box": [x1 + x, y1 + y, x2 + x, y2 + y]})
    # Tile boxes share the source image coordinates. Suppress duplicates within each class.
    return suppress(boxes, nms_iou if nms_iou is not None else 0.45, maximum), len(windows)


def infer_detection(model, image, threshold, mode, device, *, maximum=300, nms_iou=None):
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    options = {"imgsz": 640, "conf": threshold, "device": device, "verbose": False, "max_det": maximum}
    if nms_iou is not None:
        options["iou"] = nms_iou
    boxes, tiles = run_tiled(lambda part: format_boxes(model.predict(part, **options)[0]), image, mode, nms_iou, maximum)
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
    height, width = image.shape[:2]
    return {
        "boxes": boxes, "width": width, "height": height, "tiles": tiles,
        "model": Path(model.ckpt_path).name, "device": device,
        "mode": mode, "elapsed_ms": round((time.perf_counter() - start) * 1000, 2),
    }


@lru_cache(maxsize=1)
def detection_model(path):
    from ultralytics import YOLO

    return YOLO(str(path), task="detect")


@lru_cache(maxsize=1)
def faster_rcnn_model(device):
    import torchvision.models.detection as detection

    weights = detection.FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    previous = socket.getdefaulttimeout()
    try:
        if not cached_torch_weight(FASTER_RCNN_URL):
            socket.setdefaulttimeout(30)
        model = detection.fasterrcnn_resnet50_fpn_v2(weights=weights, box_score_thresh=0.05).to(device).eval()
    finally:
        socket.setdefaulttimeout(previous)
    return model, weights.meta["categories"]


@lru_cache(maxsize=1)
def haar_cascade():
    cascade = cv2.CascadeClassifier(HAAR_FACE)
    if cascade.empty():
        raise RuntimeError("OpenCV 未附带 Haar 人脸级联文件")
    return cascade


def faster_rcnn_predictor(threshold, nms_iou, device):
    try:
        model, categories = faster_rcnn_model(device)
    except Exception as error:
        raise HTTPException(503, "Faster R-CNN R50-FPN v2 权重未缓存且当前无法联网下载（约 170 MB），请联网后重试。") from error

    def predict(part):
        tensor = torch.from_numpy(cv2.cvtColor(part, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float().div(255).to(device)
        with torch.inference_mode():
            output = model([tensor])[0]
        rows = [{"box": box, "score": float(score), "class_id": int(label), "label": categories[int(label)]}
                for box, score, label in zip(output["boxes"].cpu().tolist(), output["scores"].cpu(), output["labels"].cpu())
                if score >= threshold]
        return suppress(rows, nms_iou) if nms_iou is not None else rows

    return predict


def viola_jones_predictor(scale_factor, min_neighbors):
    cascade = haar_cascade()

    def predict(part):
        gray = cv2.equalizeHist(cv2.cvtColor(part, cv2.COLOR_BGR2GRAY))
        found = cascade.detectMultiScale(gray, scaleFactor=scale_factor, minNeighbors=min_neighbors, minSize=(20, 20))
        # A Haar cascade returns accepted windows without a calibrated probability.
        return [{"box": [float(x), float(y), float(x + w), float(y + h)], "score": 1.0, "class_id": 0, "label": "face"}
                for x, y, w, h in found]

    return predict


def mark_new_from_tiles(tiled, full, minimum_iou=0.5):
    """Flag tile boxes that no same-class full-image box overlaps by at least `minimum_iou`."""
    from torchvision.ops import box_iou

    for row in tiled:
        same = [other["box"] for other in full if other["label"] == row["label"]]
        best = float(box_iou(torch.tensor([row["box"]]), torch.tensor(same)).max()) if same else 0.0
        row["new_from_tiles"] = best < minimum_iou
    return sum(row["new_from_tiles"] for row in tiled)


class DetectionRequest(BaseModel):
    image: str = Field(max_length=12_000_000)
    threshold: float = Field(0.25, ge=0.05, le=0.95)
    nms_iou: float | None = Field(None, ge=0.1, le=0.9)
    mode: str = Field("full", pattern=r"^(full|tiles)$")
    model: str = Field("yolov8n", pattern=r"^(yolov8n|viola_jones|faster_rcnn)$")
    scale_factor: float = Field(1.1, ge=1.01, le=1.5)
    min_neighbors: int = Field(5, ge=1, le=20)


DETECTOR_NAMES = {"yolov8n": "YOLOv8n", "faster_rcnn": "Faster R-CNN R50-FPN v2", "viola_jones": "Viola–Jones Haar 级联"}


@router.post("/ch5/detect")
def detect(request: DetectionRequest):
    image = decode_upload(request.image)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    mode = "full" if request.model == "viola_jones" else request.mode  # the cascade already scans every scale
    with DETECT_LOCK:
        if request.model == "yolov8n":
            path = weight_path("CV_DETECTION_WEIGHTS", "yolov8n.pt")
            if not path.is_file():
                raise HTTPException(503, "本机尚未配置 YOLO 检测权重")
            try:
                model = detection_model(path)
            except ImportError as error:
                raise HTTPException(503, "本机尚未安装 ultralytics") from error
            result = infer_detection(model, image, request.threshold, mode, device, nms_iou=request.nms_iou)
            full = (infer_detection(model, image, request.threshold, "full", device, nms_iou=request.nms_iou)
                    if mode == "tiles" else None)
        else:
            predict = (faster_rcnn_predictor(request.threshold, request.nms_iou, device) if request.model == "faster_rcnn"
                       else viola_jones_predictor(request.scale_factor, request.min_neighbors))
            started = time.perf_counter()
            boxes, tiles = run_tiled(predict, image, mode, request.nms_iou)
            elapsed = round((time.perf_counter() - started) * 1000, 2)
            result = {"boxes": boxes, "width": image.shape[1], "height": image.shape[0], "tiles": tiles,
                      "model": DETECTOR_NAMES[request.model], "device": "cpu" if request.model == "viola_jones" else device,
                      "mode": mode, "elapsed_ms": elapsed}
            full = None
            if mode == "tiles":
                started = time.perf_counter()
                full = {"boxes": run_tiled(predict, image, "full", request.nms_iou)[0],
                        "elapsed_ms": round((time.perf_counter() - started) * 1000, 2)}
    result["detector"] = request.model
    result["class_counts"] = dict(Counter(row["label"] for row in result["boxes"]).most_common())
    if full is not None:
        result["new_count"] = mark_new_from_tiles(result["boxes"], full["boxes"])
        result["full_count"] = len(full["boxes"])
        result["full_elapsed_ms"] = full["elapsed_ms"]
    return result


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


def extract_faces(image, paths, crops=False):
    """Return normalized descriptors, image-space boxes and the five YuNet landmarks. Caller holds FACE_LOCK."""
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
        row = {"box": [max(0, x), max(0, y), min(width, x + w), min(height, y + h)],
               "embedding": (feature / length).tolist(), "confidence": float(face[-1]),
               # YuNet order: right eye, left eye, nose tip, right mouth corner, left mouth corner.
               "landmarks": [[float(face[4 + 2 * k]), float(face[5 + 2 * k])] for k in range(5)]}
        if crops:
            row["aligned_crop"] = encode_jpeg(aligned)
        embeddings.append(row)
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
            faces = extract_faces(image, paths, crops=True)
        except (cv2.error, OSError) as error:
            raise HTTPException(503, "本机 OpenCV 无法读取模型或处理此图像，请检查 ONNX 权重和 OpenCV 版本") from error
    return {"faces": faces, "width": image.shape[1], "height": image.shape[0],
            "landmark_order": ["右眼", "左眼", "鼻尖", "右嘴角", "左嘴角"]}
