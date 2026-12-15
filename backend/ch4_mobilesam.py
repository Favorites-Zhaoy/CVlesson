"""MobileSAM prompt inference with a three-image embedding cache."""
import base64
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from importlib.util import find_spec
from threading import Lock
from time import perf_counter
from typing import Literal

import cv2
import numpy as np
import torch
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, FiniteFloat
from torch.nn.functional import interpolate

from advanced import WEIGHTS, decode_image_rgb, upload_bytes

router = APIRouter(prefix="/api/ch4")
WEIGHT = WEIGHTS / "mobile_sam.pt"
SIZE = 1024
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
LOCK = Lock()


@dataclass
class EncodedImage:
    embedding: torch.Tensor
    rgb: np.ndarray
    resized_shape: tuple[int, int]


IMAGES: OrderedDict[bytes, EncodedImage] = OrderedDict()
BACKGROUND_RGB = {
    "bg_blue": (56, 132, 224),
    "bg_red": (210, 48, 48),
    "bg_white": (250, 250, 248),
}


def mobilesam_available():
    return WEIGHT.is_file() and find_spec("ultralytics") is not None


@lru_cache(maxsize=1)
def load_model():
    if not mobilesam_available():
        raise HTTPException(503, "MobileSAM 需要 ultralytics 与 backend/weights/mobile_sam.pt。")
    try:
        from ultralytics.models.sam.build import build_sam

        return build_sam(str(WEIGHT)).to(DEVICE).eval()
    except (ImportError, RuntimeError, OSError) as error:
        raise HTTPException(503, "MobileSAM 加载失败，请检查本机依赖与权重。") from error


class PromptPoint(BaseModel):
    x: FiniteFloat
    y: FiniteFloat
    label: Literal[0, 1]


class SegmentPrompt(BaseModel):
    image: str = Field(max_length=12_000_000)
    points: list[PromptPoint] = Field(default_factory=list, max_length=64)
    box: tuple[FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat] | None = None
    view: Literal["cutout", "bg_blue", "bg_red", "bg_white", "blur", "color_pop", "inpaint", "overlay"] = "overlay"
    feather: int = Field(default=3, ge=0, le=16)
    blur_strength: int = Field(default=18, ge=4, le=45)


def as_pixels(coords, width, height):
    # A point or box with all coordinates in [0, 1] uses normalized coordinates.
    coords = np.asarray(coords, dtype=np.float64).reshape(-1, 2)
    bounds = np.array([width, height])
    if np.any(coords < 0):
        raise HTTPException(422, "提示坐标超出图像范围。")
    if np.all(coords <= 1):
        return coords * (bounds - 1)
    if np.any(coords >= bounds):
        raise HTTPException(422, "提示坐标超出图像范围。")
    return coords


def prompt_tensors(request, width, height, resized_shape):
    scale = np.array([resized_shape[1] / width, resized_shape[0] / height])
    points = None
    if request.points:
        coords = np.stack([as_pixels([p.x, p.y], width, height)[0] for p in request.points])
        points = (torch.as_tensor(coords * scale, device=DEVICE, dtype=torch.float32)[None],
                  torch.tensor([[p.label for p in request.points]], device=DEVICE))
    box = None
    if request.box is not None:
        corners = as_pixels(request.box, width, height)
        low, high = corners.min(axis=0), corners.max(axis=0)
        if np.any(high <= low):
            raise HTTPException(422, "提示框需要有有效的宽度和高度。")
        box = torch.as_tensor(np.r_[low * scale, high * scale], device=DEVICE, dtype=torch.float32)[None]
    return points, box


def elapsed_ms(started):
    return (perf_counter() - started) * 1000


def encode_image(model, rgb, resized_shape):
    h, w = resized_shape
    resized = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR)
    tensor = torch.from_numpy(resized).to(DEVICE).permute(2, 0, 1).float()
    tensor = (tensor - model.pixel_mean) / model.pixel_std
    tensor = torch.nn.functional.pad(tensor, (0, SIZE - w, 0, SIZE - h))[None]
    if DEVICE.type == "cuda":
        torch.cuda.synchronize(DEVICE)
    started = perf_counter()
    embedding = model.image_encoder(tensor)
    if DEVICE.type == "cuda":
        torch.cuda.synchronize(DEVICE)
    return EncodedImage(embedding, rgb, resized_shape), elapsed_ms(started)


def decode_prompt(model, encoded, points, box):
    if DEVICE.type == "cuda":
        torch.cuda.synchronize(DEVICE)
    started = perf_counter()
    sparse, dense = model.prompt_encoder(points=points, boxes=box, masks=None)
    masks, scores = model.mask_decoder(
        image_embeddings=encoded.embedding, image_pe=model.prompt_encoder.get_dense_pe(),
        sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense,
        multimask_output=box is None and points[0].shape[1] == 1,
    )
    if DEVICE.type == "cuda":
        torch.cuda.synchronize(DEVICE)
    decoder_ms = elapsed_ms(started)
    best = int(scores[0].argmax())
    h, w = encoded.resized_shape
    mask = interpolate(masks[:, best:best + 1], (SIZE, SIZE), mode="bilinear", align_corners=False)[..., :h, :w]
    mask = interpolate(mask, encoded.rgb.shape[:2], mode="bilinear", align_corners=False)[0, 0]
    return (mask > model.mask_threshold).cpu().numpy(), float(scores[0, best].clamp(0, 1)), decoder_ms


def render_view(rgb, mask, view, feather=3, blur_strength=18):
    binary = mask.astype(np.uint8) * 255
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if view == "overlay":
        pixels = bgr
        pixels[mask] = (pixels[mask] * 0.58 + np.array([0, 77, 255]) * 0.42).astype(np.uint8)
        contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(pixels, contours, -1, (216, 78, 29), max(1, max(rgb.shape[:2]) // 450), cv2.LINE_AA)
    elif view == "inpaint":
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        dilated_mask = cv2.dilate(binary, kernel)
        pixels = cv2.inpaint(bgr, dilated_mask, 5, cv2.INPAINT_TELEA)
    else:
        alpha = binary
        if feather > 0:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
            alpha = cv2.GaussianBlur(closed, (0, 0), max(0.6, feather * 0.55))
        if view == "cutout":
            pixels = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)
            pixels[alpha == 0] = 0
            pixels[:, :, 3] = alpha
        else:
            if view == "blur":
                background = cv2.GaussianBlur(bgr, (0, 0), blur_strength)
            elif view == "color_pop":
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                background = (gray * 0.85).astype(np.uint8)[..., None]
            else:
                background = np.array(BACKGROUND_RGB[view][::-1], dtype=np.uint8)
            weight = alpha[..., None].astype(np.uint16)
            pixels = ((bgr * weight + background * (255 - weight) + 127) // 255).astype(np.uint8)
    ok, png = cv2.imencode(".png", pixels, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise HTTPException(500, "无法编码分割结果。")
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


@torch.inference_mode()
def predict_mask(request):
    if not request.points and request.box is None:
        raise HTTPException(422, "请至少提供一个点或一个框。")
    content = upload_bytes(request.image)
    key = sha256(content).digest()
    with LOCK:
        encoded = IMAGES.get(key)
        cached = encoded is not None
        rgb = encoded.rgb if cached else decode_image_rgb(content)
        height, width = rgb.shape[:2]
        ratio = SIZE / max(height, width)
        resized = (max(1, round(height * ratio)), max(1, round(width * ratio)))
        points, box = prompt_tensors(request, width, height, resized)
        model = load_model()
        encoder_ms = 0.0
        if encoded is None:
            encoded, encoder_ms = encode_image(model, rgb, resized)
            IMAGES[key] = encoded
            if len(IMAGES) > 3:
                IMAGES.popitem(last=False)
        IMAGES.move_to_end(key)
        mask, score, decoder_ms = decode_prompt(model, encoded, points, box)
    return rgb, mask, score, cached, encoder_ms, decoder_ms


@router.post("/mobilesam")
def segment(request: SegmentPrompt):
    started = perf_counter()
    rgb, mask, score, cached, encoder_ms, decoder_ms = predict_mask(request)
    height, width = rgb.shape[:2]
    result = render_view(rgb, mask, request.view, request.feather, request.blur_strength)
    return {"result_image": result, "iou_score": round(score, 4), "foreground_pct": round(100 * mask.mean(), 2),
            "encoder_cached": cached, "encoder_ms": round(encoder_ms, 2), "decoder_ms": round(decoder_ms, 2),
            "total_ms": round(elapsed_ms(started), 2), "width": width, "height": height}
