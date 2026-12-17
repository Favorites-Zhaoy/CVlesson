"""Ch.5 bin detection, uncertainty gating, and grasp planning."""

import math
import time
from functools import lru_cache
from threading import Lock
from typing import Literal

import cv2
import torch
from fastapi import APIRouter, HTTPException
from PIL import Image
from pydantic import BaseModel, Field

from advanced import WEIGHTS, decode_upload, format_boxes
from ch3_clip import CLIP_LOCK, clip_cached, load_clip

router = APIRouter(prefix="/api/ch5")
ModelKey = Literal["yolo44", "yolo6", "yolo4"]
MaterialHint = Literal["none", "metal", "plastic_paper", "organic_wet", "battery_chem"]
DEFAULT_MODEL: ModelKey = "yolo44"
MODEL_PATHS = {key: WEIGHTS / f"garbage_{key}.pt" for key in ("yolo6", "yolo44", "yolo4")}
MODEL_LOCK = Lock()
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
COMPETITOR_IOU = 0.45
CLIP_BATCH_SIZE = 16

# Dict order determines ties; the browser uses the same order.
BINS = {
    "recyclable": ("可回收物", "清空残留并保持干燥后投至可回收物仓。"),
    "hazardous": ("有害垃圾", "保留包装并防止破损、漏液，单独投至有害垃圾仓。"),
    "kitchen": ("厨余垃圾", "先沥干水分并去除外包装，再投至厨余垃圾仓。"),
    "other": ("其他垃圾", "倒净残留后投至其他垃圾仓，碎片先包好。"),
}
SAFETY_ORDER = {key: order for order, key in enumerate(("hazardous", "recyclable", "kitchen", "other"))}
FINE_CLASSES = {
    "hazardous": ("干电池", "过期药物", "软膏", "充电宝"),
    "kitchen": ("剩饭剩菜", "果皮果肉", "茶叶渣", "菜帮菜叶", "蛋壳", "鱼骨"),
    "other": ("一次性快餐盒", "垃圾桶", "大骨头", "污损塑料", "污损用纸", "烟蒂", "牙签", "筷子", "花盆", "陶瓷器皿"),
    "recyclable": ("书籍纸张", "包", "塑料器皿", "塑料玩具", "塑料衣架", "快递纸袋", "插头电线", "旧衣服", "易拉罐", "枕头",
                   "毛绒玩具", "洗护用品", "玻璃器皿", "砧板", "纸盒纸箱", "调料瓶", "酒瓶", "金属厨具", "金属器皿", "金属食品罐",
                   "锅", "鞋", "食用油桶", "饮料瓶"),
}
LABEL_BINS = {label: key for key, labels in FINE_CLASSES.items() for label in labels}
COARSE_LABEL_BINS = {f"{key} waste": key for key in BINS}
MATERIAL_CLASSES = {
    "biodegradable": ("厨余果蔬", "kitchen", "沥干水分后投入绿色厨余垃圾桶。"),
    "cardboard": ("纸板纸箱", "recyclable", "拆扁叠放后投入蓝色可回收物桶。"),
    "glass": ("玻璃制品", "recyclable", "清空内容物，轻放入蓝色可回收物桶。"),
    "metal": ("金属罐器", "recyclable", "清空内容物并压扁后投入蓝色可回收物桶。"),
    "paper": ("废纸纸杯", "recyclable", "保持干燥后投入蓝色可回收物桶。沾有油污时改投其他垃圾。"),
    "plastic": ("塑料瓶盒", "recyclable", "清空内容物并压扁后投入蓝色可回收物桶。"),
}
LABEL_TIPS = {
    "干电池": "完整电池单独投放，漏液电池先密封。",
    "过期药物": "保留药品包装，密封后投至有害垃圾仓。",
    "软膏": "拧紧管盖以防漏液，连同外包装单独投放。",
    "充电宝": "勿挤压或拆解，单独投至有害垃圾仓。",
    "易拉罐": "倒空残液，条件允许时压扁后投至可回收物仓。",
    "陶瓷器皿": "先包好碎片，再投至其他垃圾仓。",
    "饮料瓶": "清空并简单冲洗，再投至可回收物仓。",
}
MODEL_CLASSES = {
    "yolo6": MATERIAL_CLASSES,
    "yolo44": {label: (label, key, LABEL_TIPS.get(label, BINS[key][1])) for label, key in LABEL_BINS.items()},
    "yolo4": {label: (label, key, BINS[key][1]) for label, key in COARSE_LABEL_BINS.items()},
}
SENSOR_PRIORS = {
    "metal": {"recyclable": .72, "hazardous": .20, "kitchen": .02, "other": .06},
    "plastic_paper": {"recyclable": .62, "hazardous": .05, "kitchen": .03, "other": .30},
    "organic_wet": {"recyclable": .04, "hazardous": .02, "kitchen": .82, "other": .12},
    "battery_chem": {"recyclable": .08, "hazardous": .84, "kitchen": .02, "other": .06},
}
PROMPTS = {
    "recyclable": ("an aluminum soda can or a metal food tin", "an empty plastic beverage bottle or container",
                   "a dry cardboard box or clean paper", "an empty glass bottle or glass jar"),
    "hazardous": ("a cylindrical AA dry battery", "a silver blister pack of medicine pills",
                  "a tube of medicinal ointment", "a used lithium battery or power bank"),
    "kitchen": ("fruit peel and vegetable scraps", "leftover food and wet tea leaves",
                "broken eggshells or fish bones", "discarded fruit and vegetables"),
    "other": ("a greasy stained paper cup", "a brick or a rough stone",
              "dirty plastic or broken ceramic", "used disposable tissues"),
}


class GarbageRequest(BaseModel):
    image: str = Field(max_length=12_000_000)
    model: ModelKey = DEFAULT_MODEL
    conf: float = Field(.25, ge=0, le=1)
    nms_iou: float = Field(.45, ge=0, le=1)
    tau_c: float = Field(.55, ge=0, le=1)
    tau_d: float = Field(.15, ge=0, le=1)
    multimodal: bool = True
    material_hint: MaterialHint = "none"


def garbage_capabilities():
    return {f"ch5_garbage{key.removeprefix('yolo')}": path.is_file() for key, path in MODEL_PATHS.items()}


@lru_cache(maxsize=len(MODEL_PATHS))
def load_detector(key):
    from ultralytics import YOLO

    path = MODEL_PATHS[key]
    if not path.is_file():
        raise HTTPException(503, f"缺少垃圾检测权重 {path.name}")
    model = YOLO(str(path), task="detect")
    if set(model.names.values()) != MODEL_CLASSES[key].keys():
        raise HTTPException(503, f"{path.name} 的类别表与分拣仓位映射不一致")
    return model


def box_iou(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0


def detect_candidates(image, model_key, conf):
    """Preserve low-score competitors before applying the user's Conf and class-wise NMS."""
    with MODEL_LOCK:
        detector = load_detector(model_key)
        started = time.perf_counter()
        result = detector.predict(image, conf=min(conf, .08), iou=1.0, agnostic_nms=False,
                                  device=DEVICE, max_det=1000, verbose=False)[0]
        raw = sorted(format_boxes(result), key=lambda row: -row["score"])
        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    candidates = []
    classes = MODEL_CLASSES[model_key]
    for row in raw:
        x1, y1, x2, y2 = row["box"]
        if x2 <= x1 or y2 <= y1 or row["score"] < conf:
            continue
        raw_label = row["label"]
        competitor = next((other for other in raw if other["label"] != raw_label
                           and box_iou(row["box"], other["box"]) >= COMPETITOR_IOU), None)
        label, vision_bin, tip = classes[raw_label]
        candidates.append({
            "box": row["box"], "label": label, "score": row["score"], "vision_bin": vision_bin,
            "second_score": competitor["score"] if competitor else 0.0,
            "second_bin": classes[competitor["label"]][1] if competitor else None,
            "tip": tip,
            "clip_probs": None, "clip_top_bin": None, "clip_top_score": None,
        })
    return candidates, elapsed_ms


def filter_candidates(candidates, conf, nms_iou):
    kept = []
    for row in sorted(candidates, key=lambda row: -row["score"]):
        if row["score"] >= conf and not any(other["label"] == row["label"] and box_iou(other["box"], row["box"]) > nms_iou
                                            for other in kept):
            kept.append(row)
    return kept


def crop_with_context(rgb, box):
    x1, y1, x2, y2 = box
    dx, dy = .12 * (x2 - x1), .12 * (y2 - y1)
    height, width = rgb.shape[:2]
    return Image.fromarray(rgb[max(0, math.floor(y1 - dy)):min(height, math.ceil(y2 + dy)),
                               max(0, math.floor(x1 - dx)):min(width, math.ceil(x2 + dx))])


@lru_cache(maxsize=1)
def clip_text_features(model, processor):
    prompts = [f"a close-up photo of {prompt}" for key in BINS for prompt in PROMPTS[key]]
    tokens = processor(text=prompts, return_tensors="pt", padding=True, truncation=True).to(model.device)
    return torch.nn.functional.normalize(model.get_text_features(**tokens), dim=-1)


def score_clip_crops(image, candidates):
    """Score every candidate in bounded batches using Ch.3's cached CLIP model."""
    if not candidates or not clip_cached():
        return 0.0
    with CLIP_LOCK:
        model, processor = load_clip()
        started = time.perf_counter()
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        with torch.inference_mode():
            text_features = clip_text_features(model, processor)
            prompt_counts = [len(PROMPTS[key]) for key in BINS]
            for start in range(0, len(candidates), CLIP_BATCH_SIZE):
                batch = candidates[start:start + CLIP_BATCH_SIZE]
                crops = [crop_with_context(rgb, row["box"]) for row in batch]
                inputs = processor(images=crops, return_tensors="pt").to(model.device)
                features = torch.nn.functional.normalize(model.get_image_features(**inputs), dim=-1)
                scores = model.logit_scale.exp() * features @ text_features.T
                per_bin = torch.stack([part.amax(dim=1) for part in scores.split(prompt_counts, dim=1)], dim=1)
                for row, probs in zip(batch, per_bin.softmax(dim=1).cpu().tolist()):
                    row["clip_probs"] = dict(zip(BINS, probs))
                    row["clip_top_bin"] = max(BINS, key=row["clip_probs"].get)
                    row["clip_top_score"] = row["clip_probs"][row["clip_top_bin"]]
        return round((time.perf_counter() - started) * 1000, 2)


def gate(score, margin, tau_c, tau_d):
    return "review" if score < tau_c or margin < tau_d else "auto_sort"


def vision_weight(score):
    return min(.72, max(.30, .25 + .50 * score))


def vision_probs(row):
    assigned = {row["vision_bin"]: row["score"]}
    if row["second_bin"] is not None:
        key = row["second_bin"]
        assigned[key] = assigned.get(key, 0) + row["second_score"]
    remaining = max(0, 1 - sum(assigned.values())) / (len(BINS) - len(assigned))
    scores = {key: assigned.get(key, remaining) for key in BINS}
    total = 0.0
    for score in scores.values():
        total += score
    return {key: value / total for key, value in scores.items()}


def fuse_probs(vision, clip, sensor, raw_v):
    raw_c = 1.0 - raw_v if clip else 0.0
    raw_s = .28 if sensor else 0.0
    total = raw_v + raw_c + raw_s
    wv, wc, ws = raw_v / total, raw_c / total, raw_s / total
    fused = {key: wv * vision[key] + wc * (clip[key] if clip else 0) + ws * (sensor[key] if sensor else 0) for key in BINS}
    return fused, {"vision": wv, "clip": wc, "sensor": ws}


def decide_items(candidates, width, height, tau_c, tau_d, multimodal=False, material_hint="none"):
    """Equations 3-1 and 3-2; mirrored by src/lib/garbageDecision.ts."""
    items = []
    sensor = SENSOR_PRIORS.get(material_hint) if multimodal else None
    for row in candidates:
        score = row["score"]
        margin = max(0.0, score - row["second_score"])
        vision_decision = gate(score, margin, tau_c, tau_d)
        vision = vision_probs(row)
        clip = row["clip_probs"] if multimodal else None
        raw_v = vision_weight(score) if multimodal else 1.0
        fused, weights = fuse_probs(vision, clip, sensor, raw_v)
        ranked = sorted(BINS, key=lambda key: -fused[key])
        fused_bin, second = ranked[:2]
        fused_score = fused[fused_bin]
        fused_margin = fused_score - fused[second]
        fused_decision = gate(fused_score, fused_margin, tau_c, tau_d)
        x1, y1, x2, y2 = row["box"]
        size = [(x2 - x1) / width, (y2 - y1) / height]
        items.append({**row, "vision_probs": vision, "vision_margin": margin, "vision_decision": vision_decision,
                      "uncertain": vision_decision == "review", "decision": vision_decision,
                      "weights": weights, "fused_probs": fused,
                      "fused_bin": fused_bin, "fused_score": fused_score, "fused_margin": fused_margin,
                      "fused_decision": fused_decision, "rescued": multimodal and vision_decision == "review" and fused_decision == "auto_sort",
                      "bin_corrected": multimodal and fused_bin != row["vision_bin"],
                      "center": [(x1 + x2) / (2 * width), (y1 + y2) / (2 * height)], "size": size,
                      "gripper_mm": math.floor(25 + 70 * min(1, *size) + .5)})
    return items


def grasp_action(row, decision, multimodal, material_hint, tau_c, tau_d):
    if decision == "review":
        if not multimodal:
            return "单视觉置信不足，建议开启 CLIP 修缮"
        if material_hint == "none":
            return "缺少 4×4 材质传感模块，需硬件复核"
        return "置信度偏低，人工复核"
    if row["rescued"] or row["bin_corrected"]:
        if row["weights"]["sensor"] > 0:
            baseline, _ = fuse_probs(row["vision_probs"], row["clip_probs"], None, vision_weight(row["score"]))
            first, second = sorted(BINS, key=lambda key: -baseline[key])[:2]
            if first != row["fused_bin"] or gate(baseline[first], baseline[first] - baseline[second], tau_c, tau_d) == "review":
                return "多模态融合自动投放"
        if row["clip_probs"]:
            return "CLIP 修缮后自动投放"
    return "自动抓取投放"


def grasp_queue(items, multimodal, material_hint="none", tau_c=.55, tau_d=.15):
    queue = []
    for index, row in enumerate(items):
        key = row["fused_bin"] if multimodal else row["vision_bin"]
        decision = row["fused_decision"] if multimodal else row["vision_decision"]
        score = row["fused_score"] if multimodal else row["score"]
        queue.append((score, {"item_index": index, "label": row["label"], "bin": key, "decision": decision,
                              "center": row["center"], "gripper_mm": row["gripper_mm"],
                              "action": grasp_action(row, decision, multimodal, material_hint, tau_c, tau_d),
                              "tip": row["tip"] if key == row["vision_bin"] else BINS[key][1]}))
    queue.sort(key=lambda entry: (entry[1]["decision"] == "review", SAFETY_ORDER[entry[1]["bin"]], -entry[0]))
    return [{"step": step, **row} for step, (_, row) in enumerate(queue, 1)]


@router.post("/garbage_detect")
def garbage_detect(request: GarbageRequest):
    image = decode_upload(request.image)
    height, width = image.shape[:2]
    candidates, elapsed_ms = detect_candidates(image, request.model, request.conf)
    kept = filter_candidates(candidates, request.conf, request.nms_iou)
    clip_ms = score_clip_crops(image, kept) if request.multimodal else 0.0
    items = decide_items(kept, width, height, request.tau_c, request.tau_d, request.multimodal, request.material_hint)
    return {"width": width, "height": height, "model": request.model, "device": DEVICE,
            "multimodal": request.multimodal, "material_hint": request.material_hint, "elapsed_ms": elapsed_ms,
            "clip_ms": clip_ms, "items": items,
            "grasp_queue": grasp_queue(items, request.multimodal, request.material_hint, request.tau_c, request.tau_d)}
