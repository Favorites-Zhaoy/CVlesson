"""Ch.3 CLIP 开放词汇零样本分类（openai/clip-vit-base-patch32，transformers 懒加载）。

权重缓存在用户目录（~/.cache/huggingface），不进入仓库。加载顺序：本地缓存 → HF_ENDPOINT（默认 hf-mirror.com）
→ huggingface.co。hf-mirror 偶尔对部分请求返回跨域 308 重定向，huggingface_hub 的 HEAD 校验不会跟随，此时自动回退官方源。
"""
import os

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("USE_TF", "0")  # transformers would otherwise import TensorFlow when it is installed (+10 s)

import time  # noqa: E402
from contextlib import contextmanager  # noqa: E402
from functools import lru_cache  # noqa: E402
from importlib.util import find_spec  # noqa: E402
from pathlib import Path  # noqa: E402
from threading import Lock  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from fastapi import APIRouter, HTTPException  # noqa: E402
from PIL import Image  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from advanced import decode_upload  # noqa: E402

router = APIRouter(prefix="/api/ch3")
MODEL_ID = "openai/clip-vit-base-patch32"
CLIP_LOCK = Lock()
_STATE = {"model": None, "processor": None, "source": None}

# 中文视觉短语 → 英文提示词。CLIP ViT-B/32 只用英文语料训练，中文需先映射。
PROMPTS = {
    # 安全合规
    "戴安全帽": "a photo of a construction worker wearing a hard hat helmet",
    "未戴安全帽": "a photo of a worker with a bare head and no helmet",
    "反光背心": "a photo of a person wearing a high-visibility reflective safety vest",
    "施工现场": "a photo of a construction site with scaffolding and machinery",
    "安全帽": "a photo of a hard hat safety helmet",
    "口罩": "a photo of a person wearing a face mask",
    "戴口罩": "a photo of a person wearing a face mask",
    "未戴口罩": "a photo of a person without a face mask",
    "灭火器": "a photo of a fire extinguisher",
    "火灾": "a photo of a fire with flames and smoke",
    "烟雾": "a photo of thick smoke",
    "吸烟": "a photo of a person smoking a cigarette",
    "打电话": "a photo of a person talking on a mobile phone",
    "摔倒": "a photo of a person who has fallen on the ground",
    # 垃圾分类
    "塑料瓶": "a photo of a plastic bottle",
    "果皮厨余": "a photo of fruit peels and leftover food waste",
    "厨余垃圾": "a photo of leftover food waste",
    "废纸箱": "a photo of a cardboard box",
    "废纸": "a photo of waste paper",
    "废旧电池": "a photo of used batteries",
    "电池": "a photo of batteries",
    "易拉罐": "a photo of an aluminum soda can",
    "玻璃瓶": "a photo of a glass bottle",
    "旧衣服": "a photo of old clothes",
    "过期药品": "a photo of expired medicine pills",
    "外卖盒": "a photo of a plastic takeaway food container",
    # 校园生活
    "教室上课": "a photo of students attending a lecture in a classroom",
    "操场运动": "a photo of students doing sports on a playground running track",
    "图书馆自习": "a photo of students studying in a library",
    "校园建筑": "a photo of university campus buildings",
    "宿舍": "a photo of a student dormitory room",
    "宿舍门": "a photo of a dormitory door decorated with red spring festival couplets",
    "食堂": "a photo of a university cafeteria",
    "实验室": "a photo of a science laboratory",
    "毕业合影": "a group photo of graduates in gowns",
    "班级合影": "a group photo of a class of students standing in rows",
    "合影": "a group photo of many people",
    "演讲": "a photo of a person giving a speech on stage",
    "篮球比赛": "a photo of a basketball game",
    "跑步": "a photo of people running",
    "黑板": "a photo of a blackboard",
    "投影仪": "a photo of a projector screen",
    "城市天际线": "a photo of a city skyline with skyscrapers",
    "全景": "a panoramic photo of a city",
    # 常见物体
    "人": "a photo of a person", "人物": "a photo of a person", "人像": "a portrait photo of a person",
    "女人": "a photo of a woman", "男人": "a photo of a man", "儿童": "a photo of a child", "婴儿": "a photo of a baby",
    "猫": "a photo of a cat", "小猫": "a photo of a kitten", "狗": "a photo of a dog", "鸟": "a photo of a bird",
    "马": "a photo of a horse", "牛": "a photo of a cow", "羊": "a photo of a sheep",
    "汽车": "a photo of a car", "自行车": "a photo of a bicycle", "摩托车": "a photo of a motorcycle",
    "公交车": "a photo of a bus", "火车": "a photo of a train", "飞机": "a photo of an airplane", "船": "a photo of a boat",
    "手机": "a photo of a smartphone", "笔记本电脑": "a photo of a laptop computer", "电脑": "a photo of a computer",
    "键盘": "a photo of a keyboard", "鼠标": "a photo of a computer mouse", "书": "a photo of a book", "书本": "a photo of books",
    "椅子": "a photo of a chair", "桌子": "a photo of a table", "杯子": "a photo of a cup", "雨伞": "a photo of an umbrella",
    "帽子": "a photo of a hat", "眼镜": "a photo of glasses", "背包": "a photo of a backpack",
    "树": "a photo of a tree", "花": "a photo of a flower", "草地": "a photo of a grass lawn", "森林": "a photo of a forest",
    "山": "a photo of a mountain", "海滩": "a photo of a beach", "雪景": "a photo of a snowy landscape", "天空": "a photo of the sky",
    "夜景": "a photo of a city at night", "街道": "a photo of a street", "桥": "a photo of a bridge",
    "建筑": "a photo of a building", "高楼": "a photo of a skyscraper", "塔": "a photo of a tower",
    "埃菲尔铁塔": "a photo of the Eiffel Tower", "城市": "a photo of a city",
    "水果": "a photo of fruit", "苹果": "a photo of an apple", "香蕉": "a photo of a banana", "橙子": "a photo of an orange",
    "蛋糕": "a photo of a cake", "披萨": "a photo of a pizza", "面条": "a photo of noodles", "米饭": "a photo of rice",
    "食物": "a photo of food", "咖啡": "a photo of coffee",
    "油画": "an oil painting", "素描": "a pencil sketch drawing", "卡通": "a cartoon illustration", "文档": "a photo of a document page with text",
}


def prompt_for(label):
    if label in PROMPTS:
        return PROMPTS[label], True
    # Longest dictionary phrase contained in the label, e.g. 「一只猫」→ 猫.
    contained = [key for key in PROMPTS if key in label]
    if contained:
        return PROMPTS[max(contained, key=len)], True
    if label.lower().startswith(("a photo of ", "a portrait photo of ")):
        return label, label.isascii()
    return f"a photo of {label}", label.isascii()


def clip_cached():
    """True when config and weights of MODEL_ID are already in the local Hugging Face cache."""
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return False
    config = try_to_load_from_cache(MODEL_ID, "config.json")
    weights = [try_to_load_from_cache(MODEL_ID, name) for name in ("model.safetensors", "pytorch_model.bin")]
    return isinstance(config, str) and any(isinstance(path, str) and Path(path).is_file() for path in weights)


def clip_capabilities():
    available = find_spec("transformers") is not None
    return {"ch3_clip": available, "ch3_clip_cached": available and clip_cached()}


def warm_up():
    """Load CLIP in a background thread at startup so the first live request does not pay the ~20 s import."""
    if os.environ.get("CV_PRELOAD_CLIP", "1") == "0" or not clip_capabilities()["ch3_clip_cached"]:
        return None
    from threading import Thread

    def run():
        with CLIP_LOCK:
            try:
                load_clip()
            except HTTPException:
                pass

    thread = Thread(target=run, name="clip-warm-up", daemon=True)
    thread.start()
    return thread


@contextmanager
def hub_endpoint(endpoint):
    """Point huggingface_hub at another endpoint for one attempt (the URL template is copied at import time)."""
    from huggingface_hub import constants, file_download

    saved = constants.ENDPOINT, constants.HUGGINGFACE_CO_URL_TEMPLATE, file_download.HUGGINGFACE_CO_URL_TEMPLATE
    if endpoint:
        template = endpoint.rstrip("/") + "/{repo_id}/resolve/{revision}/{filename}"
        constants.ENDPOINT = endpoint.rstrip("/")
        constants.HUGGINGFACE_CO_URL_TEMPLATE = file_download.HUGGINGFACE_CO_URL_TEMPLATE = template
    try:
        yield
    finally:
        constants.ENDPOINT, constants.HUGGINGFACE_CO_URL_TEMPLATE, file_download.HUGGINGFACE_CO_URL_TEMPLATE = saved


def load_clip():
    if _STATE["model"] is not None:
        return _STATE["model"], _STATE["processor"]
    from transformers import CLIPModel, CLIPProcessor

    mirror = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
    attempts = [("本地缓存", None, True), (mirror, mirror, False), ("https://huggingface.co", "https://huggingface.co", False)]
    errors = []
    for label, endpoint, local in attempts:
        try:
            with hub_endpoint(endpoint):
                model = CLIPModel.from_pretrained(MODEL_ID, local_files_only=local).eval()
                processor = CLIPProcessor.from_pretrained(MODEL_ID, local_files_only=local, use_fast=False)
            _STATE.update(model=model, processor=processor, source=label)
            return model, processor
        except Exception as error:  # offline, redirect refused, partial cache
            errors.append(f"{label}: {type(error).__name__}")
    raise HTTPException(503, "CLIP ViT-B/32 权重未缓存且无法从 hf-mirror.com 或 huggingface.co 下载（约 600 MB）："
                             + "；".join(errors))


@lru_cache(maxsize=256)
def text_feature(prompt):
    model, processor = _STATE["model"], _STATE["processor"]
    tokens = processor(text=[prompt], return_tensors="pt", padding=True, truncation=True,
                       max_length=model.config.text_config.max_position_embeddings)
    with torch.inference_mode():
        feature = model.get_text_features(**tokens)[0]
    return (feature / feature.norm()).numpy()


class ClipRequest(BaseModel):
    image: str = Field(max_length=12_000_000)
    labels: list[str] = Field(min_length=2, max_length=20)


@router.post("/clip_zero_shot")
def clip_zero_shot(request: ClipRequest):
    labels = []
    for label in request.labels:
        label = " ".join(label.split())[:120]
        if label and label not in labels:
            labels.append(label)
    if len(labels) < 2:
        raise HTTPException(400, "至少需要两个不同的类别词")
    image = decode_upload(request.image)
    started = time.perf_counter()
    with CLIP_LOCK:
        model, processor = load_clip()
        loaded = time.perf_counter()
        pixels = processor(images=Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)), return_tensors="pt")
        with torch.inference_mode():
            image_feature = model.get_image_features(**pixels)[0]
        image_feature = (image_feature / image_feature.norm()).numpy()
        prompts = [prompt_for(label) for label in labels]
        text = np.stack([text_feature(prompt) for prompt, _ in prompts])
        scale = float(model.logit_scale.detach().exp())
    cosine = text @ image_feature
    logits = scale * cosine
    probs = np.exp(logits - logits.max())
    probs /= probs.sum()
    scores = [{"label": label, "prompt_used": prompt, "mapped": mapped, "prob_pct": round(float(p) * 100, 2), "cosine": round(float(c), 4)}
              for label, (prompt, mapped), p, c in zip(labels, prompts, probs, cosine)]
    scores.sort(key=lambda row: -row["prob_pct"])
    return {"scores": scores, "model": MODEL_ID, "logit_scale": round(scale, 2), "weights_source": _STATE["source"],
            "time_ms": round((time.perf_counter() - loaded) * 1000, 1),
            "load_ms": round((loaded - started) * 1000, 1)}
