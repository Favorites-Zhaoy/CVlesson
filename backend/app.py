"""
CV Atlas 轻量级本地实时推理后端 (FastAPI)
启动命令:
  cd CV/backend
  uvicorn app:app --host 127.0.0.1 --port 8000
"""
import base64
import io
import os
import socket
import time
from contextlib import asynccontextmanager

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel

from models import LeNet5, LeNetPlus, make_cifar_resnet18
from advanced import cached_torch_weight, inference_capabilities, router as advanced_router
from sequence_labs import router as sequence_router, sequence_capabilities, tracker_engine
from ch2_apps import router as ch2_apps_router
from ch2_xfeat import DEVICE, TOP_K, load_xfeat, xfeat_cached, xfeat_correspondences
from ch3_clip import clip_capabilities, router as clip_router, warm_up as clip_warm_up
from ch4_mobilesam import mobilesam_available, router as mobilesam_router
from ch5_garbage import garbage_capabilities, router as garbage_router
from class_attendance import class_ready, router as class_router
from ch7_sot import router as sot_router, sot_engine

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_DIR = os.path.join(BASE_DIR, "weights")


@asynccontextmanager
async def lifespan(_):
    clip_warm_up()  # background thread; set CV_PRELOAD_CLIP=0 to skip
    yield


app = FastAPI(title="CV Atlas Lightweight Local Backend", version="1.0.0", lifespan=lifespan)
app.include_router(advanced_router)
app.include_router(sequence_router)
app.include_router(sot_router)
app.include_router(ch2_apps_router)
app.include_router(clip_router)
app.include_router(mobilesam_router)
app.include_router(garbage_router)
app.include_router(class_router)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def allow_private_network(request, call_next):
    response = await call_next(request)
    response.headers["Access-Control-Allow-Private-Network"] = "true"
    return response

# Lazy-loaded model cache
_MODELS = {}

VOC_CLASSES = [
    "background", "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car",
    "cat", "chair", "cow", "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor",
]

def _voc_palette():
    pal = np.zeros((256, 3), dtype=np.uint8)
    for j in range(256):
        lab = j
        r = g = b = 0
        for i in range(8):
            r |= ((lab >> 0) & 1) << (7 - i)
            g |= ((lab >> 1) & 1) << (7 - i)
            b |= ((lab >> 2) & 1) << (7 - i)
            lab >>= 3
        pal[j] = [r, g, b]
    return pal

VOC_PAL = _voc_palette()


def decode_b64_rgb(data_url: str, max_side: int = 640) -> np.ndarray:
    if "," in data_url:
        data_url = data_url.split(",", 1)[1]
    raw = base64.b64decode(data_url)
    pil = Image.open(io.BytesIO(raw)).convert("RGB")
    w, h = pil.size
    if max(w, h) > max_side:
        s = max_side / max(w, h)
        pil = pil.resize((max(1, int(w * s)), max(1, int(h * s))), Image.BILINEAR)
    return np.array(pil)


def encode_rgb_b64(rgb: np.ndarray) -> str:
    if rgb.ndim == 2:
        pil = Image.fromarray(rgb, mode="L")
    else:
        pil = Image.fromarray(rgb, mode="RGB")
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def load_lenets():
    if "lenet5" not in _MODELS:
        p5 = os.path.join(WEIGHTS_DIR, "lenet5_mnist.pth")
        pp = os.path.join(WEIGHTS_DIR, "lenet_plus_mnist.pth")
        if not (os.path.exists(p5) and os.path.exists(pp)):
            raise HTTPException(status_code=503, detail="MNIST 权重尚未就绪，请先完成第3章实验。")
        m5 = LeNet5().to(DEVICE)
        m5.load_state_dict(torch.load(p5, map_location=DEVICE, weights_only=True))
        m5.eval()
        mp = LeNetPlus().to(DEVICE)
        mp.load_state_dict(torch.load(pp, map_location=DEVICE, weights_only=True))
        mp.eval()
        _MODELS["lenet5"] = m5
        _MODELS["lenet_plus"] = mp
    return _MODELS["lenet5"], _MODELS["lenet_plus"]


def load_cifar_resnet():
    if "cifar_resnet18" not in _MODELS:
        p = os.path.join(WEIGHTS_DIR, "resnet18_cifar100.pth")
        if not os.path.exists(p):
            raise HTTPException(status_code=503, detail="CIFAR-100 ResNet18 权重尚未就绪。")
        ckpt = torch.load(p, map_location=DEVICE, weights_only=False)
        m = make_cifar_resnet18(len(ckpt["classes"])).to(DEVICE)
        m.load_state_dict(ckpt["state_dict"])
        m.eval()
        _MODELS["cifar_resnet18"] = (m, ckpt["classes"])
    return _MODELS["cifar_resnet18"]


DEEPLAB_WEIGHTS = torchvision.models.segmentation.DeepLabV3_ResNet50_Weights.DEFAULT


def load_deeplab():
    """Load DeepLabv3 once. Without a cached checkpoint and network access, answer 503 instead of hanging."""
    if "deeplab" not in _MODELS:
        cached = cached_torch_weight(DEEPLAB_WEIGHTS.url)
        previous = socket.getdefaulttimeout()
        try:
            if not cached:
                socket.setdefaulttimeout(30)
            m = torchvision.models.segmentation.deeplabv3_resnet50(weights=DEEPLAB_WEIGHTS).to(DEVICE).eval()
        except Exception as error:  # URLError, timeouts, truncated downloads and checksum failures
            raise HTTPException(
                status_code=503,
                detail=(
                    "DeepLabv3-ResNet50 权重未缓存且当前无法联网下载（约 160 MB）。请联网后重试，"
                    "或先运行 python -c \"import torchvision; torchvision.models.segmentation.deeplabv3_resnet50(weights='DEFAULT')\" 预下载。"
                    "K-Means、自适应阈值、Otsu 与 Canny 不受影响。"
                ),
            ) from error
        finally:
            socket.setdefaulttimeout(previous)
        _MODELS["deeplab"] = m
    return _MODELS["deeplab"]


@app.get("/api/health")
def health():
    mnist = os.path.exists(os.path.join(WEIGHTS_DIR, "lenet5_mnist.pth")) and os.path.exists(os.path.join(WEIGHTS_DIR, "lenet_plus_mnist.pth"))
    cifar = os.path.exists(os.path.join(WEIGHTS_DIR, "resnet18_cifar100.pth"))
    deeplab = cached_torch_weight(DEEPLAB_WEIGHTS.url)
    capabilities = {
        "ch2_process": True,
        "ch2_match": True,
        "ch2_xfeat": True,
        "ch2_xfeat_cached": xfeat_cached(),
        "ch2_docscan": True,
        "ch2_stitch": True,
        "ch3_mnist": mnist,
        "ch3_classify": cifar,
        "ch4_segment": True,
        "ch4_deeplab": deeplab,
        "ch4_mobilesam": mobilesam_available(),
        **clip_capabilities(),
        **inference_capabilities(),
        **garbage_capabilities(),
        **sequence_capabilities(),
        "ch7_sot": True,
    }
    capabilities["ch6_class"] = capabilities["ch6_embed"] and class_ready()
    avail = ["OpenCV（Ch.2 处理、匹配、文档扫描与全景拼接；Ch.4 Otsu/自适应/Canny/K-Means）",
             "XFeat (CVPR 2024) 轻量深度特征"]
    if mnist:
        avail.append("LeNet-5 & LeNet-Plus (MNIST)")
    if cifar:
        avail.append("ResNet18 + Grad-CAM (CIFAR-100)")
    if capabilities["ch3_clip"]:
        avail.append("CLIP ViT-B/32 零样本" + ("" if capabilities["ch3_clip_cached"] else "：首次调用需联网下载权重"))
    avail.append("DeepLabv3-ResNet50 (VOC 21 类)" + ("" if deeplab else "：首次调用需联网下载权重"))
    if capabilities["ch4_mobilesam"]:
        avail.append("MobileSAM 点 / 框提示分割")
    if capabilities.get("ch5_detect"):
        avail.append("YOLOv8n 检测 / SAHI 切片")
    if capabilities.get("ch5_faster_rcnn"):
        avail.append("Faster R-CNN R50-FPN v2")
    if capabilities["ch5_garbage44"]:
        avail.append("智净云联 YOLOv8 44 类垃圾检测 + CLIP 多模态修缮")
    elif capabilities["ch5_garbage6"]:
        avail.append("智净云联 YOLOv8s 垃圾检测")
    elif capabilities["ch5_garbage4"]:
        avail.append("智净云联 YOLOv8 垃圾检测")
    avail.append("Viola–Jones Haar 级联")
    if capabilities.get("ch6_embed"):
        avail.append("YuNet + SFace 人脸" + ("（班级出勤库已就绪）" if capabilities["ch6_class"] else ""))
    if capabilities.get("ch7_track"):
        avail.append("跟踪：" + ("Deep SORT + ByteTrack" if tracker_engine() == "deep_sort_realtime" else "内置 SORT + ByteTrack-Lite"))
    engine = sot_engine()
    avail.append("单目标跟踪：" + ("ViTTrack" if engine == "vittrack" else "MIL"))
    if capabilities.get("ch8_pose"):
        avail.append("姿态估计")
    return {
        "status": "online",
        "device": str(DEVICE),
        "models": avail,
        "capabilities": capabilities,
        "engines": {"ch7_track": tracker_engine(), "ch7_sot": engine},
    }


# ---------------- Ch.2 实时图像处理 ----------------
class Ch2ProcessReq(BaseModel):
    image: str
    op: str = "gamma"  # gray | gamma | gaussian | median | sobel | canny
    param: float = 1.0


@app.post("/api/ch2/process")
def ch2_process(req: Ch2ProcessReq):
    t0 = time.perf_counter()
    rgb = decode_b64_rgb(req.image, max_side=640)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    info = {}

    if req.op == "gray":
        out = np.clip(0.30 * rgb[:, :, 0] + 0.59 * rgb[:, :, 1] + 0.11 * rgb[:, :, 2], 0, 255).astype(np.uint8)
        info["formula"] = "Gray = 0.30R + 0.59G + 0.11B"
    elif req.op == "gamma":
        g = max(0.1, min(4.0, req.param))
        lut = np.clip(np.round(((np.arange(256, dtype=np.float32) / 255.0) ** g) * 255.0), 0, 255).astype(np.uint8)
        out = cv2.LUT(rgb, lut)
        info["gamma"] = round(g, 2)
    elif req.op == "gaussian":
        k = max(3, int(req.param) | 1)
        out = cv2.GaussianBlur(rgb, (k, k), 0)
        info["kernel"] = f"{k}×{k}"
    elif req.op == "median":
        k = max(3, int(req.param) | 1)
        out = cv2.medianBlur(rgb, k)
        info["kernel"] = f"{k}×{k}"
    elif req.op == "sobel":
        k = 3 if req.param < 5 else 5
        sx = cv2.convertScaleAbs(cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=k))
        sy = cv2.convertScaleAbs(cv2.Sobel(gray, cv2.CV_16S, 0, 1, ksize=k))
        out = cv2.addWeighted(sx, 0.5, sy, 0.5, 0)
        info["ksize"] = k
    elif req.op == "canny":
        hi = int(max(30, min(240, req.param)))
        lo = max(10, hi // 2)
        out = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), lo, hi)
        info["thresholds"] = f"({lo}, {hi})"
        info["edge_ratio_pct"] = round(float((out > 0).mean() * 100.0), 2)
    else:
        raise HTTPException(status_code=400, detail=f"Unsupported op: {req.op}")

    dt = (time.perf_counter() - t0) * 1000.0
    return {
        "result_image": encode_rgb_b64(out),
        "time_ms": round(dt, 1),
        "shape": list(rgb.shape),
        "info": info,
    }


# ---------------- Ch.2 实时双图特征匹配 ----------------
class Ch2MatchCompareReq(BaseModel):
    image1: str
    image2: str
    ratio: float = 0.75


class Ch2MatchReq(Ch2MatchCompareReq):
    method: str = "sift"  # sift | orb | xfeat


def run_match_pair(im1, im2, method, ratio, *, top_k=TOP_K):
    if method == "xfeat":
        return match_xfeat_pair(im1, im2, top_k)

    started = time.perf_counter()
    if method == "orb":
        det = cv2.ORB_create(nfeatures=top_k)
        bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    else:
        det = cv2.SIFT_create(nfeatures=top_k)
        bf = cv2.BFMatcher(cv2.NORM_L2)

    g1 = cv2.cvtColor(im1, cv2.COLOR_RGB2GRAY)
    g2 = cv2.cvtColor(im2, cv2.COLOR_RGB2GRAY)
    kp1, d1 = det.detectAndCompute(g1, None)
    kp2, d2 = det.detectAndCompute(g2, None)
    good = []
    if d1 is not None and d2 is not None and min(len(d1), len(d2)) >= 4:
        good = [m for m, n in bf.knnMatch(d1, d2, k=2) if m.distance < ratio * n.distance]
    p1 = np.float32([kp1[m.queryIdx].pt for m in good])
    p2 = np.float32([kp2[m.trainIdx].pt for m in good])
    return finish_match_pair(im1, im2, len(kp1), len(kp2), p1, p2, started)


def match_xfeat_pair(im1_rgb, im2_rgb, top_k=TOP_K):
    try:
        model = load_xfeat()
    except Exception as exc:
        raise HTTPException(503, "XFeat 加载失败，请检查 Torch Hub 缓存或网络后重试。") from exc
    started = time.perf_counter()
    kp1, kp2, p1, p2 = xfeat_correspondences(model, im1_rgb, im2_rgb, top_k)
    return finish_match_pair(im1_rgb, im2_rgb, kp1, kp2, p1, p2, started)


def finish_match_pair(im1, im2, kp1, kp2, p1, p2, started):
    matches = len(p1)
    inliers = np.zeros(matches, dtype=bool)
    if matches >= 4:
        _, mask = cv2.findHomography(p1, p2, cv2.RANSAC, 4.0)
        if mask is not None:
            inliers = mask.ravel().astype(bool)
    dt = (time.perf_counter() - started) * 1000.0

    h1, w1 = im1.shape[:2]
    h2, w2 = im2.shape[:2]
    canvas = np.full((max(h1, h2), w1 + w2, 3), 246, dtype=np.uint8)
    canvas[:h1, :w1] = im1
    canvas[:h2, w1 : w1 + w2] = im2
    for idx in np.where(~inliers)[0][:40]:
        cv2.line(canvas, tuple(p1[idx].astype(int)), (int(p2[idx][0]) + w1, int(p2[idx][1])), (244, 63, 94), 1, cv2.LINE_AA)
    for idx in np.where(inliers)[0][:100]:
        cv2.line(canvas, tuple(p1[idx].astype(int)), (int(p2[idx][0]) + w1, int(p2[idx][1])), (16, 185, 129), 2, cv2.LINE_AA)

    count = int(inliers.sum())
    return {
        "kp1": kp1,
        "kp2": kp2,
        "matches": matches,
        "inliers": count,
        "inlier_ratio_pct": round(100.0 * count / max(matches, 1), 1),
        "time_ms": round(dt, 1),
        "match_image": encode_rgb_b64(canvas),
    }


@app.post("/api/ch2/match")
def ch2_match(req: Ch2MatchReq):
    max_side, top_k = (640, TOP_K) if req.method == "xfeat" else (520, 1500)
    im1 = decode_b64_rgb(req.image1, max_side=max_side)
    im2 = decode_b64_rgb(req.image2, max_side=max_side)
    return run_match_pair(im1, im2, req.method, req.ratio, top_k=top_k)


@app.post("/api/ch2/match_compare")
def ch2_match_compare(req: Ch2MatchCompareReq):
    im1 = decode_b64_rgb(req.image1, max_side=640)
    im2 = decode_b64_rgb(req.image2, max_side=640)
    sift = run_match_pair(im1, im2, "sift", req.ratio)
    xfeat = run_match_pair(im1, im2, "xfeat", req.ratio)
    return {
        "sift": sift,
        "xfeat": xfeat,
        "device": DEVICE.type,
        "inlier_gain": xfeat["inliers"] - sift["inliers"],
        "inlier_ratio_x": round(xfeat["inliers"] / max(sift["inliers"], 1), 2),
        "speed_ratio_x": round(sift["time_ms"] / max(xfeat["time_ms"], 0.1), 2),
    }


# ---------------- Ch.3 手写数字实时识别 (LeNet-5 vs LeNet-Plus) ----------------
class MnistReq(BaseModel):
    image: str
    auto_center: bool = True


@app.post("/api/ch3/mnist")
def ch3_mnist(req: MnistReq):
    t0 = time.perf_counter()
    m5, mp = load_lenets()
    rgb = decode_b64_rgb(req.image, max_side=280)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    # If background is light (paper photo), invert so digit is bright on black
    if float(np.median(gray)) > 127:
        gray = 255 - gray

    if req.auto_center:
        _, bw = cv2.threshold(gray, 25, 255, cv2.THRESH_BINARY)
        ys, xs = np.where(bw > 0)
        if len(xs) > 5:
            crop = gray[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
            ch, cw = crop.shape
            scale = 20.0 / max(ch, cw)
            nh, nw = max(1, int(round(ch * scale))), max(1, int(round(cw * scale)))
            resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
            canvas = np.zeros((28, 28), dtype=np.uint8)
            y0, x0 = (28 - nh) // 2, (28 - nw) // 2
            canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
            arr28 = canvas
        else:
            arr28 = cv2.resize(gray, (28, 28), interpolation=cv2.INTER_AREA)
    else:
        arr28 = cv2.resize(gray, (28, 28), interpolation=cv2.INTER_AREA)

    x = torch.from_numpy(arr28.astype(np.float32) / 255.0).unsqueeze(0).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        p5 = F.softmax(m5(x), dim=1)[0].cpu().numpy()
        pp = F.softmax(mp(x), dim=1)[0].cpu().numpy()
        fmap = torch.tanh(m5.conv1(x))[0].cpu().numpy()  # (6, 28, 28)

    fmap_imgs = []
    for i in range(6):
        fm = fmap[i]
        fm_u8 = np.clip(((fm - fm.min()) / (fm.max() - fm.min() + 1e-6)) * 255, 0, 255).astype(np.uint8)
        fm_col = cv2.cvtColor(cv2.applyColorMap(cv2.resize(fm_u8, (84, 84), interpolation=cv2.INTER_NEAREST), cv2.COLORMAP_VIRIDIS), cv2.COLOR_BGR2RGB)
        fmap_imgs.append(encode_rgb_b64(fm_col))

    dt = (time.perf_counter() - t0) * 1000.0
    return {
        "input_28x28": encode_rgb_b64(cv2.resize(arr28, (112, 112), interpolation=cv2.INTER_NEAREST)),
        "lenet5": {"pred": int(np.argmax(p5)), "probs": [round(float(v) * 100, 1) for v in p5]},
        "lenet_plus": {"pred": int(np.argmax(pp)), "probs": [round(float(v) * 100, 1) for v in pp]},
        "conv1_fmaps": fmap_imgs,
        "time_ms": round(dt, 1),
    }


# ---------------- Ch.3 图像分类 + Grad-CAM (CIFAR-100 ResNet18) ----------------
class ClassifyReq(BaseModel):
    image: str


@app.post("/api/ch3/classify")
def ch3_classify(req: ClassifyReq):
    t0 = time.perf_counter()
    model, classes = load_cifar_resnet()
    rgb = decode_b64_rgb(req.image, max_side=320)
    pil = Image.fromarray(rgb)
    tfm = T.Compose([
        T.Resize((32, 32), interpolation=T.InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
    ])
    x = tfm(pil).unsqueeze(0).to(DEVICE)

    # Grad-CAM on layer4[-1]
    acts, grads = [], []
    h1 = model.layer4[-1].register_forward_hook(lambda m, i, o: acts.append(o.detach()))
    h2 = model.layer4[-1].register_full_backward_hook(lambda m, gi, go: grads.append(go[0].detach()))
    model.zero_grad()
    out = model(x)
    probs = F.softmax(out, dim=1)[0].detach().cpu().numpy()
    top5_idx = np.argsort(probs)[::-1][:5]
    out[0, int(top5_idx[0])].backward()
    h1.remove()
    h2.remove()

    A = acts[0][0]
    G = grads[0][0]
    cam = F.relu((G.mean(dim=(1, 2), keepdim=True) * A).sum(dim=0)).cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-6)
    cam_r = cv2.resize(cam, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_CUBIC)
    heat = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * cam_r), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    overlay = np.clip(0.55 * rgb.astype(np.float32) + 0.45 * heat.astype(np.float32), 0, 255).astype(np.uint8)

    dt = (time.perf_counter() - t0) * 1000.0
    return {
        "top5": [{"label": classes[int(i)], "prob": round(float(probs[i]) * 100, 1)} for i in top5_idx],
        "gradcam_image": encode_rgb_b64(overlay),
        "input_32x32": encode_rgb_b64(np.array(pil.resize((32, 32), Image.BICUBIC).resize((128, 128), Image.NEAREST))),
        "time_ms": round(dt, 1),
    }


# ---------------- Ch.4 实时分割实验 (Otsu / K-Means / 自适应阈值 / Canny / DeepLabv3) ----------------
class SegReq(BaseModel):
    image: str
    method: str = "deeplabv3"  # otsu | kmeans | adaptive | canny | deeplabv3
    param: int = 5


@app.post("/api/ch4/segment")
def ch4_segment(req: SegReq):
    t0 = time.perf_counter()
    rgb = decode_b64_rgb(req.image, max_side=480)
    h, w = rgb.shape[:2]
    info = {}

    if req.method == "otsu":
        gray = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (5, 5), 0)
        threshold, out = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        info["threshold"] = round(float(threshold), 1)
        info["foreground_pct"] = round(float((out > 0).mean() * 100.0), 2)
    elif req.method == "kmeans":
        k = max(2, min(12, req.param))
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        feat = np.concatenate([rgb.reshape(-1, 3).astype(np.float32), (xx.reshape(-1, 1) / w) * 120, (yy.reshape(-1, 1) / h) * 120], axis=1)
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 1.0)
        _, labels, centers = cv2.kmeans(feat, k, None, crit, 2, cv2.KMEANS_PP_CENTERS)
        out = centers[labels.flatten(), :3].reshape(h, w, 3).astype(np.uint8)
        info["clusters"] = k
    elif req.method == "adaptive":
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        blk = max(11, (req.param * 2 + 1) | 1)
        out = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, blk, 4)
        info["block_size"] = blk
    elif req.method == "canny":
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        hi = max(30, min(220, req.param * 15))
        out = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), hi // 2, hi)
        info["thresholds"] = f"({hi // 2}, {hi})"
    elif req.method == "deeplabv3":
        dl = load_deeplab()
        tfm = T.Compose([T.ToTensor(), T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
        x = tfm(Image.fromarray(rgb)).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            pred = dl(x)["out"].argmax(1)[0].cpu().numpy()
        col = VOC_PAL[np.clip(pred, 0, 20)]
        fg = pred > 0
        out = rgb.copy()
        out[fg] = np.clip(0.45 * rgb[fg].astype(np.float32) + 0.55 * col[fg].astype(np.float32), 0, 255).astype(np.uint8)
        present = [VOC_CLASSES[c] for c in sorted(set(np.unique(pred).tolist()) - {0})]
        info["detected_classes"] = present if present else ["background"]
    else:
        raise HTTPException(status_code=400, detail=f"Unsupported method: {req.method}")

    dt = (time.perf_counter() - t0) * 1000.0
    return {
        "result_image": encode_rgb_b64(out),
        "time_ms": round(dt, 1),
        "info": info,
    }
