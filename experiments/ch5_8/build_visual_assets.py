"""Rebuild the Ch.5-Ch.8 comparison figures and video background frames from local course media.

Every figure is produced here from the original course videos and images with real model runs
(OpenCV, scikit-learn, torchvision, Ultralytics). Run from the CV directory:

    python experiments/ch5_8/build_visual_assets.py [--course <课程根目录>] [--only ch5,ch7]

Outputs go to public/experiments/ch5..ch8/. A `visuals` key (and `yolov8_pose` for Ch.8) is merged
into each metrics.json; every other key is checked to stay byte-for-byte identical in value.
"""
import argparse
import json
import sys
import time
import zipfile
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

CV_ROOT = Path(__file__).resolve().parents[2]
PUBLIC = CV_ROOT / "public" / "experiments"
WEIGHTS = CV_ROOT / "backend" / "weights"
sys.path.insert(0, str(CV_ROOT / "backend"))

INK, PAPER, MUTED = (22, 22, 21), (246, 244, 238), (124, 122, 116)
COBALT, SIGNAL, GREEN, RED = (29, 78, 216), (255, 77, 0), (34, 197, 94), (225, 29, 72)
PALETTE = [(29, 78, 216), (255, 77, 0), (16, 150, 72), (115, 64, 169), (217, 119, 6), (8, 145, 178),
           (219, 39, 119), (101, 163, 13), (79, 70, 229), (190, 18, 60), (2, 132, 199), (161, 98, 7)]
COCO_LIMBS = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14),
              (14, 16), (0, 1), (0, 2), (1, 3), (2, 4)]
OWNED_KEYS = {"visuals", "yolov8_pose"}


# ---------------------------------------------------------------- I/O and drawing helpers

def read_image(path):
    value = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if value is None:
        raise FileNotFoundError(f"无法读取图像 {path}")
    return value


def write_image(path, image, quality=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".png":
        ok, buffer = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    else:
        ok, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality or 85, cv2.IMWRITE_JPEG_OPTIMIZE, 1])
    if not ok:
        raise RuntimeError(f"无法编码 {path.name}")
    buffer.tofile(str(path))
    return path.name


def read_frames(path, indices):
    """Decode the requested frame indices in one sequential pass."""
    wanted = sorted(set(indices))
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise FileNotFoundError(f"无法打开视频 {path}")
    frames, index = {}, 0
    try:
        for target in wanted:
            while index <= target:
                if not capture.grab():
                    raise ValueError(f"{path.name} 只有 {index} 帧，缺少第 {target} 帧")
                if index == target:
                    ok, frame = capture.retrieve()
                    if not ok:
                        raise ValueError(f"无法解码 {path.name} 第 {index} 帧")
                    frames[target] = frame
                index += 1
        return frames, capture.get(cv2.CAP_PROP_FPS)
    finally:
        capture.release()


def resize_width(image, width):
    height = round(image.shape[0] * width / image.shape[1])
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA if width < image.shape[1] else cv2.INTER_CUBIC)


@lru_cache(maxsize=None)
def font(size, bold=False):
    names = (["msyhbd.ttc", "simhei.ttf"] if bold else []) + ["msyh.ttc", "simhei.ttf", "NotoSansCJK-Regular.ttc", "PingFang.ttc"]
    for folder in (Path("C:/Windows/Fonts"), Path("/usr/share/fonts/opentype/noto"), Path("/System/Library/Fonts")):
        for name in names:
            if (folder / name).is_file():
                return ImageFont.truetype(str(folder / name), size)
    return ImageFont.load_default()


class Draw:
    """PIL drawing on a BGR array so Chinese labels render correctly."""

    def __init__(self, bgr):
        self.image = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")
        self.overlay = Image.new("RGBA", self.image.size, (0, 0, 0, 0))
        self.draw = ImageDraw.Draw(self.image)
        self.alpha = ImageDraw.Draw(self.overlay)

    def box(self, box, color, width=3, dashed=False):
        x1, y1, x2, y2 = (float(v) for v in box)
        if not dashed:
            self.draw.rectangle([x1, y1, x2, y2], outline=color, width=width)
            return
        for (ax, ay), (bx, by) in (((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)), ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))):
            length = max(abs(bx - ax), abs(by - ay))
            for start in np.arange(0, length, 14):
                end = min(start + 8, length)
                self.draw.line([ax + (bx - ax) * start / length, ay + (by - ay) * start / length,
                                ax + (bx - ax) * end / length, ay + (by - ay) * end / length], fill=color, width=width)

    def tag(self, x, y, text, background, color=(255, 255, 255), size=14, above=True):
        typeface = font(size, True)
        left, top, right, bottom = self.draw.textbbox((0, 0), text, font=typeface)
        w, h = right - left + 8, bottom - top + 6
        y0 = y - h if above and y - h >= 0 else y
        x0 = int(min(max(0, x), self.image.width - w))
        self.draw.rectangle([x0, y0, x0 + w, y0 + h], fill=background)
        self.draw.text((x0 + 4, y0 + 3 - top), text, font=typeface, fill=color)

    def text(self, xy, text, color=INK, size=16, bold=False, anchor="la"):
        self.draw.text(xy, text, font=font(size, bold), fill=color, anchor=anchor)

    def line(self, points, color, width=2):
        self.draw.line([tuple(map(float, p)) for p in points], fill=color, width=width, joint="curve")

    def dot(self, xy, radius, fill, outline=(255, 255, 255)):
        x, y = xy
        self.draw.ellipse([x - radius, y - radius, x + radius, y + radius], fill=fill, outline=outline, width=1)

    def fill_mask(self, mask, color, alpha=110):
        layer = Image.new("RGBA", self.image.size, color + (alpha,))
        self.overlay.paste(layer, (0, 0), Image.fromarray((mask > 0).astype(np.uint8) * 255))

    def bgr(self):
        merged = Image.alpha_composite(self.image, self.overlay).convert("RGB")
        return cv2.cvtColor(np.asarray(merged), cv2.COLOR_RGB2BGR)


def header(image, title, subtitle=None, dark=True):
    width = image.shape[1]
    height = 34 if subtitle is None else 54
    bar = np.full((height, width, 3), INK[::-1] if dark else (238, 232, 221), np.uint8)
    canvas = Draw(bar)
    canvas.text((10, 7), title, PAPER if dark else INK, 16, True)
    if subtitle:
        canvas.text((10, 31), subtitle, (207, 201, 184) if dark else (82, 81, 78), 13)
    return np.vstack([canvas.bgr(), image])


def border(image, color=INK, width=1):
    return cv2.copyMakeBorder(image, width, width, width, width, cv2.BORDER_CONSTANT, value=color[::-1])


def hconcat(images, gap=10, margin=10):
    height = max(image.shape[0] for image in images)
    padded = [cv2.copyMakeBorder(image, 0, height - image.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=PAPER[::-1]) for image in images]
    spacer = np.full((height, gap, 3), PAPER[::-1], np.uint8)
    row = padded[0]
    for image in padded[1:]:
        row = np.hstack([row, spacer, image])
    return cv2.copyMakeBorder(row, margin, margin, margin, margin, cv2.BORDER_CONSTANT, value=PAPER[::-1])


def vconcat(images, gap=10):
    width = max(image.shape[1] for image in images)
    padded = [cv2.copyMakeBorder(image, 0, 0, 0, width - image.shape[1], cv2.BORDER_CONSTANT, value=PAPER[::-1]) for image in images]
    spacer = np.full((gap, width, 3), PAPER[::-1], np.uint8)
    column = padded[0]
    for image in padded[1:]:
        column = np.vstack([column, spacer, image])
    return column


def panel(image, title, subtitle=None):
    return border(header(image, title, subtitle))


def box_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def percentile(values, q):
    return round(float(np.percentile(values, q)), 2) if len(values) else None


# ---------------------------------------------------------------- Chapter 5

def train_vehicle_svm(folder):
    """Same protocol as classroom.py ch5_classical: HOG(64x64) + LinearSVC, held-out source folders."""
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.svm import LinearSVC

    hog = cv2.HOGDescriptor((64, 64), (16, 16), (8, 8), (8, 8), 9)
    rng = np.random.default_rng(42)

    def feature(patch):
        return hog.compute(cv2.cvtColor(cv2.resize(patch, (64, 64)), cv2.COLOR_BGR2GRAY)).ravel()

    train, test, train_y, test_y = [], [], [], []
    for label, filename in ((1, "vehicles.zip"), (0, "non-vehicles.zip")):
        with zipfile.ZipFile(folder / filename) as zipped:
            groups = {}
            for name in sorted(zipped.namelist()):
                if name.lower().endswith((".png", ".jpg")) and not name.startswith("__MACOSX/"):
                    groups.setdefault(str(Path(name).parent), []).append(name)
            held_out = max(groups, key=lambda group: len(groups[group]))
            pool = [item for key, values in groups.items() if key != held_out for item in values]
            for names, count, features, outputs in ((pool, 750, train, train_y), (groups[held_out], 250, test, test_y)):
                for name in rng.choice(names, min(len(names), count), replace=False).tolist():
                    features.append(feature(cv2.imdecode(np.frombuffer(zipped.read(name), np.uint8), cv2.IMREAD_COLOR)))
                    outputs.append(label)
    classifier = LinearSVC(random_state=42).fit(train, train_y)
    accuracy = float(balanced_accuracy_score(test_y, classifier.predict(test)))
    return classifier, feature, accuracy, len(train), len(test)


def hog_visual(gray, cell=16, bins=9):
    gx = cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 0, 1, ksize=1)
    magnitude, angle = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    angle %= 180
    rows, cols = gray.shape[0] // cell, gray.shape[1] // cell
    index = (angle / (180 / bins)).astype(int) % bins
    hist = np.zeros((rows, cols, bins), np.float32)
    for b in range(bins):
        hist[..., b] = (magnitude * (index == b))[:rows * cell, :cols * cell].reshape(rows, cell, cols, cell).sum((1, 3))
    hist = np.sqrt(hist)
    hist /= max(np.percentile(hist, 99.5), 1e-6)
    canvas = np.zeros((rows * cell, cols * cell), np.float32)
    for r in range(rows):
        for c in range(cols):
            cy, cx = r * cell + cell / 2, c * cell + cell / 2
            for b in range(bins):
                value = min(1.0, float(hist[r, c, b]))
                if value < .08:
                    continue
                theta = np.deg2rad((b + .5) * 180 / bins + 90)  # draw the edge direction, normal to the gradient
                dx, dy = np.cos(theta) * cell * .48, np.sin(theta) * cell * .48
                cv2.line(canvas, (int(cx - dx), int(cy - dy)), (int(cx + dx), int(cy + dy)), value, 1, cv2.LINE_AA)
    return cv2.cvtColor(np.clip(canvas * 255, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def ch5_hog(course, out):
    folder = course / "1126/work/ex1/练习1/vehicle-detection"
    frames, _ = read_frames(folder / "test_video.mp4", [20])
    frame = frames[20]
    classifier, feature, accuracy, n_train, n_test = train_vehicle_svm(folder)
    height, width = frame.shape[:2]
    heat = np.zeros((height, width), np.float32)
    votes = np.zeros((height, width), np.uint16)
    windows = 0
    for size in (64, 96, 128):
        stride = size // 2
        coordinates = [(x, y) for y in range(height // 2, height - size + 1, stride) for x in range(0, width - size + 1, stride)]
        scores = classifier.decision_function([feature(frame[y:y + size, x:x + size]) for x, y in coordinates])
        windows += len(coordinates)
        for (x, y), score in zip(coordinates, scores):
            if score > 0:
                votes[y:y + size, x:x + size] += 1
                heat[y:y + size, x:x + size] += float(score)
    count, labels, stats, _ = cv2.connectedComponentsWithStats((votes >= 2).astype(np.uint8))
    regions = [stats[i, :4].tolist() for i in range(1, count)]

    panel_width = 520
    original = resize_width(frame, panel_width)
    hog = resize_width(hog_visual(cv2.cvtColor(cv2.resize(frame, (640, 360)), cv2.COLOR_BGR2GRAY)), panel_width)
    normalized = np.clip(heat / max(heat.max(), 1e-6) * 255, 0, 255).astype(np.uint8)
    color = cv2.applyColorMap(normalized, cv2.COLORMAP_INFERNO)
    mask = (votes > 0)[..., None]
    blended = np.where(mask, cv2.addWeighted(frame, .35, color, .65, 0), (frame * .55).astype(np.uint8))
    heat_panel = Draw(resize_width(blended, panel_width))
    scale = panel_width / width
    heat_panel.line([(0, height / 2 * scale), (panel_width, height / 2 * scale)], (255, 255, 255), 1)
    heat_panel.tag(4, height / 2 * scale + 2, "滑窗搜索区（下半幅）", (22, 22, 21), size=12, above=False)
    merged = Draw(resize_width(frame, panel_width))
    for k, (x, y, w, h) in enumerate(regions):
        merged.box([x * scale, y * scale, (x + w) * scale, (y + h) * scale], GREEN, 3)
        merged.tag(x * scale, y * scale, f"区域 {k + 1}", (21, 128, 61), size=12)
    figure = hconcat([
        panel(original, "① 原始道路帧", "test_video.mp4 第 20 帧 · 1280×720"),
        panel(hog, "② HOG 梯度方向特征", "16×16 cell · 9 个无符号方向 bin"),
        panel(heat_panel.bgr(), "③ 滑窗 SVM 响应热力图", f"64/96/128 三尺度 · 共 {windows} 个窗口"),
        panel(merged.bgr(), "④ 阈值合框结果", f"票数 ≥ 2 的连通域 · {len(regions)} 个候选区域"),
    ])
    name = write_image(out / "5a_hog_pipeline.png", figure)
    return {"hog_pipeline": {"image": name, "frame": 20, "windows": windows, "merged_regions": len(regions),
                             "balanced_accuracy": round(accuracy, 4), "training_patches": n_train, "held_out_patches": n_test}}


def ch5_viola_jones(course, out):
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    sources = [("合照 2008_002506.jpg", read_image(course / "1126/report_assets/ex3/2008_002506.jpg")),
               ("密集人群 input_test.jpg", read_image(course / "1126/report_assets/ex4/input_test.jpg"))]
    settings = [(1.05, 3), (1.1, 5), (1.3, 8)]
    columns, records = [], []
    for scale_factor, neighbors in settings:
        cells = []
        for label, image in sources:
            gray = cv2.equalizeHist(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
            timings = []
            for _ in range(3):
                started = time.perf_counter()
                boxes = cascade.detectMultiScale(gray, scaleFactor=scale_factor, minNeighbors=neighbors, minSize=(20, 20))
                timings.append((time.perf_counter() - started) * 1000)
            elapsed = float(np.median(timings))
            shown = resize_width(image, 560)
            ratio = 560 / image.shape[1]
            canvas = Draw(shown)
            for x, y, w, h in boxes:
                canvas.box([x * ratio, y * ratio, (x + w) * ratio, (y + h) * ratio], SIGNAL, 3)
            canvas.tag(6, 6, f"检出 {len(boxes)} 个 · {elapsed:.1f} ms", (22, 22, 21), size=15, above=False)
            cells.append(canvas.bgr())
            records.append({"input": label, "scale_factor": scale_factor, "min_neighbors": neighbors,
                            "boxes": int(len(boxes)), "elapsed_ms": round(elapsed, 2)})
        columns.append(border(header(vconcat(cells, gap=6), f"scaleFactor = {scale_factor} · minNeighbors = {neighbors}",
                                     "上：合照（3 人）　下：密集人群")))
    name = write_image(out / "5b_vj_ablation.png", hconcat(columns))
    return {"viola_jones_ablation": {"image": name, "cascade": "haarcascade_frontalface_default.xml",
                                     "preprocess": "灰度 + 直方图均衡，minSize 20×20，3 次计时取中位数", "runs": records}}


def torchvision_detectors():
    import torchvision.models.detection as detection

    faster_weights = detection.FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    mask_weights = detection.MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    faster = detection.fasterrcnn_resnet50_fpn_v2(weights=faster_weights).eval()
    mask = detection.maskrcnn_resnet50_fpn_v2(weights=mask_weights).eval()
    return faster, mask, faster_weights.meta["categories"]


def ch5_two_stage(_course, out):
    import torch

    source = read_image(PUBLIC / "ch4/4fg_s0_orig.png")
    faster, mask_model, categories = torchvision_detectors()
    tensor = torch.from_numpy(cv2.cvtColor(source, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255
    outputs, timings = {}, {}
    with torch.inference_mode():
        for key, model in (("faster_rcnn", faster), ("mask_rcnn", mask_model)):
            model([tensor])  # warm-up
            started = time.perf_counter()
            outputs[key] = model([tensor])[0]
            timings[key] = round((time.perf_counter() - started) * 1000, 1)
    zoom = 2
    shown = cv2.resize(source, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
    write_image(out / "5c_orig.png", shown)
    records = {}
    for key, result in outputs.items():
        keep = result["scores"] >= .5
        boxes = result["boxes"][keep].numpy() * zoom
        labels = [categories[int(i)] for i in result["labels"][keep]]
        scores = result["scores"][keep].numpy()
        canvas = Draw(shown)
        if key == "mask_rcnn":
            masks = (result["masks"][keep, 0].numpy() >= .5)
            for k, instance in enumerate(masks):
                big = cv2.resize(instance.astype(np.uint8), (shown.shape[1], shown.shape[0]), interpolation=cv2.INTER_NEAREST)
                canvas.fill_mask(big, PALETTE[k % len(PALETTE)], 125)
                contours, _ = cv2.findContours(big, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for contour in contours:
                    if len(contour) > 2:
                        canvas.line(np.vstack([contour[:, 0], contour[:1, 0]]), PALETTE[k % len(PALETTE)], 2)
        for k, (box, label, score) in enumerate(zip(boxes, labels, scores)):
            colour = PALETTE[k % len(PALETTE)]
            canvas.box(box, colour, 1 if key == "mask_rcnn" else 3, dashed=key == "mask_rcnn")
            canvas.tag(box[0], box[1], f"{label} {score:.2f}", colour, size=13)
        name = write_image(out / f"5c_{key}.png", canvas.bgr())
        records[key] = {"image": name, "detections": [{"label": l, "score": round(float(s), 3)} for l, s in zip(labels, scores)],
                        "cpu_latency_ms": timings[key]}
    return {"two_stage_compare": {"source": "ch4/4fg_s0_orig.png（PASCAL VOC 验证样例）", "orig": "5c_orig.png",
                                  "weights": "torchvision COCO_V1（R50-FPN v2）", "score_threshold": .5, "device": "cpu", **records}}


def cat_matches(boxes, truth):
    """Greedy cat-to-reference matching used by tasks.ch5_tiles (IoU >= 0.5)."""
    unmatched, pairs = set(range(len(truth))), {}
    for index in sorted((i for i, row in enumerate(boxes) if row["label"] == "cat"), key=lambda i: -boxes[i]["score"]):
        if not unmatched:
            break
        target = max(unmatched, key=lambda t: box_iou(boxes[index]["box"], truth[t]))
        if box_iou(boxes[index]["box"], truth[target]) >= .5:
            unmatched.remove(target)
            pairs[index] = target
    return pairs, unmatched


def ch5_sahi(_course, out):
    metrics = json.loads((PUBLIC / "ch5/metrics.json").read_text(encoding="utf-8"))
    scene = read_image(PUBLIC / "ch5" / metrics["image"])
    truth = metrics["truth"]
    full, tiles = metrics["results"]["full"], metrics["results"]["tiles"]
    full_pairs, full_missed = cat_matches(full["boxes"], truth)
    tile_pairs, tile_missed = cat_matches(tiles["boxes"], truth)
    recovered = sorted(set(tile_pairs.values()) - set(full_pairs.values()))
    scale = 1200 / scene.shape[1]
    s = lambda box: [v * scale for v in box]  # noqa: E731
    renders = {}
    for key, result, pairs, missed in (("full", full, full_pairs, full_missed), ("tiles", tiles, tile_pairs, tile_missed)):
        canvas = Draw(cv2.resize(scene, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA))
        for t in sorted(missed):
            canvas.box(s(truth[t]), COBALT, 3, dashed=True)
            canvas.tag(s(truth[t])[0], s(truth[t])[3] + 2, f"漏检 GT{t + 1}", COBALT, size=13, above=False)
        for index, row in enumerate(result["boxes"]):
            box = s(row["box"])
            if index in pairs:
                new = key == "tiles" and pairs[index] in recovered
                colour = GREEN if new else SIGNAL
                canvas.box(box, colour, 5 if new else 3)
                canvas.tag(box[0], box[1], f"{'切片新增' if new else '匹配'} {row['label']} {row['score']:.2f}", colour, size=14)
            else:
                canvas.box(box, MUTED, 2, dashed=True)
                canvas.tag(box[2] + 2 - 150, box[3] + 2, f"{row['label']} {row['score']:.2f}（非 cat）", MUTED, size=12, above=False)
        subtitle = (f"YOLOv8n · {result['tiles']} 次输入 · TP {result['tp']} / FN {result['fn']} · 单图 p50 {result['p50_ms']} ms（RTX 4090）")
        title = "全图直接推理（640 输入）" if key == "full" else "SAHI 切片推理（480 切片，步长 336）"
        renders[key] = border(header(canvas.bgr(), title, subtitle))
    names = {key: write_image(out / f"5d_sahi_{key}.png", image) for key, image in renders.items()}
    return {"sahi_compare": {"full": names["full"], "tiles": names["tiles"], "recovered_truth": [t + 1 for t in recovered],
                             "still_missed": [t + 1 for t in sorted(tile_missed)],
                             "legend": "橙框=两种模式都匹配；亮绿框=切片新增找回；蓝色虚线=漏检真值；灰色虚线=非 cat 类别输出"}}


def ch5_live_candidates(_course, out):
    """Low-threshold YOLOv8n candidates on scene.jpg so the browser can re-run confidence filtering and NMS."""
    import torch
    from ultralytics import YOLO

    from advanced import format_boxes, tile_starts

    metrics = json.loads((PUBLIC / "ch5/metrics.json").read_text(encoding="utf-8"))
    scene = read_image(PUBLIC / "ch5" / metrics["image"])
    model = YOLO(str(WEIGHTS / "yolov8n.pt"), task="detect")
    options = {"imgsz": 640, "conf": .05, "iou": .95, "device": "cpu", "verbose": False, "max_det": 300}
    height, width = scene.shape[:2]
    model.predict(scene, **options)
    started = time.perf_counter()
    full = format_boxes(model.predict(scene, **options)[0])
    full_ms = (time.perf_counter() - started) * 1000
    windows = [(x, y) for y in tile_starts(height, 480, 336) for x in tile_starts(width, 480, 336)]
    started = time.perf_counter()
    tiles = [row for x, y in windows for row in format_boxes(model.predict(scene[y:y + 480, x:x + 480], **options)[0], x, y)]
    tiles_ms = (time.perf_counter() - started) * 1000

    def round_rows(rows):
        return [{"box": [round(v, 1) for v in row["box"]], "score": round(row["score"], 4), "label": row["label"]} for row in rows]

    # Reference check: at the published operating point the candidates must reproduce the published detections.
    from torchvision.ops import batched_nms

    def operating(rows):
        rows = [row for row in rows if row["score"] >= .25]
        if not rows:
            return []
        keep = batched_nms(torch.tensor([r["box"] for r in rows]), torch.tensor([r["score"] for r in rows]),
                           torch.tensor([hash(r["label"]) % 10_000 for r in rows]), .45)
        return [rows[i] for i in keep.tolist()]

    check = {key: len(operating(rows)) for key, rows in (("full", full), ("tiles", tiles))}
    data = {"image": metrics["image"], "width": width, "height": height, "truth": metrics["truth"], "model": "yolov8n.pt",
            "device": "cpu", "conf_floor": .05, "tile_size": 480, "tile_stride": 336, "tiles": len(windows),
            "modes": {"full": {"boxes": round_rows(full), "cpu_ms": round(full_ms, 1)},
                      "tiles": {"boxes": round_rows(tiles), "cpu_ms": round(tiles_ms, 1)}},
            "check_at_conf025_nms045": check}
    (out / "live_candidates.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    return {"live_candidates": {"file": "live_candidates.json", "full_candidates": len(full), "tile_candidates": len(tiles),
                                "check_at_conf025_nms045": check,
                                "published": {"full": len(metrics["results"]["full"]["boxes"]), "tiles": len(metrics["results"]["tiles"]["boxes"])}}}


# ---------------------------------------------------------------- Chapter 6

LANDMARK_NAMES = ["右眼", "左眼", "鼻尖", "右嘴角", "左嘴角"]
LANDMARK_COLORS = [(225, 29, 72), (29, 78, 216), (16, 185, 129), (217, 70, 239), (245, 158, 11)]


@lru_cache(maxsize=None)
def face_detector(threshold):
    data = np.frombuffer((WEIGHTS / "face_detection_yunet_2023mar.onnx").read_bytes(), np.uint8)
    return cv2.FaceDetectorYN.create("onnx", data, [], (320, 320), score_threshold=threshold, nms_threshold=.3, top_k=5000)


@lru_cache(maxsize=1)
def face_recognizer():
    data = np.frombuffer((WEIGHTS / "face_recognition_sface_2021dec.onnx").read_bytes(), np.uint8)
    return cv2.FaceRecognizerSF.create("onnx", data, [])


def detect_faces(image, threshold=.8):
    detector = face_detector(threshold)
    detector.setInputSize((image.shape[1], image.shape[0]))
    _, faces = detector.detect(image)
    return np.zeros((0, 15), np.float32) if faces is None else faces


def embed(crop_or_image, face=None):
    recognizer = face_recognizer()
    aligned = recognizer.alignCrop(crop_or_image, face) if face is not None else crop_or_image
    feature = recognizer.feature(aligned).astype(np.float64).ravel()
    return feature / np.linalg.norm(feature), aligned


def box_crop(image, face):
    x, y, w, h = face[:4]
    crop = image[max(0, int(y)):min(image.shape[0], int(y + h)), max(0, int(x)):min(image.shape[1], int(x + w))]
    return cv2.resize(crop, (112, 112))


def ch6_lbp(course, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    image = read_image(course / "1126/report_assets/ex3/Anthony_Hopkins_0001.jpg")
    face = max(detect_faces(image), key=lambda row: row[-1])
    x, y, w, h = face[:4]
    pad = .12 * w
    crop = image[max(0, int(y - pad)):int(y + h + pad), max(0, int(x - pad)):int(x + w + pad)]
    gray = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (128, 128), interpolation=cv2.INTER_AREA).astype(np.int16)
    padded = np.pad(gray, 1, mode="edge")
    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    codes = np.zeros_like(gray, dtype=np.uint8)
    for bit, (dy, dx) in enumerate(offsets):
        neighbour = padded[1 + dy:129 + dy, 1 + dx:129 + dx]
        codes |= ((neighbour >= gray).astype(np.uint8) << bit)
    transitions = np.array([bin((c ^ ((c << 1 | c >> 7) & 255))).count("1") for c in range(256)])
    uniform_ids = {c: i for i, c in enumerate([c for c in range(256) if transitions[c] <= 2])}
    mapped = np.vectorize(lambda c: uniform_ids.get(int(c), 58))(codes)
    cy, cx = 52, 44  # a 3x3 neighbourhood near the left eye corner
    block = gray[cy - 1:cy + 2, cx - 1:cx + 2]
    bits = "".join(str(int(gray[cy + dy, cx + dx] >= gray[cy, cx])) for dy, dx in offsets)

    figure = plt.figure(figsize=(15.5, 5.2), dpi=110, facecolor="#F6F4EE")
    outer = figure.add_gridspec(1, 3, width_ratios=[1, 1, 1.25], wspace=.08)
    left = figure.add_subplot(outer[0])
    left.imshow(gray, cmap="gray", vmin=0, vmax=255)
    left.add_patch(plt.Rectangle((cx - 1.5, cy - 1.5), 3, 3, fill=False, color="#FF4D00", lw=2))
    left.set_title("① 灰度人脸（128×128）与 3×3 邻域", fontsize=12, fontweight="bold")
    left.text(2, 125, f"中心 {gray[cy, cx]}，8 邻域 {block.ravel().tolist()}\n从左上角顺时针 b0…b7 = {bits} → LBP = {int(bits[::-1], 2)}",
              fontsize=8.5, color="white", va="bottom", bbox={"facecolor": "#161615", "alpha": .75, "pad": 3})
    left.axis("off")
    middle = figure.add_subplot(outer[1])
    middle.imshow(codes, cmap="gray", vmin=0, vmax=255)
    for k in range(1, 4):
        middle.axhline(k * 32 - .5, color="#1D4ED8", lw=1.2)
        middle.axvline(k * 32 - .5, color="#1D4ED8", lw=1.2)
    middle.set_title("② 8 邻域 LBP 编码图（蓝线为 4×4 分块）", fontsize=12, fontweight="bold")
    middle.axis("off")
    inner = outer[2].subgridspec(4, 4, wspace=.12, hspace=.42)
    for r in range(4):
        for c in range(4):
            axis = figure.add_subplot(inner[r, c])
            values = np.bincount(mapped[r * 32:(r + 1) * 32, c * 32:(c + 1) * 32].ravel(), minlength=59)
            axis.bar(range(59), values / values.sum(), color="#1D4ED8", width=1)
            axis.bar([58], [values[58] / values.sum()], color="#FF4D00", width=1.6)
            axis.set_xticks([])
            axis.set_yticks([])
            axis.set_xlim(-1, 59)
            axis.set_title(f"块 ({r + 1},{c + 1})", fontsize=7.5, pad=1.5)
            for spine in axis.spines.values():
                spine.set_linewidth(.6)
    figure.text(.775, .94, "③ 4×4 分块 uniform-LBP 直方图\n58 种均匀模式（蓝）+ 1 个非均匀合并 bin（橙），拼接为 944 维",
                ha="center", va="bottom", fontsize=11, fontweight="bold")
    path = out / "6a_lbp_demo.png"
    figure.savefig(path, bbox_inches="tight", facecolor=figure.get_facecolor())
    plt.close(figure)
    return {"lbp_demo": {"image": path.name, "source": "LFW Anthony_Hopkins_0001.jpg", "size": 128, "blocks": "4×4", "bins": 59}}


def draw_landmarks(image, faces, zoom, size=13):
    canvas = Draw(cv2.resize(image, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC))
    for face in faces:
        x, y, w, h = face[:4] * zoom
        canvas.box([x, y, x + w, y + h], COBALT, 2)
        canvas.tag(x, y, f"{face[-1]:.2f}", COBALT, size=size)
        for k in range(5):
            canvas.dot((face[4 + 2 * k] * zoom, face[5 + 2 * k] * zoom), max(2.5, 3 * zoom), LANDMARK_COLORS[k])
    return canvas.bgr()


def ch6_landmarks(course, out):
    records = {}
    legend = "关键点：" + " ".join(f"{name}" for name in LANDMARK_NAMES) + "（红 蓝 绿 紫 黄）"
    for key, filename, threshold, zoom in (("group", "ex3/2008_002506.jpg", .8, 1.6), ("dense", "ex4/input_test.jpg", .6, 1.0)):
        image = read_image(course / "1126/report_assets" / filename)
        faces = detect_faces(image, threshold)
        started = time.perf_counter()
        detect_faces(image, threshold)
        elapsed = (time.perf_counter() - started) * 1000
        title = f"YuNet 人脸框 + 5 关键点 · {Path(filename).name} · 检出 {len(faces)} 张"
        figure = border(header(draw_landmarks(image, faces, zoom, 14 if key == "group" else 12), title,
                               f"置信度阈值 {threshold} · CPU {elapsed:.1f} ms · {legend}"))
        name = write_image(out / f"6b_face_5pt_{key}.png", figure)
        records[key] = {"image": name, "faces": int(len(faces)), "threshold": threshold, "cpu_ms": round(elapsed, 1),
                        "mean_score": round(float(faces[:, -1].mean()), 3) if len(faces) else None}
    return {"landmarks": {**records, "order": LANDMARK_NAMES}}


def group_faces(course):
    image = read_image(course / "1126/report_assets/ex3/2008_002506.jpg")
    faces = sorted(detect_faces(image, .8), key=lambda row: row[0])
    return image, faces


def ch6_alignment(course, out):
    hop1 = read_image(course / "1126/report_assets/ex3/Anthony_Hopkins_0001.jpg")
    hop2 = read_image(course / "1126/report_assets/ex3/Anthony_Hopkins_0002.jpg")
    group, faces = group_faces(course)
    pairs = []
    a, b = max(detect_faces(hop1), key=lambda r: r[-1]), max(detect_faces(hop2), key=lambda r: r[-1])
    pairs.append(("LFW 同人真实配对", "Anthony_Hopkins 0001 / 0002", (hop1, a), (hop2, b)))
    for index in (0, 2):
        face = faces[index]
        centre = (float(face[0] + face[2] / 2), float(face[1] + face[3] / 2))
        matrix = cv2.getRotationMatrix2D(centre, 22, 1.0)
        rotated = cv2.warpAffine(group, matrix, (group.shape[1], group.shape[0]), borderMode=cv2.BORDER_REFLECT)
        candidates = detect_faces(rotated, .5)
        target = matrix @ np.array([centre[0], centre[1], 1.0])
        match = min(candidates, key=lambda r: np.hypot(r[0] + r[2] / 2 - target[0], r[1] + r[3] / 2 - target[1]))
        pairs.append((f"合照人物 {index + 1} · 平面内旋转 22°", "2008_002506.jpg 原图 / 旋转副本", (group, face), (rotated, match)))
    rows, records = [], []
    size = 150
    for title, source, (img_a, face_a), (img_b, face_b) in pairs:
        crops = [box_crop(img_a, face_a), box_crop(img_b, face_b)]
        box_scores = [embed(c)[0] for c in crops]
        aligned = [embed(img_a, face_a), embed(img_b, face_b)]
        cos_box = float(box_scores[0] @ box_scores[1])
        cos_aligned = float(aligned[0][0] @ aligned[1][0])
        tiles = [cv2.resize(c, (size, size), interpolation=cv2.INTER_CUBIC) for c in crops + [aligned[0][1], aligned[1][1]]]
        bar =np.full((size + 64, size * 4 + 96, 3), PAPER[::-1], np.uint8)
        bar[30:30 + size, 0:size] = tiles[0]
        bar[30:30 + size, size + 6:size * 2 + 6] = tiles[1]
        bar[30:30 + size, size * 2 + 90:size * 3 + 90] = tiles[2]
        bar[30:30 + size, size * 3 + 96:size * 4 + 96] = tiles[3]
        canvas = Draw(bar)
        canvas.text((0, 4), f"{title}（{source}）", INK, 14, True)
        canvas.text((size + 3, size + 36), f"直接裁框 cos = {cos_box:.3f}", RED if cos_box < .363 else INK, 15, True, anchor="ma")
        canvas.text((size * 3 + 93, size + 36), f"五点对齐 cos = {cos_aligned:.3f}（Δ {cos_aligned - cos_box:+.3f}）",
                    GREEN if cos_aligned >= .363 else RED, 15, True, anchor="ma")
        canvas.text((size * 2 + 48, 30 + size / 2), "→", MUTED, 30, True, anchor="mm")
        rows.append(canvas.bgr())
        records.append({"pair": title, "source": source, "cos_box_crop": round(cos_box, 4), "cos_aligned": round(cos_aligned, 4)})
    body = vconcat(rows, gap=14)
    body = cv2.copyMakeBorder(body, 10, 10, 12, 12, cv2.BORDER_CONSTANT, value=PAPER[::-1])
    figure = border(header(body, "直接裁框（未对齐，112×112）  vs  5 关键点相似变换对齐（112×112）",
                           "同一身份配对的 SFace 余弦相似度；OpenCV 参考阈值 0.363（低于阈值将被判为不同人）"))
    name = write_image(out / "6c_align_ablation.png", hconcat([figure], margin=6))
    return {"align_ablation": {"image": name, "threshold": .363, "rotation_deg": 22, "pairs": records}}


def mirrored(image):
    return cv2.convertScaleAbs(cv2.flip(image, 1), alpha=.8, beta=10)


def ch6_matrix(course, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    entries = []
    for filename, label in (("Anthony_Hopkins_0001.jpg", "Hopkins 0001"), ("Anthony_Hopkins_0002.jpg", "Hopkins 0002")):
        image = read_image(course / "1126/report_assets/ex3" / filename)
        face = max(detect_faces(image), key=lambda r: r[-1])
        entries.append((label, f"LFW {filename}", "hopkins", image, face))
    group, faces = group_faces(course)
    for index, face in enumerate(faces[:3]):
        entries.append((f"合照人物 {index + 1}", "PASCAL VOC 2008_002506.jpg", f"group-{index + 1}", group, face))
    features, records = [], []
    for k, (label, source, identity, image, face) in enumerate(entries):
        feature, aligned = embed(image, face)
        features.append(feature)
        write_image(out / f"6d_face_{k}.jpg", aligned, 90)
        records.append({"file": f"6d_face_{k}.jpg", "label": label, "identity": identity, "source": source,
                        "detector_score": round(float(face[-1]), 3), "embedding": [round(float(v), 5) for v in feature]})
    features = np.asarray(features)
    cosine = np.clip(features @ features.T, -1, 1)
    euclid = np.sqrt(np.clip(2 - 2 * cosine, 0, None))
    marks = "①②③④⑤"

    figure, axes = plt.subplots(1, 2, figsize=(13, 5.6), dpi=110, facecolor="#F6F4EE")
    for axis, matrix, title, cmap in ((axes[0], cosine, "余弦相似度 cos(i, j)（越大越像）", "Blues"),
                                      (axes[1], euclid, "L2 归一化欧氏距离 d(i, j)（越小越像）", "Oranges_r")):
        axis.imshow(matrix, cmap=cmap, vmin=matrix.min(), vmax=matrix.max())
        span = max(matrix.max() - matrix.min(), 1e-9)
        for i in range(5):
            for j in range(5):
                level = (matrix[i, j] - matrix.min()) / span
                dark = level > .55 if cmap == "Blues" else level < .45
                same = i != j and records[i]["identity"] == records[j]["identity"]
                axis.text(j, i, f"{matrix[i, j]:.3f}", ha="center", va="center", fontsize=11, color="white" if dark else "#161615",
                          fontweight="bold" if same else "normal")
                if same:
                    axis.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, color="#FF4D00", lw=2.5))
        ticks = [f"{marks[k]} {r['label']}" for k, r in enumerate(records)]
        axis.set_xticks(range(5), ticks, fontsize=9, rotation=15)
        axis.set_yticks(range(5), ticks, fontsize=9)
        axis.set_title(title, fontsize=12, fontweight="bold", pad=8)
    figure.tight_layout()
    path = out / "6d_facenet_group_matrix.png"
    figure.savefig(path, bbox_inches="tight", facecolor=figure.get_facecolor())
    plt.close(figure)
    # Put the aligned crops above the heatmaps so each row and column can be matched to a face.
    heatmaps = read_image(path)
    strip = []
    for k, record in enumerate(records):
        tile = Draw(cv2.copyMakeBorder(cv2.resize(read_image(out / record["file"]), (128, 128), interpolation=cv2.INTER_CUBIC),
                                       0, 30, 0, 0, cv2.BORDER_CONSTANT, value=PAPER[::-1]))
        tile.text((64, 134), f"{marks[k]} {record['label']}", INK, 13, True, anchor="ma")
        strip.append(border(tile.bgr()))
    composite = border(header(vconcat([hconcat(strip, gap=18), heatmaps], gap=0),
                              "SFace 特征嵌入 · 5×5 对称距离矩阵",
                              "五点对齐 112×112 → 128 维 L2 归一化特征；橙框为同一身份（Hopkins 0001/0002），合照 3 人互为陌生人"))
    write_image(path, composite)
    write_image(out / "6_group_probe.jpg", group, 88)
    write_image(out / "6_hopkins_0002.jpg", read_image(course / "1126/report_assets/ex3/Anthony_Hopkins_0002.jpg"), 90)

    # Verification pairs with real thumbnails. The mirrored-brightness variant repeats the protocol of tasks.ch6_face.
    flipped = mirrored(group)
    centre = group.shape[1] - (faces[0][0] + faces[0][2] / 2)
    flipped_face = min(detect_faces(flipped, .8), key=lambda r: abs(r[0] + r[2] / 2 - centre))
    variant_feature, variant_crop = embed(flipped, flipped_face)
    write_image(out / "6e_face_mirror.jpg", variant_crop, 90)
    pair_defs = [(0, 1, "same", "LFW 同人两张照片"), ("mirror", 2, "same", "合照人物 1 · 镜像+亮度变换"),
                 (0, 2, "different", "Hopkins vs 合照人物 1"), (3, 4, "different", "合照人物 2 vs 人物 3")]
    feature_of = lambda key: variant_feature if key == "mirror" else features[key]  # noqa: E731
    file_of = lambda key: "6e_face_mirror.jpg" if key == "mirror" else records[key]["file"]  # noqa: E731
    demo_pairs = [{"a": file_of(a), "b": file_of(b), "truth": truth, "caption": caption,
                   "score": round(float(feature_of(a) @ feature_of(b)), 4)} for a, b, truth, caption in pair_defs]
    cards = []
    for pair in demo_pairs:
        tiles = [cv2.resize(read_image(out / pair[k]), (140, 140), interpolation=cv2.INTER_CUBIC) for k in ("a", "b")]
        card = np.full((140 + 70, 140 * 2 + 8, 3), PAPER[::-1], np.uint8)
        card[0:140, 0:140], card[0:140, 148:288] = tiles
        canvas = Draw(card)
        accepted = pair["score"] >= .363
        correct = accepted == (pair["truth"] == "same")
        canvas.text((144, 146), pair["caption"], INK, 13, True, anchor="ma")
        canvas.text((144, 168), f"cos = {pair['score']:.3f} · {'接受' if accepted else '拒绝'}（T = 0.363）",
                    GREEN if correct else RED, 13, True, anchor="ma")
        canvas.text((144, 190), "真值：同一身份" if pair["truth"] == "same" else "真值：不同身份", MUTED, 12, anchor="ma")
        cards.append(border(canvas.bgr(), INK))
    name = write_image(out / "6e_demo_pairs.png", hconcat(cards, gap=16))
    return {"face_gallery": {"image": path.name, "faces": records, "cosine": np.round(cosine, 4).tolist(),
                             "euclidean": np.round(euclid, 4).tolist(), "embedding_length": int(features.shape[1]),
                             "probe_images": [{"file": "6_group_probe.jpg", "label": "PASCAL VOC 合照原图"},
                                              {"file": "6_hopkins_0002.jpg", "label": "LFW Anthony_Hopkins_0002 原图"}]},
            "demo_pairs": {"image": name, "threshold": .363, "pairs": demo_pairs}}


# ---------------------------------------------------------------- Chapter 7

def flow_hsv(magnitude, angle):
    hsv = np.zeros(magnitude.shape + (3,), np.uint8)
    hsv[..., 0] = np.mod(np.rad2deg(angle) // 2, 180).astype(np.uint8)
    hsv[..., 1] = 255
    hsv[..., 2] = np.clip(magnitude * 18, 0, 255).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def colour_wheel(size=64):
    y, x = np.mgrid[-1:1:size * 1j, -1:1:size * 1j]
    radius, angle = np.hypot(x, y), np.arctan2(y, x)
    wheel = flow_hsv(np.clip(radius, 0, 1) * 14, angle)
    wheel[radius > 1] = PAPER[::-1]
    return wheel


def ch7(course, out):
    vtest = course / "12.3/第7次上机实验代码/04_optical_flow/images/vtest.mp4"
    tracks = json.loads((PUBLIC / "ch7/tracks.json").read_text(encoding="utf-8"))
    sampled = [2 * i for i in range(len(tracks["frames"]))]
    frames, fps = read_frames(vtest, set(range(0, 100)) | set(sampled))
    folder = out / "vtest_frames"
    folder.mkdir(exist_ok=True)
    for old in folder.glob("f_*.jpg"):
        old.unlink()
    sizes = 0
    for i, index in enumerate(sampled):
        write_image(folder / f"f_{i:03d}.jpg", resize_width(frames[index], 480), 68)
        sizes += (folder / f"f_{i:03d}.jpg").stat().st_size
    visuals = {"vtest_frames": {"folder": "vtest_frames", "pattern": "f_{index:03d}.jpg", "count": len(sampled), "width": 480,
                                "quality": 68, "source_frame_step": 2, "fps": tracks["fps"], "bytes": sizes}}

    # 7a: LK sparse trajectories over 10 frames vs Farneback dense flow at frames 25/50/75.
    rows, lk_records = [], []
    cell = 384
    for t in (25, 50, 75):
        grays = {k: cv2.cvtColor(frames[k], cv2.COLOR_BGR2GRAY) for k in range(t - 10, t + 1)}
        points = cv2.goodFeaturesToTrack(grays[t - 10], 140, .01, 7)
        trails = [[p.ravel()] for p in points]
        alive = np.ones(len(points), bool)
        current = points
        for k in range(t - 9, t + 1):
            nxt, status, _ = cv2.calcOpticalFlowPyrLK(grays[k - 1], grays[k], current, None)
            alive &= status.ravel() == 1
            for trail, p in zip(trails, nxt):
                trail.append(p.ravel())
            current = nxt
        moving = [np.array(tr) for tr, ok in zip(trails, alive) if ok and np.linalg.norm(tr[-1] - tr[0]) > 2]
        lk = Draw(frames[t].copy())
        for k, trail in enumerate(moving):
            colour = PALETTE[k % len(PALETTE)]
            lk.line(trail, colour, 2)
            lk.dot(trail[-1], 3, colour)
        displacement = cv2.calcOpticalFlowFarneback(grays[t - 1], grays[t], None, .5, 3, 15, 3, 5, 1.2, 0)
        magnitude, angle = cv2.cartToPolar(displacement[..., 0], displacement[..., 1])
        dense = flow_hsv(np.nan_to_num(magnitude), angle)
        wheel = colour_wheel(70)
        dense[8:78, -78:-8] = wheel
        p95 = float(np.percentile(magnitude, 95))
        tiles = [panel(resize_width(frames[t], cell), f"第 {t} 帧 · 原始画面", f"vtest.mp4 · {fps:.0f} FPS · 768×576"),
                 panel(resize_width(lk.bgr(), cell), "LK 稀疏角点轨迹（前 10 帧）", f"{int(alive.sum())}/{len(points)} 个角点持续跟踪，{len(moving)} 条运动轨迹"),
                 panel(resize_width(dense, cell), "Farneback 稠密光流（HSV）", f"色相=方向，亮度=幅值 · p95 位移 {p95:.2f} px/帧")]
        rows.append(hconcat(tiles, margin=0))
        lk_records.append({"frame": t, "corners": len(points), "tracked": int(alive.sum()), "moving_trails": len(moving),
                           "farneback_p95": round(p95, 3)})
    figure = cv2.copyMakeBorder(vconcat(rows, gap=10), 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=PAPER[::-1])
    visuals["lk_vs_farneback"] = {"image": write_image(out / "7a_lk_vs_farneback.png", figure), "rows": lk_records}

    # 7c: pick the busiest crossing interval from the replay and draw both trackers on the real frames.
    def busy(i):
        boxes = [row["box"] for row in tracks["frames"][i]["deep_sort"] + tracks["frames"][i]["byte_track"]]
        overlaps = sum(box_iou(a, b) > .05 for k, a in enumerate(boxes) for b in boxes[k + 1:])
        return len(boxes) + 2 * overlaps

    t = max(range(10, len(tracks["frames"]) - 10), key=lambda i: busy(i - 10) + busy(i) + busy(i + 10))
    keys = (t - 10, t, t + 10)
    rows, summary = [], {}
    for tracker, title in (("deep_sort", "Deep SORT（外观 ReID + 级联匹配）"), ("byte_track", "ByteTrack（高低分两阶段关联）")):
        seen_before = {row["id"] for frame in tracks["frames"][:keys[0] + 1] for row in frame[tracker]}
        new_ids = sorted({row["id"] for frame in tracks["frames"][keys[0] + 1:keys[2] + 1] for row in frame[tracker]} - seen_before)
        tiles = []
        for i in keys:
            canvas = Draw(resize_width(frames[sampled[i]], 512))
            ratio = 512 / tracks["width"]
            for row in tracks["frames"][i][tracker]:
                colour = PALETTE[row["id"] % len(PALETTE)]
                box = [v * ratio for v in row["box"]]
                canvas.box(box, colour, 3 if row["id"] in new_ids else 2, dashed=row["id"] in new_ids)
                canvas.tag(box[0], box[1], f"#{row['id']}" + ("（新）" if row["id"] in new_ids else ""), colour, size=12)
            offset = "t − 10" if i == keys[0] else "t" if i == keys[1] else "t + 10"
            tiles.append(panel(canvas.bgr(), f"{offset} · {tracks['frames'][i]['time']:.1f} s", f"{len(tracks['frames'][i][tracker])} 条在册轨迹"))
        rows.append(border(header(hconcat(tiles, margin=6), title,
                                  f"2 秒窗口内新出现 ID {len(new_ids)} 个（虚线框 + “新”）"), INK))
        summary[tracker] = {"new_ids": len(new_ids), "ids": new_ids}
    figure = cv2.copyMakeBorder(vconcat(rows, gap=12), 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=PAPER[::-1])
    visuals["mot_keyframes"] = {"image": write_image(out / "7c_mot_keyframe_compare.png", figure),
                                "frames": list(keys), "times": [tracks["frames"][i]["time"] for i in keys], "summary": summary}

    # 7d: YOLOv8n vehicles + built-in SORT + a counting segment on the course road videos.
    folder = course / "1126/work/ex1/练习1/vehicle-detection"
    short = road_tracks(folder / "test_video.mp4", 38, 1)
    full = road_tracks(folder / "project_video.mp4", 500, 2)
    video, (x_line, y_top, y_bottom) = full["frames"], full["line"]
    pick = max(full["boxes"], key=lambda i: (len(full["boxes"][i]), -i))
    height, width = video[pick].shape[:2]
    top, bottom = int(.38 * height), int(.80 * height)  # drop the sky and the bonnet
    crop = video[pick][top:bottom]
    shift = lambda pts: [(x, y - top) for x, y in pts]  # noqa: E731
    detect_panel = Draw(crop.copy())
    detect_panel.line(shift([(x_line, y_top), (x_line, y_bottom)]), SIGNAL, 5)
    detect_panel.tag(x_line + 8, y_top - top - 2, f"计数线 · 20 s 内越线 {full['crossings']} 辆", SIGNAL, size=20)
    for tid, box, label in full["boxes"][pick]:
        colour = PALETTE[tid % len(PALETTE)]
        detect_panel.box([box[0], box[1] - top, box[2], box[3] - top], colour, 3)
        detect_panel.tag(box[0], box[1] - top, f"ID {tid} · {label}", colour, size=16)
    trail_panel = Draw((crop * .55 + 255 * .45).astype(np.uint8))
    trail_panel.line(shift([(x_line, y_top), (x_line, y_bottom)]), SIGNAL, 4)
    for tid, pts in full["history"].items():
        if len(pts) < 3:
            continue
        colour = PALETTE[tid % len(PALETTE)]
        trail_panel.line(shift([(x, y) for _, x, y in pts]), colour, 4)
        trail_panel.dot(shift([pts[-1][1:]])[0], 6, colour)
        if len(pts) >= 12:
            trail_panel.tag(min(pts[-1][1] + 6, width - 90), pts[-1][2] - top + 4, f"ID {tid}", colour, size=15, above=False)
    summary = "、".join(f"{k} {v}" for k, v in sorted(full["counts"].items()))
    figure = cv2.copyMakeBorder(vconcat([
        panel(resize_width(detect_panel.bgr(), 1240), "YOLOv8n 车辆检测 + 内置 SORT 轨迹 ID",
              f"project_video.mp4 第 {pick} 帧（裁去天空与车头）· 单帧 CPU p50 {full['cpu_p50_ms']} ms"),
        panel(resize_width(trail_panel.bgr(), 1240), "前 20 s 多帧轨迹叠加（每 2 帧处理 1 帧，12.5 FPS）",
              f"共 {len(full['history'])} 条车辆轨迹（{summary}）· 橙色竖线为对向车道计数线，左侧密集短轨迹为对向来车"),
    ], gap=10), 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=PAPER[::-1])
    visuals["traffic_counting"] = {
        "image": write_image(out / "7d_traffic_counting.png", figure), "video": "project_video.mp4", "seconds": 20,
        "processed_frames": len(video), "tracks": len(full["history"]), "class_counts": full["counts"],
        "line_crossings": full["crossings"], "line": {"x_ratio": .16, "y_ratio": [.56, .74]}, "cpu_p50_ms": full["cpu_p50_ms"],
        "tracker": full["tracker"], "detector": "yolov8n.pt（COCO car / motorcycle / bus / truck，conf 0.3）",
        "test_video_check": {"frames": 38, "tracks": len(short["history"]), "line_crossings": short["crossings"],
                             "note": "test_video.mp4 仅 1.5 s，期间无车辆越过计数线，故计数演示使用同目录完整版 project_video.mp4"}}
    return visuals


def road_tracks(path, limit, step):
    """Run YOLOv8n vehicle detection + SortTracker on a road clip; count crossings of a vertical segment."""
    from trackers import SortTracker
    from ultralytics import YOLO

    model = YOLO(str(WEIGHTS / "yolov8n.pt"), task="detect")
    names = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
    tracker = SortTracker(max_age=6, min_hits=2, iou_threshold=.2, min_score=.3)
    capture = cv2.VideoCapture(str(path))
    frames, boxes, history, labels, timings = {}, {}, {}, {}, []
    index = 0
    while index < limit:
        ok, frame = capture.read()
        if not ok:
            break
        if index % step == 0:
            started = time.perf_counter()
            data = model.predict(frame, conf=.3, classes=list(names), imgsz=640, device="cpu", verbose=False)[0].boxes.data.numpy()
            timings.append((time.perf_counter() - started) * 1000)
            frames[index] = frame
            boxes[index] = []
            for track in tracker.update(data[:, :5]):
                x1, y1, x2, y2 = track["box"]
                history.setdefault(track["id"], []).append((index, (x1 + x2) / 2, y2))
                if len(data):
                    best = max(range(len(data)), key=lambda k: box_iou(track["box"], data[k, :4]))
                    labels[track["id"]] = names[int(data[best, 5])]
                boxes[index].append((track["id"], track["box"], labels.get(track["id"], "vehicle")))
        index += 1
    capture.release()
    height, width = next(iter(frames.values())).shape[:2]
    line = (.16 * width, .56 * height, .74 * height)
    crossings = sum(any((x0 - line[0]) * (x1 - line[0]) < 0 and line[1] <= (y0 + y1) / 2 <= line[2]
                        for (_, x0, y0), (_, x1, y1) in zip(pts, pts[1:])) for pts in history.values())
    counts = {}
    for tid in history:
        counts[labels.get(tid, "vehicle")] = counts.get(labels.get(tid, "vehicle"), 0) + 1
    return {"frames": frames, "boxes": boxes, "history": history, "counts": counts, "crossings": int(crossings),
            "line": line, "cpu_p50_ms": percentile(timings, 50), "tracker": SortTracker.name}


# ---------------------------------------------------------------- Chapter 8

def draw_skeletons(image, people, scale, width=3):
    canvas = Draw(image)
    for k, joints in enumerate(people):
        colour = PALETTE[k % len(PALETTE)]
        points = [None if p is None else (p[0] * scale, p[1] * scale) for p in joints]
        for a, b in COCO_LIMBS:
            if points[a] is not None and points[b] is not None:
                canvas.line([points[a], points[b]], colour, width)
        for p in points:
            if p is not None:
                canvas.dot(p, 3.5, colour)
    return canvas.bgr()


def ch8(course, out):
    from ultralytics import YOLO

    lab = course / "12.3/第7次上机实验代码"
    comparison = json.loads((PUBLIC / "ch8/pose-comparison.json").read_text(encoding="utf-8"))
    joints = json.loads((PUBLIC / "ch8/joints.json").read_text(encoding="utf-8"))
    cmp_index = [3 * i for i in range(len(comparison["frames"]))]  # tasks.ch8_alphapose: first 150 frames, step 3
    joint_index = [row["frame"] for row in joints["frames"]]
    video = lab / "01_alphapose/images/pose.mp4"
    capture = cv2.VideoCapture(str(video))
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    if max(joint_index) >= total:
        raise ValueError("joints.json 帧号超出 pose.mp4 范围")
    for folder in ("pose_cmp_frames", "joint_frames"):
        (out / folder).mkdir(exist_ok=True)
        for old in (out / folder).glob("f_*.jpg"):
            old.unlink()
    model = YOLO(str(WEIGHTS / "yolov8n-pose.pt"), task="pose")
    pick = max(range(len(comparison["frames"])), key=lambda i: len(comparison["frames"][i]["openpose"]))
    sizes = {"pose_cmp_frames": 0, "joint_frames": 0}
    sampled = []
    capture = cv2.VideoCapture(str(video))
    try:
        for index in range(max(max(cmp_index), max(joint_index)) + 1):
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"无法读取 pose.mp4 第 {index} 帧")
            if index in joint_index:
                path = out / "joint_frames" / f"f_{joint_index.index(index):03d}.jpg"
                write_image(path, resize_width(frame, 420), 60)
                sizes["joint_frames"] += path.stat().st_size
            if index in cmp_index:
                path = out / "pose_cmp_frames" / f"f_{cmp_index.index(index):03d}.jpg"
                write_image(path, resize_width(frame, 480), 65)
                sizes["pose_cmp_frames"] += path.stat().st_size
                sampled.append(frame)
    finally:
        capture.release()
    # Time inference in its own loop so video decoding and JPEG writes do not inflate the latency.
    yolo_frames, timings = [], []
    for _ in range(3):
        model.predict(sampled[0], conf=.25, imgsz=640, device="cpu", verbose=False)
    for frame in sampled:
        started = time.perf_counter()
        result = model.predict(frame, conf=.25, imgsz=640, device="cpu", verbose=False)[0]
        timings.append((time.perf_counter() - started) * 1000)
        people = [[[round(float(x), 2), round(float(y), 2)] if score >= .25 and (x or y) else None for x, y, score in person]
                  for person in result.keypoints.data.numpy().tolist()] if result.keypoints is not None else []
        yolo_frames.append({"people": people})
    chosen = sampled[pick]
    pose_yolo = {"width": comparison["width"], "height": comparison["height"], "fps": comparison["fps"], "model": "yolov8n-pose.pt",
                 "device": "cpu", "frames": yolo_frames}
    (out / "pose-yolov8.json").write_text(json.dumps(pose_yolo, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    counts = [len(frame["people"]) for frame in yolo_frames]
    yolov8_pose = {"source": "Course pose.mp4", "model": "YOLOv8n-Pose（单阶段，COCO-17）", "device": "cpu",
                   "frames": len(yolo_frames), "frames_with_detections": int(sum(c > 0 for c in counts)),
                   "multiperson_frames": int(sum(c > 1 for c in counts)), "mean_people": round(float(np.mean(counts)), 2),
                   "max_people": int(max(counts)), "latency_ms": {"p50": percentile(timings, 50), "p95": percentile(timings, 95)},
                   "poses": "pose-yolov8.json", "sampling": "前 150 帧每 3 帧取 1 帧，与 AlphaPose/OpenPose 相同"}

    scale = 640 / comparison["width"]
    base = resize_width(chosen, 640)
    current = comparison["frames"][pick]
    figure = hconcat([
        panel(draw_skeletons(base.copy(), current["alpha"], scale), "AlphaPose（自顶向下）",
              f"YOLOv5s 检人 → FastPose 单人关键点 · {len(current['alpha'])} 人"),
        panel(draw_skeletons(base.copy(), current["openpose"], scale), "OpenPose BODY_25（自底向上 PAF）",
              f"全图热图 + 部位关联场组装 · {len(current['openpose'])} 人"),
        panel(draw_skeletons(base.copy(), yolo_frames[pick]["people"], scale), "YOLOv8n-Pose（单阶段）",
              f"检测框与关键点同时回归 · {len(yolo_frames[pick]['people'])} 人"),
    ])
    figure = border(header(figure, f"pose.mp4 第 {cmp_index[pick]} 帧（采样第 {pick} 帧）· 三种姿态估计范式同帧对比",
                           "仅绘制三者共有的 COCO-17 关节点；颜色区分同帧不同人体"), INK)
    visuals = {"pose_cmp_frames": {"folder": "pose_cmp_frames", "pattern": "f_{index:03d}.jpg", "count": len(cmp_index),
                                   "width": 480, "quality": 65, "source_frame_step": 3, "bytes": sizes["pose_cmp_frames"]},
               "joint_frames": {"folder": "joint_frames", "pattern": "f_{index:03d}.jpg", "count": len(joint_index),
                                "width": 420, "quality": 60, "source_frame_step": 1, "bytes": sizes["joint_frames"]},
               "pose_3paradigms": {"image": write_image(out / "8b_pose_3paradigms.png", figure), "sample": pick,
                                   "video_frame": cmp_index[pick], "people": {"alphapose": len(current["alpha"]),
                                   "openpose": len(current["openpose"]), "yolov8_pose": len(yolo_frames[pick]["people"])}}}

    metrics = json.loads((PUBLIC / "ch8/metrics.json").read_text(encoding="utf-8"))
    strips = {}
    for case in metrics["i3d"]["cases"]:
        name = case["sample"]
        picks = np.linspace(0, case["frames"] - 1, 5).round().astype(int).tolist()
        clip, fps = read_frames(lab / "03_i3d/images" / name, picks)
        tiles = []
        for k in picks:
            tile = Draw(cv2.resize(clip[k], (320, 240), interpolation=cv2.INTER_AREA))
            tile.tag(4, 4, f"帧 #{k} · {k / fps:.2f} s", (22, 22, 21), size=13, above=False)
            tiles.append(border(tile.bgr()))
        top = case["top5"][0]
        figure = border(header(hconcat(tiles, gap=8, margin=8), f"{name} · I3D 输入前 {case['frames']} 帧中均匀抽取 5 帧",
                               f"Kinetics-400 Top-1：{top['label']}（{top['probability'] * 100:.2f}%）· {case['windows']} 个 64 帧时间窗平均"))
        key = Path(name).stem
        strips[key] = {"image": write_image(out / f"8a_{key}_strip.png", figure), "frames": picks, "fps": fps}
    visuals["i3d_strips"] = strips
    return visuals, yolov8_pose


# ---------------------------------------------------------------- metrics merge and checks

def merge_metrics(chapter, visuals, extra=None):
    path = PUBLIC / chapter / "metrics.json"
    text = path.read_text(encoding="utf-8")
    original = json.loads(text)
    data = json.loads(text)
    data.setdefault("visuals", {}).update(visuals)
    for key, value in (extra or {}).items():
        if key in original and key not in OWNED_KEYS:
            raise KeyError(f"{chapter}/metrics.json 已有 {key}，拒绝覆盖")
        data[key] = value
    for key, value in original.items():
        if key not in OWNED_KEYS and data[key] != value:
            raise AssertionError(f"{chapter}/metrics.json 的 {key} 被改动")
    path.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")


def referenced_files(visuals):
    names = []
    if isinstance(visuals, dict):
        for key, value in visuals.items():
            if key in {"image", "file", "orig", "full", "tiles", "a", "b"} and isinstance(value, str) and "." in value:
                names.append(value)
            elif key == "folder" and isinstance(value, str):
                names.append(value + "/")
            else:
                names.extend(referenced_files(value))
    elif isinstance(visuals, list):
        for item in visuals:
            names.extend(referenced_files(item))
    return names


def verify(chapters):
    report, ok = [], True
    for chapter in chapters:
        folder = PUBLIC / chapter
        data = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
        total = 0
        for name in sorted(set(referenced_files(data.get("visuals", {})) + ["metrics.json"])):
            targets = sorted((folder / name).glob("f_*.jpg")) if name.endswith("/") else [folder / name]
            if not targets:
                ok = False
                report.append(f"  ✗ {chapter}/{name} 为空目录")
            for target in targets:
                size = target.stat().st_size if target.is_file() else 0
                total += size
                readable = size > 0 and (target.suffix == ".json" or cv2.imdecode(np.fromfile(str(target), np.uint8), cv2.IMREAD_COLOR) is not None)
                if not readable:
                    ok = False
                    report.append(f"  ✗ {chapter}/{target.relative_to(folder)} 缺失、0 字节或无法解码")
            if not name.endswith("/") or targets:
                shown = f"{name}（{len(targets)} 张）" if name.endswith("/") else name
                report.append(f"  ✓ {chapter}/{shown}  {sum(t.stat().st_size for t in targets if t.is_file()) / 1024:.0f} KB")
        report.append(f"  = {chapter} 新增与引用资产合计 {total / 1024 / 1024:.2f} MB")
    print("\n".join(report))
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--course", type=Path, default=CV_ROOT.parent, help="含 1126/ 与 12.3/ 的课程根目录")
    parser.add_argument("--only", default="ch5,ch6,ch7,ch8", help="逗号分隔的章节，例如 ch5,ch7")
    parser.add_argument("--verify-only", action="store_true")
    options = parser.parse_args()
    chapters = [c.strip() for c in options.only.split(",") if c.strip()]
    cv2.setNumThreads(4)
    if not options.verify_only:
        for chapter in chapters:
            started = time.perf_counter()
            out = PUBLIC / chapter
            print(f"[{chapter}] 生成中 …", flush=True)
            if chapter == "ch5":
                visuals = {}
                for step in (ch5_hog, ch5_viola_jones, ch5_two_stage, ch5_sahi, ch5_live_candidates):
                    visuals.update(step(options.course, out))
                    print(f"  · {step.__name__} 完成", flush=True)
                merge_metrics("ch5", visuals)
            elif chapter == "ch6":
                visuals = {}
                for step in (ch6_lbp, ch6_landmarks, ch6_alignment, ch6_matrix):
                    visuals.update(step(options.course, out))
                    print(f"  · {step.__name__} 完成", flush=True)
                merge_metrics("ch6", visuals)
            elif chapter == "ch7":
                merge_metrics("ch7", ch7(options.course, out))
            elif chapter == "ch8":
                visuals, yolov8_pose = ch8(options.course, out)
                merge_metrics("ch8", visuals, {"yolov8_pose": yolov8_pose})
            else:
                raise SystemExit(f"未知章节 {chapter}")
            print(f"[{chapter}] 完成，用时 {time.perf_counter() - started:.1f} s", flush=True)
    print("自检：")
    if not verify(chapters):
        raise SystemExit("资产自检失败")
    print("全部资产存在、非空且可解码；metrics.json 原有字段未改动。")


if __name__ == "__main__":
    main()
