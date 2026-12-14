"""下载 OpenCV 官方拼接图对，用 Ch.2 后端生成离线全景及指标。"""
import base64
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from http.client import IncompleteRead
from pathlib import Path
from urllib.request import urlopen

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "public" / "experiments" / "ch2" / "stitch_presets"
SOURCE = "https://raw.githubusercontent.com/opencv/opencv_extra/4.x/testdata/stitching/"
PAIRS = {"boat": ("boat1.jpg", "boat2.jpg"), "exposure": ("s1.jpg", "s2.jpg"), "building": ("a1.png", "a2.png")}
BLENDS = ("direct", "feather", "multiband")

sys.path.insert(0, str(ROOT / "backend"))
from ch2_apps import StitchRequest, shrink, stitch


def decode(content):
    image = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("无法解码图像")
    return image


def download(item):
    filename, source = item
    for attempt in range(3):
        try:
            with urlopen(SOURCE + source, timeout=30) as response:
                content = response.read()
            break
        except (OSError, IncompleteRead):
            if attempt == 2:
                raise
    image = shrink(decode(content), 1200)
    if filename == "exposure_right.jpg":
        image = cv2.convertScaleAbs(image, alpha=0.76)
    while True:
        ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            raise ValueError(f"无法编码 {filename}")
        if encoded.size <= 260_000:
            content = encoded.tobytes()
            (OUT / filename).write_bytes(content)
            return filename, "data:image/jpeg;base64," + base64.b64encode(content).decode("ascii")
        image = shrink(image, int(max(image.shape[:2]) * 0.9))


def save_result(filename, data_url):
    content = base64.b64decode(data_url.split(",", 1)[1], validate=True)
    if not 0 < len(content) < 500_000:
        raise ValueError(f"{filename} 的文件大小超出 500 KB 限制")
    (OUT / filename).write_bytes(content)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sources = [(f"{scene}_{side}.jpg", source) for scene, pair in PAIRS.items()
               for side, source in zip(("left", "right"), pair)]
    with ThreadPoolExecutor(max_workers=3) as workers:
        inputs = dict(workers.map(download, sources))

    metrics = {}
    for scene in PAIRS:
        metrics[scene] = {}
        image1, image2 = (inputs[f"{scene}_{side}.jpg"] for side in ("left", "right"))
        for blend in BLENDS:
            result = stitch(StitchRequest(image1=image1, image2=image2, blend=blend))
            matches = result.pop("match_image")
            if blend == "direct":
                save_result(f"{scene}_matches.jpg", matches)
            save_result(f"{scene}_{blend}.jpg", result.pop("panorama_image"))
            result.pop("panorama_direct")
            metrics[scene][blend] = result
        result = metrics[scene]["multiband"]
        print(f"{scene}: 视野 {result['fov_gain_pct']:+.1f}%，内点 {result['inliers']}/{result['matches']}，"
              f"接缝梯度变化 {-result['seam_reduction_pct']:+.1f}%")

    input_names = {filename for filename, _ in sources}
    images = sorted(OUT.glob("*.jpg"))
    for path in images:
        content = path.read_bytes()
        height, width = decode(content).shape[:2]
        if not 0 < len(content) < 500_000 or (path.name in input_names and (max(width, height) > 1200 or len(content) > 260_000)):
            raise ValueError(f"{path.name} 未通过尺寸或文件大小检查")
        print(f"{path.name}: {width}×{height}, {len(content) / 1000:.1f} KB")
    (OUT / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"已验证 {len(images)} 张 JPEG 均可解码且小于 500 KB。")


if __name__ == "__main__":
    main()
