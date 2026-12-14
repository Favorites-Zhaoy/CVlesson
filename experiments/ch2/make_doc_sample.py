"""生成「文档扫描矫正仪」的预置测试图：课程讲义页 + 透视倾斜 + 台灯光照不均与阴影。

    python experiments/ch2/make_doc_sample.py

输出 public/experiments/ch2/doc_sample_skewed.png（< 200 KB）。全部内容为合成，不含任何真实照片。
"""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).resolve().parents[2] / "public" / "experiments" / "ch2" / "doc_sample_skewed.png"


def font(size, bold=False):
    names = (["msyhbd.ttc", "simhei.ttf"] if bold else []) + ["msyh.ttc", "simhei.ttf", "NotoSansCJK-Regular.ttc", "PingFang.ttc"]
    for folder in (Path("C:/Windows/Fonts"), Path("/usr/share/fonts/opentype/noto"), Path("/System/Library/Fonts")):
        for name in names:
            if (folder / name).is_file():
                return ImageFont.truetype(str(folder / name), size)
    return ImageFont.load_default()


def page():
    width, height = 840, 1188  # A4 比例
    image = Image.new("RGB", (width, height), (250, 249, 245))
    draw = ImageDraw.Draw(image)
    draw.text((64, 58), "计算机视觉 · 第 2 章 图像处理基础", font=font(34, True), fill=(22, 22, 21))
    draw.line([(64, 112), (width - 64, 112)], fill=(255, 77, 0), width=4)
    lines = [
        ("2.1 透视变换", True),
        ("平面文档在相机中成像时满足单应性关系 x' = Hx，H 为 3×3 矩阵，", False),
        ("有 8 个自由度。已知四对对应点即可求解 H，再用 warpPerspective", False),
        ("把倾斜的纸面拉回正视图。", False),
        ("2.2 光照不均与去阴影", True),
        ("台灯照明使纸面亮度由中心向边缘衰减。全局阈值（Otsu）只选", False),
        ("一个 T，阴影区文字与背景一起被判为黑色；先估计背景亮度再", False),
        ("相除，或改用自适应阈值，可得到均匀的扫描件。", False),
        ("2.3 特征匹配与拼接", True),
        ("SIFT 关键点 + 比值检验 + RANSAC 估计单应性，多频段融合可", False),
        ("消除拼接缝。", False),
    ]
    y = 150
    for text, heading in lines:
        y += 18 if heading else 0
        draw.text((64, y), text, font=font(30 if heading else 25, heading), fill=(29, 78, 216) if heading else (40, 40, 38))
        y += 52 if heading else 42
    # 一个小表格和公式框，便于观察矫正后直线是否平行。
    top = y + 24
    for row in range(4):
        draw.line([(64, top + row * 46), (width - 64, top + row * 46)], fill=(22, 22, 21), width=2)
    for col, x in enumerate([64, 300, 560, width - 64]):
        draw.line([(x, top), (x, top + 138)], fill=(22, 22, 21), width=2)
    cells = [["方法", "阴影鲁棒", "耗时"], ["Otsu 全局", "差", "极快"], ["背景除法 + 自适应", "好", "快"]]
    for r, row in enumerate(cells):
        for c, text in enumerate(row):
            draw.text(([64, 300, 560][c] + 14, top + r * 46 + 9), text, font=font(23, r == 0), fill=(22, 22, 21))
    draw.text((64, height - 80), "CV ATLAS · 合成测试页（不含真实照片）", font=font(20), fill=(124, 122, 116))
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def main():
    sheet = page()
    h, w = sheet.shape[:2]
    canvas_w, canvas_h = 960, 1100
    # 深色桌面纹理：随机噪声 + 横向木纹。
    rng = np.random.default_rng(2026)
    grain = cv2.GaussianBlur(rng.normal(0, 1, (canvas_h, canvas_w)).astype(np.float32), (0, 0), sigmaX=24, sigmaY=2)
    grain = (grain - grain.min()) / (grain.max() - grain.min())
    desk = np.stack([62 + 34 * grain, 88 + 40 * grain, 118 + 46 * grain], axis=-1).astype(np.uint8)
    source = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    target = np.float32([[205, 120], [790, 205], [880, 1000], [95, 935]])
    matrix = cv2.getPerspectiveTransform(source, target)
    warped = cv2.warpPerspective(sheet, matrix, (canvas_w, canvas_h))
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), matrix, (canvas_w, canvas_h))
    mask = cv2.GaussianBlur(mask, (3, 3), 0).astype(np.float32)[..., None] / 255
    # 纸张投影到桌面的软阴影。
    shadow = cv2.GaussianBlur(cv2.warpAffine(mask[..., 0], np.float32([[1, 0, 14], [0, 1, 18]]), (canvas_w, canvas_h)), (0, 0), 12)
    scene = desk.astype(np.float32) * (1 - 0.45 * shadow[..., None])
    scene = scene * (1 - mask) + warped.astype(np.float32) * mask
    # 台灯光照：右上亮、左下暗，再叠加一条手臂投下的斜向阴影。
    yy, xx = np.mgrid[0:canvas_h, 0:canvas_w].astype(np.float32)
    lamp = 1.12 - 0.62 * np.clip(np.hypot((xx - 820) / 900, (yy - 80) / 1000), 0, 1)
    arm = 1 - 0.38 * np.clip(1 - np.abs((xx * 0.8 + yy * 0.6 - 820) / 120), 0, 1) * (yy > 520)
    scene = np.clip(scene * lamp[..., None] * arm[..., None], 0, 255)
    scene = cv2.GaussianBlur(scene.astype(np.uint8), (3, 3), 0)
    scene = cv2.resize(scene, (720, 825), interpolation=cv2.INTER_AREA)
    # 256 色调色板 + Floyd–Steinberg 抖动：PNG 压到 200 KB 以内，光照渐变不出现色带。
    palette = Image.fromarray(cv2.cvtColor(scene, cv2.COLOR_BGR2RGB)).quantize(colors=256, method=Image.Quantize.MEDIANCUT,
                                                                              dither=Image.Dither.FLOYDSTEINBERG)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    palette.save(OUT, optimize=True)
    print(f"写入 {OUT}（{OUT.stat().st_size / 1024:.0f} KB）")


if __name__ == "__main__":
    main()
