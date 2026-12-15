"""Export the LIVE 02-B copies of the three EXP. 2-G input pairs."""

from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
COURSE_IMAGES = ROOT / "experiments/assets/hw2_images/图片及参考代码"
PUBLIC = ROOT / "public/experiments/ch2"
OUTPUT = PUBLIC / "match_presets"
JPEG_LIMIT = 180_000


def read_rgb(path):
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unable to decode {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def export_jpeg(name, rgb):
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    for quality in range(92, 19, -4):
        ok, jpeg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if ok and 0 < jpeg.nbytes < JPEG_LIMIT:
            (OUTPUT / name).write_bytes(jpeg.tobytes())
            print(f"{name}: {rgb.shape[1]} x {rgb.shape[0]}, {jpeg.nbytes:,} bytes")
            return
    raise ValueError(f"Unable to encode {name} under {JPEG_LIMIT} bytes")


def main():
    # Public 2e_in1.png is pixel-identical to the course in1.png used by run_2g_sift_vs_xfeat.
    # Preserve that experiment's geometry, RGB darkening and seeded noise before JPEG encoding.
    base = cv2.resize(read_rgb(PUBLIC / "2e_in1.png"), (640, 480), interpolation=cv2.INTER_AREA)
    h, w = base.shape[:2]
    src_pts = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst_pts = np.float32([[90, 35], [w - 40, 95], [w - 110, h - 25], [30, h - 80]])
    H_persp = cv2.getPerspectiveTransform(src_pts, dst_pts)
    base_persp = cv2.warpPerspective(base, H_persp, (w, h))

    dst_pts2 = np.float32([[40, 20], [w - 30, 50], [w - 50, h - 30], [20, h - 40]])
    H_illum = cv2.getPerspectiveTransform(src_pts, dst_pts2)
    base_dark = cv2.warpPerspective(base, H_illum, (w, h))
    dark_f = (base_dark.astype(np.float32) / 255.0) ** 2.6
    dark_f[:, :, 0] *= 0.65
    dark_f[:, :, 1] *= 0.78
    dark_f[:, :, 2] *= 1.05
    rng = np.random.default_rng(123)
    base_dark = np.clip(dark_f * 255.0 + rng.normal(0, 5.0, base_dark.shape), 0, 255).astype(np.uint8)

    eiffel1, eiffel2 = (cv2.resize(read_rgb(COURSE_IMAGES / f"Eiffel_{i}.jpg"), (540, 680)) for i in (1, 2))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, images in (("lowlight", (base, base_dark)), ("perspective", (base, base_persp)), ("eiffel", (eiffel1, eiffel2))):
        for index, rgb in enumerate(images, start=1):
            export_jpeg(f"{name}_{index}.jpg", rgb)


if __name__ == "__main__":
    main()
