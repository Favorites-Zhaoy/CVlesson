"""
第 2 章完整实验脚本（基础 + 上机 1 + 上机 2 + 拼接改进 + SIFT vs XFeat 前沿对比）
在远程 4090-B 或本地运行，统一导出可视化 PNG 与 metrics.json。
"""
import json
import math
import os
import time
import warnings

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from skimage.feature import hog, local_binary_pattern
from skimage.metrics import peak_signal_noise_ratio as psnr_fn
from skimage.metrics import structural_similarity as ssim_fn

warnings.filterwarnings("ignore")

WORK = os.environ.get("CV_WORK_DIR", "/home/zys/cv_atlas_work")
ASSETS = os.path.join(WORK, "assets")
OUT = os.path.join(WORK, "outputs", "ch2")
os.makedirs(OUT, exist_ok=True)


def imread_rgb(path):
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def save_rgb(name, rgb, max_side=960):
    h, w = rgb.shape[:2]
    if max(h, w) > max_side:
        scale = max_side / max(h, w)
        rgb = cv2.resize(rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(OUT, name), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return name


def save_gray(name, gray, max_side=960):
    h, w = gray.shape[:2]
    if max(h, w) > max_side:
        scale = max_side / max(h, w)
        gray = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(OUT, name), gray)
    return name


def find_file(root, filename):
    for r, _, files in os.walk(root):
        for fn in files:
            if fn.lower() == filename.lower():
                return os.path.join(r, fn)
    raise FileNotFoundError(f"{filename} not found under {root}")


# ------------------------------------------------------------------
# 2-A: 图像表示（RGB / Gray / HSV）
# ------------------------------------------------------------------
def run_2a_representation():
    print("[2-A] Image representation (RGB / Gray / HSV)...")
    lena_path = find_file(os.path.join(ASSETS, "hw1_images"), "lena.png")
    rgb = imread_rgb(lena_path)
    save_rgb("2a_lena_orig.png", rgb)

    # PPT formula Gray = 0.3R + 0.59G + 0.11B
    gray_manual = np.clip(
        0.30 * rgb[:, :, 0].astype(np.float32)
        + 0.59 * rgb[:, :, 1].astype(np.float32)
        + 0.11 * rgb[:, :, 2].astype(np.float32),
        0,
        255,
    ).astype(np.uint8)
    gray_cv = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    save_gray("2a_gray_manual.png", gray_manual)
    save_gray("2a_gray_cv.png", gray_cv)

    # RGB 3-channel visualization
    zeros = np.zeros_like(rgb[:, :, 0])
    r_vis = np.stack([rgb[:, :, 0], zeros, zeros], axis=2)
    g_vis = np.stack([zeros, rgb[:, :, 1], zeros], axis=2)
    b_vis = np.stack([zeros, zeros, rgb[:, :, 2]], axis=2)
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.2), dpi=140)
    for ax, im, t in zip(axes, [rgb, r_vis, g_vis, b_vis], ["RGB Original", "R Channel", "G Channel", "B Channel"]):
        ax.imshow(im)
        ax.set_title(t, fontsize=10, fontweight="bold")
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "2a_rgb_channels.png"), bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)

    # HSV 3-channel visualization
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.2), dpi=140)
    cmaps = ["hsv", "magma", "gray"]
    for ax, idx, t, cm in zip(axes, [0, 1, 2], ["Hue (H)", "Saturation (S)", "Value (V)"], cmaps):
        ax.imshow(hsv[:, :, idx], cmap=cm)
        ax.set_title(t, fontsize=10, fontweight="bold")
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "2a_hsv_channels.png"), bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)

    # BGR vs RGB display mismatch (HW1 Thought Q2)
    bgr_wrong = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    save_rgb("2a_bgr_mismatch.png", bgr_wrong)

    # Sample 6x6 pixel matrix from eye region for interactive inspection
    cy, cx = rgb.shape[0] // 2, rgb.shape[1] // 2
    patch = gray_cv[cy - 3 : cy + 3, cx - 3 : cx + 3].tolist()
    diff_mae = float(np.mean(np.abs(gray_manual.astype(np.float32) - gray_cv.astype(np.float32))))

    return {
        "image_shape": list(rgb.shape),
        "gray_manual_vs_cv_mae": round(diff_mae, 3),
        "sample_6x6_gray": patch,
        "images": {
            "orig": "2a_lena_orig.png",
            "bgr_mismatch": "2a_bgr_mismatch.png",
            "gray_manual": "2a_gray_manual.png",
            "rgb_channels": "2a_rgb_channels.png",
            "hsv_channels": "2a_hsv_channels.png",
        },
    }


# ------------------------------------------------------------------
# 2-B: 经典手工特征对比 (LBP / HOG / SIFT)
# ------------------------------------------------------------------
def run_2b_handcrafted_features():
    print("[2-B] Handcrafted features (LBP / HOG / SIFT)...")
    lena_path = find_file(os.path.join(ASSETS, "hw1_images"), "lena.png")
    rgb = imread_rgb(lena_path)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    # 1. LBP (uniform, P=8, R=1 -> 10 bins; also show standard 59-bin note for P=8,R=1 riu2 vs uniform)
    lbp_u = local_binary_pattern(gray, P=8, R=1, method="uniform")
    lbp_vis = ((lbp_u / max(lbp_u.max(), 1e-6)) * 255).astype(np.uint8)
    lbp_color = cv2.cvtColor(cv2.applyColorMap(lbp_vis, cv2.COLORMAP_VIRIDIS), cv2.COLOR_BGR2RGB)
    save_rgb("2b_lbp.png", lbp_color)
    lbp_hist, _ = np.histogram(lbp_u.ravel(), bins=10, range=(0, 10), density=True)

    # 2. HOG (PPT 64x128 -> 3780-dim standard window demo + full image viz)
    gray_hog_std = cv2.resize(gray, (64, 128))
    hog_vec_std = hog(
        gray_hog_std,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        visualize=False,
    )
    _, hog_img = hog(
        cv2.resize(gray, (256, 256)),
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        visualize=True,
    )
    hog_img_u8 = np.clip((hog_img / (hog_img.max() + 1e-6)) * 255 * 2.5, 0, 255).astype(np.uint8)
    save_gray("2b_hog.png", hog_img_u8)

    # 3. SIFT
    sift = cv2.SIFT_create()
    kps, des = sift.detectAndCompute(gray, None)
    sift_vis = cv2.drawKeypoints(
        rgb, kps[:250], None, color=(255, 77, 0), flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
    )
    save_rgb("2b_sift.png", sift_vis)

    return {
        "lbp": {
            "method": "Uniform LBP (P=8, R=1)",
            "uniform_hist": [round(float(x), 4) for x in lbp_hist],
            "image": "2b_lbp.png",
        },
        "hog": {
            "standard_64x128_dim": int(len(hog_vec_std)),
            "cell_size": "8x8",
            "orientations": 9,
            "image": "2b_hog.png",
        },
        "sift": {
            "num_keypoints": int(len(kps)),
            "descriptor_dim": int(des.shape[1]) if des is not None else 128,
            "image": "2b_sift.png",
        },
    }


# ------------------------------------------------------------------
# 2-C: 上机 1 全套 (压缩、插值、LUT/Gamma、几何/仿射、跨分辨率融合)
# ------------------------------------------------------------------
def run_2c_hw1_pipeline():
    print("[2-C] HW1 pipeline (compression, interp, LUT/Gamma, affine, fusion)...")
    hw1_dir = os.path.join(ASSETS, "hw1_images")
    lena = imread_rgb(find_file(hw1_dir, "lena.png"))
    pout = cv2.imread(find_file(hw1_dir, "pout.tif"), cv2.IMREAD_GRAYSCALE)
    rice = cv2.imread(find_file(hw1_dir, "rice.png"), cv2.IMREAD_GRAYSCALE)
    f1 = imread_rgb(find_file(hw1_dir, "fusion1.png"))
    f2 = imread_rgb(find_file(hw1_dir, "fusion2.png"))

    # 1. JPEG quality vs size & PSNR
    lena_bgr = cv2.cvtColor(lena, cv2.COLOR_RGB2BGR)
    jpeg_stats = []
    for q in [5, 15, 35, 65, 95]:
        ok, enc = cv2.imencode(".jpg", lena_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        dec = cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        jpeg_stats.append({
            "quality": q,
            "size_kb": round(len(enc) / 1024.0, 2),
            "psnr": round(float(psnr_fn(lena, dec)), 2),
            "ssim": round(float(ssim_fn(lena, dec, channel_axis=2)), 4),
        })
        if q in (5, 95):
            save_rgb(f"2c_jpeg_q{q}.png", dec)

    png_stats = []
    for lvl in [0, 3, 6, 9]:
        ok, enc = cv2.imencode(".png", lena_bgr, [int(cv2.IMWRITE_PNG_COMPRESSION), lvl])
        png_stats.append({"level": lvl, "size_kb": round(len(enc) / 1024.0, 2)})

    # 2. Interpolation zoom comparison on rice.png
    crop = rice[60:124, 60:124]
    small = cv2.resize(crop, (24, 24), interpolation=cv2.INTER_AREA)
    interp_methods = [
        ("nearest", "INTER_NEAREST", cv2.INTER_NEAREST),
        ("linear", "INTER_LINEAR", cv2.INTER_LINEAR),
        ("cubic", "INTER_CUBIC", cv2.INTER_CUBIC),
        ("lanczos4", "INTER_LANCZOS4", cv2.INTER_LANCZOS4),
    ]
    interp_stats = []
    fig, axes = plt.subplots(1, 5, figsize=(12.5, 2.8), dpi=140)
    axes[0].imshow(crop, cmap="gray")
    axes[0].set_title("Original 64x64", fontsize=9, fontweight="bold")
    axes[0].axis("off")
    for ax, (key, label, flag) in zip(axes[1:], interp_methods):
        up = cv2.resize(small, (64, 64), interpolation=flag)
        p_val = float(psnr_fn(crop, up))
        s_val = float(ssim_fn(crop, up))
        interp_stats.append({"method": label, "psnr": round(p_val, 2), "ssim": round(s_val, 4)})
        ax.imshow(up, cmap="gray")
        ax.set_title(f"{label.replace('INTER_', '')}\nPSNR {p_val:.2f}dB", fontsize=9, fontweight="bold")
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "2c_interpolation_compare.png"), bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)

    # 3. Grayscale LUT & Gamma transforms on pout.tif
    def apply_lut_linear(img, k, b=0):
        lut = np.clip(np.round(np.arange(256, dtype=np.float32) * k + b), 0, 255).astype(np.uint8)
        return cv2.LUT(img, lut)

    def apply_gamma(img, gamma):
        lut = np.clip(np.round(((np.arange(256, dtype=np.float32) / 255.0) ** gamma) * 255.0), 0, 255).astype(np.uint8)
        return cv2.LUT(img, lut)

    save_gray("2c_pout_orig.png", pout)
    save_gray("2c_pout_invert.png", apply_lut_linear(pout, -1, 255))
    save_gray("2c_pout_stretch.png", apply_lut_linear(pout, 1.4, -40))
    save_gray("2c_pout_compress.png", apply_lut_linear(pout, 0.7, 30))

    gamma_results = []
    for g in [0.4, 0.7, 1.0, 1.5, 2.2]:
        im_g = apply_gamma(pout, g)
        fn = f"2c_gamma_{str(g).replace('.', '_')}.png"
        save_gray(fn, im_g)
        hist, _ = np.histogram(im_g.ravel(), bins=16, range=(0, 256))
        gamma_results.append({
            "gamma": g,
            "mean": round(float(im_g.mean()), 1),
            "std": round(float(im_g.std()), 1),
            "image": fn,
            "hist16": [int(x) for x in hist],
        })

    # 4. Geometric & Affine transforms
    h, w = lena.shape[:2]
    M_trans = np.float32([[1, 0, 50], [0, 1, 80]])
    im_trans = cv2.warpAffine(lena, M_trans, (w, h))
    M_rot = cv2.getRotationMatrix2D((w / 2, h / 2), 35, 0.92)
    im_rot = cv2.warpAffine(lena, M_rot, (w, h))
    im_flip = cv2.flip(lena, 1)
    pts1 = np.float32([[50, 50], [w - 50, 50], [50, h - 50]])
    pts2 = np.float32([[20, 80], [w - 80, 30], [90, h - 30]])
    M_aff = cv2.getAffineTransform(pts1, pts2)
    im_aff = cv2.warpAffine(lena, M_aff, (w, h))

    fig, axes = plt.subplots(1, 4, figsize=(12, 3.2), dpi=140)
    for ax, im, t in zip(
        axes,
        [im_trans, im_rot, im_flip, im_aff],
        ["Translate (+50,+80)", "Rotate 35 deg", "Horizontal Flip", "3-Point Affine"],
    ):
        ax.imshow(im)
        ax.set_title(t, fontsize=9.5, fontweight="bold")
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "2c_geometric_grid.png"), bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)

    # 5. Multi-resolution image fusion (fusion1 & fusion2)
    target_h = min(f1.shape[0], f2.shape[0], 480)
    target_w = min(f1.shape[1], f2.shape[1], 640)
    f1_r = cv2.resize(f1, (target_w, target_h), interpolation=cv2.INTER_AREA)
    f2_r = cv2.resize(f2, (target_w, target_h), interpolation=cv2.INTER_AREA)
    fusion_results = []
    for alpha in [0.0, 0.3, 0.5, 0.7, 1.0]:
        blended = cv2.addWeighted(f1_r, 1.0 - alpha, f2_r, alpha, 0)
        fn = f"2c_fusion_a{int(alpha * 10)}.png"
        save_rgb(fn, blended)
        fusion_results.append({"alpha": alpha, "image": fn})

    return {
        "jpeg_stats": jpeg_stats,
        "png_stats": png_stats,
        "interp_stats": interp_stats,
        "gamma_results": gamma_results,
        "fusion_orig_shapes": {"fusion1": list(f1.shape), "fusion2": list(f2.shape), "aligned": [target_h, target_w, 3]},
        "fusion_results": fusion_results,
        "images": {
            "jpeg_q5": "2c_jpeg_q5.png",
            "jpeg_q95": "2c_jpeg_q95.png",
            "interp_compare": "2c_interpolation_compare.png",
            "pout_orig": "2c_pout_orig.png",
            "pout_invert": "2c_pout_invert.png",
            "pout_stretch": "2c_pout_stretch.png",
            "pout_compress": "2c_pout_compress.png",
            "geometric_grid": "2c_geometric_grid.png",
        },
    }


# ------------------------------------------------------------------
# 2-D: 上机 2-1 空域滤波去噪消融 + 微分梯度算子
# ------------------------------------------------------------------
def run_2d_filtering_and_gradients():
    print("[2-D] HW2-1 Spatial filtering ablation & gradient operators...")
    lena = imread_rgb(find_file(os.path.join(ASSETS, "hw1_images"), "lena.png"))
    gray = cv2.cvtColor(lena, cv2.COLOR_RGB2GRAY)

    rng = np.random.default_rng(42)
    # Gaussian noise sigma=20
    gauss_noisy = np.clip(gray.astype(np.float32) + rng.normal(0, 20, gray.shape), 0, 255).astype(np.uint8)
    # Salt & Pepper noise 5%
    sp_noisy = gray.copy()
    u = rng.random(gray.shape)
    sp_noisy[u < 0.025] = 0
    sp_noisy[(u >= 0.025) & (u < 0.05)] = 255

    save_gray("2d_clean.png", gray)
    save_gray("2d_noisy_gaussian.png", gauss_noisy)
    save_gray("2d_noisy_sp.png", sp_noisy)

    # Verify cv2.getGaussianKernel 2D manual kernel vs cv2.GaussianBlur
    k1d = cv2.getGaussianKernel(5, 0)
    k2d = k1d @ k1d.T
    manual_g = cv2.filter2D(gauss_noisy, -1, k2d)
    cv_g = cv2.GaussianBlur(gauss_noisy, (5, 5), 0)
    gauss_kernel_diff = float(np.mean(np.abs(manual_g.astype(np.float32) - cv_g.astype(np.float32))))

    def get_filters(img):
        k_avg5 = np.ones((5, 5), np.float32) / 25.0
        return [
            ("blur_3x3", "均值滤波 3×3", cv2.blur(img, (3, 3))),
            ("filter2d_5x5", "filter2D/方框 5×5", cv2.filter2D(img, -1, k_avg5)),
            ("gaussian_5x5", "高斯滤波 5×5", cv2.GaussianBlur(img, (5, 5), 0)),
            ("median_3x3", "中值滤波 3×3", cv2.medianBlur(img, 3)),
            ("median_5x5", "中值滤波 5×5", cv2.medianBlur(img, 5)),
        ]

    ablation = {"gaussian_noise": [], "salt_pepper_noise": []}
    for nkey, noisy_img in [("gaussian_noise", gauss_noisy), ("salt_pepper_noise", sp_noisy)]:
        ablation[nkey].append({
            "id": "noisy",
            "name": "未滤波（含噪原图）",
            "psnr": round(float(psnr_fn(gray, noisy_img)), 2),
            "ssim": round(float(ssim_fn(gray, noisy_img)), 4),
            "image": "2d_noisy_gaussian.png" if nkey == "gaussian_noise" else "2d_noisy_sp.png",
        })
        for fid, fname, out_img in get_filters(noisy_img):
            fn = f"2d_{nkey}_{fid}.png"
            save_gray(fn, out_img)
            ablation[nkey].append({
                "id": fid,
                "name": fname,
                "psnr": round(float(psnr_fn(gray, out_img)), 2),
                "ssim": round(float(ssim_fn(gray, out_img)), 4),
                "image": fn,
            })

    # Gradient operators on clean smoothed gray
    smooth = cv2.GaussianBlur(gray, (3, 3), 0)
    # Roberts
    rx = cv2.convertScaleAbs(cv2.filter2D(smooth, cv2.CV_16S, np.array([[-1, 0], [0, 1]], dtype=np.int16)))
    ry = cv2.convertScaleAbs(cv2.filter2D(smooth, cv2.CV_16S, np.array([[0, -1], [1, 0]], dtype=np.int16)))
    roberts = cv2.addWeighted(rx, 0.5, ry, 0.5, 0)
    # Prewitt
    px = cv2.convertScaleAbs(cv2.filter2D(smooth, cv2.CV_16S, np.array([[1, 1, 1], [0, 0, 0], [-1, -1, -1]], dtype=np.int16)))
    py = cv2.convertScaleAbs(cv2.filter2D(smooth, cv2.CV_16S, np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.int16)))
    prewitt = cv2.addWeighted(px, 0.5, py, 0.5, 0)
    # Sobel
    sx = cv2.convertScaleAbs(cv2.Sobel(smooth, cv2.CV_16S, 1, 0, ksize=3))
    sy = cv2.convertScaleAbs(cv2.Sobel(smooth, cv2.CV_16S, 0, 1, ksize=3))
    sobel = cv2.addWeighted(sx, 0.5, sy, 0.5, 0)
    # Scharr
    scx = cv2.convertScaleAbs(cv2.Scharr(smooth, cv2.CV_16S, 1, 0))
    scy = cv2.convertScaleAbs(cv2.Scharr(smooth, cv2.CV_16S, 0, 1))
    scharr = cv2.addWeighted(scx, 0.5, scy, 0.5, 0)
    # Laplacian ksize=3
    lap = cv2.convertScaleAbs(cv2.Laplacian(smooth, cv2.CV_16S, ksize=3))

    grad_imgs = {
        "roberts": save_gray("2d_grad_roberts.png", roberts),
        "prewitt": save_gray("2d_grad_prewitt.png", prewitt),
        "sobel_x": save_gray("2d_grad_sobel_x.png", sx),
        "sobel_y": save_gray("2d_grad_sobel_y.png", sy),
        "sobel": save_gray("2d_grad_sobel.png", sobel),
        "scharr": save_gray("2d_grad_scharr.png", scharr),
        "laplacian": save_gray("2d_grad_laplacian.png", lap),
    }

    return {
        "gauss_kernel_manual_vs_cv_mae": round(gauss_kernel_diff, 4),
        "ablation": ablation,
        "grad_images": grad_imgs,
    }


# ------------------------------------------------------------------
# 2-E & 2-F: SIFT 特征匹配、RANSAC 图像拼接与多频段拉普拉斯金字塔融合改进
# ------------------------------------------------------------------
def draw_inlier_outlier_matches(img1, img2, pts1, pts2, inlier_mask, max_draw=120):
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]
    H = max(h1, h2)
    canvas = np.full((H, w1 + w2, 3), 246, dtype=np.uint8)
    canvas[:h1, :w1] = img1
    canvas[:h2, w1 : w1 + w2] = img2

    in_idx = np.where(inlier_mask)[0]
    out_idx = np.where(~inlier_mask)[0]
    rng = np.random.default_rng(7)
    if len(out_idx) > max_draw // 3:
        out_idx = rng.choice(out_idx, max_draw // 3, replace=False)
    if len(in_idx) > max_draw:
        in_idx = rng.choice(in_idx, max_draw, replace=False)

    # Draw outliers in coral red first
    for idx in out_idx:
        p1 = tuple(np.round(pts1[idx]).astype(int))
        p2 = (int(round(pts2[idx][0])) + w1, int(round(pts2[idx][1])))
        cv2.line(canvas, p1, p2, (244, 63, 94), 1, cv2.LINE_AA)
    # Draw inliers in emerald green
    for idx in in_idx:
        p1 = tuple(np.round(pts1[idx]).astype(int))
        p2 = (int(round(pts2[idx][0])) + w1, int(round(pts2[idx][1])))
        cv2.line(canvas, p1, p2, (16, 185, 129), 2, cv2.LINE_AA)
        cv2.circle(canvas, p1, 3, (16, 185, 129), -1)
        cv2.circle(canvas, p2, 3, (16, 185, 129), -1)
    return canvas


def multiband_blend(img_a, img_b, mask_a_float, levels=5):
    """Multi-band Laplacian pyramid blending on aligned canvas."""
    h, w = img_a.shape[:2]
    # Pad to multiple of 2**levels
    mult = 2 ** levels
    ph = (mult - h % mult) % mult
    pw = (mult - w % mult) % mult
    A = cv2.copyMakeBorder(img_a.astype(np.float32), 0, ph, 0, pw, cv2.BORDER_REFLECT)
    B = cv2.copyMakeBorder(img_b.astype(np.float32), 0, ph, 0, pw, cv2.BORDER_REFLECT)
    M = cv2.copyMakeBorder(mask_a_float.astype(np.float32), 0, ph, 0, pw, cv2.BORDER_REFLECT)
    if M.ndim == 2:
        M = M[:, :, None]

    gpA, gpB, gpM = [A], [B], [M]
    for _ in range(levels):
        gpA.append(cv2.pyrDown(gpA[-1]))
        gpB.append(cv2.pyrDown(gpB[-1]))
        gpM.append(cv2.pyrDown(gpM[-1]))

    lpA, lpB = [gpA[-1]], [gpB[-1]]
    for i in range(levels, 0, -1):
        upA = cv2.pyrUp(gpA[i], dstsize=(gpA[i - 1].shape[1], gpA[i - 1].shape[0]))
        upB = cv2.pyrUp(gpB[i], dstsize=(gpB[i - 1].shape[1], gpB[i - 1].shape[0]))
        lpA.append(gpA[i - 1] - upA)
        lpB.append(gpB[i - 1] - upB)

    LS = []
    for la, lb, gm in zip(lpA, lpB, reversed(gpM)):
        if gm.ndim == 2:
            gm = gm[:, :, None]
        LS.append(la * gm + lb * (1.0 - gm))

    out = LS[0]
    for i in range(1, len(LS)):
        out = cv2.pyrUp(out, dstsize=(LS[i].shape[1], LS[i].shape[0])) + LS[i]
    return np.clip(out[:h, :w], 0, 255).astype(np.uint8)


def seam_discontinuity(img, seam_band_mask):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    vals = gx[seam_band_mask > 0]
    return float(np.mean(vals)) if len(vals) > 0 else 0.0


def run_2ef_sift_and_stitching():
    print("[2-E & 2-F] SIFT DoG pyramid, Eiffel matching, stitching & multiband blending...")
    hw2_dir = os.path.join(ASSETS, "hw2_images")
    e1 = imread_rgb(find_file(hw2_dir, "Eiffel_1.jpg"))
    e2 = imread_rgb(find_file(hw2_dir, "Eiffel_2.jpg"))
    in1 = imread_rgb(find_file(hw2_dir, "in1.png"))
    in2 = imread_rgb(find_file(hw2_dir, "in2.png"))

    # 1. Visualize DoG Pyramid on Eiffel_1
    g_base = cv2.cvtColor(cv2.resize(e1, (320, 420)), cv2.COLOR_RGB2GRAY).astype(np.float32)
    sigmas = [1.0, 1.6, 2.56, 4.1, 6.5]
    blurs = [cv2.GaussianBlur(g_base, (0, 0), s) for s in sigmas]
    dogs = [np.abs(blurs[i + 1] - blurs[i]) for i in range(len(sigmas) - 1)]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.3), dpi=140)
    for idx, (ax, d) in enumerate(zip(axes, dogs)):
        d_norm = d / (d.max() + 1e-6)
        ax.imshow(d_norm, cmap="inferno")
        ax.set_title(f"DoG Scale {idx+1} (σ={sigmas[idx]}→{sigmas[idx+1]})", fontsize=8.5, fontweight="bold")
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "2e_dog_pyramid.png"), bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)

    # 2. Eiffel_1 & Eiffel_2 SIFT + Ratio Test + RANSAC
    sift = cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(cv2.cvtColor(e1, cv2.COLOR_RGB2GRAY), None)
    kp2, des2 = sift.detectAndCompute(cv2.cvtColor(e2, cv2.COLOR_RGB2GRAY), None)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    raw_knn = bf.knnMatch(des1, des2, k=2)
    good = [m for m, n in raw_knn if m.distance < 0.75 * n.distance]
    pts1 = np.float32([kp1[m.queryIdx].pt for m in good])
    pts2 = np.float32([kp2[m.trainIdx].pt for m in good])
    H_eiffel, mask_eiffel = cv2.findHomography(pts1, pts2, cv2.RANSAC, 5.0)
    mask_eiffel = mask_eiffel.ravel().astype(bool)

    eiffel_match_vis = draw_inlier_outlier_matches(e1, e2, pts1, pts2, mask_eiffel, max_draw=110)
    save_rgb("2e_eiffel_matches.png", eiffel_match_vis, max_side=1100)

    # 3. Course stitching on in1.png & in2.png
    # Match in2 -> in1 (warp in2 into in1 coordinate space)
    kp_a, des_a = sift.detectAndCompute(cv2.cvtColor(in1, cv2.COLOR_RGB2GRAY), None)
    kp_b, des_b = sift.detectAndCompute(cv2.cvtColor(in2, cv2.COLOR_RGB2GRAY), None)
    knn_st = bf.knnMatch(des_b, des_a, k=2)
    good_st = [m for m, n in knn_st if m.distance < 0.75 * n.distance]
    pb = np.float32([kp_b[m.queryIdx].pt for m in good_st])
    pa = np.float32([kp_a[m.trainIdx].pt for m in good_st])
    H_st, mask_st = cv2.findHomography(pb, pa, cv2.RANSAC, 4.0)
    mask_st = mask_st.ravel().astype(bool)

    st_match_vis = draw_inlier_outlier_matches(in1, in2, pa, pb, mask_st, max_draw=100)
    save_rgb("2e_stitch_matches.png", st_match_vis, max_side=1100)
    save_rgb("2e_in1.png", in1)
    save_rgb("2e_in2.png", in2)

    # Compute stitched canvas bounds
    h1, w1 = in1.shape[:2]
    h2, w2 = in2.shape[:2]
    corners_b = np.float32([[0, 0], [w2, 0], [w2, h2], [0, h2]]).reshape(-1, 1, 2)
    warped_corners = cv2.perspectiveTransform(corners_b, H_st).reshape(-1, 2)
    corners_a = np.float32([[0, 0], [w1, 0], [w1, h1], [0, h1]])
    all_c = np.vstack([corners_a, warped_corners])
    xmin, ymin = np.floor(all_c.min(axis=0)).astype(int)
    xmax, ymax = np.ceil(all_c.max(axis=0)).astype(int)
    T = np.array([[1, 0, -xmin], [0, 1, -ymin], [0, 0, 1]], dtype=np.float64)
    W_out, H_out = int(xmax - xmin), int(ymax - ymin)

    canvas_a = np.zeros((H_out, W_out, 3), dtype=np.uint8)
    mask_a = np.zeros((H_out, W_out), dtype=np.uint8)
    canvas_a[-ymin : -ymin + h1, -xmin : -xmin + w1] = in1
    mask_a[-ymin : -ymin + h1, -xmin : -xmin + w1] = 255

    canvas_b = cv2.warpPerspective(in2, T @ H_st, (W_out, H_out))
    mask_b = cv2.warpPerspective(np.full((h2, w2), 255, dtype=np.uint8), T @ H_st, (W_out, H_out))

    # Also build an exposure-shifted version of in2 to vividly demonstrate blending improvement (2-F)
    in2_exp = np.clip(in2.astype(np.float32) * 0.78 + 12, 0, 255).astype(np.uint8)
    canvas_b_exp = cv2.warpPerspective(in2_exp, T @ H_st, (W_out, H_out))

    def stitch_three_blends(ca, cb, ma, mb, prefix):
        va = ma > 127
        vb = mb > 127
        overlap = va & vb

        # (1) PPT Baseline: Simple average in overlap
        avg = np.zeros_like(ca)
        avg[va & ~vb] = ca[va & ~vb]
        avg[vb & ~va] = cb[vb & ~va]
        avg[overlap] = ((ca[overlap].astype(np.float32) + cb[overlap].astype(np.float32)) * 0.5).astype(np.uint8)

        # (2) Distance-transform Feathering
        da = cv2.distanceTransform(va.astype(np.uint8), cv2.DIST_L2, 5)
        db = cv2.distanceTransform(vb.astype(np.uint8), cv2.DIST_L2, 5)
        wa = np.zeros((H_out, W_out), dtype=np.float32)
        wa[va & ~vb] = 1.0
        wa[overlap] = da[overlap] / (da[overlap] + db[overlap] + 1e-6)
        feather = np.clip(ca.astype(np.float32) * wa[:, :, None] + cb.astype(np.float32) * (1.0 - wa[:, :, None]), 0, 255).astype(np.uint8)

        # (3) Multi-band Laplacian Pyramid Blending
        # Hard Voronoi seam mask inside overlap, then multi-band blends smoothly across frequencies
        hard_mask_a = np.zeros((H_out, W_out), dtype=np.float32)
        hard_mask_a[va & ~vb] = 1.0
        hard_mask_a[overlap] = (da[overlap] >= db[overlap]).astype(np.float32)
        # Fill exterior with nearest valid image so pyramid doesn't bleed black into seam
        ca_fill = ca.copy()
        cb_fill = cb.copy()
        ca_fill[~va & vb] = cb[~va & vb]
        cb_fill[~vb & va] = ca[~vb & va]
        mb_img = multiband_blend(ca_fill, cb_fill, hard_mask_a, levels=5)
        mb_img[~(va | vb)] = 0

        # Seam region mask (within 8 px of overlap boundary + voronoi seam)
        seam_edge = cv2.Canny((overlap.astype(np.uint8)) * 255, 50, 150)
        seam_band = cv2.dilate(seam_edge, np.ones((7, 7), np.uint8)) & (va | vb).astype(np.uint8)

        s_avg = seam_discontinuity(avg, seam_band)
        s_fea = seam_discontinuity(feather, seam_band)
        s_mb = seam_discontinuity(mb_img, seam_band)

        return {
            "average_img": save_rgb(f"{prefix}_avg.png", avg, max_side=1100),
            "feather_img": save_rgb(f"{prefix}_feather.png", feather, max_side=1100),
            "multiband_img": save_rgb(f"{prefix}_multiband.png", mb_img, max_side=1100),
            "seam_gradient": {
                "average": round(s_avg, 2),
                "feather": round(s_fea, 2),
                "multiband": round(s_mb, 2),
            },
        }

    st_std = stitch_three_blends(canvas_a, canvas_b, mask_a, mask_b, "2e_stitch")
    st_exp = stitch_three_blends(canvas_a, canvas_b_exp, mask_a, mask_b, "2f_exposure")

    return {
        "eiffel": {
            "kp1": int(len(kp1)),
            "kp2": int(len(kp2)),
            "ratio_matches": int(len(good)),
            "ransac_inliers": int(mask_eiffel.sum()),
            "inlier_ratio_pct": round(100.0 * float(mask_eiffel.sum()) / max(len(good), 1), 1),
            "match_image": "2e_eiffel_matches.png",
        },
        "course_stitch": {
            "in1_shape": list(in1.shape),
            "in2_shape": list(in2.shape),
            "ratio_matches": int(len(good_st)),
            "ransac_inliers": int(mask_st.sum()),
            "inlier_ratio_pct": round(100.0 * float(mask_st.sum()) / max(len(good_st), 1), 1),
            "homography": [[round(float(v), 5) for v in row] for row in H_st],
            "match_image": "2e_stitch_matches.png",
            "dog_image": "2e_dog_pyramid.png",
            **st_std,
        },
        "exposure_blending_ablation": st_exp,
    }


# ------------------------------------------------------------------
# 2-G: 提升前沿对比 — SIFT vs XFeat (CVPR 2024)
# ------------------------------------------------------------------
def run_2g_sift_vs_xfeat():
    print("[2-G] Frontier comparison: SIFT vs XFeat (CVPR 2024)...")
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    xfeat = torch.hub.load("verlab/accelerated_features", "XFeat", pretrained=True, top_k=2048, trust_repo=True)
    xfeat.eval().to(device)

    hw2_dir = os.path.join(ASSETS, "hw2_images")
    e1 = imread_rgb(find_file(hw2_dir, "Eiffel_1.jpg"))
    e2 = imread_rgb(find_file(hw2_dir, "Eiffel_2.jpg"))
    in1 = imread_rgb(find_file(hw2_dir, "in1.png"))

    # Resize base for standardized benchmark pairs
    base = cv2.resize(in1, (640, 480), interpolation=cv2.INTER_AREA)
    h, w = base.shape[:2]

    # Pair 2: Strong perspective + rotation (known H_gt)
    src_pts = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst_pts = np.float32([[90, 35], [w - 40, 95], [w - 110, h - 25], [30, h - 80]])
    H_persp = cv2.getPerspectiveTransform(src_pts, dst_pts)
    base_persp = cv2.warpPerspective(base, H_persp, (w, h))

    # Pair 3: Illumination / low-light nonlinear gamma + perspective shift (known H_gt)
    dst_pts2 = np.float32([[40, 20], [w - 30, 50], [w - 50, h - 30], [20, h - 40]])
    H_illum = cv2.getPerspectiveTransform(src_pts, dst_pts2)
    base_dark = cv2.warpPerspective(base, H_illum, (w, h))
    # Strong nonlinear darkening + color temperature shift + mild noise
    dark_f = (base_dark.astype(np.float32) / 255.0) ** 2.6
    dark_f[:, :, 0] *= 0.65
    dark_f[:, :, 1] *= 0.78
    dark_f[:, :, 2] *= 1.05
    rng = np.random.default_rng(123)
    base_dark = np.clip(dark_f * 255.0 + rng.normal(0, 5.0, base_dark.shape), 0, 255).astype(np.uint8)

    pairs = [
        ("pair1_eiffel", "常规视角变化（课程 Eiffel 双图）", cv2.resize(e1, (540, 680)), cv2.resize(e2, (540, 680)), None),
        ("pair2_perspective", "大视角透视畸变（已知真值单应性）", base, base_persp, H_persp),
        ("pair3_lowlight", "暗光非线性光照剧变（已知真值单应性）", base, base_dark, H_illum),
    ]

    sift = cv2.SIFT_create(nfeatures=2048)
    bf = cv2.BFMatcher(cv2.NORM_L2)

    def eval_sift(im1, im2, H_gt):
        t0 = time.perf_counter()
        g1 = cv2.cvtColor(im1, cv2.COLOR_RGB2GRAY)
        g2 = cv2.cvtColor(im2, cv2.COLOR_RGB2GRAY)
        kp1, d1 = sift.detectAndCompute(g1, None)
        kp2, d2 = sift.detectAndCompute(g2, None)
        if d1 is None or d2 is None or len(d1) < 4 or len(d2) < 4:
            return {"matches": 0, "inliers": 0, "inlier_ratio_pct": 0.0, "reproj_err_px": None, "time_ms": round((time.perf_counter() - t0) * 1000, 1)}, np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0, dtype=bool)
        knn = bf.knnMatch(d1, d2, k=2)
        good = [m for m, n in knn if m.distance < 0.75 * n.distance]
        p1 = np.float32([kp1[m.queryIdx].pt for m in good])
        p2 = np.float32([kp2[m.trainIdx].pt for m in good])
        inliers = np.zeros(len(good), dtype=bool)
        err = None
        if len(good) >= 4:
            H_est, msk = cv2.findHomography(p1, p2, cv2.RANSAC, 4.0)
            if msk is not None:
                inliers = msk.ravel().astype(bool)
            if H_gt is not None and inliers.sum() > 0:
                proj = cv2.perspectiveTransform(p1[inliers].reshape(-1, 1, 2), H_gt).reshape(-1, 2)
                err = round(float(np.mean(np.linalg.norm(proj - p2[inliers], axis=1))), 2)
        dt = (time.perf_counter() - t0) * 1000.0
        return {
            "matches": int(len(good)),
            "inliers": int(inliers.sum()),
            "inlier_ratio_pct": round(100.0 * float(inliers.sum()) / max(len(good), 1), 1),
            "reproj_err_px": err,
            "time_ms": round(dt, 1),
        }, p1, p2, inliers

    def eval_xfeat(im1, im2, H_gt):
        # Warmup once outside timing if needed; measure inference
        b1 = cv2.cvtColor(im1, cv2.COLOR_RGB2BGR)
        b2 = cv2.cvtColor(im2, cv2.COLOR_RGB2BGR)
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            mkpts_0, mkpts_1 = xfeat.match_xfeat(b1, b2, top_k=2048)
        if device == "cuda":
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) * 1000.0
        p1 = np.asarray(mkpts_0, dtype=np.float32)
        p2 = np.asarray(mkpts_1, dtype=np.float32)
        inliers = np.zeros(len(p1), dtype=bool)
        err = None
        if len(p1) >= 4:
            H_est, msk = cv2.findHomography(p1, p2, cv2.RANSAC, 4.0)
            if msk is not None:
                inliers = msk.ravel().astype(bool)
            if H_gt is not None and inliers.sum() > 0:
                proj = cv2.perspectiveTransform(p1[inliers].reshape(-1, 1, 2), H_gt).reshape(-1, 2)
                err = round(float(np.mean(np.linalg.norm(proj - p2[inliers], axis=1))), 2)
        return {
            "matches": int(len(p1)),
            "inliers": int(inliers.sum()),
            "inlier_ratio_pct": round(100.0 * float(inliers.sum()) / max(len(p1), 1), 1),
            "reproj_err_px": err,
            "time_ms": round(dt, 1),
        }, p1, p2, inliers

    # Warmup XFeat once
    with torch.no_grad():
        _ = xfeat.match_xfeat(cv2.cvtColor(base, cv2.COLOR_RGB2BGR), cv2.cvtColor(base, cv2.COLOR_RGB2BGR), top_k=512)

    results = []
    for pid, title, im1, im2, H_gt in pairs:
        s_met, sp1, sp2, sinl = eval_sift(im1, im2, H_gt)
        x_met, xp1, xp2, xinl = eval_xfeat(im1, im2, H_gt)
        s_img = save_rgb(f"2g_{pid}_sift.png", draw_inlier_outlier_matches(im1, im2, sp1, sp2, sinl, max_draw=110), max_side=1050)
        x_img = save_rgb(f"2g_{pid}_xfeat.png", draw_inlier_outlier_matches(im1, im2, xp1, xp2, xinl, max_draw=110), max_side=1050)
        results.append({
            "id": pid,
            "title": title,
            "sift": {**s_met, "image": s_img},
            "xfeat": {**x_met, "image": x_img},
        })

    return {"device": device, "model": "XFeat (CVPR 2024)", "pairs": results}


def main():
    metrics = {
        "exp_2a": run_2a_representation(),
        "exp_2b": run_2b_handcrafted_features(),
        "exp_2c": run_2c_hw1_pipeline(),
        "exp_2d": run_2d_filtering_and_gradients(),
        "exp_2ef": run_2ef_sift_and_stitching(),
        "exp_2g": run_2g_sift_vs_xfeat(),
    }
    with open(os.path.join(OUT, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print("CH2 ALL EXPERIMENTS DONE ->", os.path.join(OUT, "metrics.json"))


if __name__ == "__main__":
    main()
