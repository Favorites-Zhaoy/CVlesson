"""Ch.2 综合应用：文档扫描矫正（四边形检测 + 透视变换 + 去阴影）与双图全景拼接（单应性 + 三种融合）。"""
import time

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from advanced import decode_upload, encode_jpeg

router = APIRouter(prefix="/api/ch2")


def encode_png(image):
    import base64

    ok, buffer = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 6])
    return "data:image/png;base64," + base64.b64encode(buffer.tobytes()).decode("ascii") if ok else None


def order_corners(points):
    """Sort four points as top-left, top-right, bottom-right, bottom-left."""
    points = np.asarray(points, dtype=np.float32).reshape(4, 2)
    total = points.sum(axis=1)
    diff = np.diff(points, axis=1).ravel()
    return np.array([points[np.argmin(total)], points[np.argmin(diff)], points[np.argmax(total)], points[np.argmax(diff)]],
                    dtype=np.float32)


# ---------------------------------------------------------------- 文档四角检测

class DocDetectRequest(BaseModel):
    image: str = Field(max_length=12_000_000)


@router.post("/doc_detect")
def doc_detect(request: DocDetectRequest):
    started = time.perf_counter()
    image = decode_upload(request.image)
    height, width = image.shape[:2]
    scale = min(1.0, 800 / max(height, width))
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    median = float(np.median(blurred))
    low, high = int(max(10, 0.66 * median)), int(min(255, 1.33 * median))
    edges = cv2.Canny(blurred, low, high)
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)), iterations=2)
    contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    area_total = small.shape[0] * small.shape[1]
    quad = None
    candidates = 0
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:12]:
        hull = cv2.convexHull(contour)
        if cv2.contourArea(hull) < 0.12 * area_total:
            break
        candidates += 1
        perimeter = cv2.arcLength(hull, True)
        for epsilon in (0.02, 0.03, 0.04, 0.06):
            approx = cv2.approxPolyDP(hull, epsilon * perimeter, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                quad = approx.reshape(4, 2).astype(np.float32)
                break
        if quad is not None:
            break
    auto = quad is not None
    if auto:
        corners = order_corners(quad / scale)
    else:
        mx, my = 0.1 * width, 0.1 * height
        corners = np.array([[mx, my], [width - mx, my], [width - mx, height - my], [mx, height - my]], np.float32)
    # Edge preview: dimmed photo, orange Canny edges, cobalt quadrilateral.
    preview = (small.astype(np.float32) * 0.45 + 140).clip(0, 255).astype(np.uint8)
    preview[edges > 0] = (0, 77, 255)
    cv2.polylines(preview, [np.round(corners * scale).astype(np.int32)], True, (216, 78, 29), max(2, small.shape[1] // 250),
                  cv2.LINE_AA)
    normalized = (corners / np.array([width, height], np.float32)).clip(0, 1)
    return {
        "corners": [[round(float(x), 5), round(float(y), 5)] for x, y in normalized], "auto_detected": auto,
        "edge_preview": encode_jpeg(preview, 85), "width": width, "height": height, "canny": [low, high],
        "contours_checked": candidates, "time_ms": round((time.perf_counter() - started) * 1000, 1),
    }


# ---------------------------------------------------------------- 透视矫正 + 增强

class DocWarpRequest(BaseModel):
    image: str = Field(max_length=12_000_000)
    corners: list[list[float]] = Field(min_length=4, max_length=4)
    enhance: str = Field("adaptive_bw", pattern=r"^(color|adaptive_bw|otsu|gamma)$")


def background(gray_or_channel):
    """Paper-white background estimate: dilate away thin ink strokes, then a wide median blur."""
    dilated = cv2.dilate(gray_or_channel, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)))
    size = max(21, (min(gray_or_channel.shape[:2]) // 20) | 1)
    return cv2.medianBlur(dilated, min(size, 255))


def flatten(channel):
    """Divide by the background so shadows and lamp fall-off become a flat white page."""
    base = background(channel).astype(np.float32)
    return np.clip(channel.astype(np.float32) / np.maximum(base, 1) * 255, 0, 255).astype(np.uint8)


def illumination_std(gray):
    """Std of a heavily blurred gray image: how uneven the page lighting still is."""
    size = max(31, (min(gray.shape[:2]) // 8) | 1)
    return float(cv2.GaussianBlur(gray, (size, size), 0).std())


@router.post("/doc_warp")
def doc_warp(request: DocWarpRequest):
    started = time.perf_counter()
    image = decode_upload(request.image)
    height, width = image.shape[:2]
    corners = np.array(request.corners, dtype=np.float32)
    if not np.isfinite(corners).all() or (corners < -0.05).any() or (corners > 1.05).any():
        raise HTTPException(400, "角点需为 0–1 之间的归一化坐标")
    source = order_corners(corners.clip(0, 1) * np.array([width, height], np.float32))
    if cv2.contourArea(source) < 0.01 * width * height:
        raise HTTPException(422, "四个角点围成的面积过小，请拖动控制柄框住整页文档")
    top, bottom = np.linalg.norm(source[1] - source[0]), np.linalg.norm(source[2] - source[3])
    left, right = np.linalg.norm(source[3] - source[0]), np.linalg.norm(source[2] - source[1])
    out_w, out_h = max(top, bottom), max(left, right)
    limit = min(1.0, 1600 / max(out_w, out_h))
    out_w, out_h = max(32, int(round(out_w * limit))), max(32, int(round(out_h * limit)))
    target = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], np.float32)
    matrix = cv2.getPerspectiveTransform(source, target)
    warped = cv2.warpPerspective(image, matrix, (out_w, out_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    if request.enhance == "color":
        result = cv2.merge([flatten(channel) for channel in cv2.split(warped)])
        lab = cv2.cvtColor(result, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(8, 8)).apply(lab[:, :, 0])
        result = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        note = "逐通道除以背景估计去阴影 + Lab 亮度 CLAHE"
    elif request.enhance == "adaptive_bw":
        flat = flatten(gray)
        block = max(15, (min(out_w, out_h) // 30) | 1)
        result = cv2.adaptiveThreshold(flat, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, 10)
        note = f"背景除法去阴影 + 高斯自适应阈值（块 {block}×{block}，C = 10）"
    elif request.enhance == "otsu":
        threshold, result = cv2.threshold(cv2.GaussianBlur(gray, (3, 3), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        note = f"全局 Otsu 阈值 T = {threshold:.0f}（光照不均时阴影区易整块变黑）"
    else:
        lut = np.clip(((np.arange(256) / 255.0) ** 0.6) * 255, 0, 255).astype(np.uint8)
        result = cv2.LUT(warped, lut)
        note = "Gamma γ = 0.6 提亮暗部（不去阴影，作对照）"
    result_gray = result if result.ndim == 2 else cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
    contrast_before, contrast_after = float(gray.std()), float(result_gray.std())
    light_before, light_after = illumination_std(gray), illumination_std(result_gray)
    encoded = encode_png(result) if result.ndim == 2 else encode_jpeg(result, 90)
    return {
        "warped_image": encoded, "warped_raw": encode_jpeg(warped, 88), "width": out_w, "height": out_h,
        "enhance": request.enhance, "note": note,
        "homography": [[round(float(v), 6) for v in row] for row in matrix],
        "contrast_before": round(contrast_before, 2), "contrast_after": round(contrast_after, 2),
        "contrast_gain_pct": round(100 * (contrast_after - contrast_before) / max(contrast_before, 1e-6), 1),
        "illumination_std_before": round(light_before, 2), "illumination_std_after": round(light_after, 2),
        "time_ms": round((time.perf_counter() - started) * 1000, 1),
    }


# ---------------------------------------------------------------- 全景拼接

class StitchRequest(BaseModel):
    image1: str = Field(max_length=12_000_000)
    image2: str = Field(max_length=12_000_000)
    detector: str = Field("sift", pattern=r"^(sift|orb)$")
    blend: str = Field("multiband", pattern=r"^(direct|feather|multiband)$")
    ratio: float = Field(0.75, ge=0.4, le=0.95)


def shrink(image, limit=900):
    scale = min(1.0, limit / max(image.shape[:2]))
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image


def feather_weights(mask):
    """Distance to the nearest invalid pixel: 0 on the image border, growing toward its centre."""
    return cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)


def multiband(first, second, mask, levels=5):
    """Laplacian-pyramid blend; `mask` is 1 where `first` should win (float32, H×W)."""
    first, second = first.astype(np.float32), second.astype(np.float32)
    gauss_mask = [mask]
    lap_a, lap_b = [], []
    a, b = first, second
    for _ in range(levels):
        down_a, down_b = cv2.pyrDown(a), cv2.pyrDown(b)
        size = (a.shape[1], a.shape[0])
        lap_a.append(a - cv2.pyrUp(down_a, dstsize=size))
        lap_b.append(b - cv2.pyrUp(down_b, dstsize=size))
        gauss_mask.append(cv2.pyrDown(gauss_mask[-1]))
        a, b = down_a, down_b
    blended = gauss_mask[levels][..., None] * a + (1 - gauss_mask[levels][..., None]) * b
    for level in range(levels - 1, -1, -1):
        size = (lap_a[level].shape[1], lap_a[level].shape[0])
        weight = gauss_mask[level][..., None]
        blended = cv2.pyrUp(blended, dstsize=size) + weight * lap_a[level] + (1 - weight) * lap_b[level]
    return np.clip(blended, 0, 255).astype(np.uint8)


def crop_valid(image, mask):
    """Shrink the bounding box of the valid region until no edge row or column touches a black pixel."""
    ys, xs = np.where(mask)
    top, bottom, left, right = ys.min(), ys.max(), xs.min(), xs.max()
    for _ in range(max(mask.shape)):
        region = mask[top:bottom + 1, left:right + 1]
        if region.size == 0:
            break
        misses = {"top": (~region[0]).sum(), "bottom": (~region[-1]).sum(), "left": (~region[:, 0]).sum(), "right": (~region[:, -1]).sum()}
        side = max(misses, key=misses.get)
        if misses[side] == 0:
            break
        if side == "top":
            top += 1
        elif side == "bottom":
            bottom -= 1
        elif side == "left":
            left += 1
        else:
            right -= 1
        if bottom - top < 16 or right - left < 16:
            ys, xs = np.where(mask)
            top, bottom, left, right = ys.min(), ys.max(), xs.min(), xs.max()
            break
    return image[top:bottom + 1, left:right + 1], [int(left), int(top), int(right - left + 1), int(bottom - top + 1)]


def seam_gradient(image, seam):
    if not seam.any():
        return 0.0
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    magnitude = cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    return float(magnitude[seam].mean())


@router.post("/stitch")
def stitch(request: StitchRequest):
    started = time.perf_counter()
    first, second = shrink(decode_upload(request.image1)), shrink(decode_upload(request.image2))
    gray1, gray2 = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY), cv2.cvtColor(second, cv2.COLOR_BGR2GRAY)
    if request.detector == "orb":
        detector, norm = cv2.ORB_create(nfeatures=3000), cv2.NORM_HAMMING
    else:
        detector, norm = cv2.SIFT_create(nfeatures=3000), cv2.NORM_L2
    kp1, d1 = detector.detectAndCompute(gray1, None)
    kp2, d2 = detector.detectAndCompute(gray2, None)
    if d1 is None or d2 is None or len(kp1) < 8 or len(kp2) < 8:
        raise HTTPException(422, "特征点过少，无法估计单应性：请换用纹理更丰富、重叠更多的图像")
    knn = cv2.BFMatcher(norm).knnMatch(d2, d1, k=2)
    good = [pair[0] for pair in knn if len(pair) == 2 and pair[0].distance < request.ratio * pair[1].distance]
    if len(good) < 8:
        raise HTTPException(422, f"比值检验后只剩 {len(good)} 对匹配，两图重叠不足或比值阈值过严")
    points2 = np.float32([kp2[m.queryIdx].pt for m in good])
    points1 = np.float32([kp1[m.trainIdx].pt for m in good])
    homography, inlier_mask = cv2.findHomography(points2, points1, cv2.RANSAC, 4.0)
    if homography is None:
        raise HTTPException(422, "RANSAC 未能估计出单应性矩阵")
    inliers = inlier_mask.ravel().astype(bool)
    if inliers.sum() < 8 or abs(np.linalg.det(homography[:2, :2])) < 0.05:
        raise HTTPException(422, f"仅 {int(inliers.sum())} 个内点或单应性退化，无法可靠拼接")

    h1, w1 = first.shape[:2]
    h2, w2 = second.shape[:2]
    outline = cv2.perspectiveTransform(np.float32([[0, 0], [w2, 0], [w2, h2], [0, h2]]).reshape(-1, 1, 2), homography).reshape(-1, 2)
    every = np.vstack([outline, [[0, 0], [w1, 0], [w1, h1], [0, h1]]])
    x0, y0 = np.floor(every.min(axis=0)).astype(int)
    x1, y1 = np.ceil(every.max(axis=0)).astype(int)
    width, height = int(x1 - x0), int(y1 - y0)
    if width * height > 9_000_000 or width > 5 * (w1 + w2) or height > 5 * max(h1, h2):
        raise HTTPException(422, "单应性变换后画布异常大（透视过强），请换用重叠更规整的图像")
    shift = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], np.float64)
    warp2 = cv2.warpPerspective(second, shift @ homography, (width, height))
    mask2 = cv2.warpPerspective(np.full((h2, w2), 255, np.uint8), shift @ homography, (width, height), flags=cv2.INTER_NEAREST) > 0
    place1 = cv2.warpPerspective(first, shift, (width, height))
    mask1 = cv2.warpPerspective(np.full((h1, w1), 255, np.uint8), shift, (width, height), flags=cv2.INTER_NEAREST) > 0
    overlap = mask1 & mask2

    direct = warp2.copy()
    direct[mask1] = place1[mask1]
    if request.blend == "direct":
        panorama = direct
    else:
        weight1, weight2 = feather_weights(mask1), feather_weights(mask2)
        if request.blend == "feather":
            total = np.maximum(weight1 + weight2, 1e-6)[..., None]
            panorama = ((place1.astype(np.float32) * weight1[..., None] + warp2.astype(np.float32) * weight2[..., None]) / total)
            panorama = np.clip(panorama, 0, 255).astype(np.uint8)
        else:
            # Fill each source outside its own footprint with the other so pyramid levels do not bleed black.
            source1 = np.where(mask1[..., None], place1, warp2)
            source2 = np.where(mask2[..., None], warp2, place1)
            panorama = multiband(source1, source2, (weight1 >= weight2).astype(np.float32) * mask1)
        panorama[~(mask1 | mask2)] = 0
    # Seam band: the boundary of image 1 that lies inside image 2 (where direct overwrite switches source).
    boundary = mask1 & ~cv2.erode(mask1.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    inner2 = cv2.erode(mask2.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    seam = cv2.dilate((boundary & inner2).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & inner2
    seam_direct, seam_blend = seam_gradient(direct, seam), seam_gradient(panorama, seam)
    cropped, crop_box = crop_valid(panorama, mask1 | mask2)

    canvas = np.full((max(h1, h2), w1 + w2, 3), 246, np.uint8)
    canvas[:h1, :w1] = first
    canvas[:h2, w1:] = second
    for index in np.flatnonzero(~inliers)[:60]:
        cv2.line(canvas, tuple(np.int32(points1[index])), (int(points2[index][0]) + w1, int(points2[index][1])), (94, 63, 244), 1, cv2.LINE_AA)
    for index in np.flatnonzero(inliers)[:150]:
        cv2.line(canvas, tuple(np.int32(points1[index])), (int(points2[index][0]) + w1, int(points2[index][1])), (129, 185, 16), 1, cv2.LINE_AA)
    return {
        "match_image": encode_jpeg(canvas, 85), "panorama_image": encode_jpeg(cropped, 90),
        "homography": [[round(float(v), 6) for v in row] for row in homography],
        "kp1": len(kp1), "kp2": len(kp2), "matches": len(good), "inliers": int(inliers.sum()),
        "inlier_ratio_pct": round(100 * float(inliers.mean()), 1),
        "overlap_pct": round(100 * float(overlap.sum()) / max(1, int(mask1.sum())), 1),
        "seam_gradient_direct": round(seam_direct, 2), "seam_gradient_blend": round(seam_blend, 2),
        "seam_reduction_pct": round(100 * (seam_direct - seam_blend) / seam_direct, 1) if seam_direct > 0 else 0.0,
        "panorama_size": [int(cropped.shape[1]), int(cropped.shape[0])], "canvas_size": [width, height], "crop_box": crop_box,
        "detector": request.detector, "blend": request.blend,
        "time_ms": round((time.perf_counter() - started) * 1000, 1),
    }
