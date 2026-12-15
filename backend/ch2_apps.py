"""Ch.2 综合应用：文档扫描矫正（四边形检测 + 透视变换 + 去阴影）与双图全景拼接（单应性 + 三种融合）。"""
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from advanced import decode_upload, encode_jpeg
from ch2_xfeat import TOP_K as XFEAT_TOP_K, load_xfeat, xfeat_correspondences

router = APIRouter(prefix="/api/ch2")


def encode_png(image):
    import base64

    ok, buffer = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 6])
    return "data:image/png;base64," + base64.b64encode(buffer.tobytes()).decode("ascii") if ok else None


def order_corners(points):
    """Sort four points as top-left, top-right, bottom-right, bottom-left."""
    points = np.asarray(points, dtype=np.float32).reshape(4, 2)
    centered = points - points.mean(axis=0)
    ordered = points[np.argsort(np.arctan2(centered[:, 1], centered[:, 0]))]
    return np.roll(ordered, -int(np.argmin(ordered.sum(axis=1))), axis=0)


# ---------------------------------------------------------------- 文档四角检测

class DocDetectRequest(BaseModel):
    image: str = Field(max_length=12_000_000)


DOC_STRATEGIES = ("形态学去字 + 多通道轮廓", "亮纸前景分割", "霍夫直线四边求交", "Lab 色度分离 + 贴边四边拟合")
DOC_WORKERS = ThreadPoolExecutor(max_workers=4)
INK_KERNEL = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
EDGE_KERNEL = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
# Build OpenCV's 8-bit Lab lookup table at startup, before the first scan request.
cv2.cvtColor(np.zeros((1, 1, 3), np.uint8), cv2.COLOR_BGR2LAB)


def paper_edges(channel):
    smooth = cv2.GaussianBlur(cv2.morphologyEx(channel, cv2.MORPH_CLOSE, INK_KERNEL, iterations=2), (5, 5), 0)
    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1)
    magnitude = cv2.convertScaleAbs(cv2.magnitude(gx, gy))
    threshold, _ = cv2.threshold(magnitude, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    high = int(np.clip(threshold, 12, 110))
    low = max(5, int(0.4 * high))
    return smooth, cv2.Canny(smooth, low, high, L2gradient=True), (gx, gy), [low, high]


def fit_paper_quad(hull):
    perimeter = cv2.arcLength(hull, True)
    for epsilon in (0.012, 0.022, 0.036, 0.055, 0.075):
        approx = cv2.approxPolyDP(hull, epsilon * perimeter, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return order_corners(approx)
    return None


def contour_quads(edge_maps):
    quads, checked = [], 0
    for edges in edge_maps:
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, EDGE_KERNEL, iterations=2)
        contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:10]:
            hull = cv2.convexHull(contour)
            if cv2.contourArea(hull) < 0.09 * edges.size:
                continue
            checked += 1
            quad = fit_paper_quad(hull)
            if quad is not None:
                quads.append(quad)
    return quads, checked


def foreground_quads(paper):
    _, bright = cv2.threshold(paper, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, EDGE_KERNEL)
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, EDGE_KERNEL, iterations=2)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(bright, connectivity=8)
    if count <= 1:
        return []
    label = 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
    component = cv2.compare(labels, int(label), cv2.CMP_EQ)
    contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    quad = fit_paper_quad(cv2.convexHull(max(contours, key=cv2.contourArea)))
    return [quad] if quad is not None else []


def chroma_quads(lightness, chroma):
    # A stronger chroma penalty keeps the shaded paper brighter than the warm wood.
    paper = np.clip(lightness - 2 * chroma, 0, 255).astype(np.uint8)
    paper = cv2.morphologyEx(paper, cv2.MORPH_CLOSE, INK_KERNEL)
    _, mask = cv2.threshold(paper, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, EDGE_KERNEL)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, EDGE_KERNEL)
    border = 2
    padded = cv2.copyMakeBorder(mask, border, border, border, border, cv2.BORDER_CONSTANT, value=0)
    contours, _ = cv2.findContours(padded, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE, offset=(-border, -border))
    if not contours:
        return []
    contour = max(contours, key=cv2.contourArea)
    quad = fit_paper_quad(cv2.convexHull(contour))
    if quad is None:
        return []

    # Fit only visible boundary pixels. The artificial frame closes the component
    # but should not pull a clipped corner away from the physical paper edges.
    bounds = np.float32(mask.shape[::-1]) - 1
    points = contour.reshape(-1, 2).astype(np.float32)
    points = points[((points > 0) & (points < bounds)).all(axis=1)]
    lines = []
    for start, end in zip(quad, np.roll(quad, -1, axis=0)):
        length = np.linalg.norm(end - start)
        direction = (end - start) / length
        normal = direction[::-1] * [-1, 1]
        relative = points - start
        along = relative @ direction / length
        nearby = points[(along > 0.05) & (along < 0.95) & (np.abs(relative @ normal) < 0.045 * min(mask.shape))]
        if len(nearby) >= 0.25 * length and len(nearby) >= 2:
            vx, vy, x, y = cv2.fitLine(nearby, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
            lines.append(np.float32([-vy, vx, vy * x - vx * y]))
        else:
            lines.append(np.float32([*normal, -normal @ start]))
    intersections = np.cross(np.roll(lines, 1, axis=0), lines)
    if np.any(np.abs(intersections[:, 2]) < 1e-3):
        return [quad]
    fitted = np.clip(intersections[:, :2] / intersections[:, 2, None], 0, bounds)
    return [quad, fitted]


def hough_quads(edges):
    height, width = edges.shape
    short_side = min(height, width)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, max(20, int(short_side * 0.07)),
                           minLineLength=max(12, int(short_side * 0.18)), maxLineGap=max(3, int(short_side * 0.055)))
    if lines is None:
        return []
    segments = lines.reshape(-1, 2, 2).astype(np.float32)
    delta = segments[:, 1] - segments[:, 0]
    lengths = np.linalg.norm(delta, axis=1)
    horizontal = np.abs(delta[:, 0]) >= np.abs(delta[:, 1])
    boundaries = []
    for axis, extent, group in ((0, height, horizontal), (1, width, ~horizontal)):
        if not group.any():
            return []
        cross_axis = 1 - axis
        selected = group & (lengths >= 0.42 * lengths[group].max())
        sides, direction = segments[selected], delta[selected]
        middle = edges.shape[cross_axis] * 0.5
        positions = sides[:, 0, cross_axis] + (middle - sides[:, 0, axis]) * direction[:, cross_axis] / direction[:, axis]
        inside = (positions >= -0.04 * extent) & (positions <= 1.04 * extent)
        if not inside.any():
            return []
        sides, positions = sides[inside], positions[inside]
        if positions.max() - positions.min() < 0.15 * extent:
            return []
        for index in (positions.argmin(), positions.argmax()):
            start, end = sides[index]
            dx, dy = (end - start) / np.linalg.norm(end - start)
            # Fit the outermost line together with nearby collinear fragments.
            distances = np.abs((sides - start) @ np.float32([-dy, dx]))
            points = sides[np.max(distances, axis=1) <= max(3, short_side * 0.008)]
            vx, vy, x, y = cv2.fitLine(points.reshape(-1, 2), cv2.DIST_L2, 0, 0.01, 0.01).ravel()
            boundaries.append(np.float32([-vy, vx, vy * x - vx * y]))
    top, bottom, left, right = boundaries
    corners = np.array([np.cross(a, b) for a, b in ((top, left), (top, right), (bottom, right), (bottom, left))])
    if np.any(np.abs(corners[:, 2]) < 1e-3):
        return []
    return [corners[:, :2] / corners[:, 2, None]]


def paper_score(quad, gradients):
    height, width = gradients[0][0].shape
    bounds = np.float32([width - 1, height - 1])
    margin = max(2, 0.03 * min(height, width))
    if not np.isfinite(quad).all() or np.any(quad < -margin) or np.any(quad > bounds + margin):
        return None
    quad = np.clip(quad, 0, bounds)
    area = cv2.contourArea(quad) / (height * width)
    if not 0.10 <= area <= 0.97 or not cv2.isContourConvex(quad):
        return None
    sides = np.roll(quad, -1, axis=0) - quad
    sides /= np.linalg.norm(sides, axis=1, keepdims=True)
    cosines = -(sides * np.roll(sides, 1, axis=0)).sum(axis=1)
    angles = np.degrees(np.arccos(np.clip(cosines, -1, 1)))
    if np.any((angles < 42) | (angles > 138)):
        return None

    # Sample the normal gradient on both channels in a thin band along each side.
    normals = sides[:, ::-1] * np.float32([-1, 1])
    along = np.linspace(0.04, 0.96, 56, dtype=np.float32)[None, :, None]
    samples = quad[:, None] + (np.roll(quad, -1, axis=0) - quad)[:, None] * along
    offsets = np.arange(-3, 4, dtype=np.float32)[None, None, :, None]
    band = samples[:, :, None] + normals[:, None, None] * offsets
    x, y = np.rint(np.clip(band, 0, bounds)).astype(np.int32).transpose(3, 0, 1, 2)
    nx, ny = normals.T[:, :, None, None]
    strength = np.maximum.reduce([np.abs(gx[y, x] * nx + gy[y, x] * ny) for gx, gy in gradients]).max(axis=2)
    edge_fit = np.minimum(strength / 45, 1).mean()
    if edge_fit < 0.2:
        return None
    area_fit = min(area / 0.55, 1, (1 - area) / 0.18)
    angle_fit = 1 - np.abs(angles - 90).mean() / 48
    return float(100 * (0.72 * edge_fit + 0.14 * area_fit + 0.14 * angle_fit))


@router.post("/doc_detect")
def doc_detect(request: DocDetectRequest):
    started = time.perf_counter()
    image = decode_upload(request.image)
    height, width = image.shape[:2]
    small = shrink(image, 640)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    lightness, a, b = cv2.split(cv2.cvtColor(small, cv2.COLOR_BGR2LAB))
    chroma = cv2.magnitude(a.astype(np.float32) - 128, b.astype(np.float32) - 128)
    paper = np.clip(lightness - 0.8 * chroma, 0, 255).astype(np.uint8)
    _, gray_edges, gray_gradient, canny = paper_edges(gray)
    smooth_paper, paper_edge_map, paper_gradient, _ = paper_edges(paper)
    edges = cv2.bitwise_or(gray_edges, paper_edge_map)
    contour_job = DOC_WORKERS.submit(contour_quads, (gray_edges, paper_edge_map))
    foreground_job = DOC_WORKERS.submit(foreground_quads, smooth_paper)
    hough_job = DOC_WORKERS.submit(hough_quads, edges)
    chroma_job = DOC_WORKERS.submit(chroma_quads, lightness, chroma)
    contour_candidates, contours_checked = contour_job.result()
    candidates = 0
    best_quad, strategy, score = None, "默认兜底框", 0.0
    strategies = (contour_candidates, foreground_job.result(), hough_job.result(), chroma_job.result())
    for name, quads in zip(DOC_STRATEGIES, strategies):
        for quad in quads:
            value = paper_score(quad, (gray_gradient, paper_gradient))
            if value is None:
                continue
            candidates += 1
            if value > score:
                best_quad, strategy, score = quad, name, value
    auto = best_quad is not None
    small_h, small_w = small.shape[:2]
    if best_quad is not None:
        corners = order_corners(best_quad) / np.float32([small_w, small_h])
    else:
        corners = np.float32([[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]])
    # Edge preview: dimmed photo, orange Canny edges, cobalt quadrilateral.
    preview = (small.astype(np.float32) * 0.45 + 140).clip(0, 255).astype(np.uint8)
    preview[edges > 0] = (0, 77, 255)
    cv2.polylines(preview, [np.round(corners * [small_w, small_h]).astype(np.int32)], True, (216, 78, 29), max(2, small_w // 250),
                  cv2.LINE_AA)
    return {
        "corners": [[round(float(x), 5), round(float(y), 5)] for x, y in corners.clip(0, 1)], "auto_detected": auto,
        "edge_preview": encode_jpeg(preview, 85), "width": width, "height": height, "canny": canny,
        "contours_checked": contours_checked, "strategy": strategy, "candidates_scored": candidates, "score": round(score, 1),
        "time_ms": round((time.perf_counter() - started) * 1000, 1),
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
    detector: str = Field("sift", pattern=r"^(sift|orb|xfeat)$")
    blend: str = Field("multiband", pattern=r"^(direct|feather|multiband)$")
    ratio: float = Field(0.75, ge=0.4, le=0.95)


def shrink(image, limit=900):
    scale = min(1.0, limit / max(image.shape[:2]))
    height, width = image.shape[:2]
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA) if scale < 1 else image


def feather_weights(mask):
    """Distance to the nearest invalid pixel, including beyond the canvas."""
    padded = cv2.copyMakeBorder(mask.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    return cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]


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


def valid_crop_box(mask, reference_box):
    """Trim uncovered borders, with the fully supported reference frame as a fallback."""
    rows = np.flatnonzero(mask.any(axis=1))
    columns = np.flatnonzero(mask.any(axis=0))
    top, bottom = rows[0], rows[-1]
    left, right = columns[0], columns[-1]
    for _ in range(max(mask.shape)):
        region = mask[top:bottom + 1, left:right + 1]
        if region.shape[0] < 16 or region.shape[1] < 16:
            return reference_box
        misses = {"top": (~region[0]).sum(), "bottom": (~region[-1]).sum(), "left": (~region[:, 0]).sum(), "right": (~region[:, -1]).sum()}
        side = max(misses, key=misses.get)
        if misses[side] == 0:
            if not region.all():
                return reference_box
            return [int(left), int(top), int(right - left + 1), int(bottom - top + 1)]
        if side == "top":
            top += 1
        elif side == "bottom":
            bottom -= 1
        elif side == "left":
            left += 1
        else:
            right -= 1
    return reference_box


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
    if request.detector == "xfeat":
        try:
            model = load_xfeat()
        except Exception as exc:
            raise HTTPException(503, "XFeat 加载失败，请检查 Torch Hub 缓存或网络后重试。") from exc
        rgb1 = cv2.cvtColor(first, cv2.COLOR_BGR2RGB)
        rgb2 = cv2.cvtColor(second, cv2.COLOR_BGR2RGB)
        kp1_count, kp2_count, points1, points2 = xfeat_correspondences(model, rgb1, rgb2, XFEAT_TOP_K)
        if kp1_count < 8 or kp2_count < 8:
            raise HTTPException(422, "XFeat 提取的关键点过少，无法估计单应性：请换用纹理更丰富、重叠更多的图像")
        match_count = len(points1)
        if match_count < 8:
            raise HTTPException(422, f"XFeat 互为最近邻仅匹配到 {match_count} 对特征，两图重叠不足")
    else:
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
        kp1_count, kp2_count, match_count = len(kp1), len(kp2), len(good)
        points2 = np.float32([kp2[m.queryIdx].pt for m in good])
        points1 = np.float32([kp1[m.trainIdx].pt for m in good])
    homography, inlier_mask = cv2.findHomography(points2, points1, cv2.RANSAC, 4.0)
    if homography is None or not np.isfinite(homography).all():
        raise HTTPException(422, "RANSAC 未能估计出单应性矩阵")
    inliers = inlier_mask.ravel().astype(bool)
    if inliers.sum() < 8 or abs(np.linalg.det(homography[:2, :2])) < 0.05:
        raise HTTPException(422, f"仅 {int(inliers.sum())} 个内点或单应性退化，无法可靠拼接")

    h1, w1 = first.shape[:2]
    h2, w2 = second.shape[:2]
    corners2 = np.float32([[0, 0], [w2, 0], [w2, h2], [0, h2]])
    depth = corners2 @ homography[2, :2] + homography[2, 2]
    if np.any(depth <= 0):
        raise HTTPException(422, "单应性跨越投影平面，请换用重叠更规整的图像")
    outline = cv2.perspectiveTransform(corners2.reshape(-1, 1, 2), homography).reshape(-1, 2)
    every = np.vstack([outline, [[0, 0], [w1, 0], [w1, h1], [0, h1]]])
    if not np.isfinite(outline).all() or (np.ptp(every, axis=0) > [5 * (w1 + w2), 5 * max(h1, h2)]).any():
        raise HTTPException(422, "单应性变换后画布异常大（透视过强），请换用重叠更规整的图像")
    x0, y0 = np.floor(every.min(axis=0)).astype(int)
    x1, y1 = np.ceil(every.max(axis=0)).astype(int)
    width, height = int(x1 - x0), int(y1 - y0)
    if width * height > 9_000_000 or width > 5 * (w1 + w2) or height > 5 * max(h1, h2):
        raise HTTPException(422, "单应性变换后画布异常大（透视过强），请换用重叠更规整的图像")
    shift = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], np.float64)
    warp2 = cv2.warpPerspective(second, shift @ homography, (width, height), borderMode=cv2.BORDER_REPLICATE)
    mask2 = cv2.warpPerspective(np.full((h2, w2), 255, np.uint8), shift @ homography, (width, height), flags=cv2.INTER_NEAREST) > 0
    place1 = cv2.warpPerspective(first, shift, (width, height))
    mask1 = cv2.warpPerspective(np.full((h1, w1), 255, np.uint8), shift, (width, height), flags=cv2.INTER_NEAREST) > 0
    overlap = mask1 & mask2

    direct = warp2.copy()
    direct[mask1] = place1[mask1]
    direct[~(mask1 | mask2)] = 0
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
            source1 = np.where(mask1[..., None], place1, direct)
            source2 = np.where(mask2[..., None], warp2, place1)
            panorama = multiband(source1, source2, (weight1 >= weight2).astype(np.float32) * mask1)
        panorama[~(mask1 | mask2)] = 0
    # Seam band: the boundary of image 1 that lies inside image 2 (where direct overwrite switches source).
    boundary = mask1 & ~cv2.erode(mask1.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    inner2 = cv2.erode(mask2.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    seam = cv2.dilate((boundary & inner2).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & inner2
    crop_box = valid_crop_box(mask1 | mask2, [-int(x0), -int(y0), w1, h1])
    left, top, crop_width, crop_height = crop_box
    crop = np.s_[top:top + crop_height, left:left + crop_width]
    cropped = panorama[crop]
    direct_crop = direct[crop]
    seam_direct, seam_blend = seam_gradient(direct_crop, seam[crop]), seam_gradient(cropped, seam[crop])

    canvas = np.full((max(h1, h2), w1 + w2, 3), 246, np.uint8)
    canvas[:h1, :w1] = first
    canvas[:h2, w1:] = second
    for index in np.flatnonzero(~inliers)[:60]:
        cv2.line(canvas, tuple(np.int32(points1[index])), (int(points2[index][0]) + w1, int(points2[index][1])), (94, 63, 244), 1, cv2.LINE_AA)
    for index in np.flatnonzero(inliers)[:150]:
        cv2.line(canvas, tuple(np.int32(points1[index])), (int(points2[index][0]) + w1, int(points2[index][1])), (129, 185, 16), 1, cv2.LINE_AA)
    panorama_direct = encode_jpeg(direct_crop, 90)
    return {
        "match_image": encode_jpeg(canvas, 85), "panorama_image": panorama_direct if request.blend == "direct" else encode_jpeg(cropped, 90),
        "panorama_direct": panorama_direct, "fov_gain_pct": round(100 * (crop_width / w1 - 1), 1),
        "homography": [[round(float(v), 6) for v in row] for row in homography],
        "kp1": kp1_count, "kp2": kp2_count, "matches": match_count, "inliers": int(inliers.sum()),
        "inlier_ratio_pct": round(100 * float(inliers.mean()), 1),
        "overlap_pct": round(100 * float(overlap.sum()) / max(1, int(mask1.sum())), 1),
        "seam_gradient_direct": round(seam_direct, 2), "seam_gradient_blend": round(seam_blend, 2),
        "seam_reduction_pct": round(100 * (seam_direct - seam_blend) / seam_direct, 1) if seam_direct > 0 else 0.0,
        "panorama_size": [int(cropped.shape[1]), int(cropped.shape[0])], "canvas_size": [width, height], "crop_box": crop_box,
        "detector": request.detector, "blend": request.blend,
        "time_ms": round((time.perf_counter() - started) * 1000, 1),
    }
