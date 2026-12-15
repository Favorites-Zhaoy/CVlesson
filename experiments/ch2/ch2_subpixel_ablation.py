"""Four-way homography ablation on HPatches and course pairs, with a COCO fallback."""
import argparse
from itertools import chain
import json
from pathlib import Path
from time import perf_counter

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares
import torch

METHODS = ("sift", "xfeat", "direct_zncc", "warped_zncc")
LABELS = ("SIFT", "XFeat", "Direct ZNCC", "Warp-aligned ZNCC")
SEED = 42


def project(h, points):
    if len(points) == 0:
        return np.empty((0, 2))
    xyw = np.c_[points, np.ones(len(points))] @ h.T
    return xyw[:, :2] / xyw[:, 2:]


def baseline(a, b):
    if len(a) < 4:
        return None, np.zeros(len(a), dtype=bool)
    cv2.setRNGSeed(SEED)
    h, mask = cv2.findHomography(a, b, cv2.RANSAC, 4.0)
    return h, mask.ravel().astype(bool) if mask is not None else np.zeros(len(a), dtype=bool)


def peak_offset(correlation, x, y):
    samples = correlation[y-1:y+2, x-1:x+2]
    dx = (samples[1, 2] - samples[1, 0]) * .5
    dy = (samples[2, 1] - samples[0, 1]) * .5
    xx = samples[1, 2] + samples[1, 0] - 2 * samples[1, 1]
    yy = samples[2, 1] + samples[0, 1] - 2 * samples[1, 1]
    xy = (samples[2, 2] - samples[2, 0] - samples[0, 2] + samples[0, 0]) * .25
    det = xx * yy - xy * xy
    if xx >= 0 or det <= 1e-8:
        return None
    offset = np.array([(xy * dy - yy * dx) / det, (xy * dx - xx * dy) / det])
    return offset if np.max(np.abs(offset)) <= 1 else None


def inside(point, image, margin):
    x, y = point
    return margin <= x < image.shape[1] - margin and margin <= y < image.shape[0] - margin


def refine(gray1, gray2, a, b, h0, inliers, warp):
    if h0 is None:
        return h0, inliers, b, np.zeros(len(b), dtype=bool)
    size = gray2.shape[::-1]
    if warp:
        template_image = cv2.warpPerspective(gray1, h0, size)
        valid = cv2.warpPerspective(np.full(gray1.shape, 255, np.uint8), h0, size)
        valid = cv2.erode(valid, np.ones((17, 17), np.uint8))
        centers = project(h0, a)
    else:
        template_image, valid, centers = gray1, None, a
    target = b.copy()
    weights = np.zeros(len(a))
    for i in np.flatnonzero(inliers):
        p, q = tuple(centers[i]), tuple(b[i])
        if not inside(p, template_image, 8) or not inside(q, gray2, 11):
            continue
        if valid is not None and valid[round(p[1]), round(p[0])] < 255:
            continue
        reference = cv2.getRectSubPix(template_image, (15, 15), p)
        if np.std(reference) < 2:
            continue
        search = cv2.getRectSubPix(gray2, (21, 21), q)
        correlation = cv2.matchTemplate(search, reference, cv2.TM_CCOEFF_NORMED)
        _, score, _, (x, y) = cv2.minMaxLoc(correlation)
        if score < .70 or not (0 < x < 6 and 0 < y < 6):
            continue
        offset = peak_offset(correlation, x, y)
        if offset is not None:
            target[i] += np.array([x - 3, y - 3]) + offset
            weights[i] = score**2
    used = weights > 0
    if used.sum() < max(8, .12 * inliers.sum()):
        return h0, inliers, b, np.zeros(len(b), dtype=bool)
    # The two ZNCC arms use the same robust fit and confidence weighting.
    cv2.setRNGSeed(SEED)
    h, consensus = cv2.findHomography(a[used], target[used], cv2.USAC_MAGSAC, 2.5)
    if h is None or consensus.sum() < 8:
        return h0, inliers, b, np.zeros(len(b), dtype=bool)
    fit = np.flatnonzero(used)[consensus.ravel().astype(bool)]
    if cv2.contourArea(cv2.convexHull(a[fit])) < .20 * cv2.contourArea(cv2.convexHull(a[inliers])):
        return h0, inliers, b, np.zeros(len(b), dtype=bool)
    h /= h[2, 2]
    solution = least_squares(
        lambda x: ((project(np.r_[x, 1].reshape(3, 3), a[fit]) - target[fit])
                   * np.sqrt(weights[fit, None])).ravel(),
        h.ravel()[:8], method="lm", max_nfev=20,
    )
    h = np.r_[solution.x, 1].reshape(3, 3)
    # Count support on the same original correspondence set in all XFeat variants.
    support = np.linalg.norm(project(h, a) - target, axis=1) <= 4
    return h, support, target, used


def corners(image):
    rows, cols = image.shape[:2]
    return np.float32([[0, 0], [cols - 1, 0], [cols - 1, rows - 1], [0, rows - 1]])


def grayscale(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def measure_pair(a, b, truth, sift, model, device):
    cv2.setRNGSeed(SEED)
    sample = corners(a)
    expected = project(truth, sample)
    gray1, gray2 = grayscale(a), grayscale(b)
    results = {}

    def record(key, h, n, dt, p, q, mask, refined_count=0):
        estimates = project(h, sample) if h is not None else None
        value = float(np.linalg.norm(estimates - expected, axis=1).mean()) if estimates is not None else None
        residual = np.linalg.norm(project(truth, p[mask]) - q[mask], axis=1)
        results[key] = dict(corner_px=value if value is not None and np.isfinite(value) else None,
                            match_px=float(residual.mean()) if len(residual) else None,
                            inliers=int(n), time_ms=dt * 1000, refined=int(refined_count))
        return estimates

    start = perf_counter()
    k1, d1 = sift.detectAndCompute(gray1, None)
    k2, d2 = sift.detectAndCompute(gray2, None)
    matches = cv2.BFMatcher().knnMatch(d1, d2, k=2) if d1 is not None and d2 is not None and len(d2) >= 2 else []
    good = [m for m, n in matches if m.distance < .75 * n.distance]
    sp = np.float32([k1[m.queryIdx].pt for m in good]).reshape(-1, 2)
    sq = np.float32([k2[m.trainIdx].pt for m in good]).reshape(-1, 2)
    h, mask = baseline(sp, sq)
    record("sift", h, mask.sum(), perf_counter() - start, sp, sq, mask)

    torch.cuda.synchronize(device)
    start = perf_counter()
    with torch.inference_mode():
        p, q = (np.asarray(x, np.float32).reshape(-1, 2) for x in model.match_xfeat(a, b, top_k=2048))
    torch.cuda.synchronize(device)
    h0, mask = baseline(p, q)
    elapsed = perf_counter() - start
    before = record("xfeat", h0, mask.sum(), elapsed, p, q, mask)
    for name, warp in (("direct_zncc", False), ("warped_zncc", True)):
        start = perf_counter()
        h, support, target, used = refine(gray1, gray2, p, q, h0, mask, warp)
        estimates = record(name, h, support.sum(), elapsed + perf_counter() - start,
                           p, target, support, used.sum())
    return results, (expected, before, estimates)


def load_image(path):
    value = cv2.imread(str(path))
    if value is None:
        raise ValueError(f"Cannot read benchmark image {path.name}")
    return value


def hpatches_pairs(root):
    rng = np.random.default_rng(SEED)
    for prefix, split in (("v_", "viewpoint"), ("i_", "illumination")):
        sequences = sorted(root.glob(f"{prefix}*"))
        if len(sequences) < 30:
            raise ValueError(f"Expected at least 30 {split} sequences, found {len(sequences)}")
        for index in sorted(rng.choice(len(sequences), size=30, replace=False)):
            seq = sequences[index]
            target = int(rng.integers(2, 7))
            yield f"{seq.name}/1-{target}", split, load_image(seq / "1.ppm"), load_image(seq / f"{target}.ppm"), np.loadtxt(seq / f"H_1_{target}")


def synthetic_pairs(root):
    rng = np.random.default_rng(SEED)
    files = sorted(root.glob("*.jpg"))
    sift = cv2.SIFT_create(nfeatures=400)
    selected = 0
    for index in rng.permutation(len(files)):
        image = cv2.resize(load_image(files[index]), (640, 480), interpolation=cv2.INTER_AREA)
        if len(sift.detect(grayscale(image), None)) < 250:
            continue
        dark = selected >= 30
        source = np.float32([[0, 0], [640, 0], [640, 480], [0, 480]])
        destination = np.float32([[90, 35], [600, 95], [530, 455], [30, 400]])
        if rng.random() < .5:
            destination[:, 0] = 640 - destination[[1, 0, 3, 2], 0]
            destination[:, 1] = destination[[1, 0, 3, 2], 1]
        destination += rng.uniform(-24, 24, (4, 2)).astype(np.float32)
        h = cv2.getPerspectiveTransform(source, destination)
        second = cv2.warpPerspective(image, h, (640, 480))
        if dark:
            exposure = rng.uniform(.65, .90)
            gamma = rng.uniform(1.8, 2.6)
            second = np.clip(255 * exposure * (second.astype(np.float32) / 255)**gamma
                             + rng.normal(0, 4, second.shape), 0, 255).astype(np.uint8)
        yield files[index].stem, "illumination" if dark else "viewpoint", image, second, h
        selected += 1
        if selected == 60:
            return
    raise ValueError("Expected 60 retained COCO images")


def course_pairs(path):
    image = cv2.resize(load_image(path), (640, 480), interpolation=cv2.INTER_AREA)
    source = np.float32([[0, 0], [640, 0], [640, 480], [0, 480]])
    for key, destination in (
        ("pair2_perspective", [[90, 35], [600, 95], [530, 455], [30, 400]]),
        ("pair3_lowlight", [[40, 20], [610, 50], [590, 450], [20, 440]]),
    ):
        h = cv2.getPerspectiveTransform(source, np.float32(destination))
        second = cv2.warpPerspective(image, h, (640, 480))
        if key == "pair3_lowlight":
            dark = (second.astype(np.float32) / 255)**2.6 * np.array([1.05, .78, .65], np.float32)
            second = np.clip(dark * 255 + np.random.default_rng(123).normal(0, 5, second.shape), 0, 255).astype(np.uint8)
        yield key, "course", image, second, h


def summarize(rows):
    summary = {}
    for method in METHODS:
        scores = [row["results"][method] for row in rows]
        errors = np.array([score["corner_px"] if score["corner_px"] is not None else np.inf for score in scores])
        finite = np.isfinite(errors)
        summary[method] = {
            "mean_corner_px": float(errors[finite].mean()) if finite.any() else None,
            "median_corner_px": float(np.median(errors[finite])) if finite.any() else None,
            **{f"auc_{limit}px": float(np.maximum(0, 1 - errors / limit).mean()) for limit in (1, 3, 5)},
            "mean_inliers": float(np.mean([s["inliers"] for s in scores])),
            "mean_ms": float(np.mean([s["time_ms"] for s in scores])),
            "mean_refined": float(np.mean([s["refined"] for s in scores])),
            "failures": int((~finite).sum()),
        }
    return summary


def draw(out, rows, case):
    name, image, expected, before, after, corner = case
    colors = ["#4b5563", "#bd4c22", "#536bb3", "#00765e"]
    fig, (distrib, crop) = plt.subplots(1, 2, figsize=(12.5, 5.2), layout="constrained")
    for method, label, color in zip(METHODS, LABELS, colors):
        errors = sorted(row["results"][method]["corner_px"] for row in rows if row["results"][method]["corner_px"] is not None)
        xmax = max(8, errors[-1]) if errors else 8
        distrib.step([0, *errors, xmax], np.r_[np.arange(len(errors) + 1), len(errors)] / len(rows),
                     where="post", label=label, color=color, linewidth=2)
    distrib.set(xlim=(0, 8), ylim=(0, 1.02), xlabel="Mean four-corner error (px)", ylabel="Fraction of all pairs", title="Homography accuracy")
    distrib.grid(alpha=.22)
    distrib.legend(loc="lower right")
    crop.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), extent=(-.5, image.shape[1]-.5, image.shape[0]-.5, -.5))
    for pt, marker, color, label in ((expected[corner], "+", "#ffffff", "Ground truth"),
                                      (before[corner], "x", colors[1], "XFeat"),
                                      (after[corner], "+", "#66ffd7", "Warp-aligned ZNCC")):
        crop.scatter(*pt, marker=marker, c=color, s=180, linewidths=2, label=label)
    x, y = expected[corner]
    span = max(5., float(np.max(np.abs(np.stack([before[corner], after[corner]]) - [x, y]))) + 1.5)
    label = {"pair2_perspective": "Course viewpoint pair", "pair3_lowlight": "Course low-light pair"}[name]
    crop.set(xlim=(x-span, x+span), ylim=(y+span, y-span), title=f"{label} | source corner {corner + 1}",
             xlabel="Target x (px)", ylabel="Target y (px)")
    legend = crop.legend(loc="upper left", facecolor="#212121", labelcolor="white", framealpha=.85)
    legend.get_frame().set_edgecolor("#444444")
    fig.savefig(out, dpi=180)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choose = parser.add_mutually_exclusive_group(required=True)
    choose.add_argument("--hpatches", type=Path)
    choose.add_argument("--coco", type=Path)
    parser.add_argument("--course-image", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    device = torch.device("cuda:0")
    local = Path(torch.hub.get_dir()) / "verlab_accelerated_features_main"
    model = torch.hub.load(str(local), "XFeat", source="local", pretrained=True, top_k=2048) if local.exists() else torch.hub.load("verlab/accelerated_features", "XFeat", pretrained=True, top_k=2048, trust_repo=True)
    model = model.to(device).eval()
    sift = cv2.SIFT_create(nfeatures=2048)
    data = hpatches_pairs(args.hpatches) if args.hpatches else synthetic_pairs(args.coco)
    first, *tail = list(course_pairs(args.course_image))
    with torch.inference_mode():
        model.match_xfeat(first[2], first[3], top_k=2048)
    sift.detect(grayscale(first[2]), None)
    rows, course, chosen, gain = [], [], None, -np.inf
    for name, group, a, b, h in chain(data, [first, *tail]):
        values, (expected, prior, after) = measure_pair(a, b, h, sift, model, device)
        row = dict(id=name, group=group, results=values)
        (course if group == "course" else rows).append(row)
        if group == "course" and prior is not None and after is not None:
            gains = np.linalg.norm(prior - expected, axis=1) - np.linalg.norm(after - expected, axis=1)
            corner = int(np.argmax(gains))
            if gains[corner] > gain:
                chosen, gain = (name, b, expected, prior, after, corner), gains[corner]
        print(name, {k: round(v["corner_px"], 3) if v["corner_px"] is not None else None for k, v in values.items()}, flush=True)
    dataset = "HPatches" if args.hpatches else "COCO val2017 synthetic homographies"
    payload = dict(dataset=dataset, device=torch.cuda.get_device_name(device), seed=SEED, pairs=len(rows),
                   image="2h_subpixel_refine.png", results=summarize(rows), course_pairs=course,
                   groups={g: summarize([r for r in rows if r["group"] == g]) for g in ("viewpoint", "illumination")},
                   pair_results=rows, figure_case=dict(pair=chosen[0], corner=chosen[-1]+1))
    (args.output / "ch2_ablation.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    draw(args.output / payload["image"], rows, chosen)


if __name__ == "__main__":
    main()
