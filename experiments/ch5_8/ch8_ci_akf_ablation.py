"""Kalman filter ablation on synthetic degradations and raw video keypoints."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks, savgol_filter

SEED = 42
Q0 = 1.0
R0 = 40.0
STANDARD_R = 100.0
CONF_HIGH = .80
TAU = 4.0
ALPHA = 3.0
MAX_SCALE = 120.0
SCAN = (5, 15, 40, 100, 200, 400)
ANGLES = ("Shoulders", "Elbows", "Knees", "Torso")
COLORS = {"raw": "#87939c", "fixed_100": "#c15333", "ci_akf": "#007c62", "reference": "#1d3d84"}


def kalman(points, confidence, *, r0=R0, adaptive_r=False, adaptive_q=False, gate_q=True):
    """Causal constant velocity filter. Each joint shares one covariance across x and y."""
    state = np.zeros((points.shape[1], 2, 2))
    cov = np.broadcast_to(np.diag([r0, 25.0]), state.shape).copy()
    started = np.zeros(points.shape[1], dtype=bool)
    transition = np.array([[1., 1.], [0., 1.]])
    acceleration = Q0 * np.array([[.25, .5], [.5, 1.]])
    identity = np.eye(2)
    output = []
    activations = 0
    for observation, conf in zip(points, confidence):
        valid = np.isfinite(observation).all(axis=1) & (conf > 0)
        first = valid & ~started
        state[first, 0, :] = observation[first]
        started |= valid

        prediction = transition @ state
        projected = transition @ cov @ transition.T
        variance = r0 / np.maximum(conf, .25)**2 if adaptive_r else np.full(len(conf), r0)
        innovation = np.where(valid[:, None], observation - prediction[:, 0, :], 0)
        distance = np.sum(innovation**2, axis=1) / (projected[:, 0, 0] + acceleration[0, 0] + variance)
        eligible = (conf >= CONF_HIGH) if gate_q else valid
        bumped = adaptive_q & eligible & (distance > TAU) & ~first
        scale = np.where(bumped, np.minimum(MAX_SCALE, 1 + ALPHA * (distance - TAU)), 1)
        activations += int(bumped.sum())

        prior = projected + scale[:, None, None] * acceleration
        gain = prior[:, :, 0] / (prior[:, :1, 0] + variance[:, None])
        gain[~valid] = 0
        state = prediction + gain[:, :, None] * innovation[:, None, :]
        # Joseph form preserves symmetry and positive semidefiniteness.
        residual_update = identity - gain[:, :, None] * np.array([1., 0.])
        cov = residual_update @ prior @ residual_update.transpose(0, 2, 1)
        cov += gain[:, :, None] * variance[:, None, None] * gain[:, None, :]
        output.append(np.where(started[:, None], state[:, 0, :], np.nan))
    return np.array(output), activations


def reference(points, confidence):
    t = np.arange(len(points))
    visible = (confidence >= .50) & np.isfinite(points).all(axis=-1)
    values = np.zeros_like(points, dtype=float)
    support = np.zeros_like(visible)
    for joint, ok in enumerate(visible.T):
        frames = np.flatnonzero(ok)
        if frames.size < 11:
            continue
        for axis in (0, 1):
            filled = np.interp(t, frames, points[ok, joint, axis])
            values[:, joint, axis] = savgol_filter(filled, 11, 3, mode="interp")
        left = frames[np.maximum(0, np.searchsorted(frames, t, side="right") - 1)]
        right = frames[np.minimum(len(frames) - 1, np.searchsorted(frames, t))]
        support[:, joint] = (t >= frames[0]) & (t <= frames[-1]) & (right - left <= 8)
        values[:frames[0], joint] = np.nan
        values[frames[-1]+1:, joint] = np.nan
    return values, support, visible


def degrade(truth, raw, visible, seed):
    rng = np.random.default_rng(seed)
    residual = (raw - truth)[visible]
    sigma = np.clip(1.4826 * np.median(np.abs(residual - np.median(residual, axis=0)), axis=0), 1, 8)
    valid = np.isfinite(truth).all(axis=-1)
    noise = rng.normal(0, 1, truth.shape) * sigma
    confidence = np.clip(.98 - .04 * np.linalg.norm(noise / sigma, axis=-1) + rng.normal(0, .025, valid.shape), .68, .99)
    outlier = np.zeros(valid.shape, dtype=bool)
    chosen = rng.choice(np.flatnonzero(valid), int(round(.05 * valid.sum())), replace=False)
    outlier.flat[chosen] = True
    phi = rng.uniform(0, 2 * np.pi, len(chosen))
    amplitude = rng.uniform(18, 70, len(chosen))
    noise[outlier] += amplitude[:, None] * np.stack([np.cos(phi), np.sin(phi)], axis=-1)
    confidence[outlier] = rng.uniform(.08, .25, len(chosen))
    confidence[~valid] = 0
    return truth + noise, confidence, sigma, len(chosen)


def angle(a, pivot, b):
    u, v = a - pivot, b - pivot
    cross = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    dot = np.sum(u * v, axis=1)
    result = np.degrees(np.arctan2(abs(cross), dot))
    return np.where((np.linalg.norm(u, axis=1) >= 3) & (np.linalg.norm(v, axis=1) >= 3), result, np.nan)


def joint_angles(points, support=None):
    if support is not None:
        points = np.where(support[:, :, None], points, np.nan)
    p = points.transpose(1, 0, 2)
    shoulder, hip = (p[5] + p[6]) / 2, (p[11] + p[12]) / 2
    angles = [angle(p[i], p[j], p[k]) for i, j, k in
              ((7,5,11), (8,6,12), (5,7,9), (6,8,10), (11,13,15), (12,14,16))]
    angles.append(angle(shoulder, hip, hip + [0, -1e3]))
    return np.array(angles).T


def dynamics(truth, scores):
    delta = np.linalg.norm(np.diff(truth, axis=0, prepend=truth[:1]), axis=-1)
    delta[~scores] = np.nan
    return delta >= np.nanquantile(delta, .80, axis=0)


def phase_lag(prediction, truth):
    """Best velocity alignment over shifts -8..+8, interpolated at the maximum."""
    a = np.diff(prediction, axis=0)
    b = np.diff(truth, axis=0)
    correlation = []
    for shift in range(-8, 9):
        search, reference = ((a[shift:], b[:-shift]) if shift > 0 else
                             (a[:shift], b[-shift:]) if shift < 0 else (a, b))
        ok = np.isfinite(search) & np.isfinite(reference)
        u, v = search[ok], reference[ok]
        u, v = u - u.mean(), v - v.mean()
        correlation.append(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v)))
    i = int(np.argmax(correlation))
    offset = 0.
    if 0 < i < len(correlation) - 1:
        lo, mid, hi = correlation[i-1:i+2]
        offset = .5 * (lo - hi) / (lo - 2*mid + hi) if lo + hi < 2*mid else 0.
    return i - 8 + offset


def metrics(prediction, truth, support, fast):
    squared = np.sum((prediction - truth)**2, axis=-1)
    acceleration = np.sum(np.diff(prediction, n=2, axis=0)**2, axis=-1)
    triplets = support[2:] & support[1:-1] & support[:-2]
    truth_angles = joint_angles(truth, support)
    prediction_angles = joint_angles(prediction, support)
    angular_error = np.abs(prediction_angles - truth_angles)
    return dict(rmse_px=float(np.sqrt(np.nanmean(squared[support]))),
                jitter_px_frame2=float(np.sqrt(np.nanmean(acceleration[triplets]))),
                fast_rmse_px=float(np.sqrt(np.nanmean(squared[fast & support]))),
                angle_mae_deg=float(np.nanmean(angular_error)),
                angle_groups_deg={name: float(np.nanmean(angular_error[:, group]))
                                  for name, group in zip(ANGLES, (slice(0,2), slice(2,4), slice(4,6), slice(6,7)))},
                lag_frames=phase_lag(prediction_angles, truth_angles))


def read_observations(path):
    with np.load(path) as file:
        points = file["points"].astype(float)
        confidence = file["confidence"].astype(float)
    points[(confidence <= 0) | ~np.isfinite(points).all(axis=-1)] = np.nan
    return points, confidence


def ablation(raw, confidence, seed):
    truth, support, visibility = reference(raw, confidence)
    measurements, simulated, sigma, outliers = degrade(truth, raw, visibility, seed)
    scores = support.copy()
    scores[:8] = False
    fast = dynamics(truth, scores)
    runs = {
        "raw": measurements,
        "fixed_15": kalman(measurements, simulated, r0=15)[0],
        "fixed_100": kalman(measurements, simulated, r0=STANDARD_R)[0],
        "confidence_r": kalman(measurements, simulated, adaptive_r=True)[0],
        "innovation_q": kalman(measurements, simulated, adaptive_q=True)[0],
        "ci_akf": kalman(measurements, simulated, adaptive_r=True, adaptive_q=True)[0],
    }
    scan = {str(r): metrics(kalman(measurements, simulated, r0=r)[0], truth, scores, fast) for r in SCAN}
    result = {name: metrics(estimate, truth, scores, fast) for name, estimate in runs.items()}
    result["innovation_q_ungated_diagnostic"] = metrics(
        kalman(measurements, simulated, adaptive_q=True, gate_q=False)[0], truth, scores, fast)
    return result, scan, dict(sigma_px=sigma.tolist(), injected_outliers=outliers,
                              scored_joints=int(scores.sum()), scored_fast_joints=int((fast & scores).sum())), truth, runs


def real_video(raw, conf):
    truth, support, visible = reference(raw, conf)
    mask = support & np.isfinite(raw).all(axis=-1) & (conf > 0)
    mask[:8] = False
    fast = dynamics(truth, mask)
    fixed, _ = kalman(raw, conf, r0=STANDARD_R)
    adaptive, activated = kalman(raw, conf, adaptive_r=True, adaptive_q=True)
    scores = {name: metrics(estimate, truth, mask, fast) for name, estimate in
              (("raw", raw), ("fixed_100", fixed), ("ci_akf", adaptive))}
    return dict(frames=len(raw), visible_joints=int(visible.sum()), scored_joints=int(mask.sum()),
                fast_joint_count=int((fast & mask).sum()), q_activations=activated, results=scores), (truth, fixed, adaptive)


def compare_peaks(series, support, lo, hi, angle_columns, *, prominence=9):
    """Compare matched local maxima within ±7 frames of supported proxy peaks."""
    reference, fixed, adaptive = [joint_angles(points, support) for points in series]
    events = []
    for index in angle_columns:
        signal = reference[:, index]
        peaks, _ = find_peaks(np.nan_to_num(signal, nan=-360.0), prominence=prominence, distance=18)
        for frame in peaks:
            if not (lo <= frame < hi and np.isfinite(signal[frame-7:frame+8]).all()):
                continue
            item = dict(angle_index=index, frame=int(frame), reference_deg=float(signal[frame]))
            for name, array in (("fixed_100", fixed), ("ci_akf", adaptive)):
                local = array[frame-7:frame+8, index]
                peak = int(frame - 7 + np.nanargmax(local))
                item[name] = dict(frame=peak, degrees=float(array[peak, index]))
            events.append(item)
    return events


def figure(out, scan, results, truth, runs, dance, dance_peaks):
    fig, axes = plt.subplot_mosaic([["curve", "peak"], ["curve", "real"]], figsize=(13, 6.5), layout="constrained")
    axis = axes["curve"]
    x = [v["jitter_px_frame2"] for v in scan.values()]
    for field, label, color, marker in (("rmse_px", "Position RMSE", "#1d3d84", "o"),
                                           ("fast_rmse_px", "Fast-motion RMSE", "#c15333", "s")):
        y = [v[field] for v in scan.values()]
        axis.plot(x, y, color=color, marker=marker, label=f"Fixed KF: {label}")
        axis.scatter(results["ci_akf"]["jitter_px_frame2"], results["ci_akf"][field],
                     marker="*", s=210, facecolor="#007c62", edgecolor="white", linewidth=1.0, zorder=5,
                     label="CI-AKF (both metrics)" if marker == "o" else None)
        for xx, yy, r in zip(x, y, scan):
            axis.annotate(r, (xx, yy), xytext=(6, 4), textcoords="offset points", fontsize=8, color=color)
    axis.set(xlabel="Acceleration RMS (px/frame²)", ylabel="Error vs. reference (px)",
             title="A | Fixed observation variance sweep")
    axis.legend(loc="best", fontsize=9)
    axis.grid(alpha=.23)

    def curves(axis, series, title, window, joint, ylabel):
        frames = np.arange(*window)
        for name, points in series.items():
            y = joint_angles(points)[frames, joint]
            axis.plot(frames, y, label={"reference": "Smoothed reference", "fixed_100": "Fixed KF (R=100)",
                                        "ci_akf": "CI-AKF"}[name], color=COLORS[name], linewidth=1.8)
        axis.set(title=title, xlabel="Frame", ylabel=ylabel)
        axis.grid(alpha=.23)
        axis.legend(loc="best", fontsize=8, ncols=3)

    curves(axes["peak"], {"reference": truth, "fixed_100": runs["fixed_100"], "ci_akf": runs["ci_akf"]},
           "A | Raised arm under injected observation noise", (105, 185), 1, "Shoulder (°)")
    def peak_improvement(event):
        baseline, adaptive = event["fixed_100"], event["ci_akf"]
        gain_angle = abs(baseline["degrees"] - event["reference_deg"]) - abs(adaptive["degrees"] - event["reference_deg"])
        gain_frame = abs(baseline["frame"] - event["frame"]) - abs(adaptive["frame"] - event["frame"])
        return gain_angle if gain_frame > 0 else -np.inf

    representative = max(dance_peaks["arm"], key=peak_improvement)
    frame, joint = representative["frame"], representative["angle_index"]
    curves(axes["real"], dict(zip(("reference", "fixed_100", "ci_akf"), dance)),
           "B | Shoulder movement in raw dance video", (frame-16, frame+17), joint, "Shoulder (°)")
    axes["real"].axvline(frame, color="#1d3d84", alpha=.35, linestyle=":")
    fig.savefig(out, dpi=175)
    return representative


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dance", type=Path, required=True)
    parser.add_argument("--course", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    dance, confidence = read_observations(args.dance)
    course, course_conf = read_observations(args.course)
    assert dance.shape == (636, 17, 2) and course.shape == (205, 17, 2)
    results, scan, noise, truth, runs = ablation(dance, confidence, SEED)
    actual_dance, dance_curves = real_video(dance, confidence)
    actual_course, _ = real_video(course, course_conf)
    _, dance_support, _ = reference(dance, confidence)
    dance_peaks = {
        "arm": compare_peaks(dance_curves, dance_support, 90, 390, (0, 1)),
        "backbend": compare_peaks(dance_curves, dance_support, 500, 565, (6,)),
    }
    validation = {}
    for seed in (43, 44, 45, 46):
        benchmark = ablation(dance, confidence, seed)[0]
        validation[str(seed)] = {name: benchmark[name] for name in ("fixed_100", "ci_akf")}
    output = dict(dataset="YOLOv8m-Pose dance proxy and two raw video sequences", video_model="YOLOv8m-Pose",
                  seed=SEED, frames=636, joints=17, image="8d_ci_akf_pareto.png", noise=noise,
                  filter=dict(q0=Q0, r0=R0, confidence_high=CONF_HIGH, confidence_floor=.25,
                              tau=TAU, alpha=ALPHA, max_scale=MAX_SCALE),
                  reference=dict(window=11, degree=3, confidence_floor=.5, max_interpolated_gap=8),
                  results=results, scan=scan, seed_checks=validation, dance_peaks=dance_peaks,
                  videos={"pose.mp4": actual_course, "dance_demo.mp4": actual_dance})
    output["figure_case"] = figure(args.output / output["image"], scan, results, truth, runs, dance_curves, dance_peaks)
    (args.output / "ch8_ablation.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: {i: round(v, 4) for i, v in s.items() if isinstance(v, float)} for k, s in results.items()}, indent=2))


if __name__ == "__main__":
    main()
