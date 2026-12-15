"""Evaluate a clean appearance memory extension to ByteTrack on official MOT17 detections."""
import argparse
from collections import defaultdict
from dataclasses import dataclass
import configparser
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
from deep_sort_realtime.deepsort_tracker import DeepSort
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment
import torch
import trackeval
from ultralytics.trackers.byte_tracker import BYTETracker, STrack
from ultralytics.trackers.basetrack import TrackState

NAMES = ("MOT17-09-SDP", "MOT17-02-SDP")
METHODS = ("deep_sort", "byte_track", "ungated_reid", "clean_reid")
MIN_SCORE, CLEAN_SCORE, MAX_OVERLAP = .40, .50, .15
EMA, MAX_GAP = .85, 90
CLEAN_STRIDE = 3
QUERY_OVERLAP, QUERY_SCORE = .30, .50
SIMILARITY, MARGIN = .84, .035
MIN_SCALE, MAX_SCALE = .55, 1.8
RADIUS_BASE, RADIUS_STEP, RADIUS_LIMIT = .40, .025, 1.85
BYTETRACK = dict(track_high_thresh=MIN_SCORE, track_low_thresh=.10, new_track_thresh=.45,
                 track_buffer=30, match_thresh=.80, fuse_score=True)


class Detections:
    """Minimal Ultralytics Boxes interface, preserving indices across masks."""
    def __init__(self, values, indices=None):
        self.xyxy = np.asarray(values, dtype=np.float32).reshape(-1, 5)[:, :4]
        self.conf = np.asarray(values, dtype=np.float32).reshape(-1, 5)[:, 4]
        self.cls = np.zeros(len(self.conf), np.float32)
        self.indices = np.arange(len(self.conf)) if indices is None else indices
        size = self.xyxy[:, 2:] - self.xyxy[:, :2]
        self.xywh = np.column_stack((self.xyxy[:, :2] + size / 2, size))

    def __len__(self):
        return len(self.conf)

    def __getitem__(self, mask):
        return Detections(np.column_stack((self.xyxy[mask], self.conf[mask])), self.indices[mask])


def xywh_int(box):
    x1, y1, x2, y2 = map(int, box)
    return [x1, y1, x2 - x1, y2 - y1]


def pairwise_iou(a, b):
    intersection = np.maximum(np.minimum(a[:, None, 2:], b[None, :, 2:]) -
                              np.maximum(a[:, None, :2], b[None, :, :2]), 0).prod(axis=-1)
    union = (a[:, 2:] - a[:, :2]).prod(axis=1)[:, None] + (b[:, 2:] - b[:, :2]).prod(axis=1) - intersection
    return intersection / np.maximum(union, 1e-8)


class PendingTrack(STrack):
    """Provisional identity until the third association stage finishes."""
    def activate(self, kalman_filter, frame_id):
        self.kalman_filter = kalman_filter
        self.track_id = -int(self.idx) - 1
        self.mean, self.covariance = kalman_filter.initiate(self.convert_coords(self._tlwh))
        self.tracklet_len = 0
        self.state = TrackState.Tracked
        self.is_activated = frame_id == 1
        self.frame_id = self.start_frame = frame_id


@dataclass
class Memory:
    track: STrack
    last_seen: int
    last_box: np.ndarray
    feature: np.ndarray | None = None
    count: int = 0


class LazyByteTrack(BYTETracker):
    """Keep the official motion associations and designate IDs after appearance matching."""
    def __init__(self, fps, clean):
        super().__init__(SimpleNamespace(**BYTETRACK), frame_rate=fps)
        self.clean = clean
        self.memory = {}
        self.events = []
        self.next_public_id = 1

    def init_track(self, results, feats=None):
        return [PendingTrack(np.r_[box, index], score, label)
                for box, score, label, index in zip(results.xywh, results.conf, results.cls, results.indices)]

    def reachability(self, lost, pending, results):
        old = np.array([entry.last_box for entry in lost])
        new = results.xyxy[[int(track.idx) for track in pending]]
        old_height = old[:, 3] - old[:, 1]
        new_height = new[:, 3] - new[:, 1]
        gap = np.array([self.frame_id - entry.last_seen for entry in lost])
        h = np.sqrt(old_height[:, None] * new_height[None, :])
        motion = np.minimum(RADIUS_LIMIT, RADIUS_BASE + RADIUS_STEP * gap)[:, None]
        old_center = (old[:, :2] + old[:, 2:]) * .5
        new_center = (new[:, :2] + new[:, 2:]) * .5
        distance = np.linalg.norm(old_center[:, None, :] - new_center[None, :, :], axis=-1) / np.maximum(h, 1)
        ratio = new_height[None, :] / old_height[:, None]
        reachable = (distance <= motion) & (ratio >= MIN_SCALE) & (ratio <= MAX_SCALE)
        return reachable, distance / motion

    def update_lazy(self, results, frame, embed):
        super().update(results, frame)
        tracks = self.tracked_stracks
        active_ids = {track.track_id for track in tracks if track.track_id > 0}
        pending = [track for track in tracks if track.track_id < 0]
        lost = [entry for key, entry in self.memory.items()
                if key not in active_ids and self.frame_id - entry.last_seen >= 2 and entry.count >= 2]
        allowed, displacement = self.reachability(lost, pending, results) if lost and pending else (None, None)

        if self.clean and len(results.conf):
            overlaps = pairwise_iou(results.xyxy, results.xyxy)
            np.fill_diagonal(overlaps, 0)
            max_overlap = overlaps.max(axis=1)
            clean = (results.conf >= CLEAN_SCORE) & (max_overlap < MAX_OVERLAP)
            if allowed is not None:
                query_indices = [int(track.idx) for track in pending]
                reliable = (results.conf[query_indices] >= QUERY_SCORE) & (max_overlap[query_indices] < QUERY_OVERLAP)
                allowed &= reliable[None, :]
            clean &= self.frame_id % CLEAN_STRIDE == 0
        else:
            clean = np.ones(len(results.conf), dtype=bool)
        requested = {int(track.idx) for track in tracks if clean[int(track.idx)]}
        if allowed is not None:
            requested.update(int(track.idx) for track, reachable in zip(pending, allowed.any(axis=0)) if reachable)
        indices = sorted(requested)
        features = dict(zip(indices, embed(indices))) if indices else {}

        replacements = {}
        if allowed is not None and allowed.any():
            exemplar = next(iter(features.values()))
            bank = np.array([entry.feature for entry in lost])
            candidates = np.array([features.get(int(track.idx), np.zeros_like(exemplar)) for track in pending])
            similarity = bank @ candidates.T
            score = similarity - .04 * displacement
            use = allowed & (similarity >= SIMILARITY)
            best_by_column = np.max(np.where(allowed, score, -np.inf), axis=0)
            best_by_row = np.max(np.where(allowed, score, -np.inf), axis=1)
            # Leave near-tied links unresolved instead of merging two identities.
            close = allowed & (score >= best_by_column[None, :] - MARGIN)
            close_row = allowed & (score >= best_by_row[:, None] - MARGIN)
            use &= (close.sum(axis=0)[None, :] == 1) & (close_row.sum(axis=1)[:, None] == 1)
            for i, j in zip(*linear_sum_assignment(np.where(use, -score, 1e3))):
                if not use[i, j]:
                    continue
                candidate, entry = pending[j], lost[i]
                old = entry.track
                # Reset stale velocities and covariance at the new measurement.
                old.mean, old.covariance = candidate.mean.copy(), candidate.covariance.copy()
                old.frame_id = self.frame_id
                old.state, old.is_activated = TrackState.Tracked, candidate.is_activated
                old.start_frame = candidate.start_frame
                old.score, old.cls, old.idx = candidate.score, candidate.cls, candidate.idx
                old.tracklet_len = 0
                self.events.append(dict(frame=self.frame_id, prior_frame=entry.last_seen,
                                        id=int(old.track_id), similarity=float(similarity[i, j]),
                                        box=results.xyxy[int(candidate.idx)].tolist(),
                                        old_box=entry.last_box.tolist()))
                replacements[candidate.track_id] = old
        if replacements:
            reused = {track.track_id for track in replacements.values()}
            self.lost_stracks = [track for track in self.lost_stracks if track.track_id not in reused]
            self.removed_stracks = [track for track in self.removed_stracks if track.track_id not in reused]

        for i, track in enumerate(tracks):
            if track.track_id in replacements:
                track = tracks[i] = replacements[track.track_id]
            elif track.track_id < 0:
                track.track_id = self.next_public_id
                self.next_public_id += 1
            idx = int(track.idx)
            box = results.xyxy[idx]
            entry = self.memory.get(track.track_id)
            if entry is None:
                entry = self.memory[track.track_id] = Memory(track, self.frame_id, box)
            entry.track, entry.last_box, entry.last_seen = track, box.copy(), self.frame_id
            if idx in features and clean[idx]:
                feature = features[idx]
                blend = feature if entry.feature is None else EMA * entry.feature + (1 - EMA) * feature
                entry.feature = blend / max(np.linalg.norm(blend), 1e-8)
                entry.count += 1
        self.memory = {key: entry for key, entry in self.memory.items() if self.frame_id - entry.last_seen < MAX_GAP}
        return np.asarray([track.result for track in tracks if track.is_activated], dtype=np.float32)


class Embedder:
    """Use the same MobileNetV2 crop pipeline and account for actual model forwards."""
    def __init__(self, deep_sort):
        self.deep_sort = deep_sort
        model = self.deep_sort.embedder.model
        original_forward = model.forward

        def counted_forward(inputs):
            if self.current is not None:
                self.counts[self.current]["reid_batches"] += 1
                self.counts[self.current]["reid_crops"] += len(inputs)
            return original_forward(inputs)

        model.forward = counted_forward
        self.current = None
        self.counts = defaultdict(lambda: dict(reid_calls=0, reid_batches=0, reid_crops=0))

    def __call__(self, method, frame, candidates):
        if not candidates:
            return np.empty((0, 0))
        self.current = method
        self.counts[method]["reid_calls"] += 1
        try:
            return np.asarray(self.deep_sort.generate_embeds(frame, candidates))
        finally:
            self.current = None


def frame_detections(sequence, width, height):
    by_frame = defaultdict(list)
    for f, _, x, y, w, h, score, *_ in np.loadtxt(sequence / "det/det.txt", delimiter=","):
        x1, y1 = np.clip([x, y], 0, [width - 2, height - 2])
        x2, y2 = np.clip([x + w, y + h], [x1 + 2, y1 + 2], [width, height])
        if x2 - x1 >= 4 and y2 - y1 >= 4:
            by_frame[int(f)].append([x1, y1, x2, y2, score])
    return by_frame


def evaluate(name, seq_root, expected, records, target):
    target.mkdir(parents=True, exist_ok=True)
    for method, rows in records.items():
        file = target / method / "data" / f"{name}.txt"
        file.parent.mkdir(parents=True, exist_ok=True)
        np.savetxt(file, rows, fmt="%d,%d,%.2f,%.2f,%.2f,%.2f,1,-1,-1,-1")
    dataset = trackeval.datasets.MotChallenge2DBox({
        "GT_FOLDER": str(seq_root), "TRACKERS_FOLDER": str(target), "TRACKERS_TO_EVAL": list(METHODS),
        "TRACKER_SUB_FOLDER": "data", "SKIP_SPLIT_FOL": True, "BENCHMARK": "MOT17", "SPLIT_TO_EVAL": "train",
        "SEQ_INFO": {name: expected}, "PRINT_CONFIG": False,
    })
    evaluator = trackeval.Evaluator({"USE_PARALLEL": False, "PRINT_RESULTS": False, "PRINT_CONFIG": False,
                                     "OUTPUT_SUMMARY": False, "OUTPUT_DETAILED": False, "PLOT_CURVES": False,
                                     "DISPLAY_LESS_PROGRESS": True})
    scores, _ = evaluator.evaluate([dataset], [trackeval.metrics.HOTA({"PRINT_CONFIG": False}),
                                               trackeval.metrics.CLEAR({"PRINT_CONFIG": False}),
                                               trackeval.metrics.Identity({"PRINT_CONFIG": False})])
    summary = {}
    for method in METHODS:
        result = scores[dataset.get_name()][method][name]["pedestrian"]
        hota, clear, identity = result["HOTA"], result["CLEAR"], result["Identity"]
        summary[method] = dict(hota=float(hota["HOTA"].mean()), deta=float(hota["DetA"].mean()),
                               assa=float(hota["AssA"].mean()), idf1=float(identity["IDF1"]),
                               mota=float(clear["MOTA"]), idsw=int(clear["IDSW"]),
                               fp=int(clear["CLR_FP"]), fn=int(clear["CLR_FN"]))
    return summary


def relink_audit(sequence, events):
    """Classify links with evaluable pedestrian GT at both endpoints; keep unknowns."""
    truth = np.loadtxt(sequence / "gt/gt.txt", delimiter=",")
    truth = truth[(truth[:, 6] == 1) & (truth[:, 7] == 1)]
    truth[:, 4:6] += truth[:, 2:4]
    by_frame = {int(frame): truth[truth[:, 0] == frame] for frame in np.unique(truth[:, 0])}

    def identity(frame, box):
        labels = by_frame.get(frame)
        if labels is None:
            return None
        overlaps = pairwise_iou(np.array([box]), labels[:, 2:6])[0]
        best = int(overlaps.argmax())
        return int(labels[best, 1]) if overlaps[best] >= .50 else None

    correct = wrong = unknown = 0
    for event in events:
        prior = identity(event["prior_frame"], event["old_box"])
        current = identity(event["frame"], event["box"])
        if prior is None or current is None:
            unknown += 1
        elif prior == current:
            correct += 1
        else:
            wrong += 1
    return dict(correct=correct, wrong=wrong, unknown=unknown)


def run_sequence(name, mot, output):
    seq = mot / "labels/train" / name
    cfg = configparser.ConfigParser()
    cfg.read(seq / "seqinfo.ini")
    info = cfg["Sequence"]
    width, height, fps, expected = (info.getint(k) for k in ("imWidth", "imHeight", "frameRate", "seqLength"))
    video = mot / (name.replace("-SDP", "-FRCNN") + ".mp4")
    cap = cv2.VideoCapture(str(video))
    all_dets = frame_detections(seq, width, height)
    deep = DeepSort(max_age=30, n_init=3, half=False, embedder_gpu=True)
    features = Embedder(deep)
    baseline = BYTETracker(SimpleNamespace(**BYTETRACK), frame_rate=fps)
    ablations = [LazyByteTrack(fps, clean) for clean in (False, True)]
    records = {name: [] for name in METHODS}
    for frame_id in range(1, expected + 1):
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError(f"{name}: missing frame {frame_id} of {expected}")
        if frame.shape[:2] != (height, width):
            frame = cv2.resize(frame, (width, height))
        dets = Detections(all_dets[frame_id])
        raw = [(xywh_int(box), float(score), "person") for box, score in zip(dets.xyxy, dets.conf)]
        deep_dets = [item for item in raw if item[1] >= MIN_SCORE]
        deep_vectors = features("deep_sort", frame, deep_dets)
        for track in deep.update_tracks(deep_dets, embeds=deep_vectors):
            if track.is_confirmed() and track.time_since_update == 0:
                x, y, x2, y2 = track.to_ltrb()
                records["deep_sort"].append((frame_id, int(track.track_id), x, y, x2-x, y2-y))
        for method, tracker in zip(METHODS[1:], (baseline, *ablations)):
            def get_features(indices):
                vectors = features(method, frame, [raw[i] for i in indices])
                return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-8)

            tracks = tracker.update(dets, frame) if method == "byte_track" else tracker.update_lazy(dets, frame, get_features)
            for x1, y1, x2, y2, tid, *_ in tracks:
                records[method].append((frame_id, int(tid), x1, y1, x2-x1, y2-y1))
        if frame_id % 100 == 0:
            print(f"{name} {frame_id}/{expected}", flush=True)
    cap.release()
    scores = evaluate(name, seq.parent, expected, records, output / "trackeval")
    for method in METHODS:
        scores[method].update(features.counts[method])
    return dict(name=name, frames=expected, fps=fps, results=scores,
                relinks={method: relink_audit(seq, algorithm.events) for method, algorithm in zip(METHODS[2:], ablations)}), (seq, video, records, ablations[-1].events, width, height)


def build_example(output, example):
    seq, video, records, events, width, height = example
    gt = np.loadtxt(seq / "gt/gt.txt", delimiter=",")
    gt = gt[(gt[:, 6] == 1) & (gt[:, 7] == 1)]
    gt[:, 4:6] += gt[:, 2:4]
    by_frame = {method: defaultdict(list) for method in ("byte_track", "clean_reid")}
    for method in by_frame:
        for f, tid, x, y, w, h in records[method]:
            by_frame[method][f].append((tid, [x, y, x+w, y+h]))

    def lookup(method, frame, box):
        rows = by_frame[method][frame]
        if not rows:
            return None, None
        overlap = pairwise_iou(np.array([box]), np.array([r[1] for r in rows]))[0]
        i = overlap.argmax()
        return rows[i] if overlap[i] >= .5 else (None, None)

    candidates = []
    for event in events:
        first, last = event["prior_frame"], event["frame"]
        known = gt[gt[:, 0] == last]
        if not len(known):
            continue
        overlap = pairwise_iou(np.array([event["box"]]), known[:, 2:6])[0]
        match = known[overlap.argmax()]
        if overlap.max() < .5:
            continue
        identity = int(match[1])
        track = gt[gt[:, 1] == identity]
        before, after = track[track[:, 0] == first], track[track[:, 0] == last]
        if len(before) != 1 or len(after) != 1:
            continue
        previous, previous_box = lookup("byte_track", first, before[0, 2:6])
        clean_a, clean_box_a = lookup("clean_reid", first, before[0, 2:6])
        visible_after = track[(track[:, 0] >= last) & (track[:, 0] <= last+4)]
        if clean_a != event["id"] or previous is None:
            continue
        for row in visible_after:
            right = int(row[0])
            following, following_box = lookup("byte_track", right, row[2:6])
            clean_b, clean_box_b = lookup("clean_reid", right, row[2:6])
            if following is None or following == previous or clean_b != clean_a:
                continue
            middle_rows = track[(track[:, 0] > first) & (track[:, 0] < last)]
            if not len(middle_rows):
                continue
            middle_row = middle_rows[np.argmin(middle_rows[:, 8])]
            middle = int(middle_row[0])
            if middle_row[8] > .5:
                continue
            candidates.append((middle_row[8], -(last-first), first, middle, right, previous, following,
                               clean_a, identity, previous_box, following_box, clean_box_a, clean_box_b,
                               middle_row[2:6].tolist(), event))
            break
    if not candidates:
        return None
    _, _, first, middle, last, prior, next_id, clean_id, gt_id, b1, b2, c1, c2, mid, event = min(candidates, key=lambda c: c[:2])
    roi = np.array([b1, b2, c1, c2, mid])
    x, y = np.maximum(roi[:, :2].min(axis=0) - 70, [0, 0]).astype(int)
    x2, y2 = np.minimum(roi[:, 2:].max(axis=0) + 70, [width, height]).astype(int)
    capture = cv2.VideoCapture(str(video))
    fig, panels = plt.subplots(2, 3, figsize=(9.1, 7.2), layout="constrained")
    for col, (f, label) in enumerate(zip((first, middle, last), ("Before occlusion", "Occluded", "After reappearance"))):
        capture.set(cv2.CAP_PROP_POS_FRAMES, f-1)
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError("Could not open example frame")
        if frame.shape[:2] != (height, width):
            frame = cv2.resize(frame, (width, height))
        crop = cv2.cvtColor(frame[y:y2, x:x2], cv2.COLOR_BGR2RGB)
        for row, (color, box, text) in enumerate((("#ffb17b", (b1, mid, b2)[col], (f"ByteTrack ID {prior}", "GT: occluded", f"ByteTrack ID {next_id}")[col]),
                                                  ("#76ffdf", (c1, mid, c2)[col], (f"Clean ReID ID {clean_id}", "GT: occluded", f"Clean ReID ID {clean_id}")[col]))):
            ax = panels[row, col]
            ax.imshow(crop)
            xx, yy, xx2, yy2 = box
            ax.add_patch(plt.Rectangle((xx-x, yy-y), xx2-xx, yy2-yy, fill=False, linewidth=2,
                                       linestyle="--" if col == 1 else "-", edgecolor=color))
            ax.text(.035, .94, text, color=color, weight="bold", fontsize=11, va="top", transform=ax.transAxes,
                    bbox=dict(facecolor="#15202b", alpha=.90, edgecolor="none", pad=4))
            ax.set_title(f"{label} | frame {f}", fontsize=10) if row == 0 else None
            ax.axis("off")
    capture.release()
    fig.suptitle(f"MOT17-09-SDP | ground-truth pedestrian {gt_id} | occlusion and re-link", fontsize=13)
    fig.savefig(output, dpi=160)
    return dict(frames=[int(first), int(middle), int(last)], gt_id=gt_id, baseline_ids=[prior, next_id],
                clean_id=clean_id, event=event)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mot", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    data = []
    example = None
    image = "7e_lazy_reid_ablation.png"
    for name in NAMES:
        result, details = run_sequence(name, args.mot, args.output)
        data.append(result)
        if name == NAMES[0]:
            example = build_example(args.output / image, details)
        print(json.dumps(result), flush=True)
    payload = dict(dataset="MOT17 train, official SDP detections", evaluator="TrackEval HOTA/CLEAR/Identity",
                   device=torch.cuda.get_device_name(), image=image, case=example, sequences=data,
                   config=dict(min_score=MIN_SCORE, clean_score=CLEAN_SCORE, max_overlap=MAX_OVERLAP,
                               ema=EMA, max_gap=MAX_GAP, similarity=SIMILARITY, margin=MARGIN,
                               min_scale=MIN_SCALE, max_scale=MAX_SCALE, clean_stride=CLEAN_STRIDE,
                               query_overlap=QUERY_OVERLAP, query_score=QUERY_SCORE,
                               radius_base=RADIUS_BASE, radius_step=RADIUS_STEP, radius_limit=RADIUS_LIMIT,
                               byte_track=BYTETRACK))
    (args.output / "ch7_ablation.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
