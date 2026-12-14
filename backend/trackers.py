"""Built-in SORT and ByteTrack-style trackers for machines without deep_sort_realtime or lap.

Both trackers use a constant-velocity Kalman filter on (cx, cy, area, aspect) as in SORT
and match boxes by IoU with the Hungarian algorithm (SciPy) or a greedy fallback.
Input rows are [x1, y1, x2, y2, score]; outputs are dicts with an integer id and an xyxy box.
"""
import numpy as np

try:
    from scipy.optimize import linear_sum_assignment
except ImportError:  # SciPy is optional. The greedy matcher gives the same result for well separated boxes.
    linear_sum_assignment = None


def iou_matrix(first, second):
    first = np.asarray(first, dtype=float).reshape(-1, 4)
    second = np.asarray(second, dtype=float).reshape(-1, 4)
    if not len(first) or not len(second):
        return np.zeros((len(first), len(second)))
    x1 = np.maximum(first[:, None, 0], second[None, :, 0])
    y1 = np.maximum(first[:, None, 1], second[None, :, 1])
    x2 = np.minimum(first[:, None, 2], second[None, :, 2])
    y2 = np.minimum(first[:, None, 3], second[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (first[:, 2] - first[:, 0]) * (first[:, 3] - first[:, 1])
    area_b = (second[:, 2] - second[:, 0]) * (second[:, 3] - second[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def match(iou, minimum):
    """Return matched (row, col) pairs with IoU >= minimum, plus unmatched rows and columns."""
    rows, cols = iou.shape
    if not rows or not cols:
        return [], list(range(rows)), list(range(cols))
    if linear_sum_assignment is not None:
        pairs = zip(*linear_sum_assignment(-iou))
    else:
        pairs, used_r, used_c = [], set(), set()
        for flat in np.argsort(-iou, axis=None):
            r, c = divmod(int(flat), cols)
            if r not in used_r and c not in used_c:
                pairs.append((r, c))
                used_r.add(r)
                used_c.add(c)
    matched = [(int(r), int(c)) for r, c in pairs if iou[r, c] >= minimum]
    done_r = {r for r, _ in matched}
    done_c = {c for _, c in matched}
    return matched, [r for r in range(rows) if r not in done_r], [c for c in range(cols) if c not in done_c]


def to_measurement(box):
    x1, y1, x2, y2 = box
    w, h = max(x2 - x1, 1e-3), max(y2 - y1, 1e-3)
    return np.array([x1 + w / 2, y1 + h / 2, w * h, w / h])


class KalmanBox:
    """SORT state [cx, cy, s, r, vx, vy, vs]: constant velocity for position and area."""

    F = np.eye(7)
    F[0, 4] = F[1, 5] = F[2, 6] = 1
    H = np.eye(4, 7)
    Q = np.diag([1, 1, 1, 1, .01, .01, 1e-4])
    R = np.diag([1, 1, 10, 10])

    def __init__(self, box, score, track_id):
        self.x = np.r_[to_measurement(box), 0, 0, 0]
        self.P = np.diag([10, 10, 10, 10, 1e4, 1e4, 1e4])
        self.id = track_id
        self.score = score
        self.hits = 1
        self.hit_streak = 1
        self.time_since_update = 0

    def predict(self):
        if self.x[2] + self.x[6] <= 0:
            self.x[6] = 0
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        return self.box()

    def update(self, box, score):
        residual = to_measurement(box) - self.H @ self.x
        covariance = self.H @ self.P @ self.H.T + self.R
        gain = self.P @ self.H.T @ np.linalg.inv(covariance)
        self.x = self.x + gain @ residual
        self.P = (np.eye(7) - gain @ self.H) @ self.P
        self.score = score
        self.hits += 1
        self.hit_streak += 1
        self.time_since_update = 0

    def box(self):
        cx, cy, s, r = self.x[:4]
        w = np.sqrt(max(s * r, 1e-6))
        h = max(s, 1e-6) / w
        return [float(cx - w / 2), float(cy - h / 2), float(cx + w / 2), float(cy + h / 2)]


class SortTracker:
    """SORT: Kalman prediction + one Hungarian IoU association over detections above `min_score`."""

    name = "SORT（内置 Kalman + 匈牙利 IoU）"

    def __init__(self, max_age=20, min_hits=2, iou_threshold=.3, min_score=.25):
        self.max_age, self.min_hits, self.iou_threshold, self.min_score = max_age, min_hits, iou_threshold, min_score
        self.tracks = []
        self.frame = 0
        self.next_id = 1

    def _spawn(self, box, score):
        self.tracks.append(KalmanBox(box, score, self.next_id))
        self.next_id += 1

    def update(self, detections):
        self.frame += 1
        detections = np.asarray(detections, dtype=float).reshape(-1, 5)
        detections = detections[detections[:, 4] >= self.min_score]
        predicted = [track.predict() for track in self.tracks]
        pairs, new, _ = match(iou_matrix(detections[:, :4], predicted), self.iou_threshold)
        for d, t in pairs:
            self.tracks[t].update(detections[d, :4], detections[d, 4])
        for d in new:
            self._spawn(detections[d, :4], detections[d, 4])
        self.tracks = [track for track in self.tracks if track.time_since_update <= self.max_age]
        return [{"id": track.id, "box": track.box(), "score": float(track.score)} for track in self.tracks
                if track.time_since_update == 0 and (track.hit_streak >= self.min_hits or self.frame <= self.min_hits)]


class ByteTrackLite(SortTracker):
    """Two-stage association: high-score boxes first, then low-score boxes recover tracks lost in this frame."""

    name = "ByteTrack-Lite（内置高低分两阶段关联）"

    def __init__(self, high=.25, low=.10, new_track=.25, buffer=20, first_iou=.2, second_iou=.5):
        super().__init__(max_age=buffer, min_hits=2, iou_threshold=first_iou, min_score=low)
        self.high, self.low, self.new_track, self.second_iou = high, low, new_track, second_iou

    def update(self, detections):
        self.frame += 1
        detections = np.asarray(detections, dtype=float).reshape(-1, 5)
        strong = detections[detections[:, 4] >= self.high]
        weak = detections[(detections[:, 4] >= self.low) & (detections[:, 4] < self.high)]
        was_tracked = [track.time_since_update == 0 for track in self.tracks]
        predicted = [track.predict() for track in self.tracks]
        # Stage 1: every track, including recently lost ones, competes for the confident boxes.
        pairs, new, left = match(iou_matrix(strong[:, :4], predicted), self.iou_threshold)
        for d, t in pairs:
            self.tracks[t].update(strong[d, :4], strong[d, 4])
        # Stage 2: tracks visible in the previous frame may continue with occluded, low-score boxes.
        candidates = [t for t in left if was_tracked[t]]
        second, _, _ = match(iou_matrix(weak[:, :4], [predicted[t] for t in candidates]), self.second_iou)
        for d, index in second:
            self.tracks[candidates[index]].update(weak[d, :4], weak[d, 4])
        for d in new:
            if strong[d, 4] >= self.new_track:
                self._spawn(strong[d, :4], strong[d, 4])
        self.tracks = [track for track in self.tracks if track.time_since_update <= self.max_age]
        return [{"id": track.id, "box": track.box(), "score": float(track.score)} for track in self.tracks
                if track.time_since_update == 0 and (track.hits >= self.min_hits or self.frame == 1)]
