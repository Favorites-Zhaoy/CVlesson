"""Decode OpenPose BODY_25 heatmaps and associate people with part affinity fields."""
import cv2
import numpy as np


# BODY_25 topology and field indices from OpenPose poseParameters.cpp.
LIMBS = (
    (1, 8, 0), (1, 2, 14), (1, 5, 22), (2, 3, 16), (3, 4, 18), (5, 6, 24),
    (6, 7, 26), (8, 9, 6), (9, 10, 2), (10, 11, 4), (8, 12, 8), (12, 13, 10),
    (13, 14, 12), (1, 0, 30), (0, 15, 32), (15, 17, 36), (0, 16, 34), (16, 18, 38),
    (2, 17, 20), (5, 18, 28), (14, 19, 40), (19, 20, 42), (14, 21, 44),
    (11, 22, 46), (22, 23, 48), (11, 24, 50),
)
COCO17 = (0, 16, 15, 18, 17, 5, 2, 6, 3, 7, 4, 12, 9, 13, 10, 14, 11)


def peaks(heatmap, cutoff, maximum=24):
    smooth = cv2.GaussianBlur(heatmap, (3, 3), 0)
    mask = (smooth >= cv2.dilate(smooth, np.ones((3, 3), dtype=np.uint8))) & (heatmap >= cutoff)
    ys, xs = np.nonzero(mask)
    ranked = np.argsort(-heatmap[ys, xs], kind="stable")[:maximum]
    return [(float(xs[i]), float(ys[i]), float(heatmap[ys[i], xs[i]])) for i in ranked]


def connections(first, second, px, py):
    proposals = []
    for i, start in enumerate(first):
        for j, end in enumerate(second):
            delta = np.subtract(end[:2], start[:2])
            length = np.linalg.norm(delta)
            if length < 1:
                continue
            xs = np.rint(np.linspace(start[0], end[0], 10)).astype(int)
            ys = np.rint(np.linspace(start[1], end[1], 10)).astype(int)
            dots = (px[ys, xs] * delta[0] + py[ys, xs] * delta[1]) / length
            if np.count_nonzero(dots > 0.05) >= 7 and dots.mean() > 0.05:
                proposals.append((float(dots.mean()), i, j))
    used_first, used_second = set(), set()
    for _, i, j in sorted(proposals, reverse=True):
        if i not in used_first and j not in used_second:
            used_first.add(i)
            used_second.add(j)
            yield i, j


def decode_body25(tensor, width, height, *, peak_threshold=0.08):
    if tensor.ndim != 3 or tensor.shape[0] != 78:
        raise ValueError(f"Unexpected BODY_25 model output: {tensor.shape}")
    map_height, map_width = tensor.shape[1:]
    candidates = [peaks(heatmap, peak_threshold) for heatmap in tensor[:25]]
    people = []
    for first, second, index in LIMBS:
        for i, j in connections(candidates[first], candidates[second], tensor[26 + index], tensor[27 + index]):
            left = next((person for person in people if person.get(first) == i), None)
            right = next((person for person in people if person.get(second) == j), None)
            if left is None and right is None:
                people.append({first: i, second: j})
            elif left is None and first not in right:
                right[first] = i
            elif right is None and second not in left:
                left[second] = j
            elif left is not None and right is not None and left is not right and not (left.keys() & right.keys()):
                left.update(right)
                people.remove(right)

    result = []
    for person in people:
        if len(person) < 4:
            continue
        body = [None] * 25
        for part, index in person.items():
            x, y, score = candidates[part][index]
            body[part] = [round((x + .5) * width / map_width, 2), round((y + .5) * height / map_height, 2), round(score, 4)]
        result.append({"body25": body, "coco17": [body[index] for index in COCO17]})
    return result


def estimate_body25(model, frame):
    height, width = frame.shape[:2]
    input_width = max(32, round(width * 368 / height / 16) * 16)
    model.setInput(cv2.dnn.blobFromImage(frame, 1 / 256, (input_width, 368), (128, 128, 128)))
    return decode_body25(model.forward()[0], width, height)
