"""Export Ch.5 comparisons and offline candidates from the selected COCO photos."""
import argparse
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path
from shutil import copyfile

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from advanced import (detection_model, faster_rcnn_model, faster_rcnn_predictor, format_boxes,
                      haar_cascade, mark_new_from_tiles, suppress, tile_starts)

PUBLIC = ROOT / "public" / "experiments"
OUT = PUBLIC / "ch5"
SOURCES = {
    "dense_traffic": "sahi_3_000000254814.jpg",
    "dense_herd": "sahi_0_000000387148.jpg",
    "street_occluded": "street_0_000000314251.jpg",
}
FLOOR, CONF, NMS = 0.05, 0.25, 0.45
TILE_SIZE, STRIDE = 480, 336


def measured(predict, image, inputs=1):
    started = time.perf_counter()
    boxes = predict(image)
    elapsed = round(1000 * (time.perf_counter() - started), 2)
    height, width = image.shape[:2]
    for row in boxes:
        row["box"] = [min(max(value, 0), limit) for value, limit in zip(row["box"], (width, height, width, height))]
    return {"boxes": boxes, "elapsed_ms": elapsed, "tiles": inputs}


def haar_candidates(image):
    gray = cv2.equalizeHist(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    boxes, _, weights = haar_cascade().detectMultiScale3(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(20, 20), outputRejectLevels=True,
    )
    rows = []
    for (x, y, w, h), weight in zip(boxes, weights):
        # The sigmoid puts the raw cascade margin on the slider scale without calibrating it.
        score = 1 / (1 + math.exp(-float(weight)))
        if score >= FLOOR:
            rows.append({"box": [int(x), int(y), int(x + w), int(y + h)], "score": score,
                         "class_id": 0, "label": "face"})
    return rows


def operating(rows):
    return suppress([row.copy() for row in rows if row["score"] >= CONF], NMS)


def render(name, image, boxes, color=(0, 77, 255)):
    output = image.copy()
    for row in sorted(boxes, key=lambda row: row.get("new_from_tiles", False)):
        x1, y1, x2, y2 = map(round, row["box"])
        box_color = (76, 255, 76) if row.get("new_from_tiles") else color
        cv2.rectangle(output, (x1, y1), (x2, y2), box_color, 2, cv2.LINE_AA)
    ok, encoded = cv2.imencode(".jpg", output, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise RuntimeError(f"Could not encode {name}")
    (OUT / name).write_bytes(encoded.tobytes())
    return name


def save_json(path, value, *, compact=False):
    options = {"separators": (",", ":")} if compact else {"indent": 2}
    path.write_text(json.dumps(value, ensure_ascii=False, **options) + "\n", encoding="utf-8")


def main(source):
    torch.set_num_threads(4)
    picks_file = source / "ch5_picks.json"
    picks = json.loads(picks_file.read_text(encoding="utf-8"))["sahi"] if picks_file.is_file() else []
    small_matches = {row[2]: {"full": row[6], "tiles": row[7]} for row in picks}
    files = {key: f"sample_{key}.jpg" for key in SOURCES}
    for key, name in SOURCES.items():
        copyfile(source / name, OUT / files[key])
    files["group_faces"] = "6_group_probe.jpg"

    yolo = detection_model(ROOT / "backend" / "weights" / "yolov8n.pt")
    faster, _ = faster_rcnn_model("cpu")
    faster.roi_heads.nms_thresh = .95
    faster.roi_heads.detections_per_img = 300
    predict_faster = faster_rcnn_predictor(FLOOR, None, "cpu")

    def predict_yolo(image, x=0, y=0):
        return format_boxes(yolo.predict(image, imgsz=640, conf=FLOOR, iou=.95, device="cpu",
                                         verbose=False, max_det=300)[0], x, y)

    example = np.zeros((480, 640, 3), dtype=np.uint8)
    predict_yolo(example)
    predict_faster(example)
    presets, scenes = {}, {}
    street = None
    for key, file in files.items():
        chapter = "ch6" if key == "group_faces" else "ch5"
        image = cv2.imdecode(np.fromfile(PUBLIC / chapter / file, np.uint8), cv2.IMREAD_COLOR)
        height, width = image.shape[:2]
        windows = [(x, y) for y in tile_starts(height, TILE_SIZE, STRIDE) for x in tile_starts(width, TILE_SIZE, STRIDE)]

        def predict_tiles(frame):
            return [row for x, y in windows for row in predict_yolo(frame[y:y + TILE_SIZE, x:x + TILE_SIZE], x, y)]

        candidates = {"yolov8n": measured(predict_yolo, image),
                      "yolov8n_tiles": measured(predict_tiles, image, len(windows))}
        if key != "dense_herd":
            candidates.update(faster_rcnn=measured(predict_faster, image), viola_jones=measured(haar_candidates, image))
            presets[key] = {"chapter": chapter, "image": file, "width": width, "height": height, "detectors": candidates}
        full = operating(candidates["yolov8n"]["boxes"])
        if key in {"dense_traffic", "dense_herd"}:
            tiles = operating(candidates["yolov8n_tiles"]["boxes"])
            new_count = mark_new_from_tiles(tiles, full)
            suffix = key.removeprefix("dense_")
            scenes[key] = {"image": file, "width": width, "height": height,
                           "full": render(f"5e_sahi_{suffix}_full.jpg", image, full),
                           "tiles": render(f"5e_sahi_{suffix}_tiles.jpg", image, tiles),
                           "full_count": len(full), "tile_count": len(tiles), "new_count": new_count}
            source_name = SOURCES[key].split("_", 2)[2]
            if source_name in small_matches:
                scenes[key]["rtx4090_small_matches"] = small_matches[source_name]
            print(f"{key}: {len(full)} -> {len(tiles)}, {new_count} tile-only")
        if key == "street_occluded":
            two_stage = operating(candidates["faster_rcnn"]["boxes"])
            street = {"image": file, "width": width, "height": height,
                      "yolo": render("5e_street_yolo.jpg", image, full),
                      "faster": render("5e_street_faster.jpg", image, two_stage, (216, 78, 29)),
                      "yolo_count": len(full), "faster_count": len(two_stage),
                      "yolo_classes": dict(Counter(row["label"] for row in full)),
                      "faster_classes": dict(Counter(row["label"] for row in two_stage))}
            print(f"{key}: YOLO {len(full)}, Faster R-CNN {len(two_stage)}")

    filename = "live_presets_candidates.json"
    save_json(OUT / filename, {"device": "cpu", "conf_floor": FLOOR, "tile_size": TILE_SIZE, "tile_stride": STRIDE,
                              "presets": presets}, compact=True)
    metrics_path = OUT / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics["visuals"]["coco_samples"] = {"confidence": CONF, "nms_iou": NMS, "sahi": scenes, "street": street,
                                         "live_presets": filename,
                                         "yolo_parameters": sum(p.numel() for p in yolo.model.parameters())}
    save_json(metrics_path, metrics, compact=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Directory containing the three selected COCO JPEGs")
    main(parser.parse_args().source)
