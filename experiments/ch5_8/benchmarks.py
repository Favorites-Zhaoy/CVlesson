"""Official COCO, LFW View 2 and TrackEval metrics with private prediction files."""
import configparser
import json
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np


def save(path, value):
    path.write_text(json.dumps(value, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8")


def coco_metrics(truth, predictions, ids, kind):
    from pycocotools.cocoeval import COCOeval

    evaluator = COCOeval(truth, truth.loadRes(predictions), kind)
    evaluator.params.imgIds = ids
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    names = {0: "ap", 1: "ap50", 3: "ap_small", 9: "ar_small"}
    metrics = {key: float(evaluator.stats[index]) for index, key in names.items()}
    matched = set()
    false_positives = 0
    for row in evaluator.evalImgs:
        if row and row["aRng"] == evaluator.params.areaRng[1]:
            for target, ignored in zip(row["dtMatches"][0], row["dtIgnore"][0]):
                if ignored:
                    continue
                if target:
                    matched.add(int(target))
                else:
                    false_positives += 1
    metrics["small_tp_iou50"] = len(matched)
    metrics["small_fp_iou50"] = false_positives
    return metrics, matched


def coco_environment(root):
    import torch
    from pycocotools.coco import COCO

    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError("COCO evaluation requires CUDA")
    data = root / "data/coco"
    truth = COCO(str(data / "annotations/instances_val2017.json"))
    return torch, data, truth, sorted(truth.getImgIds())


def coco_input(data, truth, image_id):
    path = data / "val2017" / truth.imgs[image_id]["file_name"]
    image = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError(f"Cannot decode COCO image {image_id}")
    if image.shape[:2] != (truth.imgs[image_id]["height"], truth.imgs[image_id]["width"]):
        raise ValueError(f"COCO dimensions do not match annotations for {image_id}")
    return image


def coco_row(image_id, category_id, box, score):
    x1, y1, x2, y2 = box
    return {"image_id": image_id, "category_id": category_id, "bbox": [x1, y1, x2 - x1, y2 - y1], "score": score}


def latency(timings):
    return {name: round(float(np.percentile(timings, value)), 2) for name, value in (("p50_ms", 50), ("p95_ms", 95))}


def yolo_coco(root, output, data, truth, ids, modes):
    from advanced import detection_model, infer_detection

    model = detection_model(root / "models/yolov8n.pt")
    example = coco_input(data, truth, ids[0])
    categories = {category["name"]: key for key, category in truth.cats.items()}
    results, matches = {}, {}
    for mode in modes:
        infer_detection(model, example, .001, mode, "cuda:0", nms_iou=.45)
        rows, timings = [], []
        for index, image_id in enumerate(ids, start=1):
            image = coco_input(data, truth, image_id)
            result = infer_detection(model, image, .001, mode, "cuda:0", nms_iou=.45)
            rows.extend(coco_row(image_id, categories[box["label"]], box["box"], box["score"]) for box in result["boxes"])
            timings.append(result["elapsed_ms"])
            if index % 250 == 0:
                print(f"COCO {mode}: {index}/{len(ids)}")
        save(output / f"yolov8n-{mode}.json", rows)
        scores, matches[mode] = coco_metrics(truth, rows, ids, "bbox")
        results[mode] = {**scores, **latency(timings), "predictions": len(rows)}
    return results, matches


def ch5_coco(root, output):
    torch, data, truth, ids = coco_environment(root)
    if len(ids) != 5000:
        raise ValueError(f"Expected all 5000 COCO val2017 images, found {len(ids)}")
    results, matches = yolo_coco(root, output, data, truth, ids, ("full", "tiles"))
    return {"dataset": "COCO val2017", "image_count": len(ids), "image_ids": ids, "device": torch.cuda.get_device_name(0),
            "model": "YOLOv8n", "score_threshold": .001, "nms_iou": .45, "input_size": 640, "tile_size": 480,
            "tile_stride": 336, "small_recovered": len(matches["tiles"] - matches["full"]),
            "small_lost": len(matches["full"] - matches["tiles"]), "results": results}


def ch5_twostage(root, output):
    from pycocotools import mask as masks
    from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2, maskrcnn_resnet50_fpn_v2

    torch, data, truth, all_ids = coco_environment(root)
    ids = sorted(np.random.default_rng(42).choice(all_ids, 300, replace=False).tolist())
    yolo, _ = yolo_coco(root, output, data, truth, ids, ("full",))
    results = [{"model": "YOLOv8n", **yolo["full"]}]
    for label, factory, filename in (
        ("Faster R-CNN R50-FPN v2", fasterrcnn_resnet50_fpn_v2, "fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth"),
        ("Mask R-CNN R50-FPN v2", maskrcnn_resnet50_fpn_v2, "maskrcnn_resnet50_fpn_v2_coco-73cbd019.pth"),
    ):
        model = factory(weights=None, weights_backbone=None, box_score_thresh=.001)
        model.load_state_dict(torch.load(root / "models" / filename, map_location="cpu", weights_only=True))
        model.eval().to("cuda:0")
        rows, segmentation, timings = [], [], []
        for index, image_id in enumerate([ids[0], *ids]):
            bgr = coco_input(data, truth, image_id)
            torch.cuda.synchronize()
            start = time.perf_counter()
            image = torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).to("cuda:0").permute(2, 0, 1).float() / 255
            with torch.inference_mode():
                result = model([image])[0]
            output_rows = zip(result["boxes"].tolist(), result["labels"].tolist(), result["scores"].tolist())
            if not index:
                continue
            for row_index, (box, category, score) in enumerate(output_rows):
                if category not in truth.cats:
                    continue
                row = coco_row(image_id, category, box, score)
                rows.append(row)
                if "masks" in result:
                    binary = np.asfortranarray((result["masks"][row_index, 0] >= .5).cpu().numpy(), dtype=np.uint8)
                    encoded = masks.encode(binary)
                    encoded["counts"] = encoded["counts"].decode("ascii")
                    segmentation.append({key: value for key, value in row.items() if key != "bbox"} | {"segmentation": encoded})
            torch.cuda.synchronize()
            timings.append((time.perf_counter() - start) * 1000)
        scores, _ = coco_metrics(truth, rows, ids, "bbox")
        save(output / (filename + ".bbox.json"), rows)
        if segmentation:
            save(output / (filename + ".segm.json"), segmentation)
            mask_scores, _ = coco_metrics(truth, segmentation, ids, "segm")
            scores["mask_ap"] = mask_scores["ap"]
        results.append({"model": label, **scores, **latency(timings), "parameters": sum(v.numel() for v in model.parameters())})
    return {"dataset": "COCO val2017 fixed subset", "image_count": len(ids), "image_ids": ids, "seed": 42,
            "device": torch.cuda.get_device_name(0), "results": results}


def lfw_pairs(file):
    rows = [line.split() for line in file.read_text().splitlines() if line.strip()]
    folds, per_class = map(int, rows[0])
    if (folds, per_class, len(rows) - 1) != (10, 300, 6000):
        raise ValueError("Unexpected LFW View 2 pairs format")

    def image(name, index):
        return f"{name}/{name}_{int(index):04}.jpg"

    pairs = []
    for index, row in enumerate(rows[1:]):
        same = len(row) == 3
        first = image(row[0], row[1])
        second = image(row[0], row[2]) if same else image(row[2], row[3])
        pairs.append((first, second, same, index // (2 * per_class)))
    return pairs


def verify_folds(scores, labels, folds):
    from sklearn.metrics import roc_auc_score, roc_curve

    summaries = []
    for fold in range(10):
        test = folds == fold
        fpr, tpr, thresholds = roc_curve(labels[~test], scores[~test], drop_intermediate=False)
        accuracy_threshold = thresholds[np.argmax(tpr - fpr)]
        low_far = thresholds[np.flatnonzero(fpr <= .001)[-1]]
        prediction = scores[test] >= accuracy_threshold
        accepted = scores[test] >= low_far
        positive = labels[test]
        summaries.append({"fold": fold + 1, "threshold": float(min(1.0001, accuracy_threshold)),
                          "accuracy": float(np.mean(prediction == positive)),
                          "true_accepts_at_target": int(np.count_nonzero(accepted & positive)),
                          "false_accepts_at_target": int(np.count_nonzero(accepted & ~positive))})
    positive_count = int(labels.sum())
    negative_count = int(len(labels) - positive_count)
    return {"accuracy": float(np.mean([row["accuracy"] for row in summaries])),
            "auc": float(roc_auc_score(labels, scores)),
            "tar": sum(row["true_accepts_at_target"] for row in summaries) / positive_count,
            "far": sum(row["false_accepts_at_target"] for row in summaries) / negative_count,
            "false_accepts": sum(row["false_accepts_at_target"] for row in summaries),
            "negative_count": negative_count, "folds": summaries}


def ch6_lfw(root, output):
    from advanced import face_models

    data = root / "data/lfw"
    pairs = lfw_pairs(data / "pairs.txt")
    detector, recognizer = face_models(root / "models/face_detection_yunet_2023mar.onnx", root / "models/face_recognition_sface_2021dec.onnx")
    features = {}
    paths = sorted({filename for first, second, _, _ in pairs for filename in (first, second)})
    for index, filename in enumerate(paths, start=1):
        image = cv2.imread(str(data / "lfw" / filename))
        if image is None:
            raise ValueError(f"Cannot read LFW image {filename}")
        height, width = image.shape[:2]
        detector.setInputSize((width, height))
        _, faces = detector.detect(image)
        if faces is not None:
            # LFW is centered on the labeled subject. Avoid choosing a second face near a border.
            row = min(faces, key=lambda face: (face[0] + face[2] / 2 - width / 2) ** 2 + (face[1] + face[3] / 2 - height / 2) ** 2)
            x, y, w, h = row[:4]
            crop = image[max(0, int(y)):min(height, int(y + h)), max(0, int(x)):min(width, int(x + w))]
            if crop.size:
                inputs = (cv2.resize(crop, (112, 112)), recognizer.alignCrop(image, row))
                embeddings = [recognizer.feature(value).ravel().copy() for value in inputs]
                features[filename] = [value / np.linalg.norm(value) for value in embeddings]
        if index % 1000 == 0:
            print(f"LFW faces: {index}/{len(paths)}")
    modes = ("box_crop", "aligned")
    score_rows = []
    for first, second, same, fold in pairs:
        valid = first in features and second in features
        scores = [float(np.clip(a @ b, -1, 1)) for a, b in zip(features[first], features[second])] if valid else [-1.0001] * 2
        score_rows.append({"truth": same, "fold": fold, "scores": dict(zip(modes, scores)), "valid": valid})
    labels = np.array([row["truth"] for row in score_rows])
    folds = np.array([row["fold"] for row in score_rows])
    save(output / "pair_scores.json", score_rows)
    return {"dataset": "LFW View 2 raw images", "pairs": len(pairs), "images": len(paths),
            "detected_images": len(features), "failed_pairs": sum(not row["valid"] for row in score_rows),
            "model": "YuNet + SFace", "target_far": .001,
            "results": {mode: verify_folds(np.array([row["scores"][mode] for row in score_rows]), labels, folds) for mode in modes}}


def make_trackers(fps):
    from deep_sort_realtime.deepsort_tracker import DeepSort
    from ultralytics.trackers.byte_tracker import BYTETracker

    return (DeepSort(max_age=20, n_init=2, half=False, embedder_gpu=True),
            BYTETracker(SimpleNamespace(track_high_thresh=.25, track_low_thresh=.10, new_track_thresh=.25,
                                         track_buffer=20, match_thresh=.80, fuse_score=True), frame_rate=round(fps)))


def update_trackers(trackers, boxes, frame):
    deep_sort, byte_track = trackers
    candidates = [([x1, y1, x2 - x1, y2 - y1], score, "person")
                  for x1, y1, x2, y2, score, _ in boxes.data.tolist() if x2 > x1 and y2 > y1]
    deep = [(int(track.track_id), track.to_ltrb().tolist())
            for track in deep_sort.update_tracks(candidates, frame=frame) if track.is_confirmed() and track.time_since_update == 0]
    byte = [(int(row[4]), row[:4].tolist()) for row in byte_track.update(boxes.numpy(), frame)]
    return {"deep_sort": deep, "byte_track": byte}


def ch7_mot(root, output):
    import torch
    import trackeval
    from ultralytics import YOLO

    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    name = "MOT17-02-FRCNN"
    data = root / "data/mot"
    gt_file = next((data / "labels").rglob(f"{name}/gt/gt.txt"))
    config = configparser.ConfigParser()
    config.read(gt_file.parent.parent / "seqinfo.ini")
    expected = int(config["Sequence"]["seqLength"])
    fps = int(config["Sequence"]["frameRate"])
    cap = cv2.VideoCapture(str(data / (name + ".mp4")))
    if not cap.isOpened() or int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != expected:
        cap.release()
        raise ValueError(f"Video frame count does not match {name}, expected {expected}")
    width, height = int(config["Sequence"]["imWidth"]), int(config["Sequence"]["imHeight"])
    if abs(cap.get(cv2.CAP_PROP_FPS) - fps) > .05:
        cap.release()
        raise ValueError("MOT video frame rate does not match labels")
    model = YOLO(str(root / "models/yolov8n.pt"), task="detect")
    trackers = make_trackers(fps)
    rows = {"deep_sort": [], "byte_track": []}
    try:
        for index in range(1, expected + 1):
            ok, frame = cap.read()
            if not ok:
                raise ValueError(f"Cannot decode frame {index}")
            if frame.shape[:2] != (height, width):
                frame = cv2.resize(frame, (width, height))
            boxes = model.predict(frame, conf=.10, classes=[0], imgsz=640, device="cuda:0", verbose=False)[0].boxes.cpu()
            for key, tracks in update_trackers(trackers, boxes, frame).items():
                for identifier, (x1, y1, x2, y2) in tracks:
                    rows[key].append(f"{index},{identifier},{x1:.4f},{y1:.4f},{x2-x1:.4f},{y2-y1:.4f},1,-1,-1,-1\n")
    finally:
        cap.release()
    tracker_folder = output / "trackeval-input"
    for key, values in rows.items():
        target = tracker_folder / key / "data"
        target.mkdir(parents=True, exist_ok=True)
        (target / (name + ".txt")).write_text("".join(values), encoding="utf-8")
        # A directly checksummed copy for the experiment archive.
        (output / (key + ".txt")).write_text("".join(values), encoding="utf-8")
    dataset = trackeval.datasets.MotChallenge2DBox({
        "GT_FOLDER": str(gt_file.parents[2]), "TRACKERS_FOLDER": str(tracker_folder),
        "SKIP_SPLIT_FOL": True, "TRACKERS_TO_EVAL": list(rows), "SEQ_INFO": {name: expected},
        "PRINT_CONFIG": False, "BENCHMARK": "MOT17", "SPLIT_TO_EVAL": "train",
    })
    evaluator = trackeval.Evaluator({"PRINT_CONFIG": False, "PRINT_RESULTS": False, "PLOT_CURVES": False,
                                     "OUTPUT_SUMMARY": False, "OUTPUT_DETAILED": False})
    metrics = [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(), trackeval.metrics.Identity()]
    packed, _ = evaluator.evaluate([dataset], metrics)
    results = {}
    for tracker, tracker_result in packed[dataset.get_name()].items():
        pedestrian = tracker_result[name]["pedestrian"]
        results[tracker] = {"hota": float(pedestrian["HOTA"]["HOTA"].mean()), "idf1": float(pedestrian["Identity"]["IDF1"]),
                            "idsw": int(pedestrian["CLEAR"]["IDSW"]), "mota": float(pedestrian["CLEAR"]["MOTA"])}
    return {"dataset": name, "split": "train", "frames": expected, "fps": fps,
            "detector": "YOLOv8n", "detector_confidence": .10, "results": results}
