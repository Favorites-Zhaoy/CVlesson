"""Reproduce selected classroom exercises with locally supplied course files."""
import argparse
import hashlib
import json
import os
import random
import sys
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np


def image(path):
    value = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if value is None:
        raise ValueError(f"Could not read {path.name}")
    return value


def write_image(path, value):
    ok, buffer = cv2.imencode(path.suffix, value)
    if not ok:
        raise ValueError(f"Could not encode {path.name}")
    buffer.tofile(path)


def fingerprint(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def yolo_v1(course, output):
    import torch
    from PIL import ImageDraw
    from torchvision.transforms import ToTensor

    archive = course / "11.12/05-YOLOv1.zip"
    source = output / "course-code"
    source.mkdir(exist_ok=True)
    names = ("config.py", "dataset.py", "generate.py", "loss.py", "model.py", "utils.py")
    with zipfile.ZipFile(archive) as zipped:
        for name in names:
            (source / name).write_bytes(zipped.read("05-YOLOv1/" + name))
    sys.path.insert(0, str(source))
    import config
    from dataset import Dataset
    from generate import generate_image
    from loss import YoloLoss
    from model import Yolo

    torch.set_num_threads(4)
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)
    config.device = "cpu"
    pictures = output / "dataset/shape/images"
    labels = output / "dataset/shape/labels"
    pictures.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    entries = ["image,label"]
    for index in range(8):
        sample, boxes = generate_image()
        sample.convert("RGB").save(pictures / f"{index}.png")
        (labels / f"{index}.txt").write_text("".join(" ".join(map(str, box)) + "\n" for box in boxes), encoding="utf-8")
        entries.append(f"{index}.png,{index}.txt")
        if index == 0:
            marked = sample.convert("RGB")
            draw = ImageDraw.Draw(marked)
            for _, x, y, width, height in boxes:
                draw.rectangle(((x - width / 2) * marked.width, (y - height / 2) * marked.height,
                                (x + width / 2) * marked.width, (y + height / 2) * marked.height), outline="#FF4D00", width=3)
            marked.save(output / "yolov1-labelled.png")
    (pictures.parent / "test.csv").write_text("\n".join(entries) + "\n", encoding="utf-8")
    current = Path.cwd()
    try:
        os.chdir(output)
        test = Dataset("shape", "test.csv", transform=lambda value, boxes: (ToTensor()(value), boxes))
        value, target = test[0]
        model = Yolo().eval()
        with torch.inference_mode():
            prediction = model(value[None])
            loss = YoloLoss()(prediction, target[None])[0]
    finally:
        os.chdir(current)
    return {"source": "Course YOLOv1 geometry generator and mini_dense model", "input_shape": list(value.shape),
            "output_shape": list(prediction.shape), "seed": 42, "initialized_loss": float(loss), "archive_sha256": fingerprint(archive)}


def classical_detection(course, output):
    from matplotlib.cbook import get_sample_data
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.svm import LinearSVC

    folder = course / "1126/work/ex1/练习1/vehicle-detection"
    hog = cv2.HOGDescriptor((64, 64), (16, 16), (8, 8), (8, 8), 9)
    rng = np.random.default_rng(42)

    def feature(frame):
        gray = cv2.cvtColor(cv2.resize(frame, (64, 64)), cv2.COLOR_BGR2GRAY)
        return hog.compute(gray).ravel()

    train, test, train_y, test_y = [], [], [], []
    sources = {}
    for label, filename in ((1, "vehicles.zip"), (0, "non-vehicles.zip")):
        sources[filename] = fingerprint(folder / filename)
        with zipfile.ZipFile(folder / filename) as zipped:
            groups = {}
            for name in sorted(zipped.namelist()):
                if name.lower().endswith((".png", ".jpg")) and not name.startswith("__MACOSX/"):
                    groups.setdefault(str(Path(name).parent), []).append(name)
            if len(groups) < 2:
                raise ValueError("At least two source folders per class are required")
            held_out = max(groups, key=lambda group: len(groups[group]))
            train_pool = [item for key, values in groups.items() if key != held_out for item in values]
            for pool, count, features, outputs in ((train_pool, 750, train, train_y), (groups[held_out], 250, test, test_y)):
                for name in rng.choice(pool, min(len(pool), count), replace=False).tolist():
                    patch = cv2.imdecode(np.frombuffer(zipped.read(name), np.uint8), cv2.IMREAD_COLOR)
                    features.append(feature(patch))
                    outputs.append(label)
            sources[filename + "_held_out"] = held_out
    clf = LinearSVC(random_state=42).fit(train, train_y)
    predicted = clf.predict(test)
    car_source = next((folder / "test_images").glob("*.jpg"), None)
    windows = count = 0
    if car_source:
        frame = image(car_source)
        height, width = frame.shape[:2]
        heatmap = np.zeros((height, width), np.uint16)
        for size in (64, 96, 128):
            stride = size // 2
            coordinates = [(x, y) for y in range(height // 2, height - size + 1, stride)
                           for x in range(0, width - size + 1, stride)]
            if not coordinates:
                continue
            scores = clf.decision_function([feature(frame[y:y + size, x:x + size]) for x, y in coordinates])
            windows += len(coordinates)
            for (x, y), score in zip(coordinates, scores):
                if score > 0:
                    heatmap[y:y + size, x:x + size] += 1
        count = cv2.connectedComponents((heatmap >= 2).astype(np.uint8))[0] - 1
        write_image(output / "vehicle-heatmap.png", (heatmap * (255 / max(1, heatmap.max()))).astype(np.uint8))
    face = image(Path(get_sample_data("grace_hopper.jpg", asfileobj=False)))
    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    haar = []
    for scale in (1.05, 1.1, 1.25):
        for neighbors in (3, 5, 8):
            started = time.perf_counter()
            boxes = cascade.detectMultiScale(gray, scale, neighbors)
            haar.append({"scale_factor": scale, "min_neighbors": neighbors, "boxes": len(boxes),
                         "elapsed_ms": round((time.perf_counter() - started) * 1000, 3)})
    return {"hog": {"training_patches": len(train), "held_out_patches": len(test), "seed": 42,
                    "balanced_accuracy": float(balanced_accuracy_score(test_y, predicted)),
                    "slide_windows": windows, "merged_regions": count, "inputs": sources},
            "viola_jones": {"source": "Matplotlib Grace Hopper sample", "parameters": haar}}


def face_examples(course, _output):
    import tensorflow as tf
    import torch

    root = course / "1126/work"
    retina_path = root / "ex4/Retinaface/Pytorch_Retinaface"
    net_path = retina_path / "weights/mobilenet0.25_Final.pth"
    graph_path = root / "ex3/facenet/upstream/models/20180402-114759/20180402-114759.pb"
    source = root / "ex3/facenet/upstream/detection_input/group/group.jpg"
    sys.path.insert(0, str(retina_path))
    from data import cfg_mnet
    from layers.functions.prior_box import PriorBox
    from models.retinaface import RetinaFace
    from utils.box_utils import decode, decode_landm
    from utils.nms.py_cpu_nms import py_cpu_nms

    torch.set_num_threads(4)
    frame = image(source)
    h, w = frame.shape[:2]
    scale = min(1., 1280 / max(h, w))
    frame = cv2.resize(frame, (round(w * scale), round(h * scale)))
    h, w = frame.shape[:2]
    model = RetinaFace(cfg={**cfg_mnet, "pretrain": False}, phase="test")
    weights = torch.load(net_path, map_location="cpu", weights_only=True)
    model.load_state_dict({key.removeprefix("module."): val for key, val in weights.get("state_dict", weights).items()})
    with torch.inference_mode():
        model.eval()
        prepared = frame.astype(np.float32) - np.array([104, 117, 123], np.float32)
        loc, conf, land = model(torch.from_numpy(prepared).permute(2, 0, 1)[None])
        priors = PriorBox(cfg_mnet, image_size=(h, w)).forward()
        boxes = decode(loc[0], priors, cfg_mnet["variance"]).numpy() * np.array([w, h, w, h])
        landmarks = decode_landm(land[0], priors, cfg_mnet["variance"]).numpy() * np.array([w, h] * 5)
        scores = conf[0, :, 1].numpy()
    graph = tf.Graph()
    with graph.as_default():
        proto = tf.compat.v1.GraphDef()
        proto.ParseFromString(graph_path.read_bytes())
        tf.import_graph_def(proto, name="")
    selected = np.flatnonzero(scores >= .80)
    order = selected[np.argsort(-scores[selected])]
    determinant = np.column_stack([boxes[order], scores[order]]).astype(np.float32)
    kept = order[py_cpu_nms(determinant, .4)]
    if not len(kept):
        raise ValueError("RetinaFace did not find a face")
    chips = []
    reference = np.array([[54.7, 73.9], [105.1, 73.5], [80.0, 102.5], [59.1, 131.2], [101.7, 131.0]], np.float32)
    for index in kept:
        matrix, _ = cv2.estimateAffinePartial2D(landmarks[index].reshape(5, 2).astype(np.float32), reference)
        if matrix is None:
            continue
        crop = cv2.cvtColor(cv2.warpAffine(frame, matrix, (160, 160)), cv2.COLOR_BGR2RGB).astype(np.float32)
        chips.append((crop - crop.mean()) / max(crop.std(), 1 / np.sqrt(crop.size)))
    if not chips:
        raise ValueError("No valid FaceNet crops")
    conf = tf.compat.v1.ConfigProto(intra_op_parallelism_threads=4, inter_op_parallelism_threads=2)
    with tf.compat.v1.Session(graph=graph, config=conf) as session:
        embeddings = session.run(graph.get_tensor_by_name("embeddings:0"), {
            graph.get_tensor_by_name("input:0"): np.stack(chips), graph.get_tensor_by_name("phase_train:0"): False,
        })
    normalized = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    # Release only aggregate values for the class photo. Embeddings and names stay private.
    similarity = (normalized @ normalized.T)[np.triu_indices(len(normalized), 1)]
    return {"detected_faces": len(kept), "embedded_faces": len(chips), "embedding_length": embeddings.shape[1],
            "pair_count": len(similarity), "pair_similarity_min": float(similarity.min()) if len(similarity) else None,
            "pair_similarity_max": float(similarity.max()) if len(similarity) else None,
            "retinaface_sha256": fingerprint(net_path), "facenet_sha256": fingerprint(graph_path)}


def yolo_v3(model_dir, source, output):
    cfg = model_dir / "yolov3.cfg"
    weights = model_dir / "yolov3.weights"
    network = cv2.dnn.readNetFromDarknet(str(cfg), str(weights))
    frame = image(source)
    h, w = frame.shape[:2]
    names = (model_dir / "coco.names").read_text().splitlines()
    network.setInput(cv2.dnn.blobFromImage(frame, 1 / 255, (416, 416), swapRB=True))
    results = network.forward(network.getUnconnectedOutLayersNames())
    boxes, labels, confidence = [], [], []
    for scale in results:
        for row in scale:
            category = int(row[5:].argmax())
            score = float(row[5 + category])
            if score < .25:
                continue
            x, y, width, height = row[:4] * np.array([w, h, w, h])
            boxes.append([int(x - width / 2), int(y - height / 2), int(width), int(height)])
            labels.append(category)
            confidence.append(score)
    chosen = cv2.dnn.NMSBoxesBatched(boxes, confidence, labels, .25, .45) if boxes else []
    kept = []
    for index in np.asarray(chosen, int).ravel():
        x, y, width, height = boxes[index]
        cv2.rectangle(frame, (x, y), (x + width, y + height), (0, 77, 255), 3)
        cv2.putText(frame, names[labels[index]], (x, max(16, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 77, 255), 2)
        kept.append({"label": names[labels[index]], "score": confidence[index]})
    write_image(output / "yolov3-detected.jpg", frame)
    return {"model": "Darknet YOLOv3", "input": [416, 416],
            "scales": [round(np.sqrt(len(scale) / 3)) for scale in results], "detections": kept,
            "weights_sha256": fingerprint(weights), "config_sha256": fingerprint(cfg)}


def course_tracking(course, output):
    import torch
    from deep_sort_realtime.deepsort_tracker import DeepSort

    sys.path.insert(0, str(course / "support"))
    from engine import person_boxes

    device = "cuda" if torch.cuda.is_available() else "cpu"
    input_video = course / "04_optical_flow/images/vtest.mp4"
    video = cv2.VideoCapture(str(input_video))
    fps = video.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        video.release()
        raise ValueError("Course vtest video unavailable")
    tracker = DeepSort(max_age=20, n_init=2, half=False, embedder_gpu=device == "cuda")
    report = []
    try:
        for index in range(100):
            ok, frame = video.read()
            if not ok:
                break
            detections = [([x1, y1, x2 - x1, y2 - y1], conf, "person")
                          for x1, y1, x2, y2, conf, _ in person_boxes(frame, device, 40)
                          if x2 > x1 and y2 > y1]
            rows = [{"id": int(track.track_id), "box": track.to_ltrb().tolist()}
                    for track in tracker.update_tracks(detections, frame=frame)
                    if track.is_confirmed() and track.time_since_update == 0]
            report.append({"time": index / fps, "tracked": rows})
    finally:
        video.release()
    (output / "tracks.json").write_text(json.dumps(report, allow_nan=False), encoding="utf-8")
    return {"model": "Course YOLOv5s + Deep SORT", "source": "Course vtest", "frames": len(report),
            "fps": fps, "device": device, "unique_ids": len({row["id"] for frame in report for row in frame["tracked"]}),
            "video_sha256": fingerprint(input_video)}

def main():
    options = {"ch5_yolov1": yolo_v1, "ch5_classical": classical_detection, "ch6_course_models": face_examples,
               "ch7_yolov5_deepsort": course_tracking}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=(*options, "ch5_yolov3"))
    parser.add_argument("--course", type=Path)
    parser.add_argument("--darknet-models", type=Path)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(4)
    if args.task == "ch5_yolov3":
        if args.darknet_models is None or args.image is None:
            parser.error("ch5_yolov3 requires --darknet-models and --image")
        result = yolo_v3(args.darknet_models.resolve(), args.image.resolve(), output)
    else:
        if args.course is None:
            parser.error(f"{args.task} requires --course")
        result = options[args.task](args.course.resolve(), output)
    (output / "metrics.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
