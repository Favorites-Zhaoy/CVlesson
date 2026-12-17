"""FastAPI TestClient smoke test for every live-lab endpoint. Run from CV/backend: python smoke_test.py

Bodies may be callables that read results stored by earlier checks (for example doc_warp reuses the corners
returned by doc_detect). Class-attendance checks are skipped, not failed, when the local roster was never built.
The output never prints classmates' names or images, only counts and timings.
"""
import base64
import sys
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app import app
from class_attendance import class_ready

PUBLIC = Path(__file__).resolve().parents[1] / "public" / "experiments"
COURSE = Path(__file__).resolve().parents[2]


def data_url(path, width=None):
    image = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if width:
        image = cv2.resize(image, (width, round(image.shape[0] * width / image.shape[1])), interpolation=cv2.INTER_AREA)
    return "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])[1]).decode()


def original_url(path):
    subtype = "png" if path.suffix == ".png" else "jpeg"
    return f"data:image/{subtype};base64," + base64.b64encode(path.read_bytes()).decode()


def occluded_document():
    image = np.full((720, 960, 3), 212, np.uint8)
    corners = np.int32([[174, 90], [768, 130], [811, 624], [121, 601]])
    cv2.fillConvexPoly(image, corners, (235, 235, 235))
    for y in range(185, 570, 34):
        cv2.putText(image, "CV ATLAS  PERSPECTIVE TRANSFORM", (225, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.66, (85, 85, 85), 2, cv2.LINE_AA)
    cv2.rectangle(image, (724, 65), (856, 230), (123, 154, 190), -1)
    url = "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", image)[1]).decode()
    return url, corners / np.array([image.shape[1], image.shape[0]])


def doc_ok(data):
    return (data["auto_detected"] is True and len(data["corners"]) == 4 and data["edge_preview"]
            and data["strategy"] != "默认兜底框" and data["candidates_scored"] > 0 and 0 < data["score"] <= 100)


def note_detect_ok(data):
    lower = np.array([[0.08, 0.01], [0.85, 0.01], [0.92, 0.90], [0.00, 0.90]])
    upper = np.array([[0.18, 0.08], [0.95, 0.09], [1.00, 1.00], [0.08, 1.00]])
    corners = np.asarray(data["corners"])
    return doc_ok(data) and corners.shape == (4, 2) and np.all((corners >= lower) & (corners <= upper))


def note_warp_ok(data):
    expected_shape = (data["height"], data["width"])
    for key in ("warped_raw", "warped_image"):
        encoded = base64.b64decode(data[key].split(",", 1)[1], validate=True)
        image = cv2.imdecode(np.frombuffer(encoded, np.uint8), cv2.IMREAD_UNCHANGED)
        if image is None or image.shape[:2] != expected_shape:
            return False
    homography = np.asarray(data["homography"])
    return (data["enhance"] == "adaptive_bw" and min(expected_shape) > 500
            and homography.shape == (3, 3) and np.isfinite(homography).all()
            and data["illumination_std_after"] < data["illumination_std_before"])


def stitch_ok(data):
    expected = tuple(reversed(data["panorama_size"]))
    for key in ("panorama_image", "panorama_direct"):
        jpeg = base64.b64decode(data[key].split(",", 1)[1], validate=True)
        image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.shape[:2] != expected:
            return False
    return (data["inliers"] >= 20 and data["fov_gain_pct"] > 0 and data["match_image"]
            and np.asarray(data["homography"]).shape == (3, 3))


def match_ok(data):
    png = base64.b64decode(data["match_image"].split(",", 1)[1], validate=True)
    image = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    return (image is not None and image.shape[:2] == (480, 1280)
            and 0 < data["inliers"] <= data["matches"] <= data["kp1"]
            and data["kp2"] >= data["inliers"] and data["time_ms"] > 0
            and data["inlier_ratio_pct"] == round(100 * data["inliers"] / data["matches"], 1))


def match_compare_ok(data):
    sift, xfeat = data["sift"], data["xfeat"]
    return (match_ok(sift) and match_ok(xfeat) and data["device"] in ("cpu", "cuda")
            and data["inlier_gain"] == xfeat["inliers"] - sift["inliers"] > 0
            and data["inlier_ratio_x"] == round(xfeat["inliers"] / max(sift["inliers"], 1), 2)
            and data["speed_ratio_x"] == round(sift["time_ms"] / max(xfeat["time_ms"], 0.1), 2))


def frames(folder, count, step=1):
    return [data_url(path) for path in sorted(folder.glob("f_*.jpg"))[:count * step:step]]


def sot_box_ok(box, width, height):
    if box is None or len(box) != 4 or not np.isfinite(box).all():
        return False
    x, y, w, h = box
    return 0 <= x < width and 0 <= y < height and 0 < w <= width - x + .01 and 0 < h <= height - y + .01


def sot_init_ok(data, session, method):
    return (data["session_id"] == session and data["engine"] in ("ViTTrack", "MIL")
            and data["init_method"] == method and (data["width"], data["height"]) == (480, 360)
            and sot_box_ok(data["box"], 480, 360) and data["total_ms"] >= data["sam_ms"]
            and (len(data["polygon"]) >= 3 and np.all((0 <= np.asarray(data["polygon"]))
                 & (np.asarray(data["polygon"]) <= 1)) and data["sam_ms"] > 0
                 if method == "sam" else data["polygon"] == [] and data["sam_ms"] == 0))


def sot_step_ok(data, initial):
    return (data["session_id"] == initial["session_id"] and data["engine"] == initial["engine"]
            and data["ok"] is True and data["state"] == "tracking" and .25 <= data["score"] <= 1
            and sot_box_ok(data["raw_box"], 480, 360) and sot_box_ok(data["filtered_box"], 480, 360)
            and data["filtered_box"] != initial["box"] and len(data["velocity"]) == 2
            and np.isfinite(data["velocity"]).all() and data["elapsed_ms"] > 0)


def sot_video_ok(data, frame_count):
    rows = data["frames"]
    return (data["tracker"] in ("ViTTrack", "MIL") and data["init_method"] == "box"
            and (data["width"], data["height"], data["fps"]) == (480, 360, 5)
            and data["init_polygon"] == [] and data["sam_ms"] == 0 and data["track_p50_ms"] > 0
            and len(rows) == frame_count and rows[0]["filtered"] == data["init_box"]
            and data["tracked_frames"] == sum(row["state"] == "tracking" for row in rows) > 1
            and all(row["frame"] == i and row["time"] == i / 5 and 0 <= row["score"] <= 1
                    and (row["filtered"] is None if row["state"] == "lost"
                         else sot_box_ok(row["filtered"], 480, 360)) for i, row in enumerate(rows)))


def mobilesam_ok(data, *, expected_shape, cached, cutout=False):
    header, payload = data["result_image"].split(",", 1)
    image = cv2.imdecode(np.frombuffer(base64.b64decode(payload, validate=True), np.uint8), cv2.IMREAD_UNCHANGED)
    return (header == "data:image/png;base64" and image is not None
            and (data["height"], data["width"]) == expected_shape
            and image.shape == (*expected_shape, 4 if cutout else 3)
            and (not cutout or (image[:, :, 3].min() == 0 and image[:, :, 3].max() == 255
                               and np.any((image[:, :, 3] > 0) & (image[:, :, 3] < 255))
                               and not image[image[:, :, 3] == 0, :3].any()))
            and data["encoder_cached"] is cached and (data["encoder_ms"] == 0 if cached else data["encoder_ms"] > 0)
            and 0 < data["decoder_ms"] < 250 and data["total_ms"] >= data["decoder_ms"]
            and 0 <= data["iou_score"] <= 1 and 0 < data["foreground_pct"] < 100)


def garbage_ok(data, model, size, *, multimodal=False, material_hint="none", conf=.25):
    items, queue = data["items"], data["grasp_queue"]
    bins = ("hazardous", "recyclable", "kitchen", "other")
    width, height = size
    if (data["model"] != model or data["multimodal"] is not multimodal or not items
            or data["material_hint"] != material_hint
            or (data["width"], data["height"]) != (width, height) or data["elapsed_ms"] <= 0
            or len(queue) != len(items) or sorted(step["item_index"] for step in queue) != list(range(len(items)))):
        return False
    order = []
    for number, step in enumerate(queue, 1):
        row = items[step["item_index"]]
        x1, y1, x2, y2 = row["box"]
        vision_margin = max(0, row["score"] - row["second_score"])
        score = row["fused_score"] if multimodal else row["score"]
        margin = row["fused_margin"] if multimodal else vision_margin
        decision = "review" if score < .55 or margin < .15 else "auto_sort"
        bin_key = row["fused_bin"] if multimodal else row["vision_bin"]
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height and row["score"] >= conf
                and abs(row["vision_margin"] - vision_margin) < 1e-6
                and row["uncertain"] == (row["score"] < .55 or vision_margin < .15)
                and step["step"] == number and step["bin"] == bin_key and step["decision"] == decision
                and np.allclose(step["center"], [(x1 + x2) / (2 * width), (y1 + y2) / (2 * height)])
                and 25 <= step["gripper_mm"] <= 95 and step["tip"] and step["action"]):
            return False
        if decision == "review":
            action = ("单视觉置信不足，建议开启 CLIP 修缮" if not multimodal
                      else "缺少 4×4 材质传感模块，需硬件复核" if material_hint == "none"
                      else "置信度偏低，人工复核")
            if step["action"] != action:
                return False
        order.append((decision == "review", bins.index(bin_key), -score))
    if order != sorted(order):
        return False
    if multimodal:
        return (data["clip_ms"] > 0
                and all(row["clip_probs"] and set(row["clip_probs"]) == set(bins)
                        and np.isclose(sum(row["clip_probs"].values()), 1)
                        and np.isclose(sum(row["weights"].values()), 1)
                        and row["weights"]["clip"] > 0
                        and (row["weights"]["sensor"] > 0) == (material_hint != "none") for row in items))
    return data["clip_ms"] == 0 and all(row["clip_probs"] is None for row in items)


def main():
    client = TestClient(app)
    state = {}
    lena, rice, voc = PUBLIC / "ch2/2a_lena_orig.png", PUBLIC / "ch4/4a_rice_orig.png", PUBLIC / "ch4/4fg_s0_orig.png"
    group = PUBLIC / "ch6/6_group_probe.jpg"
    traffic, street = PUBLIC / "ch5/sample_dense_traffic.jpg", PUBLIC / "ch5/sample_street_occluded.jpg"
    mixed = original_url(PUBLIC / "ch5/garbage/sample_mixed_bin.jpg")
    crusher = original_url(PUBLIC / "ch5/garbage/sample_crusher_can.jpg")
    sam = original_url(voc)
    sam_shape = cv2.imdecode(np.fromfile(str(voc), np.uint8), cv2.IMREAD_COLOR).shape[:2]
    positive = {"x": .55, "y": .45, "label": 1}
    negative = {"x": .05, "y": .05, "label": 0}
    doc = data_url(PUBLIC / "ch2/doc_sample_skewed.png")
    note_jpeg = (PUBLIC / "ch2/doc_sample_note.jpg").read_bytes()
    note = "data:image/jpeg;base64," + base64.b64encode(note_jpeg).decode()
    occluded, expected_corners = occluded_document()
    lowlight = {
        f"image{i}": "data:image/jpeg;base64," + base64.b64encode(
            (PUBLIC / "ch2" / "match_presets" / f"lowlight_{i}.jpg").read_bytes()).decode()
        for i in (1, 2)
    }
    stitch_checks = []
    for preset in ("boat", "exposure", "building"):
        pair = ["data:image/jpeg;base64," + base64.b64encode(
            (PUBLIC / "ch2" / "stitch_presets" / f"{preset}_{side}.jpg").read_bytes()).decode() for side in ("left", "right")]
        for reverse in (False, True):
            first, second = pair[::-1] if reverse else pair
            stitch_checks.append(("POST", "/api/ch2/stitch", {"image1": first, "image2": second,
                                  "detector": "sift", "blend": "multiband", "case": f"{preset}{' 反序' if reverse else ''}"},
                                  lambda r, improve=preset != "building": stitch_ok(r) and (not improve or r["seam_reduction_pct"] > 0)))
    pose_frames = [data_url(path, 480) for path in sorted((PUBLIC / "ch8/pose_cmp_frames").glob("f_*.jpg"))[:3]]
    pose_session = "smoke-" + uuid.uuid4().hex[:8]
    sot_frames = frames(PUBLIC / "ch7/vtest_frames", 5)
    point_session, box_session = pose_session + "-point", pose_session + "-box"
    sot_box = [.835, .419, .888, .556]
    digit = np.zeros((224, 224, 3), np.uint8)
    cv2.line(digit, (112, 40), (112, 190), (255, 255, 255), 18)
    digit_url = "data:image/png;base64," + base64.b64encode(cv2.imencode(".png", digit)[1]).decode()
    has_class = class_ready()

    def keep(key, check):
        def run(data):
            state[key] = data
            return check(data)
        return run

    def busiest_photo():
        photos = state["class_summary"]["photos"]
        return max(photos, key=lambda photo: photo["faces"])["index"]

    def mixed_clip_ok(data):
        if not garbage_ok(data, "yolo44", (960, 504), multimodal=True):
            return False
        pure = state["garbage_pure"]["items"]
        items = data["items"]
        return (len(items) == len(pure) and all(
            row["label"] == original["label"] and np.allclose(row["box"], original["box"])
            and np.isclose(row["score"], original["score"]) for row, original in zip(items, pure))
            and any(items[step["item_index"]]["rescued"] and step["bin"] == "hazardous"
                    and step["action"] == "CLIP 修缮后自动投放" for step in data["grasp_queue"])
            and any(step["decision"] == "review" for step in data["grasp_queue"]))

    checks = [
        ("GET", "/api/health", None, lambda r: r["capabilities"]["ch7_track"] is True
         and r["capabilities"]["ch7_sot"] is True and r["engines"]["ch7_sot"] in ("vittrack", "mil")
         and r["capabilities"]["ch8_pose"] is True and r["capabilities"]["ch2_xfeat"] is True
         and r["capabilities"]["ch4_mobilesam"] is True
         and r["capabilities"]["ch5_garbage6"] is True and "智净云联 YOLOv8 44 类垃圾检测 + CLIP 多模态修缮" in r["models"]
         and r["capabilities"]["ch5_garbage44"] is True and r["capabilities"]["ch5_garbage4"] is True),
        ("POST", "/api/ch2/process", {"image": data_url(lena), "op": "canny", "param": 100}, lambda r: r["result_image"]),
        ("POST", "/api/ch2/match", {"image1": data_url(PUBLIC / "ch2/2e_in1.png", 480), "image2": data_url(PUBLIC / "ch2/2e_in2.png", 480),
                                    "method": "orb"}, lambda r: r["inliers"] >= 0),
        ("POST", "/api/ch2/match", {**lowlight, "method": "xfeat"}, match_ok),
        ("POST", "/api/ch2/match_compare", lowlight, match_compare_ok),
        ("POST", "/api/ch2/doc_detect", {"image": doc, "case": "倾斜讲义"}, keep("doc", doc_ok)),
        ("POST", "/api/ch2/doc_detect", {"image": occluded, "case": "浅灰桌面 · 遮挡"},
         lambda r: doc_ok(r) and np.max(np.linalg.norm(np.asarray(r["corners"]) - expected_corners, axis=1)) < 0.04),
        ("POST", "/api/ch2/doc_warp", lambda: {"image": doc, "corners": state["doc"]["corners"], "enhance": "adaptive_bw"},
         lambda r: r["warped_image"] and r["illumination_std_after"] < r["illumination_std_before"]),
        ("POST", "/api/ch2/doc_detect", {"image": note, "case": "实拍手写笔记"}, keep("note", note_detect_ok)),
        ("POST", "/api/ch2/doc_warp", lambda: {"image": note, "corners": state.get("note", {}).get("corners", []),
                                             "enhance": "adaptive_bw", "case": "实拍手写笔记"}, note_warp_ok),
        ("POST", "/api/ch2/stitch", {"image1": data_url(PUBLIC / "ch2/2e_in1.png"), "image2": data_url(PUBLIC / "ch2/2e_in2.png"),
                                     "detector": "sift", "blend": "multiband", "case": "课程图对"},
         lambda r: stitch_ok(r) and r["seam_reduction_pct"] > 0),
        ("POST", "/api/ch2/stitch", {"image1": data_url(PUBLIC / "ch2/stitch_presets/boat_left.jpg"),
                                     "image2": data_url(PUBLIC / "ch2/stitch_presets/boat_right.jpg"),
                                     "detector": "xfeat", "blend": "multiband", "case": "boat · XFeat"},
         lambda r: stitch_ok(r) and r["detector"] == "xfeat" and r["seam_reduction_pct"] > 0),
        *stitch_checks,
        ("POST", "/api/ch3/mnist", {"image": digit_url}, lambda r: r["lenet5"]["pred"] in range(10)),
        ("POST", "/api/ch3/classify", {"image": data_url(PUBLIC / "ch3/3e_cifar_0_orig.png")}, lambda r: len(r["top5"]) == 5),
        ("POST", "/api/ch3/clip_zero_shot", {"image": original_url(traffic), "labels": ["a busy intersection", "狗", "a photo of a bird"]},
         lambda r: r["scores"][0]["label"] == "a busy intersection" and abs(sum(s["prob_pct"] for s in r["scores"]) - 100) < 0.5),
        ("POST", "/api/ch4/segment", {"image": data_url(rice), "method": "otsu"}, lambda r: r["info"]["threshold"] > 0),
        ("POST", "/api/ch4/segment", {"image": data_url(voc), "method": "kmeans", "param": 5}, lambda r: r["info"]["clusters"] == 5),
        ("POST", "/api/ch4/segment", {"image": data_url(rice), "method": "canny", "param": 6}, lambda r: r["result_image"]),
        ("POST", "/api/ch4/segment", {"image": data_url(rice), "method": "adaptive", "param": 7}, lambda r: r["result_image"]),
        ("POST", "/api/ch4/segment", {"image": data_url(voc), "method": "deeplabv3"}, lambda r: r["info"]["detected_classes"]),
        ("POST", "/api/ch4/mobilesam", {"image": sam, "points": [positive], "view": "overlay"},
         lambda r: mobilesam_ok(r, expected_shape=sam_shape, cached=False)),
        ("POST", "/api/ch4/mobilesam", {"image": sam, "points": [positive, negative], "view": "cutout"},
         lambda r: mobilesam_ok(r, expected_shape=sam_shape, cached=True, cutout=True)),
        ("POST", "/api/ch4/mobilesam", {"image": sam, "box": [.18, .13, .85, .92], "view": "blur"},
         lambda r: mobilesam_ok(r, expected_shape=sam_shape, cached=True)),
        ("POST", "/api/ch4/mobilesam", {"image": sam, "points": [positive], "view": "bg_blue", "feather": 4},
         lambda r: mobilesam_ok(r, expected_shape=sam_shape, cached=True)),
        ("POST", "/api/ch4/mobilesam", {"image": sam, "points": [positive], "view": "color_pop"},
         lambda r: mobilesam_ok(r, expected_shape=sam_shape, cached=True)),
        ("POST", "/api/ch4/mobilesam", {"image": sam, "points": [positive], "view": "inpaint"},
         lambda r: mobilesam_ok(r, expected_shape=sam_shape, cached=True)),
        ("POST", "/api/ch5/detect", {"image": original_url(traffic), "mode": "full", "nms_iou": .45}, lambda r: r["class_counts"].get("car", 0) >= 1),
        ("POST", "/api/ch5/detect", {"image": original_url(traffic), "mode": "tiles", "nms_iou": .45},
         lambda r: r["tiles"] > 1 and r["new_count"] > 0 and all("new_from_tiles" in b for b in r["boxes"])),
        ("POST", "/api/ch5/detect", {"image": data_url(traffic, 480), "threshold": .25, "nms_iou": .45},
         lambda r: r["width"] == 480 and r["elapsed_ms"] > 0),  # the webcam loop sends 480 px frames
        ("POST", "/api/ch5/detect", {"image": original_url(group), "model": "viola_jones"}, lambda r: r["class_counts"].get("face", 0) > 0),
        ("POST", "/api/ch5/detect", {"image": original_url(street), "threshold": .25, "nms_iou": .45},
         lambda r: r["class_counts"].get("person", 0) > 0),
        ("POST", "/api/ch5/detect", {"image": original_url(street), "model": "faster_rcnn", "threshold": .25, "nms_iou": .45},
         lambda r: r["class_counts"].get("person", 0) >= 1),
        ("POST", "/api/ch5/garbage_detect", {"image": mixed, "model": "yolo44", "multimodal": False, "case": "满盘混投 · 纯视觉"},
         keep("garbage_pure", lambda r: garbage_ok(r, "yolo44", (960, 504))
              and any(step["decision"] == "review" for step in r["grasp_queue"]))),
        ("POST", "/api/ch5/garbage_detect", {"image": mixed, "case": "满盘混投 · 默认 CLIP"}, mixed_clip_ok),
        # The reflection leaves the best YOLO candidate below the default Conf of .25.
        ("POST", "/api/ch5/garbage_detect", {"image": crusher, "conf": .15, "material_hint": "metal", "case": "压缩仓 · 金属感应"},
         lambda r: garbage_ok(r, "yolo44", (928, 454), multimodal=True, material_hint="metal", conf=.15)
         and len(r["items"]) == 1 and r["items"][0]["clip_top_bin"] == "recyclable"
         and r["items"][0]["rescued"] and r["grasp_queue"][0]["bin"] == "recyclable"
         and r["grasp_queue"][0]["decision"] == "auto_sort"),
        ("POST", "/api/ch6/embeddings", {"image": data_url(group)},
         lambda r: len(r["faces"]) == 3 and all(len(f["landmarks"]) == 5 and f["aligned_crop"] for f in r["faces"])),
        ("GET", "/api/ch6/class/summary", "class",
         keep("class_summary", lambda r: r["members"] and r["cluster_stats"]["loo_top1_pct"] is not None
              and all(len(m["avatar_b64s"]) >= 1 for m in r["members"]))),
        ("GET", lambda: f"/api/ch6/class/sample_photo/{busiest_photo()}", "class", keep("class_photo", lambda r: r["image"] and r["faces"] > 0)),
        ("POST", "/api/ch6/class/rollcall", lambda: {"image": state["class_photo"]["image"], "threshold": 0.363},
         lambda r: r["present_members"] and len(r["present_members"]) == len({m["id"] for m in r["present_members"]})
         and len(r["present_members"]) + len(r["absent_members"]) == r["roster_size"] and r["annotated_image"]),
        ("POST", "/api/ch7/track_frames", {"frames": frames(PUBLIC / "ch7/vtest_frames", 15), "fps": 5},
         lambda r: len(r["frames"]) == 15 and any(f["byte_track"] for f in r["frames"]) and any(f["deep_sort"] for f in r["frames"])),
        ("POST", "/api/ch7/sot_init", {"image": sot_frames[0], "session_id": point_session,
                                      "point": [.8622, .4891], "use_sam": True},
         keep("sot_point", lambda r: sot_init_ok(r, point_session, "sam"))),
        ("POST", "/api/ch7/sot_init", {"image": sot_frames[0], "session_id": box_session,
                                      "box": sot_box, "use_sam": True},
         keep("sot_box", lambda r: sot_init_ok(r, box_session, "box") and r["box"] == [401, 151, 25, 49])),
        ("POST", "/api/ch7/sot_step", {"image": sot_frames[1], "session_id": point_session},
         lambda r: sot_step_ok(r, state["sot_point"])),
        ("POST", "/api/ch7/sot_step", {"image": sot_frames[1], "session_id": box_session},
         lambda r: sot_step_ok(r, state["sot_box"])),
        ("POST", "/api/ch7/sot_video", {"frames": sot_frames, "box": sot_box, "fps": 5},
         lambda r: sot_video_ok(r, len(sot_frames))),
        ("POST", "/api/ch8/pose_frames", {"frames": frames(PUBLIC / "ch8/pose_cmp_frames", 10), "fps": 5},
         lambda r: len(r["frames"]) == 10 and any(any(p is not None for p in f["raw"]) for f in r["frames"])),
    ] + [
        ("POST", "/api/ch8/pose_frame", {"image": frame, "session_id": pose_session, "reset": index == 0},
         lambda r, index=index: r["detected"] and len(r["filtered"]) == 17 and r["frame"] == index + 1
         and (index < 2 or r["torso_angle_deg"] is not None))
        for index, frame in enumerate(pose_frames)
    ]
    failures = skipped = 0
    print(f"{'接口':<40}{'状态':>5}{'耗时':>9}  校验  摘要")
    for method, path, body, check in checks:
        needs_class = body == "class" or "/ch6/class/" in (path if isinstance(path, str) else "/api/ch6/class/")
        if needs_class and not has_class:
            skipped += 1
            print(f"{(path if isinstance(path, str) else '/api/ch6/class/sample_photo'):<40}{'—':>5}{'—':>9}  ⊘   跳过：本机未建班级出勤库")
            continue
        path = path() if callable(path) else path
        body = body() if callable(body) else (None if body == "class" else body)
        case = body.pop("case", "") if body else ""
        started = time.perf_counter()
        response = client.get(path) if method == "GET" else client.post(path, json=body)
        elapsed = (time.perf_counter() - started) * 1000
        try:
            data = response.json()
            ok = response.status_code == 200 and bool(check(data))
        except Exception as error:  # report the failing check and keep going
            data, ok = {"error": repr(error)}, False
        failures += not ok
        label = path + (f" [{case or body.get('method') or body.get('model') or body.get('mode') or body.get('enhance') or body.get('detector') or ''}]" if body else "")
        if path == "/api/ch5/detect" and body:
            label = f"{path} [{body.get('model', 'yolov8n')}/{body.get('mode', 'full')}]"
        if path == "/api/ch4/mobilesam":
            label = f"{path} [{body['view']}{'/框' if 'box' in body else ''}]"
        if path == "/api/ch8/pose_frame":
            label = f"{path} [帧 {data.get('frame', '?')}]"
        summary = {
            "/api/health": lambda d: f"ch3_clip={d['capabilities'].get('ch3_clip_cached')} ch6_class={d['capabilities'].get('ch6_class')}"
                                     f" engine={d.get('engines', {}).get('ch7_track')}",
            "/api/ch2/match_compare": lambda d: f"{d['device']} · SIFT {d['sift']['inliers']} 内点 / {d['sift']['time_ms']} ms"
                                                f" · XFeat {d['xfeat']['inliers']} 内点 / {d['xfeat']['time_ms']} ms",
            "/api/ch2/doc_detect": lambda d: f"{d['strategy']}，评估 {d['candidates_scored']} 个，置信分 {d['score']}，检测 {d['time_ms']} ms"
                                               + (f"，角点 {d['corners']}" if case == "实拍手写笔记" else ""),
            "/api/ch2/doc_warp": lambda d: f"{d['width']}×{d['height']} 光照不均 {d['illumination_std_before']}→{d['illumination_std_after']}",
            "/api/ch2/stitch": lambda d: f"视野 {d['fov_gain_pct']:+.1f}% 内点 {d['inliers']}/{d['matches']}（{d['inlier_ratio_pct']}%）"
                                         f" 接缝梯度 {d['seam_gradient_direct']}→{d['seam_gradient_blend']}（{-d['seam_reduction_pct']:+.1f}%）",
            "/api/ch3/clip_zero_shot": lambda d: " ".join(f"{s['label']}:{s['prob_pct']}%" for s in d["scores"][:3]) + f" · {d['weights_source']}",
            "/api/ch5/detect": lambda d: f"{d.get('detector')} counts={d.get('class_counts')} new={d.get('new_count', '-')}",
            "/api/ch5/garbage_detect": lambda d: f"检出 {len(d['items'])}，自动 {sum(s['decision'] == 'auto_sort' for s in d['grasp_queue'])}，"
                                                f"补盲救回 {sum(row['rescued'] for row in d['items'])}，CLIP {d['clip_ms']} ms",
            "/api/ch4/mobilesam": lambda d: f"cached={d['encoder_cached']} Encoder {d['encoder_ms']} ms · Decoder {d['decoder_ms']} ms",
            "/api/ch6/embeddings": lambda d: f"faces={len(d['faces'])} landmarks={len(d['faces'][0]['landmarks']) if d['faces'] else 0}",
            "/api/ch6/class/summary": lambda d: f"成员 {len(d['members'])} 照片 {len(d['photos'])} 留一 Top-1 {d['cluster_stats']['loo_top1_pct']}%",
            "sample": lambda d: f"检测到 {d['faces']} 张人脸",
            "/api/ch6/class/rollcall": lambda d: f"人脸 {d['faces_detected']} 实到 {len(d['present_members'])} 未知 {len(d['unknown_faces'])}"
                                                 f" 出勤率 {d['attendance_rate_pct']}%",
            "/api/ch7/track_frames": lambda d: f"{d.get('engine')} ids(bt)={len({t['id'] for f in d['frames'] for t in f['byte_track']})}"
                                                 f" ids(sort)={len({t['id'] for f in d['frames'] for t in f['deep_sort']})}",
            "/api/ch8/pose_frames": lambda d: f"{d.get('model')} frames={len(d['frames'])}",
            "/api/ch7/sot_init": lambda d: f"{d['engine']} {d['init_method']} polygon={len(d['polygon'])}",
            "/api/ch7/sot_step": lambda d: f"{d['engine']} {d['state']} score={d['score']}",
            "/api/ch7/sot_video": lambda d: f"{d['tracker']} tracked={d['tracked_frames']}/{len(d['frames'])}",
            "/api/ch8/pose_frame": lambda d: f"persons={d['persons']} torso={d['torso_angle_deg']}° 推理 {d['elapsed_ms']} ms",
        }.get(path.split("/sample_photo")[0] if "/sample_photo" not in path else "sample",
              lambda d: str({k: v for k, v in d.items() if k in ("time_ms", "info", "inliers", "lenet5", "faces", "label")})[:90])
        try:
            text = summary(data) if response.status_code == 200 else str(data)[:120]
        except Exception:
            text = str(data)[:120]
        print(f"{label:<40}{response.status_code:>5}{elapsed:>9.0f}ms  {'✓' if ok else '✗'}   {text}")
    ran = len(checks) - skipped
    print(f"\n{ran - failures}/{ran} 项通过" + (f"，{skipped} 项因未建班级库跳过" if skipped else ""))
    return failures


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
