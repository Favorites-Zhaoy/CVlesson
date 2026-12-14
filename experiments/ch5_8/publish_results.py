"""Export the selected demos from a locally verified batch. Raw media and private logs stay in the batch."""
import argparse
import hashlib
import json
from pathlib import Path
from shutil import copyfile


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")


def export(batch, public, joint_source, benchmark_batch=None):
    import cv2

    queue = json.loads((batch / "queue.json").read_text(encoding="utf-8"))

    benchmark = (json.loads((benchmark_batch / "queue.json").read_text(encoding="utf-8"))
                 if benchmark_batch is not None else None)

    def checked(task, name="metrics.json", *, formal=False):
        source, manifest = (benchmark_batch, benchmark) if formal else (batch, queue)
        record = manifest["jobs"][task]
        relative = f"results/{task}/{name}"
        file = source / relative
        if record["status"] != "completed":
            raise ValueError(f"{task} does not have a completed result")
        with file.open("rb") as data:
            digest = hashlib.file_digest(data, "sha256").hexdigest()
        if digest != record["outputs"][relative]["sha256"]:
            raise ValueError(f"Incorrect checksum for {relative}")
        return file

    def read(task, name="metrics.json", *, formal=False):
        return json.loads(checked(task, name, formal=formal).read_text(encoding="utf-8"))

    def result(task):
        job = benchmark and benchmark["jobs"].get(task)
        return read(task, formal=True) if job and job["status"] == "completed" else None

    def classroom_result(task):
        if benchmark_batch is None:
            return None
        folder = benchmark_batch / "course-results" / task
        source = folder / "metrics.json"
        return json.loads(source.read_text(encoding="utf-8")) if source.is_file() else None

    output = {chapter: public / chapter for chapter in ("ch5", "ch6", "ch7", "ch8")}
    for folder in output.values():
        folder.mkdir(parents=True, exist_ok=True)

    classroom = {key: classroom_result("ch5_" + key) for key in ("yolov1", "yolov3", "classical")}
    for task, filename in (("yolov1", "yolov1-labelled.png"), ("yolov3", "yolov3-detected.jpg")):
        if classroom[task]:
            copyfile(benchmark_batch / "course-results" / ("ch5_" + task) / filename, output["ch5"] / filename)
            classroom[task]["image"] = filename
    write(output["ch5"] / "metrics.json", {**read("ch5_tiles"), "coco": result("ch5_coco"), "twostage": result("ch5_twostage"),
                                            "classroom": classroom})
    copyfile(checked("ch5_tiles", "scene.jpg"), output["ch5"] / "scene.jpg")
    write(output["ch6"] / "metrics.json", {**read("ch6_face"), "lfw": result("ch6_lfw"), "classroom": classroom_result("ch6_course_models")})

    flow = read("ch7_flow")
    flow["images"] = [f"flow-{index}.png" for index in (25, 50, 75)]
    for filename in flow["images"]:
        copyfile(checked("ch7_flow", filename), output["ch7"] / filename)
    write(output["ch7"] / "metrics.json", {"flow": flow, "kalman": read("ch7_kalman"), "tracking": read("ch7_track"),
                                            "mot": result("ch7_mot"), "classroom": classroom_result("ch7_yolov5_deepsort")})
    video = read("ch7_track", "tracks.json")
    for frame in video["frames"]:
        frame.pop("detections")
        for tracker in ("byte_track", "deep_sort"):
            for row in frame[tracker]:
                row["box"] = [round(coordinate, 2) for coordinate in row["box"]]
    write(output["ch7"] / "tracks.json", video)

    openpose = result("ch8_openpose")
    if openpose:
        alpha = read("ch8_alphapose", "poses.json")
        bottom_up = read("ch8_openpose", "poses.json", formal=True)
        if (alpha["width"], alpha["height"], alpha["fps"], len(alpha["frames"])) != (
                bottom_up["width"], bottom_up["height"], bottom_up["fps"], len(bottom_up["frames"])):
            raise ValueError("Pose outputs must use identical sampled frames")
        comparison = {key: alpha[key] for key in ("width", "height", "fps")}
        comparison["frames"] = [
            {"alpha": [[None if score < .25 else [round(x, 2), round(y, 2)] for x, y, score in person["keypoints"]]
                       for person in top["people"]],
             "openpose": [[point[:2] if point is not None else None for point in person["coco17"]] for person in bottom["people"]]}
            for top, bottom in zip(alpha["frames"], bottom_up["frames"])
        ]
        write(output["ch8"] / "pose-comparison.json", comparison)
    write(output["ch8"] / "metrics.json", {"i3d": read("ch8_i3d"), "joints": read("ch8_joint_kalman"),
          "alphapose": read("ch8_alphapose"), "openpose": openpose})
    joints = read("ch8_joint_kalman", "joints.json")
    for frame in joints:
        for key in ("raw", "filtered"):
            frame[key] = [None if point is None else [round(value, 2) for value in point] for point in frame[key]]
    video = cv2.VideoCapture(str(joint_source))
    try:
        width, height = int(video.get(cv2.CAP_PROP_FRAME_WIDTH)), int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps, frame_count = video.get(cv2.CAP_PROP_FPS), int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        if not video.isOpened() or width <= 0 or height <= 0 or fps <= 0 or joints[-1]["frame"] >= frame_count:
            raise ValueError("Joint source video does not match the exported frames")
    finally:
        video.release()
    write(output["ch8"] / "joints.json", {"width": width, "height": height, "fps": fps, "frames": joints})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("--joint-source", type=Path, required=True)
    parser.add_argument("--benchmark-batch", type=Path)
    parser.add_argument("--public", type=Path, default=Path("public/experiments"))
    options = parser.parse_args()
    export(options.batch, options.public, options.joint_source, options.benchmark_batch)


if __name__ == "__main__":
    main()
