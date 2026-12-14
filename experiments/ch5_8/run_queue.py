"""Run a frozen experiment list, saving an independent outcome and log for each task."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


TASKS = {
    "ch7_flow": ["course/04_optical_flow/images/vtest.mp4"],
    "ch7_kalman": [],
    "ch5_tiles": ["models/yolov8n.pt", "logs/dependencies.exit", "logs/dependencies-api.exit"],
    "ch6_face": ["models/face_detection_yunet_2023mar.onnx", "models/face_recognition_sface_2021dec.onnx", "logs/dependencies-api.exit"],
    "ch7_track": ["models/yolov8n.pt", "course/04_optical_flow/images/vtest.mp4", "logs/dependencies.exit"],
    "ch8_alphapose": ["course/support/pretrained/yolov5s.pt", "course/01_alphapose/pretrained/fast_res50_256x192.pth", "course/01_alphapose/images/pose.mp4", "course/support/upstream/yolov5/models/common.py", "logs/dependencies.exit"],
    "ch8_openpose": ["course/02_openpose/pretrained/pose/body_25/pose_iter_584000.caffemodel", "course/02_openpose/pretrained/pose/body_25/pose_deploy.prototxt", "course/01_alphapose/images/pose.mp4"],
    "ch8_i3d": ["course/03_i3d/pretrained/rgb_imagenet.pt", "course/03_i3d/images/archery.mp4", "course/03_i3d/images/basketball.mp4"],
    "ch8_joint_kalman": ["course/06_body_joint_kalman/images/keypoints.json"],
    "ch5_coco": ["data/coco/sources.sha256", "models/yolov8n.pt", "logs/prep-dependencies.exit"],
    "ch5_twostage": ["data/coco/sources.sha256", "models/yolov8n.pt", "models/fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth",
                    "models/maskrcnn_resnet50_fpn_v2_coco-73cbd019.pth", "logs/prep-dependencies.exit"],
    "ch6_lfw": ["data/lfw/sources.sha256", "models/face_detection_yunet_2023mar.onnx", "models/face_recognition_sface_2021dec.onnx"],
    "ch7_mot": ["data/mot/sources.sha256", "models/yolov8n.pt", "logs/prep-dependencies.exit"],
}


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def save_state(path, state):
    temporary = path.with_suffix(".json.next")
    temporary.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def fingerprint(path):
    with path.open("rb") as data:
        return {"bytes": path.stat().st_size, "sha256": hashlib.file_digest(data, "sha256").hexdigest()}


def run_batch(root, requested, input_timeout):
    state_path = root / "queue.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {
        "created_at": timestamp(), "order": requested, "jobs": {name: {"status": "queued"} for name in requested},
    }
    if state["order"] != requested:
        raise ValueError("This run directory already contains a different task list")
    save_state(state_path, state)

    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(filter(None, [str(root / "deps"), str(root / "deps_api"), str(root / "code"), environment.get("PYTHONPATH")]))
    environment["YOLO_CONFIG_DIR"] = str(root / "ultralytics")
    environment["YOLO_AUTOINSTALL"] = "false"
    environment["MPLBACKEND"] = "Agg"
    task_script = Path(__file__).with_name("tasks.py").resolve()
    inputs_deadline = time.monotonic() + input_timeout
    remaining = [name for name in requested if state["jobs"][name]["status"] != "completed"]

    while remaining:
        missing = {name: [path for path in TASKS[name] if not (root / path).is_file()] for name in remaining}
        name = next((job for job, paths in missing.items() if not paths), None)
        if name is None:
            if time.monotonic() >= inputs_deadline:
                for job in remaining:
                    state["jobs"][job].update(status="blocked", missing=missing[job], finished_at=timestamp())
                save_state(state_path, state)
                return
            for job in remaining:
                state["jobs"][job].update(status="waiting_for_inputs", missing=missing[job])
            save_state(state_path, state)
            time.sleep(5)
            continue

        remaining.remove(name)
        record = state["jobs"][name]
        log_path = root / "logs" / (name + ".log")
        outputs = root / "results" / name
        outputs.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, "-u", str(task_script), name, "--root", str(root)]
        record.clear()
        snapshots = sorted(task_script.parent.glob("*.py"))
        record.update(status="running", started_at=timestamp(), log=str(log_path.relative_to(root)),
                      result=str((outputs / "metrics.json").relative_to(root)), command=command,
                      inputs={key: fingerprint(root / key) for key in TASKS[name] if not key.startswith("logs/")},
                      code={str(path.relative_to(root)): fingerprint(path) for path in snapshots})
        save_state(state_path, state)
        with log_path.open("ab") as log:
            log.write(f"\n--- {timestamp()} ---\n".encode())
            log.flush()
            try:
                result = subprocess.run(command, cwd=root, env=environment, stdout=log, stderr=subprocess.STDOUT,
                                        check=False, timeout=1200)
                exit_code = result.returncode
            except subprocess.TimeoutExpired:
                log.write(b"Task exceeded 1200 seconds\n")
                exit_code = 124
        complete = exit_code == 0 and (outputs / "metrics.json").is_file()
        record.update(status="completed" if complete else "failed", exit_code=exit_code,
                      finished_at=timestamp(),
                      outputs={str(path.relative_to(root)): fingerprint(path) for path in sorted(outputs.iterdir()) if path.is_file()})
        save_state(state_path, state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--input-timeout", type=int, default=1800)
    arguments = parser.parse_args()
    root = arguments.root.resolve()
    (root / "logs").mkdir(parents=True, exist_ok=True)
    with (root / "logs" / "queue.lock").open("a") as lock:
        if os.name != "nt":
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_batch(root, arguments.tasks, arguments.input_timeout)


if __name__ == "__main__":
    main()
