import os
import sys
from remote_util import download_dir, run_remote, upload_file

WORK = "/home/zys/cv_atlas_work"
PY = f"{WORK}/venv/bin/python"
LOCAL_BASE = r"d:\课程\2026-2027-1\计算机视觉\CV"


def dispatch(chapter):
    script_local = os.path.join(LOCAL_BASE, "experiments", chapter, f"run_{chapter}_experiments.py")
    script_remote = f"{WORK}/scripts/run_{chapter}_experiments.py"
    print(f"[{chapter}] Uploading {script_local} -> {script_remote}...")
    upload_file(script_local, script_remote)

    print(f"[{chapter}] Running on 4090-B...")
    cmd = f"HF_ENDPOINT=https://hf-mirror.com CV_WORK_DIR={WORK} {PY} -u {script_remote}"
    rc, o, e = run_remote(cmd, timeout=3600)
    print(o)
    if e.strip():
        print("STDERR:", e[-1500:])
    if rc != 0:
        raise SystemExit(f"{chapter} failed with rc={rc}")

    # Download outputs
    targets = [chapter]
    if chapter == "ch4":
        targets.append("ch1")
    for t in targets:
        local_out = os.path.join(LOCAL_BASE, "public", "experiments", t)
        print(f"[{chapter}] Downloading outputs/{t} -> {local_out}...")
        download_dir(f"{WORK}/outputs/{t}", local_out)

    # Download weights if ch3 or ch4
    if chapter in ("ch3", "ch4"):
        local_w = os.path.join(LOCAL_BASE, "backend", "weights")
        print(f"[{chapter}] Syncing weights -> {local_w}...")
        download_dir(f"{WORK}/weights", local_w)

    print(f"[{chapter}] DONE AND SYNCED.")


if __name__ == "__main__":
    for ch in sys.argv[1:]:
        dispatch(ch)
