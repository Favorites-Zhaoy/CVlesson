import os
from remote_util import download_dir, run_remote, upload_file

HOST = os.environ.get("CV_REMOTE_HOST", "")
USER = os.environ.get("CV_REMOTE_USER", "")
PASS = os.environ.get("CV_REMOTE_PASS", "")
WORK = os.environ.get("CV_REMOTE_WORK", "/home/user/cv_atlas_work")
LOCAL_BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

print("[1/3] Installing ultralytics (for MobileSAM) and uploading updated run_ch4_experiments.py...")
rc0, o0, e0 = run_remote(
    f"{WORK}/venv/bin/pip install -q -i https://pypi.tuna.tsinghua.edu.cn/simple ultralytics",
    host=HOST, user=USER, password=PASS, timeout=180
)
print(o0.strip())
upload_file(os.path.join(LOCAL_BASE, "experiments", "ch4", "run_ch4_experiments.py"), f"{WORK}/scripts/run_ch4_experiments.py", host=HOST, user=USER, password=PASS)

print("[2/3] Running Ch.4 + Ch.1 Anchor experiments on RTX5000 Ada...")
rc, o, e = run_remote(
    f"HF_ENDPOINT=https://hf-mirror.com CV_WORK_DIR={WORK} {WORK}/venv/bin/python -u {WORK}/scripts/run_ch4_experiments.py",
    host=HOST, user=USER, password=PASS, timeout=3600
)
print(o)
if e.strip():
    print("CH4 STDERR:", e[-1000:])
if rc != 0:
    raise SystemExit(rc)

print("[3/3] Downloading ch4 and ch1 outputs...")
download_dir(f"{WORK}/outputs/ch4", os.path.join(LOCAL_BASE, "public", "experiments", "ch4"), host=HOST, user=USER, password=PASS)
download_dir(f"{WORK}/outputs/ch1", os.path.join(LOCAL_BASE, "public", "experiments", "ch1"), host=HOST, user=USER, password=PASS)
print("RTX5000 CH4 & CH1 COMPLETE AND SYNCED.")
