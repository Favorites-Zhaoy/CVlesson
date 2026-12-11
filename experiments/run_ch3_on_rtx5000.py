import os
from remote_util import download_dir, run_remote, upload_dir, upload_file

HOST = os.environ.get("CV_REMOTE_HOST", "")
USER = os.environ.get("CV_REMOTE_USER", "")
PASS = os.environ.get("CV_REMOTE_PASS", "")
WORK = os.environ.get("CV_REMOTE_WORK", "/home/user/cv_atlas_work")
BASE_PY = os.environ.get("CV_REMOTE_BASE_PY", "python3")
LOCAL_BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

print("[1/3] Setting up RTX5000 venv & extracting local CIFAR-100 + VOC2012...")
setup_cmd = f"""
set -e
mkdir -p {WORK}/outputs {WORK}/scripts {WORK}/weights {WORK}/data {WORK}/assets
if [ ! -d {WORK}/data/cifar-100-python ]; then
  cp /home/zys/cv_dl/cifar-100-python.tar.gz {WORK}/data/
  tar -xzf {WORK}/data/cifar-100-python.tar.gz -C {WORK}/data
fi
if [ ! -d {WORK}/data/VOCdevkit/VOC2012 ]; then
  cp /home/zys/cv_dl/VOCtrainval_11-May-2012.tar {WORK}/data/
  tar -xf {WORK}/data/VOCtrainval_11-May-2012.tar -C {WORK}/data
fi
if [ ! -x {WORK}/venv/bin/python ]; then
  {BASE_PY} -m venv --system-site-packages {WORK}/venv
fi
{WORK}/venv/bin/python -c "import torch, torchvision, cv2, sklearn, skimage, matplotlib, open_clip; print('RTX5000 ENV OK:', torch.__version__, 'CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
"""
rc, o, e = run_remote(setup_cmd, host=HOST, user=USER, password=PASS, timeout=360)
print(o)
if e.strip():
    print("STDERR:", e[-600:])
if rc != 0:
    raise SystemExit(rc)

print("[2/3] Uploading lightweight assets & scripts to RTX5000...")
upload_file(r"C:\Users\zhaoy\.keras\datasets\mnist.npz", f"{WORK}/data/mnist.npz", host=HOST, user=USER, password=PASS)
for sub in ["hw1_images", "hw2_images", "hw4_ref"]:
    upload_dir(os.path.join(LOCAL_BASE, "experiments", "assets", sub), f"{WORK}/assets/{sub}", host=HOST, user=USER, password=PASS)
bovw_zip = r"D:\课程\2026-2027-1\计算机视觉\10.29\Bag-of-Visual-Words-master.zip"
upload_file(bovw_zip, f"{WORK}/assets/Bag-of-Visual-Words-master.zip", host=HOST, user=USER, password=PASS)
run_remote(f"unzip -qo {WORK}/assets/Bag-of-Visual-Words-master.zip -d {WORK}/assets/hw3_bovw", host=HOST, user=USER, password=PASS, timeout=60)

upload_file(os.path.join(LOCAL_BASE, "experiments", "ch3", "run_ch3_experiments.py"), f"{WORK}/scripts/run_ch3_experiments.py", host=HOST, user=USER, password=PASS)
upload_file(os.path.join(LOCAL_BASE, "experiments", "ch4", "run_ch4_experiments.py"), f"{WORK}/scripts/run_ch4_experiments.py", host=HOST, user=USER, password=PASS)

print("[3/3] Running Ch.3 experiments on RTX5000 Ada...")
rc3, o3, e3 = run_remote(f"HF_ENDPOINT=https://hf-mirror.com CV_WORK_DIR={WORK} {WORK}/venv/bin/python -u {WORK}/scripts/run_ch3_experiments.py", host=HOST, user=USER, password=PASS, timeout=3600)
print(o3)
if e3.strip():
    print("CH3 STDERR:", e3[-1000:])
if rc3 != 0:
    raise SystemExit(rc3)

print("[SYNC CH3] Downloading ch3 outputs and weights...")
download_dir(f"{WORK}/outputs/ch3", os.path.join(LOCAL_BASE, "public", "experiments", "ch3"), host=HOST, user=USER, password=PASS)
download_dir(f"{WORK}/weights", os.path.join(LOCAL_BASE, "backend", "weights"), host=HOST, user=USER, password=PASS)
print("RTX5000 CH3 COMPLETE AND SYNCED.")
