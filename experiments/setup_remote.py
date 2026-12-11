import os
from remote_util import run_remote, upload_dir

PR_PY = "/home/zys/project/experiment4/paper/final/envs/pr/bin/python"
WORK = "/home/zys/cv_atlas_work"

print("[1/2] Creating layered venv on 4090-B (non-destructive) and installing lightweight packages...")
setup_cmd = f"""
set -e
mkdir -p {WORK}/outputs {WORK}/scripts {WORK}/weights {WORK}/data {WORK}/assets
if [ ! -x {WORK}/venv/bin/python ]; then
  {PR_PY} -m venv --system-site-packages {WORK}/venv
fi
{WORK}/venv/bin/pip install -q -i https://pypi.tuna.tsinghua.edu.cn/simple scikit-learn matplotlib open-clip-torch pandas tqdm
{WORK}/venv/bin/pip install -q -i https://pypi.tuna.tsinghua.edu.cn/simple git+https://github.com/ChaoningZhang/MobileSAM.git || {WORK}/venv/bin/pip install -q -i https://pypi.tuna.tsinghua.edu.cn/simple segment-anything
{WORK}/venv/bin/python -c "
import torch, torchvision, cv2, sklearn, skimage, matplotlib, open_clip, timm
print('ALL OK:', torch.__version__, 'CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0))
print('  cv2:', cv2.__version__, 'sklearn:', sklearn.__version__, 'open_clip: OK')
try:
    import mobile_sam
    print('  mobile_sam: OK')
except Exception:
    import segment_anything
    print('  segment_anything: OK')
"
"""
rc, o, e = run_remote(setup_cmd, timeout=600)
print("RC:", rc)
print(o)
if e.strip():
    print("STDERR:", e[-1000:])
if rc != 0:
    raise SystemExit(rc)

print("[2/2] Uploading course original assets to 4090-B...")
local_assets = r"d:\课程\2026-2027-1\计算机视觉\CV\experiments\assets"
for sub in ["hw1_images", "hw2_images", "hw3_lenet", "hw4_ref"]:
    lp = os.path.join(local_assets, sub)
    if os.path.exists(lp):
        print(f"  uploading {sub}...")
        upload_dir(lp, f"{WORK}/assets/{sub}")

# Upload BoVW zip as single file (much faster than 1020 tiny files) and unzip remotely
bovw_zip = r"D:\课程\2026-2027-1\计算机视觉\10.29\Bag-of-Visual-Words-master.zip"
if os.path.exists(bovw_zip):
    from remote_util import upload_file
    print("  uploading BoVW zip...")
    upload_file(bovw_zip, f"{WORK}/assets/Bag-of-Visual-Words-master.zip")
    rc2, o2, e2 = run_remote(f"unzip -qo {WORK}/assets/Bag-of-Visual-Words-master.zip -d {WORK}/assets/hw3_bovw && ls {WORK}/assets/hw3_bovw/Bag-of-Visual-Words-master/dataset/train", timeout=60)
    print("  BoVW train classes:", o2.strip())

print("STAGE 1 COMPLETE.")
