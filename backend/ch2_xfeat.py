"""Lazy Torch Hub loader and sparse XFeat matching for LIVE 02-B."""

from pathlib import Path
from threading import Lock

import numpy as np
import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TOP_K = 2048
_model = None
_load_lock = Lock()


def xfeat_cached():
    hub = Path(torch.hub.get_dir())
    return (hub / "verlab_accelerated_features_main/hubconf.py").is_file() and (
        hub / "checkpoints/xfeat.pt"
    ).is_file()


def load_xfeat():
    global _model
    with _load_lock:
        if _model is None:
            # Torch Hub reuses the checkout and checkpoint in its local cache.
            repo = "verlab/accelerated_features:main" if xfeat_cached() else "verlab/accelerated_features"
            model = torch.hub.load(repo, "XFeat", pretrained=True, top_k=TOP_K, trust_repo=True)
            _model = model.to(DEVICE).eval()
        return _model


@torch.inference_mode()
def xfeat_correspondences(model, im1, im2, top_k):
    def extract(image):
        if min(image.shape[:2]) < 32:
            return None  # Upstream rounds each input dimension down to a multiple of 32.
        return model.detectAndCompute(model.parse_input(image), top_k=top_k)[0]

    first, second = extract(im1), extract(im2)
    kp1 = len(first["keypoints"]) if first is not None else 0
    kp2 = len(second["keypoints"]) if second is not None else 0
    if not kp1 or not kp2:
        empty = np.empty((0, 2), dtype=np.float32)
        return kp1, kp2, empty, empty
    i, j = model.match(first["descriptors"], second["descriptors"], min_cossim=-1)
    return kp1, kp2, first["keypoints"][i].cpu().numpy(), second["keypoints"][j].cpu().numpy()
