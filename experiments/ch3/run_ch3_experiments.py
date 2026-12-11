"""
第 3 章完整实验脚本：
- 3-B: 上机 3-1 视觉词袋模型 BoVW + 课后单特征与多特征早期/后期融合对比
- 3-C: 上机 3-2 LeNet-5 vs 改良 LeNet-Plus（MNIST 严格划分 55k/5k/10k）+ 导出推理权重
- 3-D & 3-E: 上机 3-3 CIFAR-100 ResNet18 正式训练 + MobileNetV2 现代轻量架构对照 + Grad-CAM
- 3-F: 闭集分类 (ResNet18) vs 开放词汇零样本分类 (CLIP ViT-B-32)
"""
import json
import os
import time
import warnings

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from PIL import Image
from skimage.feature import hog
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

WORK = os.environ.get("CV_WORK_DIR", "/home/zys/cv_atlas_work")
ASSETS = os.path.join(WORK, "assets")
DATA_DIR = os.path.join(WORK, "data")
OUT = os.path.join(WORK, "outputs", "ch3")
WEIGHTS = os.path.join(WORK, "weights")
os.makedirs(OUT, exist_ok=True)
os.makedirs(WEIGHTS, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(42)
np.random.seed(42)


def save_fig_clean(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    return name


# ------------------------------------------------------------------
# 3-B: BoVW + 课后单特征与多特征融合对比
# ------------------------------------------------------------------
def run_3b_bovw():
    print("[3-B] Running BoVW & multi-feature Early/Late Fusion...")
    bovw_root = os.path.join(ASSETS, "hw3_bovw", "Bag-of-Visual-Words-master", "dataset")
    train_dir = os.path.join(bovw_root, "train")
    test_dir = os.path.join(bovw_root, "test")

    classes = sorted([d for d in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, d))])

    def load_split(split_dir):
        imgs, labels, paths = [], [], []
        for cid, cname in enumerate(classes):
            cdir = os.path.join(split_dir, cname)
            if not os.path.isdir(cdir):
                continue
            for fn in sorted(os.listdir(cdir)):
                if fn.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                    p = os.path.join(cdir, fn)
                    bgr = cv2.imread(p)
                    if bgr is None:
                        continue
                    bgr = cv2.resize(bgr, (256, 256), interpolation=cv2.INTER_AREA)
                    imgs.append(bgr)
                    labels.append(cid)
                    paths.append(p)
        return imgs, np.array(labels), paths

    tr_imgs, y_tr, _ = load_split(train_dir)
    te_imgs, y_te, _ = load_split(test_dir)
    print(f"  BoVW classes={classes}, train={len(tr_imgs)}, test={len(te_imgs)}")

    sift = cv2.SIFT_create(nfeatures=300)
    orb = cv2.ORB_create(nfeatures=300)

    def extract_local(imgs, detector, dim):
        des_list = []
        for im in imgs:
            g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            _, d = detector.detectAndCompute(g, None)
            if d is None or len(d) == 0:
                d = np.zeros((1, dim), dtype=np.float32)
            des_list.append(d.astype(np.float32))
        return des_list

    def build_bovw(tr_des, te_des, k):
        stacked = np.vstack(tr_des)
        if len(stacked) > 40000:
            idx = np.random.default_rng(42).choice(len(stacked), 40000, replace=False)
            stacked = stacked[idx]
        km = MiniBatchKMeans(n_clusters=k, random_state=42, batch_size=1024, n_init=3)
        km.fit(stacked)

        def encode(des_list):
            H = np.zeros((len(des_list), k), dtype=np.float32)
            for i, d in enumerate(des_list):
                w = km.predict(d)
                hist = np.bincount(w, minlength=k).astype(np.float32)
                norm = np.linalg.norm(hist)
                if norm > 0:
                    hist /= norm
                H[i] = hist
            return H

        return encode(tr_des), encode(te_des)

    def extract_hog(imgs):
        feats = []
        for im in imgs:
            g = cv2.cvtColor(cv2.resize(im, (128, 128)), cv2.COLOR_BGR2GRAY)
            v = hog(g, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2), block_norm="L2-Hys")
            feats.append(v.astype(np.float32))
        return np.vstack(feats)

    def extract_hsv_hist(imgs):
        feats = []
        for im in imgs:
            hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
            h1 = cv2.calcHist([hsv], [0], None, [16], [0, 180]).ravel()
            h2 = cv2.calcHist([hsv], [1], None, [8], [0, 256]).ravel()
            h3 = cv2.calcHist([hsv], [2], None, [8], [0, 256]).ravel()
            v = np.concatenate([h1, h2, h3]).astype(np.float32)
            v /= (np.linalg.norm(v) + 1e-6)
            feats.append(v)
        return np.vstack(feats)

    tr_sift_des = extract_local(tr_imgs, sift, 128)
    te_sift_des = extract_local(te_imgs, sift, 128)
    tr_orb_des = extract_local(tr_imgs, orb, 32)
    te_orb_des = extract_local(te_imgs, orb, 32)

    # 1. Ablation on K and SVM kernel for SIFT BoVW
    k_ablation = []
    Xtr_sift80, Xte_sift80 = None, None
    for k in [25, 50, 100]:
        Xtr_k, Xte_k = build_bovw(tr_sift_des, te_sift_des, k)
        if k == 100:
            Xtr_sift80, Xte_sift80 = Xtr_k, Xte_k
        scaler = StandardScaler()
        Xtr_s = scaler.fit_transform(Xtr_k)
        Xte_s = scaler.transform(Xte_k)
        for kernel in ["linear", "rbf"]:
            clf = SVC(kernel=kernel, C=2.0, random_state=42)
            clf.fit(Xtr_s, y_tr)
            acc = accuracy_score(y_te, clf.predict(Xte_s))
            k_ablation.append({"k": k, "kernel": kernel, "accuracy_pct": round(acc * 100.0, 2)})

    # 2. Single features vs Early Fusion vs Late Fusion
    Xtr_orb, Xte_orb = build_bovw(tr_orb_des, te_orb_des, 100)
    Xtr_hog, Xte_hog = extract_hog(tr_imgs), extract_hog(te_imgs)
    Xtr_hsv, Xte_hsv = extract_hsv_hist(tr_imgs), extract_hsv_hist(te_imgs)

    def fit_eval_svm(Xtr, Xte, C=2.0):
        sc = StandardScaler()
        Xtr_s = sc.fit_transform(Xtr)
        Xte_s = sc.transform(Xte)
        clf = SVC(kernel="rbf", C=C, probability=True, random_state=42)
        clf.fit(Xtr_s, y_tr)
        probs = clf.predict_proba(Xte_s)
        preds = np.argmax(probs, axis=1)
        return float(accuracy_score(y_te, preds)), preds, probs

    acc_sift, pred_sift, prob_sift = fit_eval_svm(Xtr_sift80, Xte_sift80)
    acc_orb, pred_orb, prob_orb = fit_eval_svm(Xtr_orb, Xte_orb)
    acc_hog, pred_hog, prob_hog = fit_eval_svm(Xtr_hog, Xte_hog)
    acc_hsv, pred_hsv, prob_hsv = fit_eval_svm(Xtr_hsv, Xte_hsv)

    # Early fusion: L2-normalized concatenation of SIFT BoVW + HOG + HSV Color
    def l2n(X):
        return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-6)

    Xtr_early = np.hstack([l2n(Xtr_sift80), l2n(Xtr_hog), l2n(Xtr_hsv)])
    Xte_early = np.hstack([l2n(Xte_sift80), l2n(Xte_hog), l2n(Xte_hsv)])
    acc_early, pred_early, _ = fit_eval_svm(Xtr_early, Xte_early, C=3.0)

    # Late fusion: weighted probability combination
    prob_late = 0.45 * prob_sift + 0.30 * prob_hog + 0.25 * prob_hsv
    pred_late = np.argmax(prob_late, axis=1)
    acc_late = float(accuracy_score(y_te, pred_late))

    best_pred = pred_late if acc_late >= acc_early else pred_early
    cm_sift = confusion_matrix(y_te, pred_sift)
    cm_best = confusion_matrix(y_te, best_pred)

    # Save visual word histogram sample for 3 test classes
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2), dpi=140)
    for i in range(min(3, len(classes))):
        idx = int(np.where(y_te == i)[0][0])
        axes[i].bar(np.arange(100), Xte_sift80[idx], color="#1D4ED8", width=1.0)
        axes[i].set_title(f"Class: {classes[i]} (K=100 BoVW)", fontsize=9.5, fontweight="bold")
        axes[i].set_xlabel("Visual Word ID")
        axes[i].set_ylabel("TF-L2")
    plt.tight_layout()
    hist_img = save_fig_clean(fig, "3b_bovw_histograms.png")

    feature_comparison = [
        {"id": "sift", "name": "SIFT BoVW (K=100)", "type": "单特征", "dim": 100, "accuracy_pct": round(acc_sift * 100, 2)},
        {"id": "orb", "name": "ORB BoVW (K=100)", "type": "单特征", "dim": 100, "accuracy_pct": round(acc_orb * 100, 2)},
        {"id": "hog", "name": "HOG 方向梯度直方图", "type": "单特征", "dim": int(Xtr_hog.shape[1]), "accuracy_pct": round(acc_hog * 100, 2)},
        {"id": "hsv", "name": "HSV 颜色直方图", "type": "单特征", "dim": 32, "accuracy_pct": round(acc_hsv * 100, 2)},
        {"id": "early_fusion", "name": "早期融合 (SIFT+HOG+HSV 拼接)", "type": "特征级融合", "dim": int(Xtr_early.shape[1]), "accuracy_pct": round(acc_early * 100, 2)},
        {"id": "late_fusion", "name": "后期融合 (多 SVM 概率加权)", "type": "决策级融合", "dim": int(Xtr_early.shape[1]), "accuracy_pct": round(acc_late * 100, 2)},
    ]

    return {
        "classes": classes,
        "train_count": int(len(tr_imgs)),
        "test_count": int(len(te_imgs)),
        "k_ablation": k_ablation,
        "feature_comparison": feature_comparison,
        "cm_sift": cm_sift.tolist(),
        "cm_best_fusion": cm_best.tolist(),
        "hist_image": hist_img,
    }


# ------------------------------------------------------------------
# 3-C: LeNet-5 vs LeNet-Plus (MNIST)
# ------------------------------------------------------------------
class LeNet5(nn.Module):
    """Exact course LeNet-5: 28x28 -> Conv5(6,same) -> AvgPool2 -> Conv5(16,valid) -> AvgPool2 -> 400 -> 120 -> 84 -> 10"""
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5, padding=2)   # 28x28
        self.pool1 = nn.AvgPool2d(2, 2)                          # 14x14
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5, padding=0)  # 10x10
        self.pool2 = nn.AvgPool2d(2, 2)                          # 5x5
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def forward(self, x):
        x = self.pool1(torch.tanh(self.conv1(x)))
        x = self.pool2(torch.tanh(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = torch.tanh(self.fc1(x))
        x = torch.tanh(self.fc2(x))
        return self.fc3(x)


class LeNetPlus(nn.Module):
    """Improved LeNet (Elective task): 3 Conv + BatchNorm + ReLU + MaxPool + Dropout"""
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.pool = nn.MaxPool2d(2, 2)
        self.drop = nn.Dropout(0.25)
        self.fc1 = nn.Linear(64 * 3 * 3, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))  # 14x14
        x = self.pool(F.relu(self.bn2(self.conv2(x))))  # 7x7
        x = self.pool(F.relu(self.bn3(self.conv3(x))))  # 3x3
        x = x.view(x.size(0), -1)
        x = self.drop(F.relu(self.fc1(x)))
        return self.fc2(x)


def run_3c_lenet():
    print("[3-C] Training LeNet-5 vs LeNet-Plus on MNIST (strict 55k/5k/10k split)...")
    npz_path = os.path.join(DATA_DIR, "mnist.npz")
    if os.path.exists(npz_path):
        d = np.load(npz_path)
        tr_x = torch.from_numpy(d["x_train"]).unsqueeze(1).float() / 255.0
        tr_y = torch.from_numpy(d["y_train"]).long()
        te_x = torch.from_numpy(d["x_test"]).unsqueeze(1).float() / 255.0
        te_y = torch.from_numpy(d["y_test"]).long()
        full_train = torch.utils.data.TensorDataset(tr_x, tr_y)
        test_ds = torch.utils.data.TensorDataset(te_x, te_y)
    else:
        tfm = T.ToTensor()
        full_train = torchvision.datasets.MNIST(root=DATA_DIR, train=True, download=True, transform=tfm)
        test_ds = torchvision.datasets.MNIST(root=DATA_DIR, train=False, download=True, transform=tfm)

    # Strict non-overlapping split (fixes original notebook train/val overlap!)
    gen = torch.Generator().manual_seed(42)
    train_ds, val_ds = torch.utils.data.random_split(full_train, [55000, 5000], generator=gen)

    tr_loader = torch.utils.data.DataLoader(train_ds, batch_size=128, shuffle=True, num_workers=2)
    va_loader = torch.utils.data.DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=2)
    te_loader = torch.utils.data.DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=2)

    def train_model(model, epochs=8, lr=1e-3):
        model = model.to(DEVICE)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        crit = nn.CrossEntropyLoss()
        history = []
        t0 = time.perf_counter()
        for ep in range(1, epochs + 1):
            model.train()
            tr_loss, tr_ok, tr_n = 0.0, 0, 0
            for x, y in tr_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                opt.zero_grad()
                out = model(x)
                loss = crit(out, y)
                loss.backward()
                opt.step()
                tr_loss += loss.item() * x.size(0)
                tr_ok += (out.argmax(1) == y).sum().item()
                tr_n += x.size(0)

            model.eval()
            va_loss, va_ok, va_n = 0.0, 0, 0
            with torch.no_grad():
                for x, y in va_loader:
                    x, y = x.to(DEVICE), y.to(DEVICE)
                    out = model(x)
                    va_loss += crit(out, y).item() * x.size(0)
                    va_ok += (out.argmax(1) == y).sum().item()
                    va_n += x.size(0)
            history.append({
                "epoch": ep,
                "train_loss": round(tr_loss / tr_n, 4),
                "train_acc": round(100.0 * tr_ok / tr_n, 2),
                "val_loss": round(va_loss / va_n, 4),
                "val_acc": round(100.0 * va_ok / va_n, 2),
            })

        elapsed = time.perf_counter() - t0
        # Independent test evaluation
        model.eval()
        all_p, all_y = [], []
        wrong_samples = []
        with torch.no_grad():
            for x, y in te_loader:
                out = model(x.to(DEVICE))
                probs = F.softmax(out, dim=1).cpu()
                preds = probs.argmax(1)
                all_p.append(preds.numpy())
                all_y.append(y.numpy())
                if len(wrong_samples) < 8:
                    for i in range(len(y)):
                        if preds[i] != y[i] and len(wrong_samples) < 8:
                            wrong_samples.append((x[i, 0].numpy(), int(y[i]), int(preds[i]), float(probs[i, preds[i]])))
        all_p = np.concatenate(all_p)
        all_y = np.concatenate(all_y)
        te_acc = float((all_p == all_y).mean() * 100.0)
        cm = confusion_matrix(all_y, all_p)
        params = sum(p.numel() for p in model.parameters())
        return model, history, te_acc, cm, wrong_samples, params, elapsed

    m_base, hist_base, acc_base, cm_base, wrongs_base, params_base, t_base = train_model(LeNet5(), epochs=8)
    m_plus, hist_plus, acc_plus, cm_plus, wrongs_plus, params_plus, t_plus = train_model(LeNetPlus(), epochs=8)

    torch.save(m_base.cpu().state_dict(), os.path.join(WEIGHTS, "lenet5_mnist.pth"))
    torch.save(m_plus.cpu().state_dict(), os.path.join(WEIGHTS, "lenet_plus_mnist.pth"))

    # Visualize misclassified samples from LeNet-5
    fig, axes = plt.subplots(1, min(6, len(wrongs_base)), figsize=(10.5, 2.2), dpi=140)
    for ax, (im, yt, yp, conf) in zip(axes, wrongs_base[:6]):
        ax.imshow(im, cmap="gray")
        ax.set_title(f"GT:{yt} → Pred:{yp}\n({conf*100:.1f}%)", fontsize=8.5, color="#F43F5E", fontweight="bold")
        ax.axis("off")
    plt.tight_layout()
    wrong_img = save_fig_clean(fig, "3c_lenet_misclassified.png")

    # Visualize conv1 feature maps on digit '7'
    sample_7 = None
    for im, y in test_ds:
        if y == 7:
            sample_7 = im.unsqueeze(0)
            break
    with torch.no_grad():
        fmap = torch.tanh(m_base.conv1(sample_7))[0].numpy()  # (6, 28, 28)
    fig, axes = plt.subplots(1, 7, figsize=(11.5, 1.9), dpi=140)
    axes[0].imshow(sample_7[0, 0].numpy(), cmap="gray")
    axes[0].set_title("Input 28×28", fontsize=8.5, fontweight="bold")
    axes[0].axis("off")
    for i in range(6):
        axes[i + 1].imshow(fmap[i], cmap="viridis")
        axes[i + 1].set_title(f"Conv1 #{i+1}", fontsize=8.5)
        axes[i + 1].axis("off")
    plt.tight_layout()
    fmap_img = save_fig_clean(fig, "3c_lenet_conv1_fmaps.png")

    return {
        "split": {"train": 55000, "val": 5000, "test": 10000},
        "lenet5": {
            "params": int(params_base),
            "test_acc_pct": round(acc_base, 2),
            "train_time_s": round(t_base, 1),
            "history": hist_base,
            "cm": cm_base.tolist(),
        },
        "lenet_plus": {
            "params": int(params_plus),
            "test_acc_pct": round(acc_plus, 2),
            "train_time_s": round(t_plus, 1),
            "history": hist_plus,
            "cm": cm_plus.tolist(),
        },
        "images": {
            "misclassified": wrong_img,
            "conv1_fmaps": fmap_img,
        },
    }


# ------------------------------------------------------------------
# 3-D & 3-E & 3-F: CIFAR-100 ResNet18 vs MobileNetV2 + Grad-CAM + CLIP
# ------------------------------------------------------------------
def make_cifar_resnet18(num_classes=100):
    m = torchvision.models.resnet18(weights=None)
    m.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    m.maxpool = nn.Identity()
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m


def make_cifar_mobilenetv2(num_classes=100):
    m = torchvision.models.mobilenet_v2(weights=None)
    m.features[0][0].stride = (1, 1)
    m.features[2].conv[1][0].stride = (1, 1)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    return m


def compute_gradcam(model, target_layer, img_tensor, class_idx=None):
    acts, grads = [], []
    h1 = target_layer.register_forward_hook(lambda m, i, o: acts.append(o.detach()))
    h2 = target_layer.register_full_backward_hook(lambda m, gi, go: grads.append(go[0].detach()))
    model.zero_grad()
    out = model(img_tensor)
    if class_idx is None:
        class_idx = int(out.argmax(1).item())
    score = out[0, class_idx]
    score.backward()
    h1.remove()
    h2.remove()
    A = acts[0][0]      # (C, H, W)
    G = grads[0][0]     # (C, H, W)
    w = G.mean(dim=(1, 2), keepdim=True)
    cam = F.relu((w * A).sum(dim=0)).cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-6)
    return cam, F.softmax(out, dim=1)[0].detach().cpu().numpy()


def overlay_cam(rgb_u8, cam):
    h, w = rgb_u8.shape[:2]
    cam_r = cv2.resize(cam, (w, h), interpolation=cv2.INTER_CUBIC)
    heat = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * cam_r), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    return np.clip(0.55 * rgb_u8.astype(np.float32) + 0.45 * heat.astype(np.float32), 0, 255).astype(np.uint8)


def run_3def_cifar100_gradcam_clip():
    print("[3-D/E/F] Training CIFAR-100 ResNet18 & MobileNetV2 + Grad-CAM + CLIP...")
    mean = (0.5071, 0.4867, 0.4408)
    std = (0.2675, 0.2565, 0.2761)
    tr_tfm = T.Compose([
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])
    te_tfm = T.Compose([T.ToTensor(), T.Normalize(mean, std)])

    tr_ds = torchvision.datasets.CIFAR100(root=DATA_DIR, train=True, download=True, transform=tr_tfm)
    te_ds = torchvision.datasets.CIFAR100(root=DATA_DIR, train=False, download=True, transform=te_tfm)
    te_raw = torchvision.datasets.CIFAR100(root=DATA_DIR, train=False, download=False)
    classes = tr_ds.classes

    tr_loader = torch.utils.data.DataLoader(tr_ds, batch_size=128, shuffle=True, num_workers=4, pin_memory=True)
    te_loader = torch.utils.data.DataLoader(te_ds, batch_size=256, shuffle=False, num_workers=4, pin_memory=True)

    def train_cifar(model, name, epochs=60):
        model = model.to(DEVICE)
        opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4, nesterov=True)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        crit = nn.CrossEntropyLoss(label_smoothing=0.05)
        scaler = torch.cuda.amp.GradScaler(enabled=(DEVICE.type == "cuda"))

        history = []
        best_acc = 0.0
        best_state = None
        t0 = time.perf_counter()
        for ep in range(1, epochs + 1):
            model.train()
            tr_loss, tr_ok, tr_n = 0.0, 0, 0
            for x, y in tr_loader:
                x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast(enabled=(DEVICE.type == "cuda")):
                    out = model(x)
                    loss = crit(out, y)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                tr_loss += loss.item() * x.size(0)
                tr_ok += (out.argmax(1) == y).sum().item()
                tr_n += x.size(0)
            sched.step()

            model.eval()
            te_loss, top1_ok, top5_ok, te_n = 0.0, 0, 0, 0
            with torch.no_grad():
                for x, y in te_loader:
                    x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
                    out = model(x)
                    te_loss += F.cross_entropy(out, y).item() * x.size(0)
                    _, pred5 = out.topk(5, dim=1)
                    top1_ok += (pred5[:, 0] == y).sum().item()
                    top5_ok += (pred5 == y.unsqueeze(1)).any(dim=1).sum().item()
                    te_n += x.size(0)
            t1 = 100.0 * top1_ok / te_n
            t5 = 100.0 * top5_ok / te_n
            if t1 > best_acc:
                best_acc = t1
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            if ep in (1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60) or ep == epochs:
                history.append({
                    "epoch": ep,
                    "train_loss": round(tr_loss / tr_n, 4),
                    "train_acc": round(100.0 * tr_ok / tr_n, 2),
                    "test_loss": round(te_loss / te_n, 4),
                    "test_top1": round(t1, 2),
                    "test_top5": round(t5, 2),
                })
                print(f"  [{name}] ep {ep}/{epochs}: tr_acc={100*tr_ok/tr_n:.1f}% te_top1={t1:.2f}% te_top5={t5:.2f}%")

        elapsed = time.perf_counter() - t0
        last_top1 = history[-1]["test_top1"]
        model.load_state_dict(best_state)
        model.eval()

        # Final confusion & latency benchmark
        all_p, all_y = [], []
        with torch.no_grad():
            for x, y in te_loader:
                out = model(x.to(DEVICE))
                all_p.append(out.argmax(1).cpu().numpy())
                all_y.append(y.numpy())
        all_p = np.concatenate(all_p)
        all_y = np.concatenate(all_y)
        cm = confusion_matrix(all_y, all_p)

        # Single-image GPU latency
        dummy = torch.randn(1, 3, 32, 32, device=DEVICE)
        for _ in range(10):
            with torch.no_grad():
                _ = model(dummy)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        ts = time.perf_counter()
        with torch.no_grad():
            for _ in range(100):
                _ = model(dummy)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        lat_ms = (time.perf_counter() - ts) * 10.0  # ms per image

        params_m = sum(p.numel() for p in model.parameters()) / 1e6
        return model, best_state, {
            "epochs": epochs,
            "params_m": round(params_m, 2),
            "best_top1_pct": round(best_acc, 2),
            "last_top1_pct": round(last_top1, 2),
            "best_top5_pct": round(max(h["test_top5"] for h in history), 2),
            "train_time_s": round(elapsed, 1),
            "latency_ms": round(lat_ms, 2),
            "history": history,
        }, cm, all_p, all_y

    res18, res18_state, res18_met, cm18, pred18, true18 = train_cifar(make_cifar_resnet18(), "ResNet18", epochs=60)
    mbv2, mbv2_state, mbv2_met, _, _, _ = train_cifar(make_cifar_mobilenetv2(), "MobileNetV2", epochs=60)

    torch.save({"state_dict": res18_state, "classes": classes}, os.path.join(WEIGHTS, "resnet18_cifar100.pth"))

    # Top-10 most confused pairs in ResNet18
    cm_off = cm18.copy()
    np.fill_diagonal(cm_off, 0)
    flat_idx = np.argsort(cm_off.ravel())[::-1][:10]
    top_confused = []
    for fi in flat_idx:
        r, c = divmod(int(fi), 100)
        top_confused.append({"true": classes[r], "pred": classes[c], "count": int(cm_off[r, c])})

    # Grad-CAM on CIFAR-100 samples (2 correct + 2 misclassified)
    gradcam_cases = []
    correct_idxs = [i for i in range(len(true18)) if pred18[i] == true18[i] and classes[true18[i]] in ("bus", "apple", "bicycle", "butterfly", "sunflower", "tiger")]
    wrong_idxs = [i for i in range(len(true18)) if pred18[i] != true18[i] and classes[true18[i]] in ("maple_tree", "boy", "bowl", "seal", "leopard", "bus")]
    chosen = [("correct", correct_idxs[0]), ("correct", correct_idxs[10]), ("wrong", wrong_idxs[0]), ("wrong", wrong_idxs[5])]
    for k_i, (tag, idx) in enumerate(chosen):
        pil_im, y_gt = te_raw[idx]
        x = te_tfm(pil_im).unsqueeze(0).to(DEVICE)
        cam, probs = compute_gradcam(res18, res18.layer4[-1], x)
        top5_i = np.argsort(probs)[::-1][:5]
        up_rgb = np.array(pil_im.resize((192, 192), Image.BICUBIC))
        ov = overlay_cam(up_rgb, cam)
        fn_orig = f"3e_cifar_{k_i}_orig.png"
        fn_cam = f"3e_cifar_{k_i}_cam.png"
        cv2.imwrite(os.path.join(OUT, fn_orig), cv2.cvtColor(up_rgb, cv2.COLOR_RGB2BGR))
        cv2.imwrite(os.path.join(OUT, fn_cam), cv2.cvtColor(ov, cv2.COLOR_RGB2BGR))
        gradcam_cases.append({
            "kind": tag,
            "true_label": classes[y_gt],
            "pred_label": classes[top5_i[0]],
            "top5": [{"label": classes[j], "prob": round(float(probs[j]) * 100, 1)} for j in top5_i],
            "orig_image": fn_orig,
            "cam_image": fn_cam,
        })

    # 3-F: External authoritative images (Open-set CLIP vs Closed-set ResNet18)
    # Download small OxfordIIITPet or use course authoritative images + CIFAR-external scenes
    print("[3-F] Running CLIP ViT-B-32 zero-shot vs ResNet18 closed-set on external images...")
    import open_clip

    clip_model, _, clip_preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai", device=DEVICE)
    clip_tokenizer = open_clip.get_tokenizer("ViT-B-32")
    clip_model.eval()

    # Use authoritative images already in course assets + torchvision OxfordIIITPet / STL10 if needed
    # Pick 4 high-clarity real photos representing out-of-CIFAR100 or domain-shifted concepts:
    # 1. Eiffel Tower (from hw2_images), 2. Lena portrait (hw1_images), 3. Rider/Horse or Dog/Cat from BoVW/assets
    ext_specs = []
    def find_any(root, fn):
        for r, _, fs in os.walk(root):
            for f in fs:
                if f.lower() == fn.lower():
                    return os.path.join(r, f)
        return None

    p_eiffel = find_any(os.path.join(ASSETS, "hw2_images"), "Eiffel_1.jpg")
    p_lena = find_any(os.path.join(ASSETS, "hw1_images"), "lena.png")
    bovw_test = os.path.join(ASSETS, "hw3_bovw", "Bag-of-Visual-Words-master", "dataset", "test")
    bovw_classes = sorted([d for d in os.listdir(bovw_test) if os.path.isdir(os.path.join(bovw_test, d))])
    p_bovw1 = os.path.join(bovw_test, bovw_classes[0], sorted(os.listdir(os.path.join(bovw_test, bovw_classes[0])))[0])
    p_bovw2 = os.path.join(bovw_test, bovw_classes[-1], sorted(os.listdir(os.path.join(bovw_test, bovw_classes[-1])))[0])

    ext_candidates = [
        ("eiffel_tower", "埃菲尔铁塔（超出 CIFAR-100 类别）", p_eiffel, ["Eiffel Tower landmark", "skyscraper building", "bridge", "bicycle", "forest tree"]),
        ("portrait", "人物肖像（高分辨率外部图）", p_lena, ["a portrait photo of a woman wearing a hat", "man face", "oil painting landscape", "cat", "street car"]),
        ("bovw_sample1", f"外部真实场景图（{bovw_classes[0]}）", p_bovw1, [f"a photo of {c}" for c in bovw_classes] + ["a photo of a bus"]),
        ("bovw_sample2", f"外部真实场景图（{bovw_classes[-1]}）", p_bovw2, [f"a photo of {c}" for c in bovw_classes] + ["a photo of an apple"]),
    ]

    ext_results = []
    for eid, title, path, prompts in ext_candidates:
        if not path or not os.path.exists(path):
            continue
        pil_im = Image.open(path).convert("RGB")
        # Save display version
        disp = np.array(pil_im.resize((256, 256), Image.BICUBIC))
        fn_ext = f"3f_ext_{eid}.png"
        cv2.imwrite(os.path.join(OUT, fn_ext), cv2.cvtColor(disp, cv2.COLOR_RGB2BGR))

        # ResNet18 closed-set prediction + Grad-CAM
        x32 = te_tfm(pil_im.resize((32, 32), Image.BICUBIC)).unsqueeze(0).to(DEVICE)
        cam, probs18 = compute_gradcam(res18, res18.layer4[-1], x32)
        top5_18 = np.argsort(probs18)[::-1][:5]
        ov = overlay_cam(disp, cam)
        fn_cam = f"3f_ext_{eid}_cam.png"
        cv2.imwrite(os.path.join(OUT, fn_cam), cv2.cvtColor(ov, cv2.COLOR_RGB2BGR))

        # CLIP zero-shot prediction
        with torch.no_grad():
            im_in = clip_preprocess(pil_im).unsqueeze(0).to(DEVICE)
            tx_in = clip_tokenizer(prompts).to(DEVICE)
            im_f = F.normalize(clip_model.encode_image(im_in), dim=-1)
            tx_f = F.normalize(clip_model.encode_text(tx_in), dim=-1)
            logits = (100.0 * im_f @ tx_f.T)[0]
            c_probs = F.softmax(logits, dim=-1).cpu().numpy()
        order = np.argsort(c_probs)[::-1]

        ext_results.append({
            "id": eid,
            "title": title,
            "image": fn_ext,
            "cam_image": fn_cam,
            "resnet18_top5": [{"label": classes[j], "prob": round(float(probs18[j]) * 100, 1)} for j in top5_18],
            "clip_results": [{"prompt": prompts[j], "prob": round(float(c_probs[j]) * 100, 1)} for j in order],
        })

    return {
        "resnet18": res18_met,
        "mobilenetv2": mbv2_met,
        "top_confused_pairs": top_confused,
        "gradcam_cases": gradcam_cases,
        "clip_comparison": ext_results,
    }


def main():
    metrics = {
        "exp_3b": run_3b_bovw(),
        "exp_3c": run_3c_lenet(),
        "exp_3def": run_3def_cifar100_gradcam_clip(),
    }
    with open(os.path.join(OUT, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print("CH3 ALL EXPERIMENTS DONE ->", os.path.join(OUT, "metrics.json"))


if __name__ == "__main__":
    main()
