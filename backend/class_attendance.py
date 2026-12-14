"""Ch.6 班级出勤库：跨活动合照人脸聚类建库、名册管理与 1:N 实时点名。

隐私约定：同学照片、对齐头像、128D 特征、姓名与出勤记录只存放在本机 backend/data/class_attendance/
（.gitignore 已忽略整个 backend/data/），不写入 public/，也不随静态站点发布。接口只在本机后端上返回 base64，
并且只接受来自本机页面或 CV_CLASS_ORIGINS 中列出的课程站点的跨域请求。

建库由 build_class_attendance.py 调用 build_database() 完成；本模块同时提供 FastAPI 路由 /api/ch6/class/*。
"""
import base64
import json
import os
import re
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from threading import RLock

import cv2
import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Request
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, Field

from advanced import FACE_LOCK, decode_upload, encode_jpeg, face_models, face_weight_paths

DATA_DIR = Path(os.environ.get("CV_CLASS_DATA", str(Path(__file__).resolve().parent / "data" / "class_attendance")))
DB_PATH = DATA_DIR / "db.json"
NAMES_PATH = DATA_DIR / "custom_names.json"
EDITS_PATH = DATA_DIR / "manual_edits.json"
AVATAR_DIR = DATA_DIR / "avatars"
DEFAULT_SOURCE = Path(os.environ.get("CV_CLASS_PHOTOS", str(DATA_DIR / "source_photos")))
CATEGORIES = ["德", "智", "体", "美", "劳"]
OTHER_CATEGORY = "其他"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MIN_FACE = 24
MIN_SCORE = 0.78
SFACE_THRESHOLD = 0.363
DEFAULT_DISTANCE = 0.60
LANDMARK_COLORS = [(225, 29, 72), (29, 78, 216), (16, 185, 129), (217, 70, 239), (245, 158, 11)]
STORE_LOCK = RLock()


# ---------------------------------------------------------------- 文件读写

def read_image(path):
    image = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"无法读取图像 {path}")
    return image


def write_jpeg(path, image, quality=92):
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError(f"无法编码 {path.name}")
    buffer.tofile(str(path))


def read_json(path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def write_json(path, value):
    """Write through a temporary file so an interrupted save never leaves a truncated database."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    os.replace(temporary, path)


def unit(vector):
    vector = np.asarray(vector, dtype=np.float64)
    length = np.linalg.norm(vector)
    return vector / length if length > 0 else vector


def rounded(vector, digits=5):
    return [round(float(value), digits) for value in vector]


# ---------------------------------------------------------------- 检测 + 对齐 + 嵌入

@contextmanager
def opencv_threads():
    """ultralytics calls cv2.setNumThreads(0) on import; YuNet + SFace on a 70-face photo then runs ~3× slower."""
    previous = cv2.getNumThreads()
    cv2.setNumThreads(os.cpu_count() or 4)
    try:
        yield
    finally:
        cv2.setNumThreads(previous)


def detect_faces(image, max_side=1600, retry_side=2400, min_face=MIN_FACE, min_score=MIN_SCORE):
    with opencv_threads():
        return _detect_faces(image, max_side, retry_side, min_face, min_score)


def _detect_faces(image, max_side, retry_side, min_face, min_score):
    """YuNet 检测 + SFace 五点对齐嵌入，返回原图坐标下的人脸列表。

    先把长边缩到 max_side 检测；若是人脸很多且中位宽度不足 36 px 的大合照，再按 retry_side 做一次小脸二次检测。
    对齐裁剪在原分辨率图像上进行，所以 112×112 头像与特征不受检测缩放影响。调用方需持有 FACE_LOCK。
    """
    detector, recognizer = face_models(*face_weight_paths())
    height, width = image.shape[:2]

    def run(limit):
        scale = min(1.0, limit / max(height, width))
        work = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image
        detector.setInputSize((work.shape[1], work.shape[0]))
        _, found = detector.detect(work)
        return scale, ([] if found is None else list(found))

    detector.setScoreThreshold(min(min_score, 0.8))
    try:
        scale, faces = run(max_side)
        widths = [face[2] for face in faces if face[-1] >= min_score]
        passes = 1
        if retry_side and max(height, width) > max_side and len(widths) >= 8 and float(np.median(widths)) < 36:
            scale, faces = run(retry_side)
            passes = 2
    finally:
        detector.setScoreThreshold(0.8)  # /api/ch6/embeddings shares this detector
    rows = []
    for face in faces:
        score = float(face[-1])
        original = np.array(face, dtype=np.float32)
        original[:14] /= scale
        x, y, w, h = (float(value) for value in original[:4])
        if score < min_score or min(w, h) < min_face:
            continue
        aligned = recognizer.alignCrop(image, original)
        feature = recognizer.feature(aligned).astype(np.float64).ravel()
        length = np.linalg.norm(feature)
        if not np.isfinite(length) or length <= 0:
            continue
        gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        rows.append({
            "box": [max(0.0, x), max(0.0, y), min(float(width), x + w), min(float(height), y + h)],
            "landmarks": [[float(original[4 + 2 * k]), float(original[5 + 2 * k])] for k in range(5)],
            "score": score, "width": w, "sharpness": sharpness,
            "quality": score * min(1.0, w / 96) * min(1.0, sharpness / 200),
            "embedding": feature / length, "aligned": aligned,
        })
    rows.sort(key=lambda row: row["box"][0])
    return rows, passes


# ---------------------------------------------------------------- 聚类（同图互斥约束）

def conflict_count(labels, photos):
    seen = Counter(zip(labels, photos))
    return sum(count - 1 for count in seen.values() if count > 1)


def enforce_cannot_link(embeddings, photos, labels, minimum):
    """同一张合照中的两张脸不可能是同一个人。

    对每个簇中来自同一照片的多张脸，只保留与簇内其余人脸均值最相似的一张，其余逐个弹出；
    弹出的脸按相似度降序重新分配到「不含该照片且原型相似度 ≥ minimum」的最佳簇，找不到则自成新簇。
    """
    labels = np.asarray(labels).copy()
    ejected = []
    for label in np.unique(labels):
        members = np.flatnonzero(labels == label)
        if len(members) < 2:
            continue
        total = embeddings[members].sum(axis=0)
        by_photo = defaultdict(list)
        for index in members:
            by_photo[photos[index]].append(index)
        for indices in by_photo.values():
            if len(indices) < 2:
                continue
            # Leave-self-out similarity: compare each face with the mean of every other face in the cluster.
            keep = max(indices, key=lambda i: float(embeddings[i] @ unit(total - embeddings[i])))
            ejected.extend(i for i in indices if i != keep)
    for index in ejected:
        labels[index] = -1
    next_label = int(labels.max()) + 1

    def clusters():
        out = {}
        for label in np.unique(labels):
            if label < 0:
                continue
            members = np.flatnonzero(labels == label)
            out[int(label)] = (unit(embeddings[members].mean(axis=0)), {photos[i] for i in members})
        return out

    pending = list(ejected)
    while pending:
        current = clusters()
        best = None
        for index in pending:
            for label, (prototype, photo_set) in current.items():
                if photos[index] in photo_set:
                    continue
                similarity = float(embeddings[index] @ prototype)
                if similarity >= minimum and (best is None or similarity > best[0]):
                    best = (similarity, index, label)
        if best is None:
            for index in pending:
                labels[index] = next_label
                next_label += 1
            break
        _, index, label = best
        labels[index] = label
        pending.remove(index)
    return labels


def cluster_faces(embeddings, photos, distance_threshold=DEFAULT_DISTANCE):
    from sklearn.cluster import AgglomerativeClustering

    if len(embeddings) < 2:
        return np.zeros(len(embeddings), dtype=int), 0
    raw = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average",
                                  distance_threshold=distance_threshold).fit_predict(embeddings)
    before = conflict_count(raw, photos)
    return enforce_cannot_link(embeddings, photos, raw, 1.0 - distance_threshold), before


# ---------------------------------------------------------------- 成员统计与留一验证

def member_embeddings(member):
    return np.array([face["embedding"] for face in member["faces"]], dtype=np.float64).reshape(-1, 128)


def mean_pairwise(matrix):
    if len(matrix) < 2:
        return None
    similarity = matrix @ matrix.T
    upper = similarity[np.triu_indices(len(matrix), 1)]
    return float(upper.mean())


def refresh_member(member, photos):
    """Recompute prototype, intra-cluster similarity and the per-category attendance history."""
    matrix = member_embeddings(member)
    if len(matrix):
        member["prototype"] = rounded(unit(matrix.mean(axis=0)))
    intra = mean_pairwise(matrix)
    member["intra_sim"] = None if intra is None else round(intra, 4)
    member["count"] = len({face["photo"] for face in member["faces"]})
    valid = Counter(photo["category"] for photo in photos if photo["faces"] > 0)
    seen = defaultdict(set)
    for face in member["faces"]:
        seen[photos[face["photo"]]["category"]].add(face["photo"])
    history = {}
    for category in CATEGORIES + [OTHER_CATEGORY]:
        total = valid.get(category, 0)
        if not total and category == OTHER_CATEGORY:
            continue
        present = len(seen.get(category, ()))
        history[category] = {"present": present, "total": total, "rate_pct": round(100 * present / total, 1) if total else None}
    member["history"] = history
    member["categories"] = [category for category in CATEGORIES if seen.get(category)]
    member["photo_indices"] = sorted({face["photo"] for face in member["faces"]})
    all_valid = sum(valid.values())
    member["overall_rate_pct"] = round(100 * member["count"] / all_valid, 1) if all_valid else None
    return member


def evaluate(members, photos):
    """Cluster quality and leave-one-out prototype identification over members seen at least twice."""
    prototypes = np.array([member["prototype"] for member in members], dtype=np.float64).reshape(-1, 128)
    stats = {
        "photos_scanned": len(photos),
        "photos_with_faces": sum(photo["faces"] > 0 for photo in photos),
        "faces_detected": sum(photo["faces"] for photo in photos),
        "faces_in_members": sum(len(member["faces"]) for member in members),
        "members": len(members),
        "members_multi": sum(member["count"] >= 2 for member in members),
    }
    intra = [(member["intra_sim"], len(member["faces"])) for member in members if member.get("intra_sim") is not None]
    stats["intra_mean"] = round(sum(s * n for s, n in intra) / sum(n for _, n in intra), 4) if intra else None
    if len(prototypes) >= 2:
        similarity = prototypes @ prototypes.T
        off = similarity[~np.eye(len(prototypes), dtype=bool)]
        stats["inter_max"] = round(float(off.max()), 4)
        stats["inter_mean"] = round(float(off.mean()), 4)
        # Nearest other prototype for each member: a margin check on how separable the roster is.
        np.fill_diagonal(similarity, -1)
        stats["nearest_inter_mean"] = round(float(similarity.max(axis=1).mean()), 4)
    else:
        stats["inter_max"] = stats["inter_mean"] = stats["nearest_inter_mean"] = None
    trials = correct = accepted = 0
    for index, member in enumerate(members):
        matrix = member_embeddings(member)
        if len(matrix) < 2:
            continue
        for k in range(len(matrix)):
            rest = unit(np.delete(matrix, k, axis=0).mean(axis=0))
            scores = prototypes @ matrix[k]
            scores[index] = float(rest @ matrix[k])
            best = int(np.argmax(scores))
            trials += 1
            correct += best == index
            accepted += best == index and scores[best] >= SFACE_THRESHOLD
    stats["loo_trials"] = trials
    stats["loo_top1_pct"] = round(100 * correct / trials, 2) if trials else None
    stats["loo_accept_pct"] = round(100 * accepted / trials, 2) if trials else None
    return stats


# ---------------------------------------------------------------- 建库

def scan_photos(source):
    files = sorted(path for path in Path(source).rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)
    rows = []
    for path in files:
        relative = path.relative_to(source)
        category = relative.parts[0] if len(relative.parts) > 1 and relative.parts[0] in CATEGORIES else OTHER_CATEGORY
        rows.append((path, relative, category))
    order = {name: index for index, name in enumerate(CATEGORIES + [OTHER_CATEGORY])}
    rows.sort(key=lambda row: (order[row[2]], str(row[1]).lower()))
    return rows


def match_prototypes(old, new, minimum):
    """Hungarian matching of stored prototypes to new clusters; returns {old_index: new_index}."""
    if not old or not new:
        return {}
    from scipy.optimize import linear_sum_assignment

    similarity = np.array(old, dtype=np.float64) @ np.array(new, dtype=np.float64).T
    rows, cols = linear_sum_assignment(-similarity)
    return {int(r): int(c) for r, c in zip(rows, cols) if similarity[r, c] >= minimum}


def build_database(source=DEFAULT_SOURCE, distance_threshold=DEFAULT_DISTANCE, max_side=1600, min_count=2,
                   keep_singletons=False, log=print):
    source = Path(source)
    if not source.is_dir():
        raise FileNotFoundError(f"找不到班级照片目录 {source}")
    started = time.perf_counter()
    photos, faces = [], []
    with FACE_LOCK:
        for index, (path, relative, category) in enumerate(scan_photos(source)):
            image = read_image(path)
            rows, passes = detect_faces(image, max_side=max_side)
            in_category = sum(photo["category"] == category for photo in photos) + 1
            photos.append({"index": index, "path": relative.as_posix(), "category": category,
                           "label": f"{category} · 合照 {in_category:02d}", "width": image.shape[1], "height": image.shape[0],
                           "faces": len(rows), "passes": passes})
            for row in rows:
                row["photo"] = index
                faces.append(row)
            log(f"  [{index + 1:02d}] {category} {relative.name[:14]:<14} {image.shape[1]}×{image.shape[0]}  人脸 {len(rows):>2}"
                + ("（小脸二次检测）" if passes == 2 else ""))
    if not faces:
        raise RuntimeError("全部照片均未检出合格人脸")
    embeddings = np.array([face["embedding"] for face in faces])
    photo_ids = [face["photo"] for face in faces]
    labels, conflicts_before = cluster_faces(embeddings, photo_ids, distance_threshold)

    groups = defaultdict(list)
    for index, label in enumerate(labels):
        groups[int(label)].append(index)
    kept = []
    singles_dropped = 0
    for indices in groups.values():
        count = len({photo_ids[i] for i in indices})
        best = max(faces[i]["quality"] for i in indices)
        if count >= min_count or (keep_singletons and best >= 0.6):
            kept.append(indices)
        else:
            singles_dropped += 1
    edits = read_json(EDITS_PATH, {})
    excluded = edits.get("excluded", [])
    prototypes = [unit(embeddings[indices].mean(axis=0)) for indices in kept]
    removed = set(match_prototypes([row["prototype"] for row in excluded], prototypes, 0.6).values())
    kept = [indices for index, indices in enumerate(kept) if index not in removed]
    # Replay merges confirmed by hand: both halves are re-found by prototype and joined unless they share a photo.
    replayed = 0
    for row in edits.get("merged", []):
        prototypes = [unit(embeddings[indices].mean(axis=0)) for indices in kept]
        found = match_prototypes([row["target"], row["source"]], prototypes, 0.6)
        if len(found) == 2 and found[0] != found[1]:
            target, source = kept[found[0]], kept[found[1]]
            if row.get("force") or not {photo_ids[i] for i in target} & {photo_ids[i] for i in source}:
                target.extend(source)
                kept.remove(source)
                replayed += 1
    kept.sort(key=lambda indices: (-len({photo_ids[i] for i in indices}), -len(indices)))

    AVATAR_DIR.mkdir(parents=True, exist_ok=True)
    for stale in AVATAR_DIR.glob("M*.jpg"):  # cluster avatars only; R*.jpg belong to live registrations
        stale.unlink()
    members = []
    for rank, indices in enumerate(kept, start=1):
        member_id = f"M{rank:02d}"
        best = sorted(indices, key=lambda i: faces[i]["quality"], reverse=True)[:3]
        samples = []
        for k, i in enumerate(best):
            name = f"{member_id}_{k}.jpg"
            write_jpeg(AVATAR_DIR / name, faces[i]["aligned"])
            samples.append({"file": name, "quality": round(faces[i]["quality"], 4), "photo": faces[i]["photo"]})
        member = {
            "id": member_id, "name": f"成员-{rank:02d}", "source": "cluster", "samples": samples,
            "faces": [{"photo": faces[i]["photo"], "box": [round(v, 1) for v in faces[i]["box"]],
                       "score": round(faces[i]["score"], 4), "quality": round(faces[i]["quality"], 4),
                       "embedding": rounded(faces[i]["embedding"])} for i in indices],
        }
        members.append(refresh_member(member, photos))

    # Carry over hand-edited names by prototype similarity so re-running never loses them.
    names = read_json(NAMES_PATH, {}).get("names", {})
    entries = [entry for entry in names.values() if entry.get("prototype") and entry.get("name")]
    carried = match_prototypes([entry["prototype"] for entry in entries], [m["prototype"] for m in members], 0.55)
    for old, new in carried.items():
        members[new]["name"] = entries[old]["name"]
    for row in edits.get("registered", []):
        members.append(registered_member(row, photos, len(members)))
    database = {
        "version": 1, "built_at": datetime.now().isoformat(timespec="seconds"), "source_root": str(source),
        "categories": CATEGORIES, "photos": photos, "members": members,
        "params": {"detector": "YuNet 2023mar", "recognizer": "SFace 2021dec (128D, L2)", "max_side": max_side,
                   "min_face_px": MIN_FACE, "min_score": MIN_SCORE, "linkage": "average", "metric": "cosine",
                   "distance_threshold": distance_threshold, "similarity_threshold": round(1 - distance_threshold, 3),
                   "min_count": min_count, "keep_singletons": keep_singletons},
    }
    stats = evaluate(members, photos)
    stats.update({"clusters_raw": len(groups), "conflicts_before": conflicts_before,
                  "conflicts_after": conflict_count(labels, photo_ids), "fragments_dropped": singles_dropped,
                  "names_carried": len(carried), "excluded_by_user": len(removed), "merges_replayed": replayed,
                  "build_seconds": round(time.perf_counter() - started, 1)})
    database["cluster_stats"] = stats
    write_json(DB_PATH, database)
    save_names(database)
    return database, embeddings, photo_ids


def sweep(embeddings, photo_ids, photos_meta, thresholds, min_count=2):
    """Quick threshold sweep printed by the build script to justify the chosen distance threshold."""
    rows = []
    for threshold in thresholds:
        labels, before = cluster_faces(embeddings, photo_ids, threshold)
        groups = defaultdict(list)
        for index, label in enumerate(labels):
            groups[int(label)].append(index)
        members = []
        for indices in groups.values():
            if len({photo_ids[i] for i in indices}) >= min_count:
                members.append(refresh_member({"faces": [{"photo": photo_ids[i], "embedding": embeddings[i]} for i in indices]},
                                              photos_meta))
        stats = evaluate(members, photos_meta)
        rows.append((threshold, len(groups), before, stats))
    return rows


# ---------------------------------------------------------------- 数据库存取

_CACHE = {"mtime": None, "db": None}


def load_db(required=True):
    with STORE_LOCK:
        try:
            mtime = DB_PATH.stat().st_mtime_ns
        except OSError:
            if required:
                raise HTTPException(404, "班级出勤库尚未建立：请在本机运行 python backend/build_class_attendance.py")
            return None
        if _CACHE["mtime"] != mtime:
            _CACHE["db"] = read_json(DB_PATH, None)
            _CACHE["mtime"] = mtime
        if _CACHE["db"] is None and required:
            raise HTTPException(500, "班级出勤库 db.json 无法解析，请重新运行建库脚本")
        return _CACHE["db"]


def save_db(database):
    with STORE_LOCK:
        database["cluster_stats"].update(evaluate(database["members"], database["photos"]))
        write_json(DB_PATH, database)
        _CACHE["db"], _CACHE["mtime"] = database, DB_PATH.stat().st_mtime_ns
        save_names(database)


def save_names(database):
    """custom_names.json keeps every non-default name together with its prototype for rebuilds."""
    names = {member["id"]: {"name": member["name"], "prototype": member["prototype"]}
             for member in database["members"]
             if member.get("source") == "cluster" and not re.fullmatch(r"成员-\d+", member["name"])}
    write_json(NAMES_PATH, {"version": 1, "names": names})


def registered_member(row, photos, position):
    member = {"id": row["id"], "name": row["name"], "source": "registered",
              "samples": [{"file": row["avatar"], "quality": 1.0, "photo": None}], "faces": [],
              "prototype": row["embedding"], "registered_at": row.get("registered_at")}
    refresh_member(member, photos)
    member["prototype"] = row["embedding"]
    member["count"] = 0
    return member


def class_ready():
    return DB_PATH.is_file() and all(path.is_file() for path in face_weight_paths())


# ---------------------------------------------------------------- 访问控制

LOCAL_ORIGIN = re.compile(r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$")
ALLOWED_ORIGINS = {value.strip().rstrip("/") for value in
                   os.environ.get("CV_CLASS_ORIGINS", "https://favorites-zhaoy.github.io").split(",") if value.strip()}


def local_only(request: Request):
    """The API sends CORS * for the public labs. Class data additionally requires a trusted page origin."""
    origin = request.headers.get("origin")
    if origin and not (LOCAL_ORIGIN.match(origin) or origin.rstrip("/") in ALLOWED_ORIGINS):
        raise HTTPException(403, "班级出勤库仅允许本机页面或已授权的课程站点访问")


router = APIRouter(prefix="/api/ch6/class", dependencies=[Depends(local_only)])


def avatar_b64(file):
    path = AVATAR_DIR / file
    try:
        return "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode("ascii")
    except OSError:
        return None


def member_card(member):
    return {
        "id": member["id"], "name": member["name"], "count": member["count"], "source": member.get("source", "cluster"),
        "categories": member.get("categories", []), "history": member.get("history", {}),
        "intra_sim": member.get("intra_sim"), "overall_rate_pct": member.get("overall_rate_pct"),
        "photo_indices": member.get("photo_indices", []),
        "avatar_b64s": [image for image in (avatar_b64(sample["file"]) for sample in member["samples"][:3]) if image],
    }


def merge_suggestions(members, minimum=0.45, limit=12):
    """Prototype pairs that look alike and never appear in the same photo: likely one person split in two."""
    clustered = [member for member in members if member.get("source") == "cluster"]
    if len(clustered) < 2:
        return []
    prototypes = np.array([member["prototype"] for member in clustered], dtype=np.float64)
    similarity = prototypes @ prototypes.T
    rows = []
    for i in range(len(clustered)):
        for j in range(i + 1, len(clustered)):
            if similarity[i, j] >= minimum and not set(clustered[i]["photo_indices"]) & set(clustered[j]["photo_indices"]):
                big, small = sorted((clustered[i], clustered[j]), key=lambda m: -m["count"])
                rows.append({"target_id": big["id"], "source_id": small["id"], "cosine": round(float(similarity[i, j]), 4)})
    return sorted(rows, key=lambda row: -row["cosine"])[:limit]


@router.get("/summary")
def summary():
    database = load_db()
    photos = database["photos"]
    return {
        "merge_suggestions": merge_suggestions(database["members"]),
        "built_at": database["built_at"], "params": database["params"], "cluster_stats": database["cluster_stats"],
        "categories": CATEGORIES,
        "photos": [{"index": p["index"], "category": p["category"], "label": p["label"], "faces": p["faces"],
                    "width": p["width"], "height": p["height"]} for p in photos],
        "category_photos": {c: sum(p["category"] == c for p in photos) for c in CATEGORIES + [OTHER_CATEGORY]},
        "members": [member_card(member) for member in database["members"]],
        "reference_threshold": SFACE_THRESHOLD,
    }


class RenameRequest(BaseModel):
    member_id: str = Field(max_length=16)
    new_name: str = Field(min_length=1, max_length=24)


def find_member(database, member_id):
    for member in database["members"]:
        if member["id"] == member_id:
            return member
    raise HTTPException(404, f"成员 {member_id} 不存在")


@router.post("/rename")
def rename(request: RenameRequest):
    name = request.new_name.strip()
    if not name or any(ch in name for ch in "<>\"'`\\/\r\n\t"):
        raise HTTPException(400, "姓名不能为空，也不能包含尖括号、引号、斜杠或换行")
    with STORE_LOCK:
        database = load_db()
        if any(m["name"] == name and m["id"] != request.member_id for m in database["members"]):
            raise HTTPException(409, f"名册中已有「{name}」，如是同一人请使用合并")
        member = find_member(database, request.member_id)
        member["name"] = name
        if member.get("source") == "registered":
            edits = read_json(EDITS_PATH, {})
            for row in edits.get("registered", []):
                if row["id"] == member["id"]:
                    row["name"] = name
            write_json(EDITS_PATH, edits)
        save_db(database)
    return {"ok": True, "member": member_card(member)}


class MergeRequest(BaseModel):
    source_id: str = Field(max_length=16)
    target_id: str = Field(max_length=16)
    force: bool = False


@router.post("/merge")
def merge(request: MergeRequest):
    if request.source_id == request.target_id:
        raise HTTPException(400, "不能把成员合并到自身")
    with STORE_LOCK:
        database = load_db()
        source = find_member(database, request.source_id)
        target = find_member(database, request.target_id)
        if "registered" in (source.get("source"), target.get("source")):
            raise HTTPException(400, "现场注册成员没有合照出勤记录，不参与合并；可直接删除后重新注册")
        shared = set(source["photo_indices"]) & set(target["photo_indices"])
        if shared and not request.force:
            labels = "、".join(database["photos"][i]["label"] for i in sorted(shared))
            raise HTTPException(409, f"两人同时出现在 {labels} 中，按同图互斥约束不可能是同一人（确需合并请勾选强制）")
        edits = read_json(EDITS_PATH, {})
        edits.setdefault("merged", []).append({"target": target["prototype"], "source": source["prototype"], "force": bool(shared),
                                               "merged_at": datetime.now().isoformat(timespec="seconds")})
        write_json(EDITS_PATH, edits)
        target["faces"].extend(source["faces"])
        target["samples"] = sorted(target["samples"] + source["samples"], key=lambda row: -row["quality"])[:3]
        keep = {row["file"] for row in target["samples"]}
        for row in source["samples"]:
            if row["file"] not in keep:
                (AVATAR_DIR / row["file"]).unlink(missing_ok=True)
        refresh_member(target, database["photos"])
        database["members"].remove(source)
        database["cluster_stats"]["manual_merges"] = database["cluster_stats"].get("manual_merges", 0) + 1
        save_db(database)
    return {"ok": True, "member": member_card(target), "cluster_stats": database["cluster_stats"]}


@router.delete("/member/{member_id}")
def delete_member(member_id: str):
    with STORE_LOCK:
        database = load_db()
        member = find_member(database, member_id)
        database["members"].remove(member)
        for row in member["samples"]:
            (AVATAR_DIR / row["file"]).unlink(missing_ok=True)
        edits = read_json(EDITS_PATH, {})
        if member.get("source") == "registered":
            edits["registered"] = [row for row in edits.get("registered", []) if row["id"] != member_id]
        else:
            # Remember the cluster so a rebuild does not bring the noise cluster back.
            edits.setdefault("excluded", []).append({"prototype": member["prototype"], "deleted_at": datetime.now().isoformat(timespec="seconds")})
        write_json(EDITS_PATH, edits)
        database["cluster_stats"]["manual_deletes"] = database["cluster_stats"].get("manual_deletes", 0) + 1
        save_db(database)
    return {"ok": True, "deleted": member_id, "cluster_stats": database["cluster_stats"]}


class RegisterRequest(BaseModel):
    name: str = Field(min_length=1, max_length=24)
    image: str = Field(max_length=12_000_000)


@router.post("/register")
def register(request: RegisterRequest):
    name = request.name.strip()
    if not name or any(ch in name for ch in "<>\"'`\\/\r\n\t"):
        raise HTTPException(400, "姓名不能为空，也不能包含尖括号、引号、斜杠或换行")
    image = decode_upload(request.image)
    with FACE_LOCK:
        faces, _ = detect_faces(image, max_side=1280, retry_side=None, min_score=0.7)
    if not faces:
        raise HTTPException(422, "照片中未检出清晰正脸，请正对镜头、保证光线后重试")
    face = max(faces, key=lambda row: (row["box"][2] - row["box"][0]) * (row["box"][3] - row["box"][1]))
    with STORE_LOCK:
        database = load_db()
        if any(m["name"] == name for m in database["members"]):
            raise HTTPException(409, f"名册中已有「{name}」")
        prototypes = [(m, float(face["embedding"] @ np.array(m["prototype"]))) for m in database["members"]]
        similar = max(prototypes, key=lambda row: row[1]) if prototypes else None
        serial = 1 + max([int(m["id"][1:]) for m in database["members"] if m["id"].startswith("R")] or [0])
        member_id = f"R{serial:02d}"
        avatar = f"{member_id}_0.jpg"
        write_jpeg(AVATAR_DIR / avatar, face["aligned"])
        row = {"id": member_id, "name": name, "embedding": rounded(face["embedding"]), "avatar": avatar,
               "registered_at": datetime.now().isoformat(timespec="seconds")}
        edits = read_json(EDITS_PATH, {})
        edits.setdefault("registered", []).append(row)
        write_json(EDITS_PATH, edits)
        member = registered_member(row, database["photos"], len(database["members"]))
        database["members"].append(member)
        save_db(database)
    warning = None
    if similar and similar[1] >= 0.45:
        warning = f"与库内「{similar[0]['name']}」余弦相似度 {similar[1]:.3f}，可能是同一人；如重复可删除其一"
    return {"ok": True, "member": member_card(member), "faces_in_photo": len(faces), "warning": warning,
            "aligned_crop": encode_jpeg(face["aligned"])}


class RollcallRequest(BaseModel):
    image: str = Field(max_length=12_000_000)
    threshold: float = Field(SFACE_THRESHOLD, ge=0.1, le=0.95)


@lru_cache(maxsize=32)
def font(size):
    for name in ("msyhbd.ttc", "msyh.ttc", "simhei.ttf", "NotoSansCJK-Regular.ttc", "PingFang.ttc"):
        for folder in (Path("C:/Windows/Fonts"), Path("/usr/share/fonts/opentype/noto"), Path("/System/Library/Fonts")):
            if (folder / name).is_file():
                return ImageFont.truetype(str(folder / name), size)
    return ImageFont.load_default()


def annotate(image, faces, decisions, limit=1600):
    scale = min(1.0, limit / max(image.shape[:2]))
    canvas = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image.copy()
    picture = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(picture)
    largest = max(12, round(picture.width / 70))
    line = max(2, round(picture.width / 500))
    for face, decision in zip(faces, decisions):
        x1, y1, x2, y2 = (value * scale for value in face["box"])
        color = (22, 163, 74) if decision["accepted"] else (225, 29, 72)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=line)
        radius = max(1.5, (x2 - x1) / 28)
        for (px, py), dot in zip(face["landmarks"], LANDMARK_COLORS):
            draw.ellipse([px * scale - radius, py * scale - radius, px * scale + radius, py * scale + radius], fill=dot)
        # Small faces in dense group photos get a smaller label without the score (scores stay in the roster lists).
        typeface = font(int(min(largest, max(11, (x2 - x1) * 0.34))))
        name = decision["name"] if decision["accepted"] else "Unknown"
        text = f"{name} {decision['score']:.2f}" if x2 - x1 >= 64 else name
        left, top, right, bottom = draw.textbbox((0, 0), text, font=typeface)
        width, height = right - left + 6, bottom - top + 6
        ty = y1 - height if y1 - height >= 0 else y2
        draw.rectangle([x1, ty, x1 + width, ty + height], fill=color)
        draw.text((x1 + 3, ty + 3 - top), text, font=typeface, fill=(255, 255, 255))
    out = cv2.cvtColor(np.asarray(picture), cv2.COLOR_RGB2BGR)
    return encode_jpeg(out, 88)


def assign(gain):
    """Maximum-weight one-to-one assignment: Hungarian (SciPy) or a greedy fallback on the largest gains."""
    try:
        from scipy.optimize import linear_sum_assignment
    except ImportError:
        pairs, rows, cols = [], set(), set()
        for flat in np.argsort(-gain, axis=None):
            r, c = divmod(int(flat), gain.shape[1])
            if gain[r, c] > 0 and r not in rows and c not in cols:
                pairs.append((r, c))
                rows.add(r)
                cols.add(c)
        return pairs
    rows, cols = linear_sum_assignment(-gain)
    return list(zip(rows.tolist(), cols.tolist()))


@router.post("/rollcall")
def rollcall(request: RollcallRequest):
    started = time.perf_counter()
    database = load_db()
    members = database["members"]
    if not members:
        raise HTTPException(409, "班级名册为空，请先建库或注册成员")
    image = decode_upload(request.image)
    with FACE_LOCK:
        faces, passes = detect_faces(image)
    threshold = request.threshold
    prototypes = np.array([member["prototype"] for member in members], dtype=np.float64)
    features = np.array([face["embedding"] for face in faces], dtype=np.float64).reshape(-1, 128)
    similarity = features @ prototypes.T if len(faces) else np.zeros((0, len(members)))
    # One-to-one assignment: maximise the summed margin above T so two faces can never sign in the same member.
    gain = np.where(similarity >= threshold, similarity - threshold + 1e-6, 0.0)
    assigned = {r: c for r, c in assign(gain) if similarity[r, c] >= threshold} if len(faces) else {}
    nearest = similarity.argmax(axis=1) if len(faces) else np.array([], dtype=int)
    naive = Counter(int(c) for r, c in enumerate(nearest) if similarity[r, c] >= threshold)
    duplicates = sum(count - 1 for count in naive.values() if count > 1)
    decisions, present, unknown = [], [], []
    for index, face in enumerate(faces):
        best = int(nearest[index]) if len(members) else -1
        if index in assigned:
            member = members[assigned[index]]
            score = float(similarity[index, assigned[index]])
            decisions.append({"accepted": True, "name": member["name"], "score": score})
            present.append({"id": member["id"], "name": member["name"], "score": round(score, 4),
                            "box": [round(v, 1) for v in face["box"]], "crop": encode_jpeg(face["aligned"])})
        else:
            score = float(similarity[index, best]) if best >= 0 else 0.0
            decisions.append({"accepted": False, "name": "Unknown", "score": score})
            unknown.append({"box": [round(v, 1) for v in face["box"]], "best_score": round(score, 4),
                            "best_name": members[best]["name"] if best >= 0 else None,
                            "reason": "低于阈值" if score < threshold else "一对一分配中让给更相似的人脸",
                            "crop": encode_jpeg(face["aligned"])})
    present_ids = {row["id"] for row in present}
    absent = [{"id": m["id"], "name": m["name"], "count": m["count"],
               "avatar": avatar_b64(m["samples"][0]["file"]) if m["samples"] else None}
              for m in members if m["id"] not in present_ids]
    present.sort(key=lambda row: -row["score"])
    return {
        "annotated_image": annotate(image, faces, decisions), "width": image.shape[1], "height": image.shape[0],
        "faces_detected": len(faces), "detect_passes": passes, "threshold": threshold,
        "present_members": present, "absent_members": absent, "unknown_faces": unknown,
        "roster_size": len(members), "attendance_rate_pct": round(100 * len(present) / len(members), 1),
        "duplicate_claims_prevented": duplicates, "assignment": "匈牙利一对一最优分配",
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
    }


@router.get("/sample_photo/{index}")
def sample_photo(index: int, max_side: int = 1920):
    """Return one local activity photo as a data URL. 1920 px keeps the ~30 px faces of the 70-person photo above
    the 24 px minimum; at 1280 px most of them would be filtered before recognition."""
    database = load_db()
    photos = database["photos"]
    if not 0 <= index < len(photos):
        raise HTTPException(404, "没有这张活动合照")
    photo = photos[index]
    path = Path(database["source_root"]) / photo["path"]
    try:
        image = read_image(path)
    except (OSError, ValueError) as error:
        raise HTTPException(404, "本机原始活动照片已移动或删除") from error
    scale = min(1.0, max(320, min(max_side, 1920)) / max(image.shape[:2]))
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return {"index": index, "category": photo["category"], "label": photo["label"], "faces": photo["faces"],
            "image": encode_jpeg(image, 86), "width": image.shape[1], "height": image.shape[0]}
