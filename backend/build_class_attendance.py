"""从「德 / 智 / 体 / 美 / 劳」活动合照离线建立班级出勤库（仅存本机，不入 Git）。

    python backend/build_class_attendance.py [--source <照片目录>] [--threshold 0.60] [--keep-singletons]

流程：YuNet 检测（长边 ≤ 1600 px，密集小脸自动二次检测）→ 过滤宽高 < 24 px 或置信度 < 0.78 的人脸 →
SFace 五点对齐 112×112 + 128D L2 特征 → 余弦距离平均链接层次聚类 → 同图互斥约束拆分 → 过滤只出现一次的碎片 →
原型、代表头像、德智体美劳出勤史 → 留一原型验证。结果写入 backend/data/class_attendance/（.gitignore 已忽略）。
已有 custom_names.json 中手动修改的姓名按原型相似度自动沿用；manual_edits.json 记录的手动合并会重放，删除的噪声簇不会再回来。
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from class_attendance import (  # noqa: E402
    CATEGORIES, DATA_DIR, DB_PATH, DEFAULT_DISTANCE, DEFAULT_SOURCE, AVATAR_DIR, build_database, sweep,
)


def percent(value):
    return "—" if value is None else f"{value:.2f}%"


def number(value):
    return "—" if value is None else f"{value:.3f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default=str(DEFAULT_SOURCE), help="活动合照根目录（含 德/智/体/美/劳 子目录）")
    parser.add_argument("--threshold", type=float, default=DEFAULT_DISTANCE, help="平均链接余弦距离阈值（默认 0.60，即相似度 ≥ 0.40）")
    parser.add_argument("--max-side", type=int, default=1600, help="检测时长边上限（像素）")
    parser.add_argument("--min-count", type=int, default=2, help="保留成员所需的最少出现照片数")
    parser.add_argument("--keep-singletons", action="store_true", help="同时保留只出现一次但清晰度高的人脸")
    parser.add_argument("--no-sweep", action="store_true", help="跳过阈值扫描表")
    args = parser.parse_args()

    print(f"扫描 {args.source}")
    database, embeddings, photo_ids = build_database(args.source, args.threshold, args.max_side, args.min_count, args.keep_singletons)
    stats = database["cluster_stats"]
    members = database["members"]

    if not args.no_sweep:
        print("\n阈值扫描（平均链接 + 同图互斥，成员 = 出现 ≥ 2 张合照的簇）")
        print(f"{'距离阈值':>8} {'原始簇':>6} {'同图冲突':>8} {'成员':>5} {'簇内均值':>8} {'簇间最大':>8} {'留一 Top-1':>10}")
        for threshold, raw, conflicts, row in sweep(embeddings, photo_ids, database["photos"],
                                                     [0.54, 0.56, 0.58, 0.60, 0.62, 0.64, 0.66], args.min_count):
            mark = " ←" if abs(threshold - args.threshold) < 1e-9 else ""
            print(f"{threshold:>10.2f} {raw:>8} {conflicts:>10} {row['members']:>7} {number(row['intra_mean']):>10}"
                  f" {number(row['inter_max']):>10} {percent(row['loo_top1_pct']):>12}{mark}")

    print("\n================ 班级出勤库建库结果 ================")
    print(f"活动照片          {stats['photos_scanned']} 张（含人脸 {stats['photos_with_faces']} 张）")
    for category in CATEGORIES:
        photos = [p for p in database["photos"] if p["category"] == category]
        print(f"  {category}：{len(photos)} 张，含人脸 {sum(p['faces'] > 0 for p in photos)} 张，人脸 {sum(p['faces'] for p in photos)} 个")
    others = [p for p in database["photos"] if p["category"] not in CATEGORIES]
    if others:
        print(f"  其他（根目录）：{len(others)} 张，人脸 {sum(p['faces'] for p in others)} 个")
    print(f"有效人脸          {stats['faces_detected']} 个（宽高 ≥ 24 px，置信度 ≥ 0.78）")
    print(f"层次聚类原始簇    {stats['clusters_raw']} 个；同图冲突 {stats['conflicts_before']} → {stats['conflicts_after']}")
    print(f"识别成员          {stats['members']} 人（出现 ≥ 2 张：{stats['members_multi']} 人；丢弃碎片簇 {stats['fragments_dropped']} 个）")
    print(f"簇内平均余弦      {number(stats['intra_mean'])}")
    print(f"簇间原型余弦      最大 {number(stats['inter_max'])} · 平均 {number(stats['inter_mean'])} · 最近邻平均 {number(stats['nearest_inter_mean'])}")
    print(f"留一原型验证      Top-1 {percent(stats['loo_top1_pct'])}（{stats['loo_trials']} 次），且超过 0.363 阈值 {percent(stats['loo_accept_pct'])}")
    if stats.get("names_carried"):
        print(f"沿用手动姓名      {stats['names_carried']} 个")
    if stats.get("merges_replayed"):
        print(f"重放手动合并      {stats['merges_replayed']} 次")
    if stats.get("excluded_by_user"):
        print(f"按用户删除记录过滤 {stats['excluded_by_user']} 个噪声簇")
    print(f"耗时              {stats['build_seconds']} s")

    print("\n成员出勤（按出现次数）")
    for member in members[:60]:
        marks = "".join(category if category in member["categories"] else "·" for category in CATEGORIES)
        intra = "  —  " if member["intra_sim"] is None else f"{member['intra_sim']:.3f}"
        print(f"  {member['id']}  {member['name']:<10} 合照 {member['count']:>2} 张  {marks}  簇内 {intra}")

    avatars = len(list(AVATAR_DIR.glob("*.jpg")))
    print(f"\n已写入 {DB_PATH}（{DB_PATH.stat().st_size / 1024:.0f} KB）与 {avatars} 张对齐头像")
    print(f"数据目录 {DATA_DIR} 已被 .gitignore 忽略，请勿复制到 public/。")


if __name__ == "__main__":
    main()
