"""Generate the chapter's offline presets using local YOLO and CLIP weights."""

import json
import os
from pathlib import Path

# The build must fail on missing weights instead of downloading them.
os.environ["HF_HUB_OFFLINE"] = "1"

from advanced import decode_image_rgb
from ch3_clip import clip_cached
from ch5_garbage import (BINS, CLIP_LIMIT, DEVICE, MODEL_PATHS, decide_items, detect_candidates,
                         filter_candidates, score_clip_crops)

import cv2

OUTPUT = Path(__file__).resolve().parents[1] / "public" / "experiments" / "ch5" / "garbage"
CONF_FLOOR = .12
SCENES = (
    ("mixed_bin", "满盘混投", "桶内顶视", "纸杯、药板、电池与砖石同处一桶，可观察同一画面内的仓位判定。", "none"),
    ("after_pick", "夹取后复检", "分拣中途", "夹走纸杯后再次拍摄，检查仍留在桶内的目标。", "none"),
    ("arm_occluded", "机械臂半遮挡", "抓取前遮挡", "机械臂进入画面并遮住部分目标，可降低 Conf 观察候选框和复核门控。", "none"),
    ("crusher_can", "压缩仓易拉罐", "金属反光", "可乐罐位于反光的金属仓内，可对照纯视觉和加入金属先验后的仓位分数。", "metal"),
)


def summary(items, multimodal):
    prefix = "fused" if multimodal else "vision"
    auto = sum(row[f"{prefix}_decision"] == "auto_sort" for row in items)
    return f"自动 {auto} / 复核 {len(items) - auto}"


def main():
    if not clip_cached():
        raise RuntimeError("缺少本机 CLIP ViT-B/32 缓存，无法生成离线样图。")
    presets = []
    for scene_id, title, tag, description, hint in SCENES:
        filename = f"sample_{scene_id}.jpg"
        image = cv2.cvtColor(decode_image_rgb((OUTPUT / filename).read_bytes()), cv2.COLOR_RGB2BGR)
        height, width = image.shape[:2]
        models = {}
        for key in MODEL_PATHS:
            candidates, elapsed_ms = detect_candidates(image, key, CONF_FLOOR)
            # Reserve the crop budget for the strongest default-NMS boxes first.
            # Use spare slots for boxes that a looser browser IoU setting may retain.
            selected = filter_candidates(candidates, CONF_FLOOR, .45)[:CLIP_LIMIT]
            if len(selected) < CLIP_LIMIT:
                remaining = [row for row in candidates if row not in selected]
                selected += remaining[:CLIP_LIMIT - len(selected)]
            clip_ms = score_clip_crops(image, selected)
            if candidates and not any(row["clip_probs"] for row in candidates):
                raise RuntimeError(f"{filename} / {key} 未取得 CLIP 裁剪得分。")
            models[key] = {"candidates": candidates, "elapsed_ms": elapsed_ms, "clip_ms": clip_ms, "device": DEVICE}
            kept = filter_candidates(candidates, .25, .45)
            vision = decide_items(kept, width, height, .55, .15)
            fused = decide_items(kept, width, height, .55, .15, True, hint)
            labels = "、".join(f"{row['label']} {row['score']:.3f}" for row in kept) or "无"
            changes = "、".join(f"{row['label']}改判{BINS[row['fused_bin']][0]}" for row in fused if row["bin_corrected"]) or "无"
            print(f"{title} [{key}] 导出 {len(candidates)} 框（{sum(row['clip_probs'] is not None for row in candidates)} 框有 CLIP）"
                  f"，默认检出 {len(kept)} 框：{labels}。单视觉 {summary(vision, False)}，融合 {summary(fused, True)}，"
                  f"救回 {sum(row['rescued'] for row in fused)}，仓位改判：{changes}。"
                  f"YOLO {elapsed_ms:.1f} ms / CLIP {clip_ms:.1f} ms", flush=True)
        presets.append({"id": scene_id, "title": title, "scene_tag": tag, "description": description,
                        "recommended_hint": hint, "image": f"garbage/{filename}", "width": width, "height": height,
                        "models": models})
    target = OUTPUT / "presets.json"
    target.write_text(json.dumps({"conf_floor": CONF_FLOOR, "clip_limit": CLIP_LIMIT, "presets": presets},
                                 ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"已生成 {target}（{len(presets)} 张样图，{DEVICE}）", flush=True)


if __name__ == "__main__":
    main()
