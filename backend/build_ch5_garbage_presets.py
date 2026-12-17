"""Generate the chapter's offline presets using local YOLO and CLIP weights."""

import json
import os
from pathlib import Path

# The build must fail on missing weights instead of downloading them.
os.environ["HF_HUB_OFFLINE"] = "1"

from advanced import decode_image_rgb
from ch3_clip import clip_cached
from ch5_garbage import (BINS, CLIP_BATCH_SIZE, DEFAULT_MODEL, DEVICE, decide_items, detect_candidates,
                         filter_candidates, score_clip_crops)

import cv2

OUTPUT = Path(__file__).resolve().parents[1] / "public" / "experiments" / "ch5" / "garbage"
CONF_FLOOR = .12
SCENES = (
    ("mixed_bin", "满盘混投", "桶内顶视",
     "托盘内混有药板、电池、纸杯、砖块和鹅卵石。CLIP 让一个低分候选通过有害垃圾门控，其余低分或语义相近的候选仍需复核。"),
    ("after_pick", "夹取后复检", "桶内顶视",
     "纸杯夹走后，托盘还剩电池、药板和砖块。对比 YOLO 原判与 CLIP 修缮，查看被错分为塑料玩具的候选如何调整到有害垃圾仓。"),
    ("arm_occluded", "机械臂半遮挡", "硬件传感边界",
     "机械臂入场后大面积遮挡托盘，默认阈值下无检出。将 Conf 调至 0.15 可查看低分候选，完整复检还需实机 4×4 材质传感阵列与多帧观测。"),
    ("crusher_can", "不锈钢压缩仓", "反光金属边界",
     "强反光下默认阈值无检出。将 Conf 调至 0.15，可看到易拉罐被 YOLO 低分误判为插头电线，CLIP 提升可回收物融合分。可点选「金属感应」比较材质先验的作用。"),
)


def clip_candidates(candidates):
    default = filter_candidates(candidates, .25, .45)
    if len(default) > CLIP_BATCH_SIZE:
        raise RuntimeError("默认检出的候选框数量超过单批 CLIP 预算。")
    # Score default detections first, then cover candidates visible when NMS changes in the UI.
    visible = filter_candidates(candidates, CONF_FLOOR, .45)
    visible_ids = {id(row) for iou in range(15, 86)
                   for row in filter_candidates(candidates, CONF_FLOOR, iou / 100)}
    prioritized = {id(row): row for row in default + visible + candidates if id(row) in visible_ids}
    return default, list(prioritized.values())[:CLIP_BATCH_SIZE]


def summary(items, multimodal):
    prefix = "fused" if multimodal else "vision"
    auto = sum(row[f"{prefix}_decision"] == "auto_sort" for row in items)
    return f"自动 {auto} / 复核 {len(items) - auto}"


def main():
    if not clip_cached():
        raise RuntimeError("缺少本机 CLIP ViT-B/32 缓存，无法生成离线样图。")
    presets = []
    for scene_id, title, tag, description in SCENES:
        filename = f"sample_{scene_id}.jpg"
        image = cv2.cvtColor(decode_image_rgb((OUTPUT / filename).read_bytes()), cv2.COLOR_RGB2BGR)
        height, width = image.shape[:2]
        candidates, elapsed_ms = detect_candidates(image, DEFAULT_MODEL, CONF_FLOOR)
        kept, crops = clip_candidates(candidates)
        clip_ms = score_clip_crops(image, crops)
        if any(row["clip_probs"] is None for row in crops):
            raise RuntimeError(f"{filename} 的选定裁剪框缺少 CLIP 得分。")
        models = {DEFAULT_MODEL: {"candidates": candidates, "elapsed_ms": elapsed_ms, "clip_ms": clip_ms, "device": DEVICE}}
        vision = decide_items(kept, width, height, .55, .15)
        fused = decide_items(kept, width, height, .55, .15, True)
        labels = "、".join(f"{row['label']} {row['score']:.3f}" for row in kept) or "无"
        changes = "、".join(f"{row['label']}改判{BINS[row['fused_bin']][0]}" for row in fused if row["bin_corrected"]) or "无"
        print(f"{title} [{DEFAULT_MODEL}] 导出 {len(candidates)} 个候选框（{len(crops)} 个有 CLIP 分数）"
              f"，默认检出 {len(kept)} 框：{labels}。单视觉 {summary(vision, False)}，融合 {summary(fused, True)}，"
              f"救回 {sum(row['rescued'] for row in fused)}，仓位改判：{changes}。"
              f"YOLO {elapsed_ms:.1f} ms / CLIP {clip_ms:.1f} ms", flush=True)
        presets.append({"id": scene_id, "title": title, "scene_tag": tag, "description": description,
                        "recommended_hint": "none", "image": f"garbage/{filename}", "width": width, "height": height,
                        "models": models})
    target = OUTPUT / "presets.json"
    target.write_text(json.dumps({"conf_floor": CONF_FLOOR, "presets": presets},
                                 ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"已生成 {target}（{len(presets)} 张样图，{DEVICE}）", flush=True)


if __name__ == "__main__":
    main()
