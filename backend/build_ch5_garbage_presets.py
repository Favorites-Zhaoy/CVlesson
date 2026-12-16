"""Generate the chapter's offline presets using local YOLO and CLIP weights."""

import json
import os
from pathlib import Path

# The build must fail on missing weights instead of downloading them.
os.environ["HF_HUB_OFFLINE"] = "1"

from advanced import decode_image_rgb
from ch3_clip import clip_cached
from ch5_garbage import (BINS, DEFAULT_MODEL, DEVICE, decide_items, detect_candidates,
                         filter_candidates, score_clip_crops)

import cv2

OUTPUT = Path(__file__).resolve().parents[1] / "public" / "experiments" / "ch5" / "garbage"
CONF_FLOOR = .12
SCENES = (
    ("crusher_can", "压缩仓易拉罐", "竞赛实机", "可乐罐横放在反光的实机压缩仓内，识别为金属罐器，进入可回收物仓。", "metal"),
    ("plastic_group", "多件废塑料瓶", "测试集实拍", "四个变形塑料瓶分别匹配测试集标注，展示多目标抓取队列。", "none"),
    ("moldy_orange", "发霉橙子", "验证集实拍", "发霉的橙子识别为厨余果蔬，进入厨余垃圾仓。", "none"),
    ("glass_group", "绿色玻璃杯", "验证集实拍", "后方玻璃杯在默认门控下需要复核。开启多模态补盲，观察 CLIP 如何帮助它通过分拣门控。", "none"),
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
        candidates, elapsed_ms = detect_candidates(image, DEFAULT_MODEL, CONF_FLOOR)
        kept = filter_candidates(candidates, .25, .45)
        # Export default boxes together, then score the rest for slider changes in offline mode.
        default_ids = {id(row) for row in kept}
        clip_ms = score_clip_crops(image, kept)
        clip_ms += score_clip_crops(image, [row for row in candidates if id(row) not in default_ids])
        if not kept or any(row["clip_probs"] is None for row in candidates):
            raise RuntimeError(f"{filename} 必须有默认检出，且每个候选框都需要 CLIP 裁剪得分。")
        models = {DEFAULT_MODEL: {"candidates": candidates, "elapsed_ms": elapsed_ms, "clip_ms": round(clip_ms, 2), "device": DEVICE}}
        vision = decide_items(kept, width, height, .55, .15)
        fused = decide_items(kept, width, height, .55, .15, True, hint)
        labels = "、".join(f"{row['label']} {row['score']:.3f}" for row in kept)
        changes = "、".join(f"{row['label']}改判{BINS[row['fused_bin']][0]}" for row in fused if row["bin_corrected"]) or "无"
        print(f"{title} [{DEFAULT_MODEL}] 导出 {len(candidates)} 个含 CLIP 分数的候选框"
              f"，默认检出 {len(kept)} 框：{labels}。单视觉 {summary(vision, False)}，融合 {summary(fused, True)}，"
              f"救回 {sum(row['rescued'] for row in fused)}，仓位改判：{changes}。"
              f"YOLO {elapsed_ms:.1f} ms / CLIP {clip_ms:.1f} ms", flush=True)
        presets.append({"id": scene_id, "title": title, "scene_tag": tag, "description": description,
                        "recommended_hint": hint, "image": f"garbage/{filename}", "width": width, "height": height,
                        "models": models})
    target = OUTPUT / "presets.json"
    target.write_text(json.dumps({"conf_floor": CONF_FLOOR, "presets": presets},
                                 ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"已生成 {target}（{len(presets)} 张样图，{DEVICE}）", flush=True)


if __name__ == "__main__":
    main()
