import type { GarbageBinKey, GarbageCandidate, GarbageDecision, GarbageDetectResponse, GarbageItem, GarbagePreset, GarbageScores, GarbageSettings, MaterialHintKey } from '../types/advancedExperiments'
import { filterAndSuppress } from './detection'

export const GARBAGE_BINS = {
  recyclable: { label: '可回收物', color: '#1D4ED8', tip: '清空残留并保持干燥后投至可回收物仓。' },
  hazardous: { label: '有害垃圾', color: '#E11D48', tip: '保留包装并防止破损、漏液，单独投至有害垃圾仓。' },
  kitchen: { label: '厨余垃圾', color: '#047857', tip: '先沥干水分并去除外包装，再投至厨余垃圾仓。' },
  other: { label: '其他垃圾', color: '#52514E', tip: '倒净残留后投至其他垃圾仓，碎片先包好。' },
} satisfies Record<GarbageBinKey, { label: string; color: string; tip: string }>

export const BIN_KEYS = Object.keys(GARBAGE_BINS) as GarbageBinKey[]
const SAFETY_ORDER: Record<GarbageBinKey, number> = { hazardous: 0, recyclable: 1, kitchen: 2, other: 3 }
const SENSOR_PRIORS: Record<Exclude<MaterialHintKey, 'none'>, GarbageScores> = {
  metal: { recyclable: .72, hazardous: .20, kitchen: .02, other: .06 },
  plastic_paper: { recyclable: .62, hazardous: .05, kitchen: .03, other: .30 },
  organic_wet: { recyclable: .04, hazardous: .02, kitchen: .82, other: .12 },
  battery_chem: { recyclable: .08, hazardous: .84, kitchen: .02, other: .06 },
}

const distribution = (value: (bin: GarbageBinKey) => number): GarbageScores => ({
  recyclable: value('recyclable'), hazardous: value('hazardous'), kitchen: value('kitchen'), other: value('other'),
})

function visionProbabilities(row: GarbageCandidate): GarbageScores {
  const assigned: Partial<GarbageScores> = { [row.vision_bin]: row.score }
  if (row.second_bin !== null) assigned[row.second_bin] = (assigned[row.second_bin] ?? 0) + row.second_score
  const values = Object.values(assigned)
  const rest = Math.max(0, 1 - values.reduce((sum, value) => sum + value, 0)) / (BIN_KEYS.length - values.length)
  const scores = distribution(bin => assigned[bin] ?? rest)
  const total = BIN_KEYS.reduce((sum, bin) => sum + scores[bin], 0)
  return distribution(bin => scores[bin] / total)
}

// Equations 3-1 and 3-2, matching backend/ch5_garbage.py.
export function decideGarbageItem(row: GarbageCandidate, width: number, height: number, settings: GarbageSettings): GarbageItem {
  const { multimodal, material_hint, tau_c, tau_d } = settings
  const gate = (score: number, margin: number): GarbageDecision => score < tau_c || margin < tau_d ? 'review' : 'auto_sort'
  const vision = visionProbabilities(row)
  const visionMargin = Math.max(0, row.score - row.second_score)
  const visionDecision = gate(row.score, visionMargin)
  const clip = multimodal ? row.clip_probs : null
  const sensor = multimodal && material_hint !== 'none' ? SENSOR_PRIORS[material_hint] : null
  const rawV = multimodal ? Math.min(.72, Math.max(.30, .25 + .50 * row.score)) : 1
  const rawC = clip ? 1 - rawV : 0
  const rawS = sensor ? .28 : 0
  const total = rawV + rawC + rawS
  const weights = { vision: rawV / total, clip: rawC / total, sensor: rawS / total }
  const fused = distribution(bin => weights.vision * vision[bin] + weights.clip * (clip?.[bin] ?? 0) + weights.sensor * (sensor?.[bin] ?? 0))
  const [fusedBin, second] = [...BIN_KEYS].sort((a, b) => fused[b] - fused[a])
  const fusedScore = fused[fusedBin]
  const fusedMargin = fusedScore - fused[second]
  const fusedDecision = gate(fusedScore, fusedMargin)
  const [x1, y1, x2, y2] = row.box
  const size: GarbageItem['size'] = [(x2 - x1) / width, (y2 - y1) / height]
  return { ...row, vision_probs: vision, vision_margin: visionMargin, vision_decision: visionDecision,
    uncertain: visionDecision === 'review', decision: visionDecision, weights, fused_probs: fused,
    fused_bin: fusedBin, fused_score: fusedScore, fused_margin: fusedMargin, fused_decision: fusedDecision,
    rescued: multimodal && visionDecision === 'review' && fusedDecision === 'auto_sort', bin_corrected: multimodal && fusedBin !== row.vision_bin,
    center: [(x1 + x2) / (2 * width), (y1 + y2) / (2 * height)], size, gripper_mm: Math.floor(25 + 70 * Math.min(1, ...size) + .5) }
}

export function planGarbageGrasps(items: GarbageItem[], multimodal: boolean) {
  return items.map((row, index) => ({
    row, index, bin: multimodal ? row.fused_bin : row.vision_bin,
    score: multimodal ? row.fused_score : row.score, decision: multimodal ? row.fused_decision : row.vision_decision,
  })).sort((a, b) => Number(a.decision === 'review') - Number(b.decision === 'review') || SAFETY_ORDER[a.bin] - SAFETY_ORDER[b.bin] || b.score - a.score)
    .map(({ row, index, bin, decision }, order) => ({ step: order + 1, item_index: index, label: row.label, bin, decision,
      center: row.center, gripper_mm: row.gripper_mm, tip: bin === row.vision_bin ? row.tip : GARBAGE_BINS[bin].tip,
      action: decision === 'auto_sort' ? `抓取并投至${GARBAGE_BINS[bin].label}仓` : '暂停抓取，人工复核' }))
}

export function replayGarbagePreset(preset: GarbagePreset, settings: GarbageSettings): GarbageDetectResponse {
  const { width, height } = preset
  const { model, multimodal, material_hint } = settings
  const record = preset.models[model]
  const items = filterAndSuppress(record.candidates, settings.conf, settings.nms_iou)
    .map(candidate => decideGarbageItem(multimodal ? candidate : {
      ...candidate, clip_probs: null, clip_top_bin: null, clip_top_score: null,
    }, width, height, settings))
  return { width, height, model, multimodal, material_hint, device: record.device, elapsed_ms: record.elapsed_ms,
    clip_ms: multimodal ? record.clip_ms : 0, items, grasp_queue: planGarbageGrasps(items, multimodal) }
}
