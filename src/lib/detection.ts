import type { Box } from '../types/advancedExperiments'

export interface Candidate { box: Box; score: number; label: string; new_from_tiles?: boolean }

export function iou(a: Box, b: Box) {
  const w = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]))
  const h = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]))
  const inter = w * h
  const union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
  return union > 0 ? inter / union : 0
}

/** 置信度过滤 + 按类别 NMS：同类框按分数降序，抑制与已保留框 IoU 超过阈值的候选。 */
export function filterAndSuppress(candidates: Candidate[], confidence: number, nmsIou: number): Candidate[] {
  const sorted = candidates.filter(row => row.score >= confidence).sort((a, b) => b.score - a.score)
  const kept: Candidate[] = []
  for (const row of sorted) {
    if (!kept.some(other => other.label === row.label && iou(other.box, row.box) > nmsIou)) kept.push(row)
  }
  return kept
}

export function classCounts(boxes: Candidate[]) {
  const counts = new Map<string, number>()
  boxes.forEach(row => counts.set(row.label, (counts.get(row.label) ?? 0) + 1))
  return [...counts.entries()].sort((a, b) => b[1] - a[1])
}
