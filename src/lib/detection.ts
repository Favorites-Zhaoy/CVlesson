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

/** 与 tasks.ch5_tiles 相同的贪心匹配：只统计目标类别，按分数从高到低与 IoU ≥ 0.5 的未匹配真值配对。 */
export function matchTruth(boxes: Candidate[], truth: Box[], label = 'cat', minimum = 0.5) {
  const unmatched = new Set(truth.map((_, index) => index))
  const pairs = new Map<number, number>()
  boxes.map((row, index) => ({ row, index }))
    .filter(({ row }) => row.label === label)
    .sort((a, b) => b.row.score - a.row.score)
    .forEach(({ row, index }) => {
      let best = -1, bestIou = 0
      unmatched.forEach(t => { const value = iou(row.box, truth[t]); if (value > bestIou) { bestIou = value; best = t } })
      if (best >= 0 && bestIou >= minimum) { pairs.set(index, best); unmatched.delete(best) }
    })
  const targets = boxes.filter(row => row.label === label).length
  return { pairs, missed: [...unmatched].sort((a, b) => a - b), tp: pairs.size, fp: targets - pairs.size, fn: unmatched.size }
}

export function classCounts(boxes: Candidate[]) {
  const counts = new Map<string, number>()
  boxes.forEach(row => counts.set(row.label, (counts.get(row.label) ?? 0) + 1))
  return [...counts.entries()].sort((a, b) => b[1] - a[1])
}
