import type { JointFrame, Point } from '../types/advancedExperiments'
import { jointAngle } from './courseLabMath'

export const DANCE_JOINTS = {
  左肩: [11, 5, 7], 右肩: [12, 6, 8],
  左肘: [5, 7, 9], 右肘: [6, 8, 10],
  左膝: [11, 13, 15], 右膝: [12, 14, 16],
} as const

export type JointName = keyof typeof DANCE_JOINTS
export type DanceAngle = JointName | '躯干'
type Pose = JointFrame['filtered']
const jointNames = Object.keys(DANCE_JOINTS) as JointName[]
const mirrorIndex = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
const coreLimbs = [
  [5, 7, '左肩', '上臂'], [6, 8, '右肩', '上臂'],
  [7, 9, '左肘', '前臂'], [8, 10, '右肘', '前臂'],
  [11, 13, '左膝', '大腿'], [12, 14, '右膝', '大腿'],
  [13, 15, '左膝', '小腿'], [14, 16, '右膝', '小腿'],
] as const

export function midpoint(a: Point | null, b: Point | null): Point | null {
  return a && b ? [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2] : null
}

function direction(a: Point | null, b: Point | null): Point | null {
  if (!a || !b) return null
  const dx = b[0] - a[0], dy = b[1] - a[1]
  const length = Math.hypot(dx, dy)
  return length > 1e-8 ? [dx / length, dy / length] : null
}

function torso(points: Pose) {
  const up = direction(midpoint(points[11], points[12]), midpoint(points[5], points[6]))
  return up ? Math.atan2(up[0], -up[1]) * 180 / Math.PI : null
}

export function poseAngles(points: Pose): Record<DanceAngle, number | null> {
  const angle = (name: JointName) => jointAngle(DANCE_JOINTS[name].map(index => points[index]))
  const lean = torso(points)
  return {
    左肩: angle('左肩'), 右肩: angle('右肩'), 左肘: angle('左肘'), 右肘: angle('右肘'),
    左膝: angle('左膝'), 右膝: angle('右膝'), 躯干: lean === null ? null : Math.abs(lean),
  }
}

export function elevatedAngle(name: DanceAngle, value: number) {
  if (name === '躯干') return value > 25
  if (name.endsWith('肩')) return value > 120
  return name.endsWith('膝') && value < 110
}

export interface DanceFeedback {
  score: number | null
  flagged: Array<[number, number]>
  hints: string[]
}

export function compareDancePose(reference: Pose, webcam: Pose): DanceFeedback {
  // Mirror the camera horizontally and match the dancer's visible side to the user's opposite anatomical side.
  const mirrored = mirrorIndex.map((index): Point | null => {
    const point = webcam[index]
    return point && [-point[0], point[1]]
  })
  const wanted = poseAngles(reference)
  const actual = poseAngles(mirrored)
  const errors = jointNames.flatMap(name => {
    const a = wanted[name], b = actual[name]
    return a === null || b === null ? [] : [Math.abs(a - b)]
  })
  const similarities: number[] = []
  const flagged: DanceFeedback['flagged'] = []
  const hints: Array<{ error: number; part: string; text: string }> = []
  for (const [a, b, joint, limb] of coreLimbs) {
    const desired = direction(reference[a], reference[b])
    const observed = direction(mirrored[a], mirrored[b])
    if (!desired || !observed) continue
    const cosine = Math.max(-1, Math.min(1, desired[0] * observed[0] + desired[1] * observed[1]))
    const error = Math.acos(cosine) * 180 / Math.PI
    similarities.push(Math.max(0, cosine))
    if (error <= 25) continue
    flagged.push([mirrorIndex[a], mirrorIndex[b]])
    const side = joint.startsWith('左') ? '右' : '左'
    const targetAngle = wanted[joint], currentAngle = actual[joint]
    const delta = targetAngle === null || currentAngle === null ? 0 : targetAngle - currentAngle
    let text: string
    if (limb === '上臂' && Math.abs(delta) >= 12) {
      text = `${side}臂${delta > 0 ? '抬高' : '放低'}约 ${Math.round(Math.abs(delta))}°`
    } else if ((limb === '前臂' || limb === '小腿') && Math.abs(delta) >= 12) {
      text = `${side}${limb === '前臂' ? '肘' : '膝'}${delta > 0 ? '再伸直一点' : '再弯曲一点'}`
    } else {
      const [dx, dy] = [desired[0] - observed[0], desired[1] - observed[1]]
      const toward = Math.abs(dx) >= Math.abs(dy) ? (dx > 0 ? '画面右侧' : '画面左侧') : (dy > 0 ? '下' : '上')
      text = `${side}${limb}往${toward}移一点`
    }
    hints.push({ error, part: side + (limb.endsWith('臂') ? '臂' : '腿'), text })
  }
  const targetLean = torso(reference), currentLean = torso(mirrored)
  if (targetLean !== null && currentLean !== null) {
    const delta = ((targetLean - currentLean + 540) % 360) - 180
    if (Math.abs(delta) > 20) {
      const text = Math.abs(targetLean) + 12 < Math.abs(currentLean) ? '上身再挺直一点'
        : `上身再向画面${delta > 0 ? '右' : '左'}侧倾一点`
      hints.push({ error: Math.abs(delta), part: '躯干', text })
    }
  }
  if (similarities.length < 4 || errors.length < 3) return { score: null, flagged: [], hints: [] }
  const mean = (values: number[]) => values.reduce((sum, value) => sum + value, 0) / values.length
  const score = Math.round(100 * (.65 * mean(similarities) + .35 * (1 - mean(errors) / 180)))
  const used = new Set<string>()
  const tips = hints.sort((a, b) => b.error - a.error).filter(hint => {
    if (used.has(hint.part)) return false
    used.add(hint.part)
    return true
  }).slice(0, 2).map(hint => hint.text)
  return { score, flagged, hints: tips }
}
