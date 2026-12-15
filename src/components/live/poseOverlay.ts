import { COCO_LIMBS } from '../../lib/courseLabMath'
import { DANCE_JOINTS, elevatedAngle, midpoint, type DanceAngle } from '../../lib/dancePose'
import type { JointFrame, Point } from '../../types/advancedExperiments'
import { strokePath } from './shared'

export function drawPose(context: CanvasRenderingContext2D, points: JointFrame['filtered'], options: {
  raw?: boolean; color?: string; good?: boolean; flagged?: Array<[number, number]>
  highlight?: number; transform?: (point: Point) => Point
} = {}) {
  const { raw, color, good, flagged, highlight, transform = (point: Point) => point } = options
  const weight = Math.max(1, context.canvas.width / 480)
  context.lineCap = 'round'
  context.lineJoin = 'round'
  context.setLineDash(raw ? [5 * weight, 4 * weight] : [])
  // Draw the flagged limbs last so neighboring joints cannot cover the correction.
  for (const [a, b, limbColor] of COCO_LIMBS) {
    const p = points[a], q = points[b]
    if (!p || !q) continue
    context.strokeStyle = raw ? '#FF6A22' : good ? '#2EE88D' : color ?? limbColor
    context.lineWidth = (raw ? 1.6 : 2.8) * weight
    strokePath(context, [transform(p), transform(q)])
  }
  context.setLineDash([])
  context.strokeStyle = '#FF6900'
  context.lineWidth = 5.2 * weight
  for (const [a, b] of flagged ?? []) {
    const p = points[a], q = points[b]
    if (p && q) strokePath(context, [transform(p), transform(q)])
  }
  points.forEach((point, index) => {
    if (!point) return
    const [x, y] = transform(point)
    context.beginPath()
    context.arc(x, y, (index === highlight ? 4.8 : raw ? 1.35 : 2.2) * weight, 0, Math.PI * 2)
    context.fillStyle = raw ? '#FF6A22' : good ? '#2EE88D' : '#fff'
    context.fill()
    if (!raw) {
      context.strokeStyle = '#161615'
      context.lineWidth = weight
      context.stroke()
    }
  })
}

export function drawPoseAngles(context: CanvasRenderingContext2D, points: JointFrame['filtered'], angles: Record<DanceAngle, number | null>) {
  const weight = Math.max(1, Math.min(context.canvas.width, context.canvas.height) / 440)
  const yStep = 7 * weight
  context.font = `bold ${13 * weight}px system-ui`
  context.textBaseline = 'middle'
  for (const name of Object.keys(angles) as DanceAngle[]) {
    const value = angles[name]
    if (value === null) continue
    const point = name === '躯干' ? midpoint(points[5], points[6]) : points[DANCE_JOINTS[name][1]]
    if (!point) continue
    const text = `${name} ${Math.round(value)}°`
    const w = context.measureText(text).width + 8 * weight
    const x = Math.max(2, Math.min(context.canvas.width - w - 2, point[0] + (name.startsWith('左') ? 7 * weight : -w - 7 * weight)))
    const y = Math.max(yStep + 2, Math.min(context.canvas.height - yStep - 2, point[1] - (name === '躯干' ? 17 * weight : 0)))
    context.fillStyle = elevatedAngle(name, value) ? '#A4470A' : '#161615D9'
    context.fillRect(x, y - yStep - weight, w, 2 * (yStep + weight))
    context.fillStyle = '#fff'
    context.fillText(text, x + 4 * weight, y)
  }
}
