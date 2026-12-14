import type { Point, Tracker, TrackingReplay } from '../types/advancedExperiments'

const cross = (a: Point, b: Point, p: Point) => (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])

function inside(point: Point, polygon: Point[]) {
  let hit = false
  for (let index = 0; index < polygon.length; index++) {
    const [x1, y1] = polygon[index]
    const [x2, y2] = polygon[(index + 1) % polygon.length]
    if ((y1 > point[1]) !== (y2 > point[1]) && point[0] < x1 + (x2 - x1) * (point[1] - y1) / (y2 - y1)) hit = !hit
  }
  return hit
}

export type TrackEvent = { time: number; frame: number; track: number; kind: 'forward' | 'backward' | 'enter' | 'exit' }

export function trackEvents(replay: TrackingReplay, tracker: Tracker, line: [Point, Point] | null, polygon: Point[]): TrackEvent[] {
  const events: TrackEvent[] = []
  const tracks = new Map<number, { frame: number; inZone: boolean; stable?: { point: Point; side: number; frame: number } }>()
  const lineLength = line ? Math.hypot(line[1][0] - line[0][0], line[1][1] - line[0][1]) : 0
  replay.frames.forEach((frame, index) => {
    for (const track of frame[tracker]) {
      const [x1, , x2, y2] = track.box
      const point: Point = [(x1 + x2) / (2 * replay.width), y2 / replay.height]
      const last = tracks.get(track.id)
      const previous = last && index - last.frame <= 2 ? last : undefined
      const inZone = polygon.length >= 3 && inside(point, polygon)
      const push = (kind: TrackEvent['kind']) => events.push({ time: frame.time, frame: index, track: track.id, kind })
      if (previous && inZone !== previous.inZone) push(inZone ? 'enter' : 'exit')
      let stable = previous?.stable
      if (line && lineLength > 0.01) {
        const side = cross(...line, point) / lineLength
        if (Math.abs(side) > 0.006) {
          if (stable && index - stable.frame <= 6 && Math.sign(side) !== Math.sign(stable.side)) {
            const start = cross(stable.point, point, line[0])
            const end = cross(stable.point, point, line[1])
            if (start * end <= 0) push(side > 0 ? 'forward' : 'backward')
          }
          stable = { point, side, frame: index }
        }
      }
      tracks.set(track.id, { frame: index, inZone, stable })
    }
  })
  return events
}

export function jointAngle([first, middle, last]: Array<Point | null>) {
  if (!first || !middle || !last) return null
  const a: Point = [first[0] - middle[0], first[1] - middle[1]]
  const b: Point = [last[0] - middle[0], last[1] - middle[1]]
  const length = Math.hypot(...a) * Math.hypot(...b)
  if (length < 1e-8) return null
  const cosine = (a[0] * b[0] + a[1] * b[1]) / length
  return Math.acos(Math.max(-1, Math.min(1, cosine))) * 180 / Math.PI
}

export function repetitionFrames(values: Array<number | null>, low: number, high: number) {
  let ready = false
  let bent = false
  const frames: number[] = []
  values.forEach((angle, index) => {
    if (angle === null) {
      ready = false
      bent = false
    } else if (angle >= high) {
      if (bent) frames.push(index)
      ready = true
      bent = false
    } else if (ready && angle <= low) {
      bent = true
    }
  })
  return frames
}

/** COCO-17 骨架连线及按身体部位的配色：躯干 / 左臂 / 右臂 / 左腿 / 右腿 / 头部。 */
export const COCO_LIMBS: Array<[number, number, string]> = [
  [5, 6, '#7340A9'], [5, 11, '#7340A9'], [6, 12, '#7340A9'], [11, 12, '#7340A9'],
  [5, 7, '#1D4ED8'], [7, 9, '#1D4ED8'], [6, 8, '#DB2777'], [8, 10, '#DB2777'],
  [11, 13, '#0891B2'], [13, 15, '#0891B2'], [12, 14, '#D97706'], [14, 16, '#D97706'],
  [0, 1, '#65A30D'], [0, 2, '#65A30D'], [1, 3, '#65A30D'], [2, 4, '#65A30D'],
]
