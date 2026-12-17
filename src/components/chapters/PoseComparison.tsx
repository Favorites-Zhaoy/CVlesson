import { useEffect, useMemo, useRef } from 'react'
import { COCO_LIMBS } from '../../lib/courseLabMath'
import type { Point, PoseComparisonReplay, PoseYoloReplay } from '../../types/advancedExperiments'
import { ExperimentResource, frameUrls, Playback, strokePath, useFrameImages, usePlayback } from '../live/shared'

const PERSON_COLORS = ['#1D4ED8', '#FF4D00', '#10963F', '#7340A9', '#D97706', '#0891B2', '#DB2777', '#65A30D']

function SkeletonCanvas({ people, picture, width, height, label }: { people: Array<Array<Point | null>>; picture?: HTMLImageElement; width: number; height: number; label: string }) {
  const canvas = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const node = canvas.current
    const context = node?.getContext('2d')
    if (!node || !context) return
    if (picture?.complete && picture.naturalWidth) context.drawImage(picture, 0, 0, node.width, node.height)
    else { context.fillStyle = '#ECE8DD'; context.fillRect(0, 0, node.width, node.height) }
    const scale = ([x, y]: Point): Point => [(x / width) * node.width, (y / height) * node.height]
    people.forEach((joints, index) => {
      const color = PERSON_COLORS[index % PERSON_COLORS.length]
      context.strokeStyle = color
      context.fillStyle = color
      context.lineWidth = 2.5
      for (const [a, b] of COCO_LIMBS) {
        const p = joints[a], q = joints[b]
        if (p && q) strokePath(context, [scale(p), scale(q)])
      }
      for (const joint of joints) {
        if (!joint) continue
        const [x, y] = scale(joint)
        context.beginPath()
        context.arc(x, y, 2.6, 0, Math.PI * 2)
        context.fill()
      }
    })
  })
  return <canvas ref={canvas} width={480} height={Math.round(480 * height / width)} role="img" aria-label={label} className="block w-full border border-[#161615]" />
}

/** AlphaPose / OpenPose / YOLOv8n-Pose 同帧回放，底图为 pose.mp4 的同一采样帧。 */
export function PoseComparison() {
  return <ExperimentResource<PoseComparisonReplay> chapter="ch8" filename="pose-comparison.json">{replay =>
    <ExperimentResource<PoseYoloReplay> chapter="ch8" filename="pose-yolov8.json">{yolo => <PosePlayer replay={replay} yolo={yolo} />}</ExperimentResource>}
  </ExperimentResource>
}

function PosePlayer({ replay, yolo }: { replay: PoseComparisonReplay; yolo: PoseYoloReplay }) {
  const player = usePlayback(replay.frames.length, replay.fps)
  const urls = useMemo(() => frameUrls('ch8', 'pose_cmp_frames', replay.frames.length), [replay.frames.length])
  const { images, loaded } = useFrameImages(urls)
  const current = replay.frames[player.index]
  const picture = loaded ? images.current[player.index] : undefined
  const panels = [
    { key: 'alpha', title: 'AlphaPose · 自顶向下', people: current.alpha },
    { key: 'openpose', title: 'OpenPose BODY_25 · 自底向上', people: current.openpose },
    { key: 'yolo', title: 'YOLOv8n-Pose · 单阶段', people: yolo.frames[player.index]?.people ?? [] },
  ]
  return <div className="space-y-3">
    <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
      {panels.map(panel => <figure key={panel.key} className="space-y-1">
        <SkeletonCanvas people={panel.people} picture={picture} width={replay.width} height={replay.height} label={`${panel.title} 骨架`} />
        <figcaption className="flex justify-between font-mono-tech text-[11px]"><span className="font-bold">{panel.title}</span><span>{panel.people.length} 人</span></figcaption>
      </figure>)}
    </div>
    <Playback length={replay.frames.length} fps={replay.fps} player={player} caption={`pose.mp4 第 ${player.index * 3} 帧（${loaded}/${urls.length} 帧已载入）`} />
    <p className="text-xs text-[#52514E]">三栏同步展示同一采样帧，统一绘制三种方法共有的 COCO-17 关节点。颜色用于区分各栏中的不同人体。</p>
  </div>
}
