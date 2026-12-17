import { useEffect, useMemo, useRef, useState } from 'react'
import { jointAngle } from '../../lib/courseLabMath'
import { DANCE_JOINTS, type JointName } from '../../lib/dancePose'
import type { JointReplay, Point } from '../../types/advancedExperiments'
import { drawPose } from './poseOverlay'
import { chipButton, frameUrls, Playback, useFrameImages, usePlayback } from './shared'
import { TimelineCanvas } from './TimelineCanvas'

export function PoseSmoothingReplay({ replay }: { replay: JointReplay }) {
  const { width, height, fps, frames } = replay
  const urls = useMemo(() => frameUrls('ch8', 'joint_frames', frames.length), [frames.length])
  const { images, loaded } = useFrameImages(urls)
  const player = usePlayback(frames.length, fps)
  const [joint, setJoint] = useState<JointName>('左膝')
  const [raw, setRaw] = useState(true)
  const [filtered, setFiltered] = useState(true)
  const canvas = useRef<HTMLCanvasElement>(null)
  const jointIndices = DANCE_JOINTS[joint]
  const current = frames[player.index]
  const curves = useMemo(() => [
    { label: '原始观测', color: '#C45218', dashed: true, values: frames.map(frame => jointAngle(jointIndices.map(index => frame.raw[index]))) },
    { label: '定参卡尔曼滤波', color: '#1D4ED8', values: frames.map(frame => jointAngle(jointIndices.map(index => frame.filtered[index]))) },
  ], [frames, jointIndices])

  useEffect(() => {
    const node = canvas.current
    const context = node?.getContext('2d')
    if (!node || !context) return
    const image = images.current[player.index]
    if (image?.complete && image.naturalWidth) context.drawImage(image, 0, 0, node.width, node.height)
    else {
      context.fillStyle = '#ECE8DD'
      context.fillRect(0, 0, node.width, node.height)
      context.font = '15px sans-serif'
      context.fillStyle = '#161615'
      context.fillText(`正在读取视频帧 ${loaded}/${frames.length}`, 12, 24)
    }
    const transform = ([x, y]: Point): Point => [x / width * node.width, y / height * node.height]
    if (filtered) drawPose(context, current.filtered, { transform, color: '#285BFF', highlight: jointIndices[1] })
    if (raw) drawPose(context, current.raw, { transform, raw: true })
  }, [current, filtered, frames.length, height, images, jointIndices, loaded, player.index, raw, width])

  const seek = (index: number) => { player.setPlaying(false); player.setIndex(index) }
  return <div className="space-y-3">
    <div className="flex flex-wrap items-center gap-2 text-xs">
      <strong>pose.mp4（{frames.length} 帧）</strong>
      {(Object.keys(DANCE_JOINTS) as JointName[]).map(name => <button key={name} type="button"
        className={chipButton} aria-pressed={joint === name} onClick={() => setJoint(name)}>{name}</button>)}
      <label><input type="checkbox" checked={raw} onChange={event => setRaw(event.target.checked)} /> 原始观测（橙色虚线）</label>
      <label><input type="checkbox" checked={filtered} onChange={event => setFiltered(event.target.checked)} /> 定参卡尔曼滤波（蓝色实线）</label>
    </div>
    <canvas ref={canvas} width={840} height={Math.round(840 * height / width)} role="img"
      aria-label="pose.mp4 上的原始骨架和卡尔曼平滑骨架" className="block w-full border border-[#161615]" />
    <Playback length={frames.length} fps={fps} player={player} caption={`第 ${current.frame + 1} 帧`} />
    <TimelineCanvas label={`${joint}关节角度`} curves={curves}
      fps={fps} index={player.index} max={180} unit="°" onSeek={seek} />
  </div>
}
