import { useEffect, useMemo, useRef, useState } from 'react'
import { Camera, RotateCcw, Square } from 'lucide-react'
import { postJson } from '../../lib/api'
import { COCO_LIMBS, jointAngle, repetitionFrames } from '../../lib/courseLabMath'
import type { JointReplay, Point } from '../../types/advancedExperiments'
import { BlueprintCard } from '../blueprint/BlueprintCard'
import { MetricTile } from '../experiments/VisualWidgets'
import { LiveStatusBanner, type BackendProps } from './LiveStatusBanner'
import { chipButton, EngineBadge, errorText, ExperimentResource, frameUrls, labButton, ModeTabs, Playback, SequenceUpload, StatusLine, strokePath, useFrameImages, usePlayback } from './shared'
import { captureFrame, overlayContext, useRateMeter, useSerialLoop, useWebcam, WebcamStage } from './webcam'

const JOINTS = { '左膝': [11, 13, 15], '右膝': [12, 14, 16], '左肘': [5, 7, 9], '右肘': [6, 8, 10], '左肩': [11, 5, 7], '右肩': [12, 6, 8] } as const
type JointName = keyof typeof JOINTS

export function Ch8LiveLab(props: BackendProps) {
  const ready = props.backend.status === 'online' && !!props.backend.capabilities?.ch8_pose
  const background = useMemo(() => frameUrls('ch8', 'joint_frames', 205), [])
  const [mode, setMode] = useState<'replay' | 'webcam'>('replay')
  return <div className="space-y-6">
    <LiveStatusBanner {...props}
      offline="离线回放：课程 pose.mp4 全部 205 帧作为底图，叠加上机 7-6 的 COCO-17 原始观测与逐关节卡尔曼滤波结果，同步绘制关节角度波形并自动计数屈伸。"
      online="后端在线：上传 15 秒内的短视频逐帧估计姿态（YOLOv8n-Pose）并做逐关节卡尔曼滤波；也可打开摄像头，单帧推理 + 会话级卡尔曼，实时计数并做跌倒预警。" />
    <ModeTabs label="姿态估计实验模式" value={mode} onChange={setMode} modes={[
      { id: 'replay', label: '课程视频回放 · 上传短视频', hint: 'pose.mp4 205 帧 · 离线可用' },
      { id: 'webcam', label: '实时摄像头姿态与计数', hint: 'Webcam Pose Live · 需本机后端' },
    ]} />
    {mode === 'replay' ? <BlueprintCard figNo="LIVE 08" tag="上机 7-6 · 关节点卡尔曼" title="真实视频画面上的骨架回放、原始 vs 滤波对比与动作计数" headerRight={<EngineBadge online={ready} offlineText="课程视频实测回放" />}>
      <ExperimentResource<JointReplay> chapter="ch8" filename="joints.json">{replay =>
        <SequenceUpload baseline={replay} baselineFrames={background} endpoint="/api/ch8/pose_frames" ready={ready} notReady="需要本机后端与 yolov8n-pose.pt；课程视频可直接回放。">
          {(result, frames) => <SkeletonReplay replay={result} frames={frames} />}
        </SequenceUpload>}
      </ExperimentResource>
    </BlueprintCard> : <WebcamPose ready={ready} online={props.backend.status === 'online'} />}
  </div>
}

function drawSkeleton(context: CanvasRenderingContext2D, points: Array<Point | null>, scale: (p: Point) => Point, style: 'raw' | 'filtered', highlight: readonly number[]) {
  context.setLineDash(style === 'raw' ? [5, 4] : [])
  context.lineWidth = style === 'raw' ? 2 : 4
  for (const [a, b, color] of COCO_LIMBS) {
    const p = points[a], q = points[b]
    if (!p || !q) continue
    context.strokeStyle = style === 'raw' ? '#FF4D00' : color
    strokePath(context, [scale(p), scale(q)])
  }
  context.setLineDash([])
  points.forEach((point, index) => {
    if (!point) return
    const [x, y] = scale(point)
    context.beginPath()
    context.arc(x, y, highlight.includes(index) ? 6 : style === 'raw' ? 2.5 : 3.5, 0, Math.PI * 2)
    context.fillStyle = style === 'raw' ? '#FF4D00' : highlight.includes(index) ? '#FFFFFF' : '#161615'
    context.fill()
    if (highlight.includes(index) && style === 'filtered') {
      context.lineWidth = 2
      context.strokeStyle = '#161615'
      context.stroke()
    }
  })
}

function SkeletonReplay({ replay, frames }: { replay: JointReplay; frames?: string[] }) {
  const { width, height, fps, model } = replay
  const player = usePlayback(replay.frames.length, Math.min(fps, 25))
  const [joint, setJoint] = useState<JointName>('左膝')
  const [showRaw, setShowRaw] = useState(true)
  const [showFiltered, setShowFiltered] = useState(true)
  const [countOn, setCountOn] = useState<'filtered' | 'raw'>('filtered')
  // 行走片段的膝角在 150°–180° 间周期变化，默认阈值取一个步态周期的屈伸幅度。
  const [low, setLow] = useState(155)
  const [high, setHigh] = useState(172)
  const canvas = useRef<HTMLCanvasElement>(null)
  const chart = useRef<HTMLCanvasElement>(null)
  const { images, loaded } = useFrameImages(frames)
  const angles = useMemo(() => ({
    raw: replay.frames.map(frame => jointAngle(JOINTS[joint].map(index => frame.raw[index]))),
    filtered: replay.frames.map(frame => jointAngle(JOINTS[joint].map(index => frame.filtered[index]))),
  }), [replay, joint])
  const repetitions = useMemo(() => repetitionFrames(angles[countOn], low, high), [angles, countOn, low, high])
  const current = replay.frames[player.index]

  useEffect(() => {
    const node = canvas.current
    const context = node?.getContext('2d')
    if (!node || !context) return
    const picture = images.current[player.index]
    context.clearRect(0, 0, node.width, node.height)
    if (picture?.complete && picture.naturalWidth) context.drawImage(picture, 0, 0, node.width, node.height)
    else {
      context.fillStyle = '#ECE8DD'
      context.fillRect(0, 0, node.width, node.height)
      context.fillStyle = '#52514E'
      context.font = '14px monospace'
      context.fillText(`正在载入视频帧 ${loaded}/${frames?.length ?? 0}…`, 16, 28)
    }
    const scale = ([x, y]: Point): Point => [(x / width) * node.width, (y / height) * node.height]
    if (showFiltered) drawSkeleton(context, current.filtered, scale, 'filtered', JOINTS[joint])
    if (showRaw) drawSkeleton(context, current.raw, scale, 'raw', JOINTS[joint])
    const angle = angles[countOn][player.index]
    context.fillStyle = 'rgba(22, 22, 21, 0.78)'
    context.fillRect(0, node.height - 26, node.width, 26)
    context.fillStyle = '#F6F4EE'
    context.font = '13px monospace'
    context.fillText(`第 ${current.frame + 1} 帧 · ${joint} ${angle === null ? '缺测' : `${angle.toFixed(1)}°`} · 已完成 ${repetitions.filter(index => index <= player.index).length} 次`, 10, node.height - 8)
  }, [current, showRaw, showFiltered, joint, width, height, images, loaded, frames, player.index, angles, countOn, repetitions])

  useEffect(() => {
    const node = chart.current
    const context = node?.getContext('2d')
    if (!node || !context) return
    const left = 34
    const count = replay.frames.length
    const x = (index: number) => left + (index / Math.max(1, count - 1)) * (node.width - left - 8)
    const y = (angle: number) => 10 + ((180 - angle) / 180) * (node.height - 26)
    context.fillStyle = '#FFFFFF'
    context.fillRect(0, 0, node.width, node.height)
    context.font = '10px monospace'
    context.fillStyle = '#52514E'
    context.strokeStyle = '#B9B4A6'
    context.setLineDash([4, 4])
    context.lineWidth = 1
    for (const angle of [low, high]) {
      context.fillText(`${angle}°`, 2, y(angle) + 3)
      strokePath(context, [[left, y(angle)], [node.width, y(angle)]])
    }
    context.setLineDash([])
    for (const [series, color, dashed] of [[angles.raw, '#FF4D00', true], [angles.filtered, '#1D4ED8', false]] as const) {
      context.strokeStyle = color
      context.lineWidth = dashed ? 1.3 : 2.2
      context.setLineDash(dashed ? [3, 2] : [])
      context.beginPath()
      series.forEach((angle, index) => {
        if (angle === null) return
        if (index === 0 || series[index - 1] === null) context.moveTo(x(index), y(angle))
        else context.lineTo(x(index), y(angle))
      })
      context.stroke()
    }
    context.setLineDash([])
    context.fillStyle = '#10B981'
    repetitions.forEach(index => { context.beginPath(); context.arc(x(index), y(high), 4, 0, Math.PI * 2); context.fill() })
    context.strokeStyle = '#161615'
    context.lineWidth = 1.5
    strokePath(context, [[x(player.index), 0], [x(player.index), node.height - 14]])
    context.fillStyle = '#52514E'
    context.fillText('帧号 →', node.width - 46, node.height - 3)
  }, [angles, high, low, player.index, replay.frames.length, repetitions])

  return <div className="space-y-4">
    <div className="flex flex-wrap items-center gap-2 text-xs">
      {model && <span className="border border-[#161615]/30 px-2 py-1 font-mono-tech">{model} · 跟踪单一主体</span>}
      {(Object.keys(JOINTS) as JointName[]).map(name => <button key={name} type="button" className={chipButton} aria-pressed={joint === name} onClick={() => setJoint(name)}>{name}</button>)}
      <span className="mx-1 h-5 w-px bg-[#161615]/30" />
      <label className="flex items-center gap-1.5"><input type="checkbox" checked={showRaw} onChange={event => setShowRaw(event.target.checked)} /><span className="text-[#FF4D00]">原始观测（橙虚线）</span></label>
      <label className="flex items-center gap-1.5"><input type="checkbox" checked={showFiltered} onChange={event => setShowFiltered(event.target.checked)} /><span className="text-[#1D4ED8]">卡尔曼滤波（彩色实线）</span></label>
    </div>
    <canvas ref={canvas} width={840} height={Math.round(840 * height / width)} role="img" aria-label="视频帧上的 COCO-17 骨架" className="block w-full border-[1.5px] border-[#161615]" />
    <Playback length={replay.frames.length} fps={Math.min(fps, 25)} player={player} caption={`${fps} FPS 视频${fps > 25 ? '，回放限速 25 FPS' : ''}`} />
    <div className="space-y-1">
      <div className="flex flex-wrap items-center justify-between gap-2 font-mono-tech text-[11px]">
        <span className="font-bold">{joint}角度时间波形（橙虚线 = 原始，蓝实线 = 卡尔曼；绿点 = 计数时刻）</span>
        <span className="flex gap-1.5">计数使用：{(['filtered', 'raw'] as const).map(value => <button key={value} type="button" className={chipButton} aria-pressed={countOn === value} onClick={() => setCountOn(value)}>{value === 'filtered' ? '滤波角度' : '原始角度'}</button>)}</span>
      </div>
      <canvas ref={chart} width={840} height={170} role="img" aria-label="关节角度时间曲线" className="block w-full border border-[#161615]/40" />
    </div>
    <div className="grid grid-cols-1 gap-3 sm:grid-cols-4">
      <label className="text-xs sm:col-span-1"><span className="font-mono-tech">屈曲阈值 ≤ {low}°</span><input className="bp-slider mt-2" type="range" min={40} max={high - 5} value={low} onChange={event => setLow(Number(event.target.value))} /></label>
      <label className="text-xs sm:col-span-1"><span className="font-mono-tech">伸展阈值 ≥ {high}°</span><input className="bp-slider bp-slider-cobalt mt-2" type="range" min={low + 5} max={180} value={high} onChange={event => setHigh(Number(event.target.value))} /></label>
      <MetricTile label="截至当前帧" value={`${repetitions.filter(index => index <= player.index).length} 次`} sub={`${joint}屈伸`} accent="signal" />
      <MetricTile label="全片计数" value={`${repetitions.length} 次`} sub={`原始 ${repetitionFrames(angles.raw, low, high).length} / 滤波 ${repetitionFrames(angles.filtered, low, high).length}`} accent="cobalt" />
    </div>
    <p className="text-xs leading-relaxed text-[#52514E]">伸展 → 屈曲 → 再次伸展记一次。原始观测缺失时计数状态复位；滤波轨迹在短暂缺测处用模型预测补齐，角度毛刺更少，因此原始与滤波两种计数可能不同。阈值规则只作演示，动作定位的正确性需要逐帧标注评估。</p>
  </div>
}

type PoseFrame = {
  raw: Array<Point | null>; filtered: Array<Point | null>; box: number[] | null; detected: boolean; persons: number
  torso_angle_deg: number | null; width: number; height: number; frame: number; model: string; elapsed_ms: number
}
type Sample = { raw: number | null; filtered: number | null; rep: boolean }

const EXERCISES = [
  { id: 'squat', label: '深蹲（膝角）', joint: '左膝', low: 100, high: 160 },
  { id: 'curl', label: '屈肘（肘角）', joint: '右肘', low: 60, high: 150 },
  { id: 'raise', label: '侧平举 / 抬臂（肩角）', joint: '左肩', low: 35, high: 80 },
] as const
const FALL_ANGLE = 55
const HISTORY = 60

function WebcamPose({ ready, online }: { ready: boolean; online: boolean }) {
  const webcam = useWebcam()
  const overlay = useRef<HTMLCanvasElement>(null)
  const chart = useRef<HTMLCanvasElement>(null)
  const session = useMemo(() => `cam-${Math.random().toString(36).slice(2, 10)}`, [])
  const resetNext = useRef(true)
  const counter = useRef({ ready: false, bent: false })
  const fallStreak = useRef(0)
  const [joint, setJoint] = useState<JointName>('左膝')
  const [low, setLow] = useState(100)
  const [high, setHigh] = useState(160)
  const [showRaw, setShowRaw] = useState(true)
  const [showFiltered, setShowFiltered] = useState(true)
  const [countOn, setCountOn] = useState<'filtered' | 'raw'>('filtered')
  const [history, setHistory] = useState<Sample[]>([])
  const [reps, setReps] = useState(0)
  const [pose, setPose] = useState<PoseFrame | null>(null)
  const [fall, setFall] = useState(false)
  const [error, setError] = useState('')
  const meter = useRateMeter()
  const live = webcam.state === 'live'

  function resetCount() {
    counter.current = { ready: false, bent: false }
    setReps(0)
    setHistory([])
  }
  function choose(exercise: (typeof EXERCISES)[number]) {
    setJoint(exercise.joint)
    setLow(exercise.low)
    setHigh(exercise.high)
    resetCount()
  }

  useSerialLoop(live && ready, async () => {
    const video = webcam.video.current
    const frame = video && captureFrame(video, 480, 0.72)
    if (!video || !frame) return
    const started = performance.now()
    const result = await postJson<PoseFrame>('/api/ch8/pose_frame', { image: frame.url, session_id: session, reset: resetNext.current })
    resetNext.current = false
    meter.tick(performance.now() - started)
    const context = overlayContext(overlay.current, video.videoWidth, video.videoHeight)
    if (context) {
      const scale = ([x, y]: Point): Point => [(x / result.width) * video.videoWidth, (y / result.height) * video.videoHeight]
      if (showFiltered) drawSkeleton(context, result.filtered, scale, 'filtered', JOINTS[joint])
      if (showRaw) drawSkeleton(context, result.raw, scale, 'raw', JOINTS[joint])
    }
    const angles = { raw: jointAngle(JOINTS[joint].map(index => result.raw[index])), filtered: jointAngle(JOINTS[joint].map(index => result.filtered[index])) }
    const angle = angles[countOn]
    const state = counter.current
    let rep = false
    // Same rule as repetitionFrames(): extension -> flexion -> extension counts once; a missing joint resets the state.
    if (angle === null) { state.ready = false; state.bent = false }
    else if (angle >= high) { rep = state.bent; state.ready = true; state.bent = false }
    else if (state.ready && angle <= low) state.bent = true
    if (rep) setReps(value => value + 1)
    fallStreak.current = result.torso_angle_deg !== null && result.torso_angle_deg > FALL_ANGLE ? fallStreak.current + 1 : 0
    setFall(fallStreak.current >= 3)
    setPose(result)
    setHistory(previous => [...previous.slice(1 - HISTORY), { ...angles, rep }])
  }, cause => { webcam.stop(); setError(`实时姿态已停止：${errorText(cause)}`) })

  useEffect(() => {
    if (!live) { resetNext.current = true; fallStreak.current = 0; setFall(false); setPose(null) }
  }, [live])

  useEffect(() => {
    const node = chart.current
    const context = node?.getContext('2d')
    if (!node || !context) return
    const left = 34
    const x = (index: number) => left + (index / (HISTORY - 1)) * (node.width - left - 8)
    const y = (angle: number) => 10 + ((180 - angle) / 180) * (node.height - 26)
    context.fillStyle = '#FFFFFF'
    context.fillRect(0, 0, node.width, node.height)
    context.font = '10px monospace'
    context.fillStyle = '#52514E'
    context.strokeStyle = '#B9B4A6'
    context.lineWidth = 1
    context.setLineDash([4, 4])
    for (const angle of [low, high]) {
      context.fillText(`${angle}°`, 2, y(angle) + 3)
      strokePath(context, [[left, y(angle)], [node.width, y(angle)]])
    }
    context.setLineDash([])
    const offset = HISTORY - history.length
    for (const [key, color, dashed] of [['raw', '#FF4D00', true], ['filtered', '#1D4ED8', false]] as const) {
      context.strokeStyle = color
      context.lineWidth = dashed ? 1.3 : 2.2
      context.setLineDash(dashed ? [3, 2] : [])
      context.beginPath()
      history.forEach((sample, index) => {
        const angle = sample[key]
        if (angle === null) return
        if (index === 0 || history[index - 1][key] === null) context.moveTo(x(index + offset), y(angle))
        else context.lineTo(x(index + offset), y(angle))
      })
      context.stroke()
    }
    context.setLineDash([])
    context.fillStyle = '#10B981'
    history.forEach((sample, index) => { if (sample.rep) { context.beginPath(); context.arc(x(index + offset), y(high), 4, 0, Math.PI * 2); context.fill() } })
    context.fillStyle = '#52514E'
    context.fillText('最近 60 帧 →', node.width - 74, node.height - 3)
  }, [history, low, high])

  const current = history.at(-1)?.[countOn] ?? null
  return <BlueprintCard figNo="LIVE 08-B" tag="Webcam Pose Live" title="实时摄像头姿态：COCO-17 骨架 · 会话级卡尔曼 · 屈伸计数 · 跌倒预警" headerRight={<EngineBadge online={ready} offlineText="需本机后端" />}>
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
      <div className="space-y-3 lg:col-span-7">
        <WebcamStage webcam={webcam} overlay={overlay} idleText={online ? (ready ? '点击「开启摄像头」后站到画面中，全身入镜时深蹲计数最稳定。' : '本机后端缺少 yolov8n-pose.pt 权重。') : '实时姿态需要本机后端在线。'}>
          {live && <span className="absolute start-2 top-2 bg-[#161615]/80 px-2 py-1 font-mono-tech text-[11px] text-[#F6F4EE]">{meter.stats.fps.toFixed(1)} FPS · {meter.stats.ms.toFixed(0)} ms/帧 · {pose?.persons ?? 0} 人</span>}
          {live && fall && <span role="alert" className="absolute end-2 top-2 animate-pulse border-2 border-white bg-[#E11D48] px-2.5 py-1 text-xs font-bold text-white">跌倒预警 · 躯干倾角 {pose?.torso_angle_deg?.toFixed(0)}°</span>}
        </WebcamStage>
        <div className="flex flex-wrap items-center gap-2">
          {!live ? <button type="button" disabled={!ready || webcam.state === 'starting'} onClick={() => { setError(''); meter.reset(); resetCount(); void webcam.start() }}
            className="inline-flex items-center gap-1.5 border-[1.5px] border-[#161615] bg-[#FF4D00] px-4 py-2 text-xs font-bold text-white shadow-[2px_2px_0_0_#161615] disabled:opacity-40">
            <Camera className="size-4" />开启摄像头</button>
            : <button type="button" className={`${labButton} inline-flex items-center gap-1.5`} onClick={() => webcam.stop()}><Square className="size-3.5" />停止摄像头</button>}
          <button type="button" className={`${labButton} inline-flex items-center gap-1.5`} onClick={resetCount}><RotateCcw className="size-3.5" />计数清零</button>
          <label className="flex items-center gap-1.5 text-xs"><input type="checkbox" checked={showRaw} onChange={event => setShowRaw(event.target.checked)} /><span className="text-[#FF4D00]">原始观测（橙虚线）</span></label>
          <label className="flex items-center gap-1.5 text-xs"><input type="checkbox" checked={showFiltered} onChange={event => setShowFiltered(event.target.checked)} /><span className="text-[#1D4ED8]">卡尔曼滤波（彩色实线）</span></label>
        </div>
        <StatusLine error={webcam.error || error} />
        <div className="space-y-1">
          <div className="flex flex-wrap items-center justify-between gap-2 font-mono-tech text-[11px]">
            <span className="font-bold">{joint}角度实时波形（橙虚线 = 原始，蓝实线 = 卡尔曼；绿点 = 计数时刻）</span>
            <span className="flex gap-1.5">计数使用：{(['filtered', 'raw'] as const).map(value => <button key={value} type="button" className={chipButton} aria-pressed={countOn === value} onClick={() => setCountOn(value)}>{value === 'filtered' ? '滤波角度' : '原始角度'}</button>)}</span>
          </div>
          <canvas ref={chart} width={840} height={160} role="img" aria-label="最近 60 帧关节角度波形" className="block w-full border border-[#161615]/40" />
        </div>
      </div>
      <div className="space-y-4 lg:col-span-5">
        <div className="space-y-2">
          <div className="font-mono-tech text-[11px] font-bold">动作预设</div>
          <div className="flex flex-wrap gap-1.5">{EXERCISES.map(exercise => <button key={exercise.id} type="button" className={chipButton}
            aria-pressed={joint === exercise.joint && low === exercise.low && high === exercise.high} onClick={() => choose(exercise)}>{exercise.label}</button>)}</div>
          <div className="font-mono-tech text-[11px] font-bold">计数关节</div>
          <div className="flex flex-wrap gap-1.5">{(Object.keys(JOINTS) as JointName[]).map(name => <button key={name} type="button" className={chipButton} aria-pressed={joint === name} onClick={() => { setJoint(name); resetCount() }}>{name}</button>)}</div>
        </div>
        <div className="grid grid-cols-2 gap-3">
          <label className="text-xs"><span className="font-mono-tech">屈曲阈值 ≤ {low}°</span><input className="bp-slider mt-2" type="range" min={10} max={high - 5} value={low} onChange={event => setLow(Number(event.target.value))} /></label>
          <label className="text-xs"><span className="font-mono-tech">伸展阈值 ≥ {high}°</span><input className="bp-slider bp-slider-cobalt mt-2" type="range" min={low + 5} max={180} value={high} onChange={event => setHigh(Number(event.target.value))} /></label>
        </div>
        <div className="grid grid-cols-2 gap-2">
          <MetricTile label="动作计数" value={`${reps} 次`} sub={`${joint} · ${countOn === 'filtered' ? '滤波' : '原始'}角度`} accent="signal" />
          <MetricTile label={`当前${joint}角`} value={current === null ? '缺测' : `${current.toFixed(1)}°`} sub={`屈曲 ≤ ${low}° · 伸展 ≥ ${high}°`} accent="cobalt" />
          <MetricTile label="躯干倾角" value={pose?.torso_angle_deg == null ? '—' : `${pose.torso_angle_deg.toFixed(1)}°`} sub={fall ? '跌倒预警（> 55° 连续 ≥ 3 帧）' : `> ${FALL_ANGLE}° 连续 3 帧触发预警`} accent={fall ? 'signal' : 'positive'} />
          <MetricTile label="帧率 / 单帧耗时" value={live ? `${meter.stats.fps.toFixed(1)} FPS` : '—'} sub={pose ? `后端推理 ${pose.elapsed_ms} ms · 往返 ${meter.stats.ms.toFixed(0)} ms` : '480 px 截帧'} accent="positive" />
        </div>
        <div className={`border-[1.5px] px-3 py-2 text-xs font-semibold ${fall ? 'border-[#E11D48] bg-[#FFF1F2] text-[#B42318]' : 'border-[#059669] bg-[#ECFDF5] text-[#047857]'}`}>
          {fall ? '跌倒预警：肩中点—髋中点连线与竖直方向夹角持续超过 55°' : pose?.detected ? `姿态正常 · 检测到 ${pose.persons} 人，跟踪离上一帧最近的主体` : live ? '画面中未检出人体' : '状态：待机'}
        </div>
        <p className="text-xs leading-relaxed text-[#52514E]">每帧缩到长边 480 px 送入 {pose?.model ?? 'YOLOv8n-Pose'}，后端按会话保存 17 个关节的恒速卡尔曼滤波器（最多保留 16 个会话），关节短暂缺测时用预测值补齐。计数规则与课程视频回放相同：伸展 → 屈曲 → 再次伸展记一次。阈值规则只作演示，侧身或遮挡会让 2D 角度失真。</p>
      </div>
    </div>
  </BlueprintCard>
}
