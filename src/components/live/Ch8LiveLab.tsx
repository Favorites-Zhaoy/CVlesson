import { useEffect, useMemo, useRef, useState, type ReactNode, type RefObject } from 'react'
import { expImgUrl, postJson } from '../../lib/api'
import { compareDancePose, poseAngles, type DanceAngle, type DanceFeedback } from '../../lib/dancePose'
import type { DancePoseData, DanceSegment, JointFrame, JointReplay } from '../../types/advancedExperiments'
import { BlueprintCard } from '../blueprint/BlueprintCard'
import { MetricTile } from '../experiments/VisualWidgets'
import { LiveStatusBanner, type BackendProps } from './LiveStatusBanner'
import { drawPose, drawPoseAngles } from './poseOverlay'
import { chipButton, errorText, ExperimentResource, labButton, sampleVideo, StatusLine } from './shared'
import { TimelineCanvas } from './TimelineCanvas'
import { captureFrame, overlayContext, useSerialLoop, useWebcam } from './webcam'

const RATES = [0.25, 0.5, 0.75, 1] as const
const GROUPS = [
  { label: '双肩角', names: ['左肩', '右肩'] },
  { label: '双肘角', names: ['左肘', '右肘'] },
  { label: '双膝角', names: ['左膝', '右膝'] },
  { label: '躯干倾角', names: ['躯干'] },
] satisfies Array<{ label: string; names: DanceAngle[] }>

const timeLabel = (frame: number, fps: number) => `${(frame / fps).toFixed(2)} s`
type PoseReply = JointFrame & { width: number; height: number; detected: boolean }
type PracticeStats = { sum: number; count: number; best: number }

function PracticeCamera({ reference }: { reference: RefObject<JointFrame['filtered'] | null> }) {
  const webcam = useWebcam()
  const { start } = webcam
  const canvas = useRef<HTMLCanvasElement>(null)
  const [feedback, setFeedback] = useState<DanceFeedback | null>(null)
  const [stats, setStats] = useState<PracticeStats>({ sum: 0, count: 0, best: 0 })
  const [error, setError] = useState('')
  const session = useRef<{ id: string; controller: AbortController; first: boolean; lastTime: number } | null>(null)
  const live = webcam.state === 'live'

  useEffect(() => {
    const frame = requestAnimationFrame(() => void start())
    return () => cancelAnimationFrame(frame)
  }, [start])

  useEffect(() => {
    if (!live) return
    const controller = new AbortController()
    session.current = { id: crypto.randomUUID(), controller, first: true, lastTime: -1 }
    return () => {
      controller.abort()
      session.current = null
    }
  }, [live])

  useSerialLoop(live && !error, async () => {
    const video = webcam.video.current
    const running = session.current
    if (!video || !running || video.currentTime === running.lastTime) return
    const frame = captureFrame(video)
    if (!frame) return
    const target = reference.current
    running.lastTime = video.currentTime
    try {
      const result = await postJson<PoseReply>('/api/ch8/pose_frame', {
        image: frame.url, session_id: running.id, reset: running.first,
      }, running.controller.signal)
      if (running.controller.signal.aborted) return
      running.first = false
      const match = result.detected && target ? compareDancePose(target, result.filtered) : null
      const score = match?.score ?? null
      setFeedback(match)
      if (score !== null) setStats(previous => ({
        sum: previous.sum + score, count: previous.count + 1, best: Math.max(previous.best, score),
      }))
      const context = overlayContext(canvas.current, result.width, result.height)
      if (context && result.detected) drawPose(context, result.filtered, {
        transform: ([x, y]) => [result.width - x, y],
        good: score !== null && score >= 80,
        flagged: match?.flagged,
      })
    } catch (cause) {
      if (!running.controller.signal.aborted) throw cause
    }
  }, cause => { setError(errorText(cause)); webcam.stop() })

  const score = live ? feedback?.score ?? null : null
  return <div className="min-w-0 space-y-3">
    <h3 className="text-sm font-bold">你的镜像画面</h3>
    <div className="relative overflow-hidden bg-[#161615]">
      <video ref={webcam.video} muted playsInline className={live ? 'block h-auto w-full -scale-x-100' : 'hidden'} />
      {live && <canvas ref={canvas} className="pointer-events-none absolute inset-0 size-full" aria-hidden="true" />}
      {!live && <div className="flex aspect-[4/3] flex-col items-center justify-center gap-3 p-4 text-center text-sm text-[#ECE8DD]">
        {webcam.state === 'starting' ? '正在请求摄像头权限…' : <button type="button" className={labButton}
          onClick={() => { setError(''); setFeedback(null); void start() }}>重新打开摄像头</button>}
      </div>}
    </div>
    <StatusLine error={error || webcam.error} />
    <div className="grid grid-cols-3 gap-2">
      <MetricTile label="动作匹配" value={score === null ? '—' : `${score} 分`} accent={score !== null && score >= 80 ? 'positive' : 'cobalt'} />
      <MetricTile label="本次平均" value={stats.count ? `${(stats.sum / stats.count).toFixed(1)} 分` : '—'} />
      <MetricTile label="本次最高" value={stats.count ? `${stats.best} 分` : '—'} />
    </div>
    {live && <div className="space-y-1 text-xs leading-relaxed text-[#52514E]">
      {score === null ? <p>请让双臂和双腿尽量入镜，并选一帧能看清动作的示范。</p>
        : feedback?.hints.length ? <ul className="list-disc space-y-0.5 pl-4 text-[#A4470A]">
          {feedback.hints.map(hint => <li key={hint}>{hint}</li>)}
        </ul> : <p>{score >= 80 ? '这个动作跟上了。' : '跟着示范调整四肢方向。'}</p>}
      <p>橙色粗线标出方向偏差超过 25° 的肢体。分数按画面里的肢体方向和关节角计算。</p>
    </div>}
  </div>
}

function DancePlayer({ data, source, ready, tools }: { data: DancePoseData; source: string; ready: boolean; tools: ReactNode }) {
  const video = useRef<HTMLVideoElement>(null)
  const canvas = useRef<HTMLCanvasElement>(null)
  const reference = useRef<JointFrame['filtered'] | null>(null)
  const [index, setIndex] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [muted, setMuted] = useState(true)
  const [rate, setRate] = useState<number>(1)
  const [showRaw, setShowRaw] = useState(false)
  const [mirror, setMirror] = useState(false)
  const [loop, setLoop] = useState(false)
  const [segmentId, setSegmentId] = useState(data.segments[0]?.id)
  const [group, setGroup] = useState(0)
  const [error, setError] = useState('')
  const frameCount = data.frames.length
  const validEnd = Math.min(frameCount - 1, data.valid_end_frame)
  const currentSegment = data.segments.reduce<DanceSegment | undefined>((latest, item) =>
    index >= item.start_frame && index <= item.end_frame ? item : latest, undefined)
  const selected = data.segments.find(item => item.id === segmentId)
  const angles = useMemo(() => data.frames.map(frame => poseAngles(frame.filtered)), [data])
  const curves = useMemo(() => GROUPS[group].names.map((name, channel) => ({
    label: name, color: channel === 0 ? '#1D4ED8' : '#C04476',
    values: angles.map((row, i) => i <= validEnd ? row[name] : null),
  })), [angles, group, validEnd])

  useEffect(() => {
    if (video.current) video.current.playbackRate = rate
  }, [rate])

  useEffect(() => { if (!ready) setMirror(false) }, [ready])

  useEffect(() => {
    const node = video.current
    if (!node) return
    let animation = 0
    let drawn = -1
    function render() {
      if (!node) return
      if (loop && selected && !node.paused && node.currentTime >= selected.end_frame / data.fps) {
        node.currentTime = selected.start_frame / data.fps
      }
      // A small epsilon compensates for floating-point division at exact frame boundaries.
      const frameIndex = Math.max(0, Math.min(frameCount - 1, Math.floor(node.currentTime * data.fps + 1e-4)))
      if (drawn !== frameIndex) {
        drawn = frameIndex
        const frame = data.frames[frameIndex]
        const valid = !!frame && frameIndex <= validEnd
        reference.current = valid ? frame.filtered : null
        const context = overlayContext(canvas.current, data.width, data.height)
        if (context && valid) {
          drawPose(context, frame.filtered)
          if (showRaw) drawPose(context, frame.raw, { raw: true })
          drawPoseAngles(context, frame.filtered, angles[frameIndex])
        }
        setIndex(frameIndex)
      }
      animation = requestAnimationFrame(render)
    }
    render()
    return () => cancelAnimationFrame(animation)
  }, [data, angles, frameCount, loop, selected, showRaw, validEnd])

  function seek(frame: number, pause = true) {
    const node = video.current
    if (!node) return
    if (pause) node.pause()
    const target = Math.max(0, Math.min(frameCount - 1, frame))
    node.currentTime = target / data.fps
  }

  function play() {
    const node = video.current
    if (!node) return
    if (!node.paused) { node.pause(); return }
    if (loop && selected && (index < selected.start_frame || index >= selected.end_frame)) seek(selected.start_frame, false)
    void node.play().catch(cause => setError(errorText(cause)))
  }

  function chooseSegment(segment: DanceSegment) {
    setSegmentId(segment.id)
    seek(segment.start_frame, false)
  }

  return <div className="space-y-4">
    <div className="flex flex-wrap items-center justify-between gap-3">
      <div className="flex flex-wrap items-center gap-2">{tools}</div>
      <button className={labButton} type="button" aria-pressed={mirror} disabled={!ready}
        onClick={() => setMirror(value => !value)}>{mirror ? '关闭摄像头跟练' : '开启摄像头镜像跟练'}</button>
    </div>
    {!ready && <p className="text-xs text-[#52514E]">示范视频可直接播放。上传视频与镜像跟练需要本地姿态推理服务。</p>}
    <div className={mirror ? 'grid items-start gap-4 md:grid-cols-2' : 'grid items-start gap-4 lg:grid-cols-[minmax(0,1fr)_16rem]'}>
      <div className="min-w-0 space-y-3">
        {mirror && <h3 className="text-sm font-bold">示范舞蹈</h3>}
        <div className="relative mx-auto w-fit max-w-full overflow-hidden bg-[#161615]">
          <video ref={video} src={source} muted={muted} playsInline preload="auto"
            onPlay={() => { setPlaying(true); setError('') }} onPause={() => setPlaying(false)}
            onEnded={() => setPlaying(false)} onError={() => setError('无法加载视频')}
            className="block h-auto max-h-[68vh] w-auto max-w-full"
            style={{ aspectRatio: `${data.width} / ${data.height}` }} aria-label="舞蹈示范视频" />
          <canvas ref={canvas} className="pointer-events-none absolute inset-0 size-full" aria-hidden="true" />
        </div>
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <button type="button" className={labButton} onClick={play}>{playing ? '暂停' : '播放'}</button>
          <button type="button" className={chipButton} onClick={() => seek(index - 1)} disabled={index === 0}>上一帧</button>
          <button type="button" className={chipButton} onClick={() => seek(index + 1)} disabled={index >= frameCount - 1}>下一帧</button>
          <label className="flex items-center gap-1.5">速度
            <select aria-label="播放速度" className="border border-[#161615]/40 bg-white p-1" value={rate} onChange={event => setRate(Number(event.target.value))}>
              {RATES.map(value => <option key={value} value={value}>{value === 1 ? '1.0' : value}×</option>)}
            </select>
          </label>
          <button type="button" className={chipButton} onClick={() => setMuted(value => !value)}>{muted ? '开启声音' : '静音'}</button>
          <label className="flex items-center gap-1.5"><input type="checkbox" checked={showRaw} onChange={event => setShowRaw(event.target.checked)} />叠加原始骨架</label>
        </div>
        <div className="flex flex-wrap items-center gap-3 text-xs">
          <input type="range" className="bp-slider min-w-32 flex-1" aria-label="视频帧位置" min={0} max={frameCount - 1}
            value={index} onChange={event => seek(Number(event.target.value))} />
          <span className="tabular-nums">{timeLabel(index, data.fps)} / {data.duration_sec.toFixed(2)} s，{index + 1} / {frameCount} 帧</span>
        </div>
        <StatusLine error={error} />
        {index > validEnd && <p className="text-xs text-[#52514E]">已到示范的收尾画面，这一段没有可用骨架。</p>}
      </div>

      {mirror && ready && <PracticeCamera reference={reference} />}
      {!mirror && data.segments.length > 0 && <div className="space-y-2">
        <SegmentPicker segments={data.segments} fps={data.fps} activeId={loop ? selected?.id : currentSegment?.id}
          loop={loop} onLoop={toggleLoop} onSelect={chooseSegment} />
      </div>}
    </div>

    {mirror && data.segments.length > 0 && <SegmentPicker segments={data.segments} fps={data.fps}
      activeId={loop ? selected?.id : currentSegment?.id} loop={loop} onLoop={toggleLoop} onSelect={chooseSegment} compact />}
    <div className="space-y-3">
      <div className="flex flex-wrap gap-2" aria-label="关节角曲线">
        {GROUPS.map(({ label }, i) => <button key={label} type="button" className={chipButton}
          aria-pressed={i === group} onClick={() => setGroup(i)}>{label}</button>)}
      </div>
      <TimelineCanvas label="舞蹈关节角随时间变化" curves={curves} fps={data.fps} index={index} max={180} unit="°" onSeek={seek} />
    </div>
  </div>

  function toggleLoop(enabled: boolean) {
    setLoop(enabled)
    if (!enabled) return
    const segment = currentSegment ?? selected ?? data.segments[0]
    if (!segment) return
    setSegmentId(segment.id)
    if (index < segment.start_frame || index >= segment.end_frame) seek(segment.start_frame, false)
    setRate(value => value === 1 ? .5 : value)
  }
}

function SegmentPicker({ segments, fps, activeId, loop, onLoop, onSelect, compact }: {
  segments: DanceSegment[]; fps: number; activeId?: string; loop: boolean; compact?: boolean
  onLoop: (enabled: boolean) => void; onSelect: (segment: DanceSegment) => void
}) {
  return <section className="min-w-0 space-y-2" aria-label="舞蹈分段">
    <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
      <strong>舞蹈分段</strong>
      <label className="flex items-center gap-1.5"><input type="checkbox" checked={loop} onChange={event => onLoop(event.target.checked)} />单段循环慢练</label>
    </div>
    <div className={compact ? 'grid gap-2 sm:grid-cols-2 xl:grid-cols-5' : 'grid gap-2 sm:grid-cols-2 lg:grid-cols-1'}>
      {segments.map(segment => <button key={segment.id} type="button" aria-pressed={activeId === segment.id}
        className="min-w-0 border border-[#161615]/30 bg-white p-2.5 text-left text-xs hover:border-[#1D4ED8] aria-pressed:border-[#1D4ED8] aria-pressed:bg-[#EDF3FF]"
        onClick={() => onSelect(segment)}>
        <span className="block font-bold">{segment.label}</span>
        <span className="mt-1 block tabular-nums text-[#52514E]">{timeLabel(segment.start_frame, fps)} – {timeLabel(segment.end_frame, fps)}</span>
        <span className="mt-1 block leading-relaxed text-[#52514E]">{segment.focus.replaceAll(' + ', '，')}</span>
      </button>)}
    </div>
  </section>
}

function DanceStudio({ demo, ready }: { demo: DancePoseData; ready: boolean }) {
  const [uploaded, setUploaded] = useState<DancePoseData | null>(null)
  const [busy, setBusy] = useState('')
  const [error, setError] = useState('')
  const job = useRef<AbortController | null>(null)
  const objectUrl = uploaded?.video
  useEffect(() => () => job.current?.abort(), [])
  useEffect(() => () => { if (objectUrl) URL.revokeObjectURL(objectUrl) }, [objectUrl])

  async function upload(file: File) {
    const controller = new AbortController()
    job.current = controller
    setError('')
    setBusy('正在读取视频…')
    try {
      const clip = await sampleVideo(file, count => {
        if (!controller.signal.aborted) setBusy(`已采样 ${count} 帧…`)
      }, 5, controller.signal)
      if (controller.signal.aborted) return
      setBusy('正在提取骨架…')
      const replay = await postJson<JointReplay>('/api/ch8/pose_frames', {
        frames: clip.frames, fps: clip.fps,
      }, controller.signal)
      if (controller.signal.aborted) return
      setUploaded({ ...replay, video: URL.createObjectURL(file), frame_count: replay.frames.length,
        duration_sec: clip.duration, valid_end_frame: replay.frames.length - 1, segments: [] })
    } catch (cause) {
      if (!controller.signal.aborted) setError(errorText(cause))
    } finally {
      if (!controller.signal.aborted) setBusy('')
    }
  }

  return <div className="space-y-3">
    <StatusLine busy={busy} error={error} />
    <DancePlayer key={objectUrl ?? demo.video} data={uploaded ?? demo} source={objectUrl ?? expImgUrl('ch8', demo.video)} ready={ready}
      tools={<>
        <label className="text-xs font-semibold">上传 15 秒内舞蹈 MP4
          <input type="file" accept="video/mp4,.mp4" disabled={!ready || !!busy} className="ml-2 max-w-full text-xs disabled:opacity-40"
            onChange={event => {
              const file = event.currentTarget.files?.[0]
              event.currentTarget.value = ''
              if (file) void upload(file)
            }} />
        </label>
        {uploaded && <button type="button" className={chipButton} disabled={!!busy} onClick={() => { setUploaded(null); setError('') }}>恢复示范</button>}
        <p className="text-xs text-[#52514E]">{uploaded ? `已提取 ${uploaded.frame_count} 帧骨架（${uploaded.fps} FPS）`
          : `示范骨架为 YOLOv8m-Pose 实测，${demo.frame_count} 帧（${demo.fps} FPS）。`}</p>
      </>} />
  </div>
}

export function Ch8LiveLab(props: BackendProps) {
  const ready = props.backend.status === 'online' && !!props.backend.capabilities?.ch8_pose
  return <div className="space-y-4">
    <LiveStatusBanner {...props}
      offline="离线可分段慢放示范视频，并同步查看关节角度曲线。"
      online={ready ? '可上传短视频提取骨架，或使用摄像头进行镜像跟练。' : '当前服务未提供姿态推理，可继续浏览示范舞蹈及其实测角度曲线。'} />
    <BlueprintCard figNo="实践 8" title="舞蹈动作拆解与镜像跟练">
      <p className="mb-4 text-xs leading-relaxed text-[#52514E]">系统从舞蹈视频提取人体骨架关键点，经时序平滑后计算 7 项关节角度。可按动作片段慢放并对照角度曲线，或在镜像跟练中查看与示范动作的偏差。</p>
      <ExperimentResource<DancePoseData> chapter="ch8" filename="dance_pose.json">
        {demo => <DanceStudio demo={demo} ready={ready} />}
      </ExperimentResource>
    </BlueprintCard>
  </div>
}
