import { useEffect, useMemo, useRef, useState, type PointerEvent, type ReactNode } from 'react'
import { postJson } from '../../lib/api'
import type { Box, Point, SotDemo, SotFrame, SotInitMethod, SotState, SotVideoResult } from '../../types/advancedExperiments'
import { BlueprintCard } from '../blueprint/BlueprintCard'
import { MetricTile } from '../experiments/VisualWidgets'
import { LiveStatusBanner, type BackendProps } from './LiveStatusBanner'
import { TimelineCanvas } from './TimelineCanvas'
import { chipButton, errorText, ExperimentResource, frameUrls, labButton, ModeTabs, Playback, sampleVideo, StatusLine, strokePath, urlToDataUrl, usePlayback } from './shared'
import { captureFrame, overlayContext, useRateMeter, useSerialLoop, useWebcam } from './webcam'

type Selection = { point: Point } | { box: Box }
type Dimensions = { width: number; height: number }
type InitResult = Dimensions & {
  session_id: string; engine: string; init_method: SotInitMethod; box: Box; polygon: Point[]; sam_ms: number; total_ms: number
}
type StepResult = {
  state: SotState; score: number; raw_box: Box | null; filtered_box: Box | null; velocity: Point; elapsed_ms: number
}
type SampledClip = Awaited<ReturnType<typeof sampleVideo>>
const stateNames = { tracking: '正在跟踪', predicted: '遮挡卡尔曼预测', lost: '目标丢失' }
const initNames = { sam: 'MobileSAM 点选', box: '拖拽框选', point: '点选默认框' }
const center = ([x, y, w, h]: Box): Point => [x + w / 2, y + h / 2]

function TargetSurface({ width, height, raw, filtered, polygon, trail, picking = false, drag = false, onPick, onBegin, onCancel, children }: Partial<Dimensions> & {
  raw?: Box | null; filtered?: Box | null; polygon?: Point[]; trail?: Point[]
  picking?: boolean; drag?: boolean; onPick?: (selection: Selection) => void
  onBegin?: () => void; onCancel?: () => void; children: ReactNode
}) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const start = useRef<{ id: number; point: Point } | null>(null)
  const [draft, setDraft] = useState<Box | null>(null)

  function position(event: PointerEvent<HTMLDivElement>): Point {
    const rect = event.currentTarget.getBoundingClientRect()
    const unit = (value: number) => Math.max(0, Math.min(1, value))
    return [unit((event.clientX - rect.left) / rect.width), unit((event.clientY - rect.top) / rect.height)]
  }

  useEffect(() => {
    if (!width || !height) return
    const context = overlayContext(canvas.current, width, height)
    if (!context) return
    const line = Math.max(1.5, width / 245)
    if (polygon && polygon.length > 2) {
      context.strokeStyle = '#61BFFF'
      context.fillStyle = 'rgba(29, 78, 216, .34)'
      context.lineWidth = line
      strokePath(context, polygon.map(([x, y]) => [x * width, y * height]), true)
      context.fill()
    }
    if (trail && trail.length > 1) {
      context.strokeStyle = '#75C4FF'
      context.lineWidth = line
      context.lineJoin = 'round'
      strokePath(context, trail)
    }
    if (filtered) {
      context.strokeStyle = '#285BFF'
      context.lineWidth = line * 1.7
      context.strokeRect(...filtered)
    }
    if (raw) {
      context.strokeStyle = '#FF6A22'
      context.lineWidth = line
      context.setLineDash([line * 2.5, line * 1.6])
      context.strokeRect(...raw)
      context.setLineDash([])
    }
    if (draft) {
      const [x1, y1, x2, y2] = draft
      context.strokeStyle = '#fff'
      context.lineWidth = line
      context.setLineDash([5, 4])
      context.strokeRect(x1 * width, y1 * height, (x2 - x1) * width, (y2 - y1) * height)
      context.setLineDash([])
    }
  }, [width, height, raw, filtered, polygon, trail, draft])

  function cancel() {
    if (!start.current) return
    start.current = null
    setDraft(null)
    onCancel?.()
  }

  return <div className={picking ? 'relative cursor-crosshair touch-none overflow-hidden bg-[#161615]' : 'relative overflow-hidden bg-[#161615]'}
    onPointerDown={event => {
      if (!picking || event.button !== 0 || start.current) return
      start.current = { id: event.pointerId, point: position(event) }
      event.currentTarget.setPointerCapture(event.pointerId)
      onBegin?.()
    }}
    onPointerMove={event => {
      if (!drag || start.current?.id !== event.pointerId) return
      setDraft([...start.current.point, ...position(event)])
    }}
    onPointerCancel={cancel}
    onLostPointerCapture={cancel}
    onPointerUp={event => {
      if (start.current?.id !== event.pointerId) return
      const origin = start.current.point
      const end = position(event)
      start.current = null
      setDraft(null)
      if (!picking || (drag && (Math.abs(origin[0] - end[0]) < .01 || Math.abs(origin[1] - end[1]) < .01))) {
        onCancel?.()
        return
      }
      onPick?.(drag ? { box: [...origin, ...end] } : { point: end })
    }}>
    {children}
    <canvas ref={canvas} aria-hidden="true" className="pointer-events-none absolute inset-0 size-full" />
  </div>
}

function TrackingStatus({ state, score }: { state: SotState; score: number | null }) {
  const color = state === 'tracking' ? '#1D4ED8' : state === 'predicted' ? '#A54403' : '#B42318'
  return <div className="space-y-1 text-xs">
    <div className="flex items-center justify-between gap-3">
      <strong style={{ color }}>{stateNames[state]}</strong>
      <span className="tabular-nums">置信分 {score === null ? '—' : `${(score * 100).toFixed(0)}%`}</span>
    </div>
    {score !== null && <progress className="block h-2 w-full accent-[#1D4ED8]" aria-label="跟踪置信分" value={score} max={1} />}
  </div>
}

function WebcamTracking({ ready, sam }: { ready: boolean; sam: boolean }) {
  const webcam = useWebcam()
  const rate = useRateMeter()
  const [drag, setDrag] = useState(false)
  const [showRaw, setShowRaw] = useState(true)
  const [initial, setInitial] = useState<{ result: InitResult; image: string } | null>(null)
  const [step, setStep] = useState<StepResult | null>(null)
  const [trail, setTrail] = useState<Point[]>([])
  const [frozen, setFrozen] = useState<ReturnType<typeof captureFrame>>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const request = useRef<AbortController | null>(null)
  const lastTime = useRef(-1)
  const snapshot = useRef<ReturnType<typeof captureFrame>>(null)
  const active = webcam.state === 'live' && ready

  useEffect(() => () => request.current?.abort(), [])
  useEffect(() => {
    if (active) return
    request.current?.abort()
    request.current = null
    snapshot.current = null
    setInitial(null)
    setStep(null)
    setTrail([])
    setFrozen(null)
    setBusy(false)
  }, [active])

  function clear() {
    request.current?.abort()
    request.current = null
    snapshot.current = null
    setFrozen(null)
    setInitial(null)
    setStep(null)
    setTrail([])
    setBusy(false)
    setError('')
    rate.reset()
    lastTime.current = -1
  }

  async function lock(selection: Selection) {
    const video = webcam.video.current
    const frame = snapshot.current ?? (video && captureFrame(video))
    if (!video || !frame) return
    clear()
    setFrozen(frame)
    setBusy(true)
    const controller = new AbortController()
    request.current = controller
    const session_id = crypto.randomUUID()
    try {
      const result = await postJson<InitResult>('/api/ch7/sot_init', { image: frame.url, session_id, use_sam: sam, ...selection }, controller.signal)
      if (controller.signal.aborted) return
      setInitial({ result, image: frame.url })
      setTrail([center(result.box)])
    } catch (cause) {
      if (!controller.signal.aborted) setError(errorText(cause))
    } finally {
      if (!controller.signal.aborted) {
        setBusy(false)
        setFrozen(null)
      }
    }
  }

  useSerialLoop(active && !!initial && !frozen && step?.state !== 'lost', async () => {
    const video = webcam.video.current
    const signal = request.current?.signal
    if (!initial || !signal || !video || video.currentTime === lastTime.current) return
    const frame = captureFrame(video)
    if (!frame) return
    lastTime.current = video.currentTime
    const started = performance.now()
    try {
      const result = await postJson<StepResult>('/api/ch7/sot_step', { image: frame.url, session_id: initial.result.session_id }, signal)
      if (signal.aborted) return
      setStep(result)
      const box = result.filtered_box
      if (box) setTrail(points => [...points.slice(-89), center(box)])
      rate.tick(performance.now() - started)
    } catch (cause) {
      if (!signal.aborted) throw cause
    }
  }, cause => { clear(); setError(errorText(cause)) })

  const result = initial?.result
  const state = step?.state ?? (result ? 'tracking' : undefined)
  return <div className="space-y-4">
    <div className="flex flex-wrap items-center gap-3 text-xs">
      <button type="button" className={labButton} disabled={!ready || webcam.state === 'starting'}
        onClick={() => { if (active) { clear(); webcam.stop() } else void webcam.start() }}>
        {active ? '关闭摄像头' : '打开摄像头'}
      </button>
      <label className="flex items-center gap-1.5"><input type="checkbox" checked={drag} onChange={event => setDrag(event.target.checked)} />手动框选初始化</label>
      <label className="flex items-center gap-1.5"><input type="checkbox" checked={showRaw} onChange={event => setShowRaw(event.target.checked)} />显示原始框</label>
      <button type="button" className={labButton} disabled={!initial && !busy} onClick={clear}>清空锁定，重新选择</button>
    </div>
    <p className="text-xs text-[#52514E]">{!ready ? '连接本机后端后可用摄像头，也可以切到离线演示。' : drag
      ? '按住鼠标拖出目标框。' : sam ? '点击要跟踪的物体，分割时请先让目标停住。' : '点击要跟踪的物体，将使用点击位置附近的默认框。'}</p>
    <div className="grid items-start gap-4 lg:grid-cols-[minmax(0,1fr)_14rem]">
      <TargetSurface width={frozen?.width ?? result?.width} height={frozen?.height ?? result?.height}
        raw={showRaw && !frozen ? step?.raw_box : null}
        filtered={!frozen ? (step ? step.filtered_box : result?.box) : null}
        polygon={!step && !frozen ? result?.polygon : undefined} trail={frozen ? undefined : trail}
        picking={active && !busy} drag={drag}
        onBegin={() => {
          const video = webcam.video.current
          snapshot.current = video && captureFrame(video)
          setFrozen(snapshot.current)
        }}
        onCancel={() => { snapshot.current = null; setFrozen(null) }}
        onPick={selection => void lock(selection)}>
        <video ref={webcam.video} muted playsInline className={active ? 'block h-auto w-full' : 'hidden'} />
        {frozen && <img src={frozen.url} alt="选取目标时的画面" className="pointer-events-none absolute inset-0 size-full" />}
        {!active && <p className="flex aspect-[4/3] items-center justify-center p-5 text-center text-sm text-[#ECE8DD]">
          {webcam.state === 'starting' ? '正在请求摄像头权限…' : '打开摄像头后，在画面里选取目标。'}
        </p>}
      </TargetSurface>
      <div className="space-y-3">
        <StatusLine busy={busy ? (drag ? '正在锁定目标…' : '正在处理选取的目标…') : undefined} error={error || webcam.error} />
        {state && <TrackingStatus state={state} score={step?.score ?? null} />}
        {result && <p className="text-xs text-[#52514E]">{result.engine} / {initNames[result.init_method]}（{result.total_ms.toFixed(1)} ms）</p>}
        <div className="grid grid-cols-2 gap-2">
          <MetricTile label="实时帧率" value={rate.stats.fps ? rate.stats.fps.toFixed(1) : '—'} sub="FPS" accent="cobalt" />
          <MetricTile label="单帧处理耗时" value={rate.stats.frames ? rate.stats.ms.toFixed(1) : '—'} sub="ms" />
          <div className="col-span-2"><MetricTile label="速度 (vx, vy)" value={step ? step.velocity.map(v => v.toFixed(1)).join(', ') : '—'} sub="px/帧" /></div>
        </div>
        {initial && initial.result.polygon.length > 0 && <div className="space-y-1">
          <p className="text-xs font-bold">首帧分割轮廓</p>
          <TargetSurface {...initial.result} polygon={initial.result.polygon} filtered={initial.result.box}>
            <img src={initial.image} alt="首帧分割得到的目标" className="block h-auto w-full" />
          </TargetSurface>
        </div>}
      </div>
    </div>
  </div>
}

function replayState(frame: SotFrame): SotState {
  return frame.state ?? (frame.raw && frame.score >= .25 ? 'tracking' : frame.filtered ? 'predicted' : 'lost')
}

function SotReplay({ demo, ready, sam }: { demo: SotDemo; ready: boolean; sam: boolean }) {
  const backgrounds = useMemo(() => frameUrls('ch7', 'vtest_frames', demo.presets[0].frames.length), [demo])
  const [presetIndex, setPresetIndex] = useState(0)
  const [uploaded, setUploaded] = useState<SampledClip | null>(null)
  const [custom, setCustom] = useState<SotVideoResult | null>(null)
  const [raw, setRaw] = useState(true)
  const [picking, setPicking] = useState(false)
  const [drag, setDrag] = useState(false)
  const [status, setStatus] = useState('')
  const [error, setError] = useState('')
  const job = useRef<AbortController | null>(null)
  useEffect(() => () => job.current?.abort(), [])
  const preset = custom ?? (uploaded ? null : demo.presets[presetIndex])
  const images = uploaded?.frames ?? backgrounds
  const fps = custom?.fps ?? uploaded?.fps ?? demo.fps
  const width = custom?.width ?? uploaded?.width ?? demo.width
  const height = custom?.height ?? uploaded?.height ?? demo.height
  const player = usePlayback(images.length, fps)
  const frame = preset?.frames[player.index]
  const scores = useMemo(() => preset ? [{ label: custom?.tracker ?? 'ViTTrack', color: '#1D4ED8',
    values: preset.frames.map(row => row.frame === 0 ? null : row.score) }] : [], [custom, preset])
  const trail = preset?.frames.slice(Math.max(0, player.index - 50), player.index + 1)
    .reduce<Point[]>((points, row) => {
      if (!row.filtered) return []
      points.push(center(row.filtered))
      return points
    }, [])
  const toFirst = () => { player.setPlaying(false); player.setIndex(0) }

  async function upload(file: File) {
    const controller = new AbortController()
    job.current = controller
    setError('')
    setStatus('正在读取视频…')
    toFirst()
    try {
      const clip = await sampleVideo(file, count => {
        if (!controller.signal.aborted) setStatus(`已读取 ${count} 帧…`)
      }, 8, controller.signal)
      if (controller.signal.aborted) return
      setUploaded(clip)
      setCustom(null)
      setPicking(true)
    } catch (cause) {
      if (!controller.signal.aborted) setError(errorText(cause))
    } finally {
      if (!controller.signal.aborted) setStatus('')
    }
  }

  async function track(selection: Selection) {
    if (!ready || status) return
    const controller = new AbortController()
    job.current = controller
    setError('')
    setStatus('正在读取首帧和后续画面…')
    try {
      const frames = uploaded?.frames ?? await Promise.all(backgrounds.map(url => urlToDataUrl(url, controller.signal)))
      if (controller.signal.aborted) return
      setStatus('本机后端正在逐帧跟踪…')
      const result = await postJson<SotVideoResult>('/api/ch7/sot_video', { frames, fps, use_sam: sam, ...selection }, controller.signal)
      if (controller.signal.aborted) return
      setCustom(result)
      setPicking(false)
      toFirst()
    } catch (cause) {
      if (!controller.signal.aborted) setError(errorText(cause))
    } finally {
      if (!controller.signal.aborted) setStatus('')
    }
  }

  return <div className="space-y-4">
    <div className="flex flex-wrap items-center gap-2">
      {demo.presets.map((item, index) => <button type="button" key={item.id} className={chipButton} disabled={!!status}
        aria-pressed={!custom && !uploaded && presetIndex === index}
        onClick={() => { setPresetIndex(index); setUploaded(null); setCustom(null); setPicking(false); setError(''); toFirst() }}>{item.label}</button>)}
      <button type="button" className={chipButton} aria-pressed={picking} disabled={!ready || !!status}
        onClick={() => { toFirst(); setPicking(!picking); setError('') }}>在首帧重新选目标</button>
      <label className="text-xs"><input type="checkbox" checked={raw} onChange={event => setRaw(event.target.checked)} /> 显示原始框</label>
    </div>
    <div className="flex flex-wrap items-center gap-3 text-xs">
      <label className="font-semibold">上传 15 秒内 MP4
        <input type="file" accept="video/mp4,.mp4" disabled={!ready || !!status} className="ml-2 max-w-full disabled:opacity-40"
          onChange={event => {
            const file = event.currentTarget.files?.[0]
            event.currentTarget.value = ''
            if (file) void upload(file)
          }} />
      </label>
      {picking && <label><input type="checkbox" checked={drag} onChange={event => setDrag(event.target.checked)} /> 手动框选初始化</label>}
    </div>
    <p className="text-xs text-[#52514E]">{picking ? (drag ? '在首帧拖框，松开鼠标后开始跟踪。' : '点击首帧里的目标，后端会跟踪整段视频。')
      : ready ? '橙色虚线为原始框，钴蓝实线为平滑框。首帧显示分割轮廓。'
        : '两个预设可离线播放。连接后端后可在首帧另选目标或上传视频。'}</p>
    <StatusLine busy={status} error={error} />
    <div className="grid items-start gap-4 lg:grid-cols-[minmax(0,1fr)_14rem]">
      <TargetSurface width={width} height={height} raw={raw ? frame?.raw : null} filtered={frame?.filtered}
        polygon={player.index === 0 && !picking ? preset?.init_polygon : undefined} trail={trail}
        picking={picking && player.index === 0 && ready && !status} drag={drag} onPick={selection => void track(selection)}>
        <img src={images[player.index]} alt="单目标跟踪视频帧" draggable={false} className="block h-auto w-full select-none"
          style={{ aspectRatio: width / height }} />
      </TargetSurface>
      <div className="space-y-3">
        {frame && <TrackingStatus state={replayState(frame)} score={frame.frame === 0 ? null : frame.score} />}
        {preset && <div className="grid grid-cols-2 gap-2">
          <MetricTile label="跟踪中位耗时（p50）" value={preset.track_p50_ms == null ? '—' : `${preset.track_p50_ms.toFixed(1)} ms`} accent="cobalt" />
          <MetricTile label="跟踪帧数" value={`${preset.tracked_frames} / ${preset.frames.length}`} />
          <p className="col-span-2 text-xs text-[#52514E]">{custom?.tracker ?? demo.tracker}
            {preset.sam_ms > 0 && `，点选分割 ${preset.sam_ms.toFixed(1)} ms`}
            {custom?.init_method && `（${initNames[custom.init_method]}）`}
          </p>
        </div>}
      </div>
    </div>
    {!picking && preset && <>
      <Playback length={images.length} fps={fps} player={player} caption={`第 ${player.index + 1} / ${images.length} 帧`} />
      <TimelineCanvas label="跟踪置信度" curves={scores} index={player.index} fps={fps} max={1}
        onSeek={index => { player.setPlaying(false); player.setIndex(index) }} />
    </>}
  </div>
}

export function Ch7LiveLab(props: BackendProps) {
  const ready = props.backend.status === 'online' && !!props.backend.capabilities?.ch7_sot
  const sam = !!props.backend.capabilities?.ch4_mobilesam
  const [mode, setMode] = useState<'webcam' | 'replay'>('webcam')
  return <div className="space-y-4">
    <LiveStatusBanner {...props}
      offline="离线演示可直接播放两个目标的跟踪结果。"
      online={ready ? `可使用摄像头或短视频进行单目标追踪。当前跟踪模型为 ${props.backend.engines?.ch7_sot === 'mil' ? 'MIL' : 'ViTTrack'}。` : '当前服务未提供单目标跟踪，可播放预置实测结果。'} />
    <BlueprintCard figNo="实践 7" title="单目标交互追踪：MobileSAM 提示初始化与 ViTTrack 实时跟踪">
      <div className="space-y-4">
        <p className="text-xs leading-relaxed text-[#52514E]">多目标跟踪（MOT）需要持续关联多个目标的身份，单目标跟踪（SOT）则由点提示或手动框指定初始目标，再以类别无关的模板匹配跟踪该目标。短时遮挡期间，本地服务利用包含中心位置和速度的四维卡尔曼状态预测位置，等待目标重新出现。</p>
        <ModeTabs label="单目标跟踪模式" value={mode} onChange={setMode} modes={[
          { id: 'webcam', label: '实时摄像头' }, { id: 'replay', label: '离线演示与短视频' },
        ]} />
        {mode === 'webcam' ? <WebcamTracking ready={ready} sam={sam} />
          : <ExperimentResource<SotDemo> chapter="ch7" filename="sot_demo.json">{demo => <SotReplay demo={demo} ready={ready} sam={sam} />}</ExperimentResource>}
      </div>
    </BlueprintCard>
  </div>
}
