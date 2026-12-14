import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { fetchExperimentJson, postJson, type AdvancedChapter } from '../../lib/api'
import { jointAngle, repetitionFrames, trackEvents } from '../../lib/courseLabMath'
import type { JointReplay, Point, PoseComparisonReplay, Tracker, TrackingReplay } from '../../types/advancedExperiments'
import { labButton } from './AdvancedImageLabs'

export function ExperimentResource<T>({ chapter, filename = 'metrics.json', children }: { chapter: AdvancedChapter; filename?: string; children: (value: T) => ReactNode }) {
  const [state, setState] = useState<{ data?: T; error?: string }>({})
  const [attempt, setAttempt] = useState(0)
  useEffect(() => {
    const request = new AbortController()
    setState({})
    fetchExperimentJson<T>(chapter, filename, request.signal).then(data => setState({ data })).catch(error => {
      if (!request.signal.aborted) setState({ error: error instanceof Error ? error.message : String(error) })
    })
    return () => request.abort()
  }, [chapter, filename, attempt])
  if (state.error) return <div role="alert" className="text-sm">{state.error} <button type="button" className={labButton} onClick={() => setAttempt(value => value + 1)}>重试</button></div>
  if (!state.data) return <div role="status" className="p-4 text-sm text-[#52514E]">正在读取实验结果…</div>
  return children(state.data)
}

function mediaEvent(video: HTMLVideoElement, event: 'loadeddata' | 'seeked') {
  return new Promise<void>((resolve, reject) => {
    function cleanup() {
      video.removeEventListener(event, finish)
      video.removeEventListener('error', fail)
      window.clearTimeout(timeout)
    }
    function finish() { cleanup(); resolve() }
    function fail() { cleanup(); reject(new Error('浏览器无法读取此视频')) }
    const timeout = window.setTimeout(fail, 8000)
    video.addEventListener(event, finish)
    video.addEventListener('error', fail)
  })
}

async function sampleVideo(file: File, progress: (count: number) => void) {
  if (file.size > 30 * 1024 * 1024) throw new Error('请选择 30 MiB 以内的视频')
  const url = URL.createObjectURL(file)
  const video = document.createElement('video')
  try {
    const loaded = mediaEvent(video, 'loadeddata')
    video.muted = true
    video.preload = 'auto'
    video.src = url
    await loaded
    if (!Number.isFinite(video.duration) || video.duration <= 0 || video.duration > 15.01)
      throw new Error('请选择 15 秒以内的视频')
    const dpi = Math.min(1, 640 / Math.max(video.videoWidth, video.videoHeight))
    const canvas = document.createElement('canvas')
    canvas.width = Math.round(video.videoWidth * dpi)
    canvas.height = Math.round(video.videoHeight * dpi)
    if (Math.min(canvas.width, canvas.height) < 16) throw new Error('视频宽度或高度过小')
    const context = canvas.getContext('2d')
    if (!context) throw new Error('浏览器无法生成采样帧')
    const fps = 5
    const frames: string[] = []
    for (let index = 0; index < Math.min(75, Math.ceil(video.duration * fps)); index++) {
      if (index > 0) {
        const seek = mediaEvent(video, 'seeked')
        video.currentTime = index / fps
        await seek
      }
      context.drawImage(video, 0, 0, canvas.width, canvas.height)
      frames.push(canvas.toDataURL('image/jpeg', .72))
      progress(index + 1)
    }
    return { frames, fps }
  } finally {
    video.removeAttribute('src')
    video.load()
    URL.revokeObjectURL(url)
  }
}

export function SequenceUpload<T>({ baseline, endpoint, ready, children }: {
  baseline: T; endpoint: string; ready: boolean; children: (replay: T, background?: string[]) => ReactNode
}) {
  const [uploaded, setUploaded] = useState<{ replay: T; frames: string[] } | null>(null)
  const [revision, setRevision] = useState(0)
  const [status, setStatus] = useState('')
  const [error, setError] = useState('')
  async function process(file: File) {
    setStatus('正在读取视频…')
    setError('')
    try {
      const data = await sampleVideo(file, count => setStatus(`已读取 ${count} 帧…`))
      setStatus('本机后端正在分析…')
      const result = await postJson<T>(endpoint, data)
      setUploaded({ replay: result, frames: data.frames })
      setRevision(value => value + 1)
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : String(cause))
    } finally {
      setStatus('')
    }
  }

  return <div className="space-y-4">
    <div className="flex flex-wrap items-center gap-3">
      <label className="text-sm">分析本机短视频<input type="file" accept="video/mp4,video/webm,video/quicktime"
        disabled={!ready || !!status} className="ml-2 max-w-full text-xs disabled:opacity-40" onChange={event => {
          const file = event.currentTarget.files?.[0]
          event.currentTarget.value = ''
          if (file) void process(file)
        }} /></label>
      {uploaded && <button type="button" className={labButton} disabled={!!status} onClick={() => { setUploaded(null); setRevision(value => value + 1) }}>恢复课程样例</button>}
    </div>
    <p className="text-xs text-[#52514E]">{ready ? '最多 15 秒。浏览器以每秒 5 帧采样，原视频留在浏览器。' : '本机模型就绪后可分析自己的视频。课程样例可直接回放。'}</p>
    {status && <p role="status" className="text-sm">{status}</p>}
    {error && <p role="alert" className="text-sm text-[#B42318]">{error}</p>}
    <div key={revision}>{children(uploaded?.replay ?? baseline, uploaded?.frames)}</div>
  </div>
}

function usePlayback(length: number, fps: number) {
  const [index, setIndex] = useState(0)
  const [playing, setPlaying] = useState(false)
  useEffect(() => {
    if (!playing) return
    const timer = window.setInterval(() => setIndex(value => (value + 1) % length), 1000 / fps)
    return () => window.clearInterval(timer)
  }, [length, fps, playing])
  return { index, setIndex, playing, setPlaying }
}

function Playback({ length, fps, player, caption }: { length: number; fps: number; player: ReturnType<typeof usePlayback>; caption: string }) {
  return <div className="flex flex-wrap items-center gap-3">
    <button className={labButton} type="button" onClick={() => player.setPlaying(!player.playing)}>{player.playing ? '暂停' : '播放'}</button>
    <input type="range" className="min-w-36 flex-1 accent-[#1D4ED8]" aria-label="播放位置" min={0} max={length - 1} value={player.index} onChange={event => { player.setPlaying(false); player.setIndex(Number(event.target.value)) }} />
    <span className="font-mono-tech text-xs">{(player.index / fps).toFixed(2)} s · {caption}</span>
  </div>
}

const eventLabel = { forward: '正向越线', backward: '反向越线', enter: '进入围栏', exit: '离开围栏' }
const defaultGate: [Point, Point] = [[.15, .62], [.83, .62]]
const defaultZone: Point[] = [[.27, .35], [.68, .35], [.78, .77], [.26, .76]]

function path(context: CanvasRenderingContext2D, points: Point[], close = false) {
  context.beginPath()
  points.forEach(([x, y], index) => index === 0 ? context.moveTo(x, y) : context.lineTo(x, y))
  if (close) context.closePath()
  context.stroke()
}

export function TrackingLab({ replay, background }: { replay: TrackingReplay; background?: string[] }) {
  const player = usePlayback(replay.frames.length, replay.fps)
  const [tracker, setTracker] = useState<Tracker>('byte_track')
  const [gate, setGate] = useState<Point[]>(defaultGate)
  const [zone, setZone] = useState<Point[]>(defaultZone)
  const [edit, setEdit] = useState<'gate' | 'zone' | null>(null)
  const canvas = useRef<HTMLCanvasElement>(null)
  const frame = replay.frames[player.index]
  const events = useMemo(() => trackEvents(replay, tracker, gate.length === 2 ? [gate[0], gate[1]] : null, zone), [replay, tracker, gate, zone])
  const active = events.filter(event => event.frame <= player.index)
  const hasVideo = !!background

  function downloadEvents() {
    const csv = ['time_sec,frame,track_id,event', ...events.map(event => `${event.time.toFixed(3)},${event.frame},${event.track},${event.kind}`)].join('\n')
    const url = URL.createObjectURL(new Blob([csv], { type: 'text/csv;charset=utf-8' }))
    const link = document.createElement('a')
    link.href = url
    link.download = `cv-atlas-${tracker}-events.csv`
    link.click()
    window.setTimeout(() => URL.revokeObjectURL(url), 1000)
  }

  useEffect(() => {
    const node = canvas.current
    const context = node?.getContext('2d')
    if (!node || !context) return
    const { width, height } = node
    const scale = (points: Point[]): Point[] => points.map(([x, y]) => [x * width, y * height])
    context.clearRect(0, 0, width, height)
    if (!hasVideo) {
      context.fillStyle = '#F6F4EE'
      context.fillRect(0, 0, width, height)
      context.strokeStyle = '#DDD9CC'
      context.lineWidth = 1
      for (let i = .1; i < .99; i += .1) {
        path(context, [[i * width, 0], [i * width, height]])
        path(context, [[0, i * height], [width, i * height]])
      }
    }
    context.lineWidth = 3
    context.strokeStyle = '#1D4ED8'
    path(context, scale(zone), zone.length > 2)
    context.strokeStyle = '#FF4D00'
    path(context, scale(gate))
    context.fillStyle = '#FF4D00'
    scale(gate).forEach(([x, y], index) => context.fillText(String(index + 1), x + 4, y - 4))
    context.strokeStyle = hasVideo ? '#FFF2D9' : '#161615'
    context.fillStyle = context.strokeStyle
    context.font = '15px monospace'
    context.lineWidth = 2
    frame[tracker].forEach(track => {
      const [x1, y1, x2, y2] = track.box
      const x = x1 / replay.width * width, y = y1 / replay.height * height
      const w = (x2 - x1) / replay.width * width, h = (y2 - y1) / replay.height * height
      context.strokeRect(x, y, w, h)
      context.fillText(`#${track.id}`, x, y - 3)
      context.fillRect(x + w / 2 - 2, y + h - 2, 4, 4)
    })
  }, [frame, gate, hasVideo, replay, tracker, zone])

  return <div className="space-y-4">
    <div className="flex flex-wrap items-center gap-2">
      <button type="button" className={labButton} aria-pressed={tracker === 'byte_track'} onClick={() => setTracker('byte_track')}>ByteTrack</button>
      <button type="button" className={labButton} aria-pressed={tracker === 'deep_sort'} onClick={() => setTracker('deep_sort')}>Deep SORT</button>
      <button type="button" className={labButton} aria-pressed={edit === 'gate'} onClick={() => { setGate([]); setEdit('gate'); player.setPlaying(false) }}>画计数线</button>
      <button type="button" className={labButton} aria-pressed={edit === 'zone'} onClick={() => { setZone([]); setEdit('zone'); player.setPlaying(false) }}>画围栏</button>
      {edit === 'zone' && <button type="button" className={labButton} disabled={zone.length < 3} onClick={() => setEdit(null)}>完成围栏</button>}
      <button type="button" className={labButton} onClick={() => { setGate(defaultGate); setZone(defaultZone); setEdit(null) }}>恢复默认线区</button>
    </div>
    <p aria-live="polite" className="text-xs text-[#52514E]">{edit === 'gate' ? `点击画面选择计数线端点（${gate.length}/2）` : edit === 'zone' ? `点击画面依次放置围栏顶点（${zone.length}/8）` : '显示同一视频中已实测的候选轨迹。橙线为计数线，蓝线为围栏。'}</p>
    <div className="relative border border-[#161615]/30">
    {background && <img src={background[player.index]} alt="" className="absolute inset-0 size-full" />}
    <canvas ref={canvas} width={768} height={Math.round(768 * replay.height / replay.width)} role="img" aria-label="短片轨迹、计数线和围栏" className={`relative block w-full ${edit ? 'cursor-crosshair' : ''}`} onClick={event => {
      if (!edit) return
      const rect = event.currentTarget.getBoundingClientRect()
      const point: Point = [(event.clientX - rect.left) / rect.width, (event.clientY - rect.top) / rect.height]
      if (edit === 'zone' && zone.length < 8) setZone([...zone, point])
      if (edit === 'gate') {
        setGate([...gate, point])
        if (gate.length === 1) setEdit(null)
      }
    }} />
    </div>
    <Playback length={replay.frames.length} fps={replay.fps} player={player} caption={`${frame[tracker].length} 条当前轨迹`} />
    <dl className="grid grid-cols-2 gap-2 text-sm sm:grid-cols-4">
      {Object.entries(eventLabel).map(([kind, label]) => <div key={kind} className="border border-[#161615]/25 bg-[#F6F4EE] p-2"><dt>{label}</dt><dd className="font-bold">{active.filter(event => event.kind === kind).length}</dd></div>)}
    </dl>
    {events.length > 0 && <ul className="max-h-44 overflow-auto text-xs">
      {events.map((event, index) => <li key={index}><button type="button" className="p-1 text-left text-[#1D4ED8] hover:underline" onClick={() => { player.setPlaying(false); player.setIndex(event.frame) }}>{event.time.toFixed(2)} s · ID {event.track} · {eventLabel[event.kind]}</button></li>)}
    </ul>}
    {events.length > 0 && <button type="button" className={labButton} onClick={downloadEvents}>下载全片事件 CSV</button>}
  </div>
}

const joints = { '左膝': [11, 13, 15], '右膝': [12, 14, 16], '左肘': [5, 7, 9], '右肘': [6, 8, 10] }
const limbs = [[5, 6], [5, 7], [7, 9], [6, 8], [8, 10], [5, 11], [6, 12], [11, 12], [11, 13], [13, 15], [12, 14], [14, 16]]

export function PoseComparison({ replay }: { replay: PoseComparisonReplay }) {
  const player = usePlayback(replay.frames.length, replay.fps)
  const first = useRef<HTMLCanvasElement>(null)
  const second = useRef<HTMLCanvasElement>(null)
  const current = replay.frames[player.index]
  useEffect(() => {
    for (const [canvas, poses] of [[first.current, current.alpha], [second.current, current.openpose]] as const) {
      const context = canvas?.getContext('2d')
      if (!canvas || !context) continue
      const { width, height } = canvas
      context.fillStyle = '#F6F4EE'
      context.fillRect(0, 0, width, height)
      const scale = ([x, y]: Point): Point => [x / replay.width * width, y / replay.height * height]
      poses.forEach((joints, index) => {
        context.lineWidth = 2
        context.fillStyle = context.strokeStyle = ['#1D4ED8', '#FF4D00', '#10634E', '#7340A9'][index % 4]
        for (const [a, b] of limbs) {
          const start = joints[a], end = joints[b]
          if (start && end) path(context, [scale(start), scale(end)])
        }
        for (const joint of joints) {
          if (!joint) continue
          const [x, y] = scale(joint)
          context.fillRect(x - 1.5, y - 1.5, 3, 3)
        }
      })
    }
  }, [current, replay.height, replay.width])
  const height = Math.round(640 * replay.height / replay.width)
  return <div className="space-y-3">
    <div className="grid gap-3 sm:grid-cols-2">
      <figure><canvas ref={first} width={640} height={height} role="img" aria-label="AlphaPose 骨架" className="block w-full border border-[#161615]/30" /><figcaption className="mt-1 text-xs">AlphaPose · {current.alpha.length} 人</figcaption></figure>
      <figure><canvas ref={second} width={640} height={height} role="img" aria-label="OpenPose PAF 骨架" className="block w-full border border-[#161615]/30" /><figcaption className="mt-1 text-xs">OpenPose PAF · {current.openpose.length} 人</figcaption></figure>
    </div>
    <Playback length={replay.frames.length} fps={replay.fps} player={player} caption={'同一采样帧'} />
    <p className="text-xs text-[#52514E]">两侧显示共有的 COCO-17 关节点。颜色用于区分同帧骨架。</p>
  </div>
}

export function ActionLab({ replay: { frames, fps, width, height, model }, background }: { replay: JointReplay; background?: string[] }) {
  const player = usePlayback(frames.length, fps)
  const [joint, setJoint] = useState<keyof typeof joints>('左膝')
  const [filtered, setFiltered] = useState(false)
  const [low, setLow] = useState(95)
  const [high, setHigh] = useState(155)
  const canvas = useRef<HTMLCanvasElement>(null)
  const chart = useRef<HTMLCanvasElement>(null)
  const measurements = filtered ? 'filtered' : 'raw'
  const angles = useMemo(() => frames.map(frame => jointAngle(joints[joint].map(index => frame[measurements][index]))), [frames, joint, measurements])
  const repetitions = repetitionFrames(angles, low, high)
  const current = frames[player.index]
  const points = current[measurements]
  const hasVideo = !!background

  useEffect(() => {
    const node = canvas.current
    const context = node?.getContext('2d')
    if (!node || !context) return
    context.clearRect(0, 0, node.width, node.height)
    if (!hasVideo) {
      context.fillStyle = '#F6F4EE'
      context.fillRect(0, 0, node.width, node.height)
    }
    const scale = (point: Point): Point => [point[0] / width * node.width, point[1] / height * node.height]
    context.strokeStyle = hasVideo ? '#FFF2D9' : '#161615'
    context.lineWidth = 3
    limbs.forEach(([first, last]) => {
      const a = points[first], b = points[last]
      if (a && b) path(context, [scale(a), scale(b)])
    })
    context.fillStyle = '#FF4D00'
    points.forEach((point, index) => {
      if (!point) return
      const [x, y] = scale(point)
      const radius = joints[joint].includes(index) ? 5 : 2.5
      context.beginPath()
      context.arc(x, y, radius, 0, Math.PI * 2)
      context.fill()
    })
  }, [hasVideo, height, joint, points, width])

  useEffect(() => {
    const node = chart.current
    const context = node?.getContext('2d')
    if (!node || !context) return
    const offset = 28
    const x = (index: number) => offset + index / Math.max(1, angles.length - 1) * (node.width - offset - 6)
    const y = (angle: number) => 8 + (180 - angle) / 180 * (node.height - 16)
    context.fillStyle = '#F6F4EE'
    context.fillRect(0, 0, node.width, node.height)
    context.font = '10px monospace'
    context.fillStyle = '#52514E'
    context.strokeStyle = '#7C7A74'
    context.setLineDash([4, 4])
    for (const angle of [low, high]) {
      context.fillText(`${angle}°`, 2, y(angle) + 3)
      path(context, [[offset, y(angle)], [node.width, y(angle)]])
    }
    context.setLineDash([])
    context.strokeStyle = '#1D4ED8'
    context.lineWidth = 2
    context.beginPath()
    angles.forEach((angle, index) => {
      if (angle === null) return
      if (index === 0 || angles[index - 1] === null) context.moveTo(x(index), y(angle))
      else context.lineTo(x(index), y(angle))
    })
    context.stroke()
    context.strokeStyle = '#FF4D00'
    path(context, [[x(player.index), 0], [x(player.index), node.height]])
  }, [angles, high, low, player.index])

  return <div className="space-y-4">
    {model && <p className="text-xs text-[#52514E]">{model} · 跟踪一名主体</p>}
    <div className="flex flex-wrap gap-3 text-sm">
      <label>关节 <select className="border border-[#161615]/60 bg-white p-2" value={joint} onChange={event => setJoint(event.target.value as keyof typeof joints)}>{Object.keys(joints).map(name => <option key={name}>{name}</option>)}</select></label>
      <label className="flex items-center gap-2"><input type="checkbox" checked={filtered} onChange={event => setFiltered(event.target.checked)} />显示滤波轨迹</label>
    </div>
    <div className="relative border border-[#161615]/30">
      {background && <img src={background[player.index]} alt="" className="absolute inset-0 size-full" />}
      <canvas ref={canvas} width={720} height={Math.round(720 * height / width)} role="img" aria-label="COCO-17 骨架序列" className="relative block w-full" />
    </div>
    <Playback length={frames.length} fps={fps} player={player} caption={`第 ${current.frame + 1} 帧 · ${joint} ${angles[player.index]?.toFixed(1) ?? '缺测'}°`} />
    <canvas ref={chart} width={720} height={140} role="img" aria-label="关节角度时间曲线" className="block w-full border border-[#161615]/30" />
    <div className="grid gap-3 sm:grid-cols-2 text-sm">
      <label>屈曲 ≤ {low}°<input className="mt-2 block w-full accent-[#1D4ED8]" type="range" min={40} max={high - 5} value={low} onChange={event => setLow(Number(event.target.value))} /></label>
      <label>伸展 ≥ {high}°<input className="mt-2 block w-full accent-[#1D4ED8]" type="range" min={low + 5} max={180} value={high} onChange={event => setHigh(Number(event.target.value))} /></label>
    </div>
    <p className="text-sm" aria-live="polite">完成屈伸 {repetitions.filter(index => index <= player.index).length} 次 · 全片 {repetitions.length} 次</p>
    <p className="text-xs text-[#52514E]">伸展、屈曲并再次达到伸展阈值算一次。原始观测缺失时重置计数状态，滤波模式可在缺测处使用模型预测。计数取自关节阈值规则。</p>
  </div>
}
