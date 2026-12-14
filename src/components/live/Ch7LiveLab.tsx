import { useEffect, useMemo, useRef, useState } from 'react'
import { trackEvents } from '../../lib/courseLabMath'
import type { Point, Tracker, TrackingReplay } from '../../types/advancedExperiments'
import { BlueprintCard } from '../blueprint/BlueprintCard'
import { MetricTile } from '../experiments/VisualWidgets'
import { LiveStatusBanner, type BackendProps } from './LiveStatusBanner'
import { chipButton, EngineBadge, ExperimentResource, frameUrls, labButton, Playback, SequenceUpload, strokePath, useFrameImages, usePlayback } from './shared'

const PALETTE = ['#1D4ED8', '#FF4D00', '#10963F', '#7340A9', '#D97706', '#0891B2', '#DB2777', '#65A30D', '#4F46E5', '#BE123C']
const eventLabel = { forward: '正向越线', backward: '反向越线', enter: '进入围栏', exit: '离开围栏' }
const defaultGate: Point[] = [[0.15, 0.62], [0.83, 0.62]]
const defaultZone: Point[] = [[0.27, 0.35], [0.68, 0.35], [0.78, 0.77], [0.26, 0.76]]

export function Ch7LiveLab(props: BackendProps) {
  const ready = props.backend.status === 'online' && !!props.backend.capabilities?.ch7_track
  const background = useMemo(() => frameUrls('ch7', 'vtest_frames', 100), [])
  return <div className="space-y-6">
    <LiveStatusBanner {...props}
      offline="离线回放：课程 vtest.mp4 的 100 个 5 FPS 采样帧作为底图，叠加同一批 YOLOv8n 行人检测驱动的 Deep SORT 与 ByteTrack 实测轨迹。"
      online={`后端在线：上传 15 秒内的 MP4 即可逐帧检测并跟踪${props.backend.engines?.ch7_track === 'builtin' ? '（本机未安装 deep_sort_realtime / lap，自动使用内置 SORT 与 ByteTrack-Lite）' : ''}。`} />
    <BlueprintCard figNo="LIVE 07" tag="上机 7-7 · 多目标跟踪" title="真实监控画面上的轨迹、计数线与电子围栏" headerRight={<EngineBadge online={ready} offlineText="课程视频实测回放" />}>
      <ExperimentResource<TrackingReplay> chapter="ch7" filename="tracks.json">{replay =>
        <SequenceUpload baseline={replay} baselineFrames={background} endpoint="/api/ch7/track_frames" ready={ready} notReady="需要本机后端与 yolov8n.pt；课程视频可直接回放。">
          {(result, frames, uploaded) => <TrackingCanvas replay={result} frames={frames} uploaded={uploaded} />}
        </SequenceUpload>}
      </ExperimentResource>
    </BlueprintCard>
  </div>
}

function TrackingCanvas({ replay, frames, uploaded }: { replay: TrackingReplay; frames?: string[]; uploaded: boolean }) {
  const player = usePlayback(replay.frames.length, replay.fps)
  const [tracker, setTracker] = useState<Tracker>('byte_track')
  const [gate, setGate] = useState<Point[]>(defaultGate)
  const [zone, setZone] = useState<Point[]>(defaultZone)
  const [edit, setEdit] = useState<'gate' | 'zone' | null>(null)
  const [trail, setTrail] = useState(12)
  const canvas = useRef<HTMLCanvasElement>(null)
  const { images, loaded } = useFrameImages(frames)
  const frame = replay.frames[player.index]
  const names = useMemo(() => ({ deep_sort: replay.trackers?.deep_sort ?? 'Deep SORT', byte_track: replay.trackers?.byte_track ?? 'ByteTrack' }), [replay])
  const events = useMemo(() => trackEvents(replay, tracker, gate.length === 2 ? [gate[0], gate[1]] : null, zone), [replay, tracker, gate, zone])
  const active = useMemo(() => events.filter(event => event.frame <= player.index), [events, player.index])
  const uniqueIds = useMemo(() => new Set(replay.frames.flatMap(row => row[tracker].map(track => track.id))).size, [replay, tracker])

  useEffect(() => {
    const node = canvas.current
    const context = node?.getContext('2d')
    if (!node || !context) return
    const { width, height } = node
    const sx = width / replay.width, sy = height / replay.height
    const picture = images.current[player.index]
    context.clearRect(0, 0, width, height)
    if (picture?.complete && picture.naturalWidth) context.drawImage(picture, 0, 0, width, height)
    else {
      context.fillStyle = '#ECE8DD'
      context.fillRect(0, 0, width, height)
      context.fillStyle = '#52514E'
      context.font = '14px monospace'
      context.fillText(`正在载入视频帧 ${loaded}/${frames?.length ?? 0}…`, 16, 28)
    }
    const scale = (points: Point[]): Point[] => points.map(([x, y]) => [x * width, y * height])
    context.lineWidth = 3
    context.setLineDash([8, 5])
    context.strokeStyle = '#1D4ED8'
    context.fillStyle = 'rgba(29, 78, 216, 0.10)'
    if (zone.length > 2) {
      context.beginPath()
      scale(zone).forEach(([x, y], index) => index ? context.lineTo(x, y) : context.moveTo(x, y))
      context.closePath()
      context.fill()
      context.stroke()
    } else strokePath(context, scale(zone))
    context.setLineDash([])
    context.strokeStyle = '#FF4D00'
    context.lineWidth = 4
    strokePath(context, scale(gate))
    // Trails: bottom-centre points of each identity over the last `trail` frames.
    if (trail > 0) {
      const history = new Map<number, Point[]>()
      for (let i = Math.max(0, player.index - trail); i <= player.index; i++) {
        for (const track of replay.frames[i][tracker]) {
          const [x1, , x2, y2] = track.box
          history.set(track.id, [...(history.get(track.id) ?? []), [((x1 + x2) / 2) * sx, y2 * sy]])
        }
      }
      context.lineWidth = 3
      history.forEach((points, id) => {
        if (points.length < 2) return
        context.strokeStyle = PALETTE[id % PALETTE.length]
        context.globalAlpha = 0.85
        strokePath(context, points)
        context.globalAlpha = 1
      })
    }
    context.font = 'bold 14px monospace'
    for (const track of frame[tracker]) {
      const [x1, y1, x2, y2] = track.box
      const color = PALETTE[track.id % PALETTE.length]
      context.lineWidth = 2.5
      context.strokeStyle = color
      context.strokeRect(x1 * sx, y1 * sy, (x2 - x1) * sx, (y2 - y1) * sy)
      const label = `#${track.id}`
      const w = context.measureText(label).width + 6
      context.fillStyle = color
      context.fillRect(x1 * sx, y1 * sy - 17, w, 17)
      context.fillStyle = '#fff'
      context.fillText(label, x1 * sx + 3, y1 * sy - 4)
    }
    context.fillStyle = 'rgba(22, 22, 21, 0.78)'
    context.fillRect(0, height - 26, width, 26)
    context.fillStyle = '#F6F4EE'
    context.font = '13px monospace'
    context.fillText(`${names[tracker]} · t = ${frame.time.toFixed(1)} s · ${frame[tracker].length} 条轨迹 · 越线 ${active.filter(e => e.kind === 'forward' || e.kind === 'backward').length} · 围栏事件 ${active.filter(e => e.kind === 'enter' || e.kind === 'exit').length}`, 10, height - 8)
  }, [frame, gate, zone, replay, tracker, trail, player.index, images, loaded, frames, names, active])

  function downloadEvents() {
    const csv = ['time_sec,frame,track_id,event', ...events.map(event => `${event.time.toFixed(3)},${event.frame},${event.track},${event.kind}`)].join('\n')
    const url = URL.createObjectURL(new Blob([csv], { type: 'text/csv;charset=utf-8' }))
    const link = document.createElement('a')
    link.href = url
    link.download = `cv-atlas-${tracker}-events.csv`
    link.click()
    window.setTimeout(() => URL.revokeObjectURL(url), 1000)
  }

  return <div className="space-y-4">
    <div className="flex flex-wrap items-center gap-2">
      {(['byte_track', 'deep_sort'] as const).map(value => <button key={value} type="button" className={chipButton} aria-pressed={tracker === value} onClick={() => setTracker(value)}>{names[value]}</button>)}
      <span className="mx-1 h-5 w-px bg-[#161615]/30" />
      <button type="button" className={chipButton} aria-pressed={edit === 'gate'} onClick={() => { setGate([]); setEdit('gate'); player.setPlaying(false) }}>画计数线</button>
      <button type="button" className={chipButton} aria-pressed={edit === 'zone'} onClick={() => { setZone([]); setEdit('zone'); player.setPlaying(false) }}>画多边形围栏</button>
      {edit === 'zone' && <button type="button" className={chipButton} disabled={zone.length < 3} onClick={() => setEdit(null)}>完成围栏</button>}
      <button type="button" className={chipButton} onClick={() => { setGate(defaultGate); setZone(defaultZone); setEdit(null) }}>恢复默认线区</button>
      <label className="ml-auto flex items-center gap-2 text-xs">轨迹尾迹 {trail} 帧<input type="range" className="bp-slider w-28" min={0} max={30} value={trail} onChange={event => setTrail(Number(event.target.value))} /></label>
    </div>
    <p aria-live="polite" className="text-xs text-[#52514E]">{edit === 'gate' ? `点击画面选择计数线端点（${gate.length}/2）` : edit === 'zone' ? `点击画面依次放置围栏顶点（${zone.length}/8），至少 3 个后点“完成围栏”` : '橙线为计数线，蓝色虚线区域为电子围栏；彩色折线为各 ID 最近若干帧的脚点轨迹。'}</p>
    <canvas ref={canvas} width={768} height={Math.round(768 * replay.height / replay.width)} role="img" aria-label="视频帧、跟踪框、轨迹尾迹、计数线与围栏"
      className={`block w-full border-[1.5px] border-[#161615] ${edit ? 'cursor-crosshair' : ''}`} onClick={event => {
        if (!edit) return
        const rect = event.currentTarget.getBoundingClientRect()
        const point: Point = [(event.clientX - rect.left) / rect.width, (event.clientY - rect.top) / rect.height]
        if (edit === 'zone' && zone.length < 8) setZone([...zone, point])
        if (edit === 'gate') {
          setGate([...gate, point])
          if (gate.length === 1) setEdit(null)
        }
      }} />
    <Playback length={replay.frames.length} fps={replay.fps} player={player} caption={`${frame[tracker].length} 条当前轨迹`} />
    <div className="grid grid-cols-2 gap-2 sm:grid-cols-5">
      <MetricTile label={`${uploaded ? '本片' : '全片'}独立 ID`} value={uniqueIds} sub={names[tracker]} accent="cobalt" />
      {Object.entries(eventLabel).map(([kind, label]) => <MetricTile key={kind} label={label} value={active.filter(event => event.kind === kind).length} sub="截至当前帧" accent={kind === 'forward' || kind === 'backward' ? 'signal' : 'ink'} />)}
    </div>
    {events.length > 0 ? <div className="grid grid-cols-1 gap-3 sm:grid-cols-[1fr_auto]">
      <ul className="max-h-40 overflow-auto border border-[#161615]/25 bg-[#F6F4EE] p-2 text-xs">
        {events.map((event, index) => <li key={index}><button type="button" className={`p-0.5 text-left hover:underline ${event.frame <= player.index ? 'text-[#1D4ED8]' : 'text-[#7C7A74]'}`} onClick={() => { player.setPlaying(false); player.setIndex(event.frame) }}>
          {event.time.toFixed(1)} s · ID {event.track} · {eventLabel[event.kind]}</button></li>)}
      </ul>
      <button type="button" className={`${labButton} self-start`} onClick={downloadEvents}>下载全片事件 CSV</button>
    </div> : <p className="text-xs text-[#52514E]">当前线区没有产生事件，可重画计数线或围栏。</p>}
  </div>
}
