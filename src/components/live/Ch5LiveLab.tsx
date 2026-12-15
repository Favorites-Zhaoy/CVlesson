import { useEffect, useMemo, useRef, useState } from 'react'
import { Camera, Pause, Play, Square } from 'lucide-react'
import { expImgUrl, postJson } from '../../lib/api'
import { classCounts, filterAndSuppress, iou } from '../../lib/detection'
import type { DetectionPreset, DetectionResult, LiveDetector, LivePresetCandidates } from '../../types/advancedExperiments'
import { BlueprintCard } from '../blueprint/BlueprintCard'
import { HorizontalBarList, MetricTile } from '../experiments/VisualWidgets'
import { LiveStatusBanner, type BackendProps } from './LiveStatusBanner'
import { acceptImages, BoxOverlay, chipButton, downloadUrl, EngineBadge, errorText, ExperimentResource, labButton, ModeTabs, readImageFile, StatusLine } from './shared'
import { captureFrame, overlayContext, useRateMeter, useSerialLoop, useWebcam, WebcamStage } from './webcam'

const ORANGE = '#FF4D00', GREEN = '#53EF67', BLUE = '#1D4ED8'
const CLASS_COLORS = ['#FF4D00', '#1D4ED8', '#16A34A', '#7340A9', '#D97706', '#0891B2', '#DB2777', '#65A30D']
type Mode = 'image' | 'webcam'
type Detector = LiveDetector | 'street_compare'
const DETECTORS: Array<[LiveDetector, string]> = [
  ['yolov8n', 'YOLOv8n 全图'], ['yolov8n_tiles', 'YOLOv8n + SAHI'], ['faster_rcnn', 'Faster R-CNN'], ['viola_jones', 'Viola–Jones 人脸'],
]
const PRESET_INFO: Record<DetectionPreset, { label: string; hint: string; detector: Detector }> = {
  dense_traffic: { label: '俯拍路口 · 密集小目标', hint: 'YOLOv8n + SAHI · 差异高亮', detector: 'yolov8n_tiles' },
  street_occluded: { label: '林荫街景 · 多类别遮挡', hint: 'YOLOv8n / Faster R-CNN 对照', detector: 'street_compare' },
  group_faces: { label: '多人正面合照', hint: 'Viola–Jones 级联人脸', detector: 'viola_jones' },
}

const colorFor = (label: string) => CLASS_COLORS[[...label].reduce((sum, char) => sum + char.charCodeAt(0), 0) % CLASS_COLORS.length]

export function Ch5LiveLab(props: BackendProps) {
  const [mode, setMode] = useState<Mode>('image')
  return <div className="space-y-6">
    <LiveStatusBanner {...props}
      offline="三张内置样图可离线切换检测器、置信度与 NMS。连接本机后端后可检测上传图片和摄像头画面。"
      online="内置样图在浏览器即时重算。上传图片与摄像头调用本机后端。" />
    <ModeTabs label="目标检测实验模式" value={mode} onChange={setMode} modes={[
      { id: 'image', label: '多检测器图像检测', hint: '三张内置样图 / 自定义上传' },
      { id: 'webcam', label: '实时摄像头检测', hint: 'Webcam Live · 串行防堆积推理' },
    ]} />
    {mode === 'image' && <ExperimentResource<LivePresetCandidates> chapter="ch5" filename="live_presets_candidates.json">{library => <ImageDetection library={library} backend={props.backend} />}</ExperimentResource>}
    {mode === 'webcam' && <WebcamDetection {...props} />}
  </div>
}

function WebcamDetection({ backend }: BackendProps) {
  const webcam = useWebcam()
  const overlay = useRef<HTMLCanvasElement>(null)
  const [model, setModel] = useState<'yolov8n' | 'viola_jones'>('yolov8n')
  const [confidence, setConfidence] = useState(0.35)
  const [nmsIou, setNmsIou] = useState(0.45)
  const [paused, setPaused] = useState(false)
  const [result, setResult] = useState<DetectionResult | null>(null)
  const [snapshot, setSnapshot] = useState<string | null>(null)
  const [error, setError] = useState('')
  const meter = useRateMeter()
  const caps = backend.capabilities ?? {}
  const online = backend.status === 'online'
  const ready = online && (model === 'yolov8n' ? !!caps.ch5_detect : caps.ch5_viola_jones !== false)
  const live = webcam.state === 'live'

  function draw(found: DetectionResult) {
    const video = webcam.video.current
    if (!video) return
    const context = overlayContext(overlay.current, video.videoWidth, video.videoHeight)
    if (!context) return
    const sx = video.videoWidth / found.width, sy = video.videoHeight / found.height
    const size = Math.max(12, Math.round(video.videoWidth / 40))
    context.font = `bold ${size}px "Microsoft YaHei", sans-serif`
    context.lineWidth = Math.max(2, video.videoWidth / 220)
    for (const row of found.boxes) {
      const [x1, y1, x2, y2] = row.box
      const color = colorFor(row.label)
      context.strokeStyle = color
      context.strokeRect(x1 * sx, y1 * sy, (x2 - x1) * sx, (y2 - y1) * sy)
      const text = model === 'viola_jones' ? 'face' : `${row.label} ${row.score.toFixed(2)}`
      const width = context.measureText(text).width + 8
      const top = Math.max(0, y1 * sy - size - 6)
      context.fillStyle = color
      context.fillRect(x1 * sx, top, width, size + 6)
      context.fillStyle = '#FFFFFF'
      context.fillText(text, x1 * sx + 4, top + size)
    }
  }

  useSerialLoop(live && !paused && ready, async () => {
    const video = webcam.video.current
    const frame = video && captureFrame(video, 480, 0.72)
    if (!frame) return
    const started = performance.now()
    const body = model === 'viola_jones' ? { image: frame.url, model: 'viola_jones' }
      : { image: frame.url, model: 'yolov8n', mode: 'full', threshold: confidence, nms_iou: nmsIou }
    const found = await postJson<DetectionResult>('/api/ch5/detect', body)
    meter.tick(performance.now() - started)
    setResult(found)
    draw(found)
  }, cause => { setPaused(true); setError(`实时检测已暂停：${errorText(cause)}`) })

  useEffect(() => { if (!live) { setResult(null); setPaused(false) } }, [live])

  function togglePause() {
    const video = webcam.video.current
    if (!video) return
    if (paused) { setError(''); void video.play(); setPaused(false) } else { video.pause(); setPaused(true) }
  }
  function freeze() {
    const video = webcam.video.current
    if (!video || !video.videoWidth) return
    const canvas = document.createElement('canvas')
    canvas.width = video.videoWidth
    canvas.height = video.videoHeight
    const context = canvas.getContext('2d')!
    context.drawImage(video, 0, 0)
    if (overlay.current) context.drawImage(overlay.current, 0, 0)
    setSnapshot(canvas.toDataURL('image/jpeg', 0.9))
  }
  const counts = Object.entries(result?.class_counts ?? {})

  return <BlueprintCard figNo="LIVE 05-B" tag="Webcam Live" title="实时摄像头目标检测：480 px 截帧 → 后端推理 → 叠加画布" headerRight={<EngineBadge online={ready} offlineText="需本机后端" />}>
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
      <div className="space-y-3 lg:col-span-8">
        <WebcamStage webcam={webcam} overlay={overlay} idleText={online ? '点击「开启摄像头」，浏览器会请求摄像头权限；画面只在本机浏览器与本机后端之间传输。' : '实时检测需要本机后端在线。'}>
          {live && <span className="absolute start-2 top-2 bg-[#161615]/80 px-2 py-1 font-mono-tech text-[11px] text-[#F6F4EE]">
            {paused ? '已暂停' : `${meter.stats.fps.toFixed(1)} FPS · ${meter.stats.ms.toFixed(0)} ms/帧`}
          </span>}
        </WebcamStage>
        <div className="flex flex-wrap gap-2">
          {!live ? <button type="button" disabled={!ready || webcam.state === 'starting'} onClick={() => { setError(''); meter.reset(); void webcam.start() }}
            className="inline-flex items-center gap-1.5 border-[1.5px] border-[#161615] bg-[#FF4D00] px-4 py-2 text-xs font-bold text-white shadow-[2px_2px_0_0_#161615] disabled:opacity-40">
            <Camera className="size-4" />开启摄像头实时识别</button>
            : <>
              <button type="button" className={`${labButton} inline-flex items-center gap-1.5`} onClick={togglePause}>{paused ? <Play className="size-3.5" /> : <Pause className="size-3.5" />}{paused ? '继续' : '暂停画面'}</button>
              <button type="button" className={`${labButton} inline-flex items-center gap-1.5`} onClick={freeze}><Camera className="size-3.5" />截帧定格</button>
              <button type="button" className={`${labButton} inline-flex items-center gap-1.5`} onClick={() => webcam.stop()}><Square className="size-3.5" />停止摄像头</button>
            </>}
        </div>
        <StatusLine error={webcam.error || error} />
        {snapshot && <figure className="space-y-1.5 border border-[#161615]/30 bg-[#F6F4EE] p-2">
          <img src={snapshot} alt="定格帧与检测框" className="w-full max-w-md border border-[#161615]/40" />
          <figcaption className="flex flex-wrap items-center gap-2 text-xs text-[#52514E]">定格帧（含检测框）仅保存在浏览器内存中。
            <button type="button" className={labButton} onClick={() => downloadUrl(snapshot, 'cv-atlas-webcam-detect.jpg')}>下载</button>
            <button type="button" className={labButton} onClick={() => setSnapshot(null)}>清除</button></figcaption>
        </figure>}
      </div>
      <div className="space-y-4 lg:col-span-4">
        <div className="space-y-2">
          <div className="font-mono-tech text-[11px] font-bold">检测器</div>
          <div className="grid grid-cols-2 gap-1.5">
            <button type="button" className={chipButton} aria-pressed={model === 'yolov8n'} disabled={online && !caps.ch5_detect} onClick={() => setModel('yolov8n')}>YOLOv8n（COCO 80 类）</button>
            <button type="button" className={chipButton} aria-pressed={model === 'viola_jones'} onClick={() => setModel('viola_jones')}>Viola–Jones 人脸</button>
          </div>
        </div>
        {model === 'yolov8n' && <>
          <label className="block text-xs"><span className="font-mono-tech">Conf 置信度阈值 = {confidence.toFixed(2)}</span>
            <input type="range" className="bp-slider mt-2" min={0.05} max={0.95} step={0.05} value={confidence} onChange={event => setConfidence(Number(event.target.value))} /></label>
          <label className="block text-xs"><span className="font-mono-tech">NMS IoU 阈值 = {nmsIou.toFixed(2)}</span>
            <input type="range" className="bp-slider bp-slider-cobalt mt-2" min={0.1} max={0.9} step={0.05} value={nmsIou} onChange={event => setNmsIou(Number(event.target.value))} /></label>
        </>}
        <div className="grid grid-cols-2 gap-2">
          <MetricTile label="实时帧率" value={live ? `${meter.stats.fps.toFixed(1)} FPS` : '—'} sub={`已处理 ${meter.stats.frames} 帧`} accent="positive" />
          <MetricTile label="单帧往返" value={live ? `${meter.stats.ms.toFixed(0)} ms` : '—'} sub={result ? `后端推理 ${result.elapsed_ms} ms` : '截帧 + 传输 + 推理'} accent="cobalt" />
          <MetricTile label="当前目标数" value={result ? result.boxes.length : '—'} sub={result ? `${result.width}×${result.height} 输入` : ''} accent="signal" />
          <MetricTile label="推理设备" value={result?.device ?? '—'} sub={result?.model} />
        </div>
        <div className="border border-[#161615] bg-[#F6F4EE] p-3">
          <div className="mb-2 font-mono-tech text-[11px] font-bold">当前帧类别计数</div>
          {counts.length ? <HorizontalBarList unit="" items={counts.map(([label, value]) => ({ label, value, color: colorFor(label) }))} />
            : <p className="text-xs text-[#52514E]">{live ? '当前帧未检出目标' : '开启摄像头后实时更新'}</p>}
        </div>
        <p className="text-xs leading-relaxed text-[#52514E]">每次只有一个请求在途：上一帧结果返回后才截取下一帧，网络或 CPU 较慢时帧率自动降低，而不会积压请求、画面越来越滞后。离开本页、切换模式或页面切到后台时摄像头会被释放。</p>
      </div>
    </div>
  </BlueprintCard>
}

function ImageDetection({ library, backend }: { library: LivePresetCandidates; backend: BackendProps['backend'] }) {
  const [preset, setPreset] = useState<DetectionPreset>('dense_traffic')
  const [upload, setUpload] = useState<string | null>(null)
  const [detector, setDetector] = useState<Detector>('yolov8n_tiles')
  const [highlight, setHighlight] = useState(true)
  const [confidence, setConfidence] = useState(.25)
  const [nmsIou, setNmsIou] = useState(.45)
  const [scaleFactor, setScaleFactor] = useState(1.1)
  const [neighbors, setNeighbors] = useState(5)
  const [result, setResult] = useState<DetectionResult | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const active = useRef<AbortController | null>(null)
  const inputVersion = useRef(0)
  const sample = library.presets[preset]
  const image = upload ?? expImgUrl(sample.chapter, sample.image)
  const online = backend.status === 'online'
  const caps = backend.capabilities
  const available: Record<LiveDetector, boolean> = {
    yolov8n: online && !!caps?.ch5_detect,
    yolov8n_tiles: online && !!caps?.ch5_detect,
    faster_rcnn: online && !!caps?.ch5_faster_rcnn,
    viola_jones: online && caps?.ch5_viola_jones !== false,
  }
  const selected = detector === 'street_compare' ? 'faster_rcnn' : detector
  const comparison = !upload && detector === 'street_compare'
  const offline = useMemo(() => {
    if (upload) return null
    const matched = sample.detectors[selected]
    const kept = filterAndSuppress(matched.boxes, confidence, nmsIou).slice(0, 300)
    const full = selected === 'yolov8n_tiles' || comparison
      ? filterAndSuppress(sample.detectors.yolov8n.boxes, confidence, nmsIou).slice(0, 300) : []
    const boxes = selected === 'yolov8n_tiles' ? kept.map(row => ({ ...row, new_from_tiles: !full.some(other => other.label === row.label && iou(other.box, row.box) >= .5) })) : kept
    return { ...matched, boxes, width: sample.width, height: sample.height, device: library.device,
      full_count: full.length, new_count: boxes.filter(row => row.new_from_tiles).length, full }
  }, [upload, sample, selected, confidence, nmsIou, comparison, library.device])
  const output = upload ? result : offline
  const counts = classCounts(output?.boxes ?? [])
  const showDiff = selected === 'yolov8n_tiles' && highlight
  const hasHaarControls = upload !== null && selected === 'viola_jones'

  useEffect(() => () => { ++inputVersion.current; active.current?.abort() }, [])

  function clearResult() {
    active.current?.abort()
    active.current = null
    setResult(null)
    setBusy(false)
    setError('')
  }

  function choose(id: DetectionPreset) {
    ++inputVersion.current
    clearResult()
    setPreset(id)
    setUpload(null)
    setDetector(PRESET_INFO[id].detector)
    setHighlight(true)
    setConfidence(.25)
    setNmsIou(.45)
  }

  async function run(target: string, model: LiveDetector) {
    if (!available[model]) return
    active.current?.abort()
    const request = new AbortController()
    active.current = request
    setBusy(true)
    setResult(null)
    setError('')
    try {
      const settings = model === 'viola_jones' ? { model, scale_factor: scaleFactor, min_neighbors: neighbors }
        : { model: model === 'faster_rcnn' ? model : 'yolov8n', mode: model === 'yolov8n_tiles' ? 'tiles' : 'full', threshold: confidence, nms_iou: nmsIou }
      const found = await postJson<DetectionResult>('/api/ch5/detect', { image: target, ...settings }, request.signal)
      if (!request.signal.aborted) setResult(found)
    } catch (cause) {
      if (!request.signal.aborted) setError(errorText(cause))
    } finally {
      if (active.current === request) {
        active.current = null
        setBusy(false)
      }
    }
  }

  function annotations(boxes: DetectionResult['boxes'], color: string, difference = false) {
    return boxes.map(row => {
      const added = difference && row.new_from_tiles
      return { box: row.box, color: added ? GREEN : color, thick: added,
        title: hasHaarControls ? 'face' : `${added ? '切片新增 · ' : ''}${row.label} ${row.score.toFixed(2)}` }
    })
  }

  return <BlueprintCard figNo="LIVE 05-A" tag="目标检测" title="三张实景样图与自定义检测" headerRight={upload ? <EngineBadge online={online} offlineText="需本机后端" /> : <EngineBadge online={false} offlineText="浏览器筛选实测候选框" />}>
    <div className="space-y-4">
      <div className="grid gap-2 sm:grid-cols-3" aria-label="内置检测样图">
        {(Object.keys(PRESET_INFO) as DetectionPreset[]).map(id => {
          const info = PRESET_INFO[id]
          const entry = library.presets[id]
          return <button key={id} type="button" aria-pressed={!upload && id === preset} onClick={() => choose(id)}
            className="flex min-w-0 items-center gap-2 border border-[#161615]/40 bg-white p-1.5 text-left hover:border-[#161615] aria-pressed:border-[#161615] aria-pressed:bg-[#ECE8DD] aria-pressed:shadow-[2px_2px_0_0_#FF4D00] sm:block">
            <img src={expImgUrl(entry.chapter, entry.image)} alt="" className="h-16 w-24 shrink-0 border border-[#161615]/30 object-cover sm:h-24 sm:w-full" />
            <span className="block p-1 text-xs font-bold">{info.label}<span className="mt-1 block font-mono-tech text-[10px] font-normal text-[#52514E]">{info.hint}</span></span>
          </button>
        })}
      </div>
      <div className="grid gap-5 lg:grid-cols-[minmax(0,2fr)_minmax(0,1fr)]">
        <div className="min-w-0 space-y-3">
          {comparison && offline ? <div className="grid gap-2 sm:grid-cols-2">
            <figure className="space-y-1.5">
              <figcaption className="font-mono-tech text-xs font-bold">YOLOv8n · {offline.full_count} 框</figcaption>
              <BoxOverlay src={image} width={offline.width} height={offline.height} boxes={annotations(offline.full, ORANGE)} alt="林荫街景的 YOLOv8n 检测框" />
            </figure>
            <figure className="space-y-1.5">
              <figcaption className="font-mono-tech text-xs font-bold">Faster R-CNN · {offline.boxes.length} 框</figcaption>
              <BoxOverlay src={image} width={offline.width} height={offline.height} boxes={annotations(offline.boxes, BLUE)} alt="同一林荫街景的 Faster R-CNN 检测框" />
            </figure>
          </div> : output ? <BoxOverlay src={image} width={output.width} height={output.height}
            boxes={annotations(output.boxes, selected === 'faster_rcnn' || selected === 'viola_jones' ? BLUE : ORANGE, showDiff)} alt="当前图像及检测框" />
            : <img src={image} alt="待检测图片" className="w-full border border-[#161615]/40" />}
          {showDiff && output && <p className="text-xs text-[#52514E]">全图 {output.full_count} 框 → 切片 {output.boxes.length} 框。亮绿框为切片预测中与全图同类框 IoU 均低于 0.5 的框。</p>}
        </div>
        <div className="min-w-0 space-y-3">
          <label className="block text-xs font-semibold">上传自定义图片（≤ 8 MiB）
            <input type="file" accept={acceptImages} disabled={!online} className="mt-1 block w-full text-xs disabled:opacity-40" onChange={async event => {
              const file = event.currentTarget.files?.[0]
              event.currentTarget.value = ''
              if (!file) return
              const version = ++inputVersion.current
              try {
                const next = await readImageFile(file)
                if (version !== inputVersion.current) return
                const model = available[selected] ? selected : DETECTORS.find(([id]) => available[id])?.[0] ?? selected
                clearResult()
                setUpload(next)
                setDetector(model)
                void run(next, model)
              } catch (cause) { if (version === inputVersion.current) setError(errorText(cause)) }
            }} />
          </label>
          <div className="flex flex-wrap gap-1.5" aria-label="检测器">
            {DETECTORS.map(([id, name]) => <button type="button" key={id} className={chipButton} disabled={!!upload && !available[id]} aria-pressed={detector === id} onClick={() => {
              clearResult()
              setDetector(id)
              if (upload) void run(upload, id)
            }}>{name}</button>)}
            {!upload && preset === 'street_occluded' && <button type="button" className={chipButton} aria-pressed={comparison} onClick={() => setDetector('street_compare')}>同图对照</button>}
          </div>
          {selected === 'yolov8n_tiles' && <div className="flex flex-wrap gap-1.5" aria-label="SAHI 叠框视图">
            <button type="button" className={chipButton} aria-pressed={!highlight} onClick={() => setHighlight(false)}>切片框</button>
            <button type="button" className={chipButton} aria-pressed={highlight} onClick={() => setHighlight(true)}>差异高亮</button>
          </div>}
          {hasHaarControls ? <>
            <label className="block text-xs">scaleFactor {scaleFactor.toFixed(2)}
              <input type="range" className="bp-slider mt-2" min={1.05} max={1.4} step={.05} value={scaleFactor} onChange={event => { clearResult(); setScaleFactor(Number(event.target.value)) }} /></label>
            <label className="block text-xs">minNeighbors {neighbors}
              <input type="range" className="bp-slider bp-slider-cobalt mt-2" min={1} max={12} value={neighbors} onChange={event => { clearResult(); setNeighbors(Number(event.target.value)) }} /></label>
          </> : <>
            <label className="block text-xs font-mono-tech">Conf 置信度 {confidence.toFixed(2)}
              <input type="range" className="bp-slider mt-2" min={library.conf_floor} max={.95} step={.05} value={confidence} onChange={event => { clearResult(); setConfidence(Number(event.target.value)) }} /></label>
            <label className="block text-xs font-mono-tech">NMS IoU {nmsIou.toFixed(2)}
              <input type="range" className="bp-slider bp-slider-cobalt mt-2" min={.1} max={.9} step={.05} value={nmsIou} onChange={event => { clearResult(); setNmsIou(Number(event.target.value)) }} /></label>
          </>}
          {!upload && selected === 'viola_jones' && <p className="text-xs text-[#52514E]">Haar 滑块使用级联判别分数的 sigmoid 映射，范围为 0–1。</p>}
          {upload && <button type="button" className={`${labButton} w-full`} disabled={!available[selected] || busy} onClick={() => void run(upload, selected)}>按当前参数检测</button>}
          <StatusLine busy={busy ? '正在调用本机后端…' : ''} error={error} />
          {output && <div className="grid grid-cols-2 gap-2">
            <MetricTile label={comparison ? 'YOLOv8n → Faster R-CNN' : '保留检测框'} value={comparison ? `${offline?.full_count} → ${output.boxes.length}` : output.boxes.length} accent="cobalt" />
            <MetricTile label={upload ? '后端推理' : '候选导出时实测推理'} value={`${output.elapsed_ms} ms`} sub={`${output.tiles} 次输入 · ${output.device}${comparison ? ' · Faster R-CNN' : ''}`} />
            {showDiff && <MetricTile label="切片新增框" value={`+${output.new_count ?? 0}`} accent="positive" />}
          </div>}
          <div className="border border-[#161615] bg-[#F6F4EE] p-3">
            <div className="mb-2 font-mono-tech text-xs font-bold">{comparison ? 'Faster R-CNN 类别计数' : '当前类别计数'}</div>
            {counts.length ? <HorizontalBarList unit="" items={counts.map(([label, value]) => ({ label, value, color: colorFor(label) }))} />
              : <p className="text-xs text-[#52514E]">{output ? '当前阈值下无检测框' : '检测完成后更新'}</p>}
          </div>
        </div>
      </div>
    </div>
  </BlueprintCard>
}
