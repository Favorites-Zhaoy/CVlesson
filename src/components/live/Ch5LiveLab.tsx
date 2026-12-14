import { useEffect, useMemo, useRef, useState } from 'react'
import { Camera, Pause, Play, Square } from 'lucide-react'
import { expImgUrl, postJson } from '../../lib/api'
import { classCounts, filterAndSuppress, matchTruth, type Candidate } from '../../lib/detection'
import type { DetectionMetrics, DetectionMode, DetectionResult, LiveCandidates } from '../../types/advancedExperiments'
import { BlueprintCard } from '../blueprint/BlueprintCard'
import { HorizontalBarList, MetricTile } from '../experiments/VisualWidgets'
import { LiveStatusBanner, type BackendProps } from './LiveStatusBanner'
import { acceptImages, BoxOverlay, chipButton, downloadUrl, EngineBadge, errorText, ExperimentResource, labButton, ModeTabs, readImageFile, StatusLine } from './shared'
import { captureFrame, overlayContext, useRateMeter, useSerialLoop, useWebcam, WebcamStage } from './webcam'

const ORANGE = '#FF4D00', GREEN = '#16A34A', BLUE = '#1D4ED8', GRAY = '#7C7A74'
const CLASS_COLORS = ['#FF4D00', '#1D4ED8', '#16A34A', '#7340A9', '#D97706', '#0891B2', '#DB2777', '#65A30D']
type View = DetectionMode | 'diff'
type Detector = 'yolov8n' | 'yolov8n_tiles' | 'viola_jones' | 'faster_rcnn'
type Mode = 'offline' | 'upload' | 'webcam'

const colorFor = (label: string) => CLASS_COLORS[[...label].reduce((sum, char) => sum + char.charCodeAt(0), 0) % CLASS_COLORS.length]

export function Ch5LiveLab(props: BackendProps) {
  const [mode, setMode] = useState<Mode>('offline')
  return <div className="space-y-6">
    <LiveStatusBanner {...props}
      offline="离线模式直接可用：载入 scene.jpg 上 YOLOv8n 的实测低阈值候选框（conf ≥ 0.05），置信度与 NMS 滑块在浏览器中实时重算，统计 TP / FP / FN 与类别计数。"
      online="后端在线：可上传自定义图片，在 YOLOv8n 全图、YOLOv8n + SAHI 切片、Viola–Jones 人脸级联与 Faster R-CNN 之间切换，或打开摄像头逐帧实时检测。" />
    <ModeTabs label="目标检测实验模式" value={mode} onChange={setMode} modes={[
      { id: 'offline', label: '离线样例实测', hint: 'scene.jpg 实测候选框 · 无需后端' },
      { id: 'upload', label: '上传图片检测', hint: 'YOLOv8n / SAHI / V–J / Faster R-CNN' },
      { id: 'webcam', label: '实时摄像头检测', hint: 'Webcam Live · 串行防堆积推理' },
    ]} />
    {mode === 'offline' && <ExperimentResource<DetectionMetrics> chapter="ch5">{metrics =>
      <ExperimentResource<LiveCandidates> chapter="ch5" filename="live_candidates.json">{candidates =>
        <OfflineDetection metrics={metrics} candidates={candidates} />}
      </ExperimentResource>}
    </ExperimentResource>}
    {mode === 'upload' && <OnlineDetection {...props} onWebcam={() => setMode('webcam')} />}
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

  return <BlueprintCard figNo="LIVE 05-C" tag="Webcam Live" title="实时摄像头目标检测：480 px 截帧 → 后端推理 → 叠加画布" headerRight={<EngineBadge online={ready} offlineText="需本机后端" />}>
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

function OfflineDetection({ metrics, candidates }: { metrics: DetectionMetrics; candidates: LiveCandidates }) {
  const [view, setView] = useState<View>('diff')
  const [confidence, setConfidence] = useState(0.25)
  const [nmsIou, setNmsIou] = useState(0.45)
  const truth = candidates.truth
  const kept = useMemo(() => ({
    full: filterAndSuppress(candidates.modes.full.boxes, confidence, nmsIou),
    tiles: filterAndSuppress(candidates.modes.tiles.boxes, confidence, nmsIou),
  }), [candidates, confidence, nmsIou])
  const scores = { full: matchTruth(kept.full, truth), tiles: matchTruth(kept.tiles, truth) }
  const shownMode: DetectionMode = view === 'full' ? 'full' : 'tiles'
  const shown = kept[shownMode]
  const match = scores[shownMode]
  const fullHits = new Set(scores.full.pairs.values())
  const recovered = [...scores.tiles.pairs.values()].filter(t => !fullHits.has(t))
  const boxes = [
    ...match.missed.map(t => ({ box: truth[t], title: `漏检 GT${t + 1}`, color: BLUE, dashed: true })),
    ...shown.map((row, index) => {
      const hit = match.pairs.get(index)
      if (hit === undefined) return { box: row.box, title: `${row.label} ${row.score.toFixed(2)}`, color: GRAY, dashed: true }
      const isNew = view === 'diff' && !fullHits.has(hit)
      return { box: row.box, title: `${isNew ? '切片新增 ' : ''}${row.label} ${row.score.toFixed(2)}`, color: isNew ? GREEN : ORANGE, thick: isNew }
    }),
  ]
  const counts = classCounts(shown)
  const published = metrics.results[shownMode]
  return <BlueprintCard figNo="LIVE 05-A" tag="离线实时交互" title="置信度过滤 + 类别 NMS + 全图 / SAHI 切片对比（scene.jpg）" headerRight={<EngineBadge online={false} />}>
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
      <div className="space-y-4 lg:col-span-4">
        <div className="space-y-2">
          <div className="font-mono-tech text-[11px] font-bold">推理方式</div>
          <div className="flex flex-wrap gap-1.5">
            {([['full', '全图推理'], ['tiles', 'SAHI 切片推理'], ['diff', '差异高亮（绿 = 切片新增）']] as const).map(([id, label]) =>
              <button key={id} type="button" className={chipButton} aria-pressed={view === id} onClick={() => setView(id)}>{label}</button>)}
          </div>
        </div>
        <label className="block text-xs"><span className="font-mono-tech">置信度阈值 = {confidence.toFixed(2)}</span>
          <input type="range" className="bp-slider mt-2" min={0.05} max={0.95} step={0.05} value={confidence} onChange={event => setConfidence(Number(event.target.value))} /></label>
        <label className="block text-xs"><span className="font-mono-tech">NMS IoU 阈值 = {nmsIou.toFixed(2)}</span>
          <input type="range" className="bp-slider bp-slider-cobalt mt-2" min={0.1} max={0.9} step={0.05} value={nmsIou} onChange={event => setNmsIou(Number(event.target.value))} /></label>
        <div className="grid grid-cols-3 gap-2">
          <MetricTile label="TP" value={match.tp} accent="positive" />
          <MetricTile label="FP" value={match.fp} accent="signal" />
          <MetricTile label="FN" value={match.fn} accent="cobalt" />
        </div>
        <div className="grid grid-cols-2 gap-2">
          <MetricTile label="保留框 / 候选框" value={`${shown.length} / ${candidates.modes[shownMode].boxes.length}`} sub={`${shownMode === 'full' ? 1 : candidates.tiles} 次网络输入`} />
          <MetricTile label="RTX 4090 p50" value={`${published.p50_ms} ms`} sub={`本机 CPU 实测 ${candidates.modes[shownMode].cpu_ms} ms`} />
        </div>
        {view === 'diff' && <p className="border-l-4 border-l-[#16A34A] bg-[#F6F4EE] px-3 py-2 text-xs text-[#52514E]">当前阈值下，切片比全图多找回 <strong className="text-[#161615]">{recovered.length}</strong> 个参考目标（GT {recovered.map(t => t + 1).join('、') || '—'}）。</p>}
      </div>
      <div className="space-y-3 lg:col-span-8">
        <BoxOverlay src={expImgUrl('ch5', candidates.image)} width={candidates.width} height={candidates.height} boxes={boxes} alt="scene.jpg 与当前阈值下的检测框" />
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
          <div className="border border-[#161615] bg-[#F6F4EE] p-3">
            <div className="mb-2 font-mono-tech text-[11px] font-bold">类别计数（当前保留框）</div>
            {counts.length ? <HorizontalBarList unit="" items={counts.map(([label, value]) => ({ label, value, highlight: label === 'cat' }))} /> : <p className="text-xs text-[#52514E]">阈值过高，无保留框</p>}
          </div>
          <p className="text-xs leading-relaxed text-[#52514E]">橙框为与参考框匹配的 cat，亮绿框为仅切片模式找回的小目标，蓝色虚线为漏检参考框，灰色虚线为未计入 TP 的其他类别（如把小猫误判为 kite）。候选框由 yolov8n.pt 在 conf ≥ 0.05 下实测导出；在 0.25 / 0.45 工作点复现发布结果（全图 {metrics.results.full.boxes.length} 框、切片 {metrics.results.tiles.boxes.length} 框）。</p>
        </div>
      </div>
    </div>
  </BlueprintCard>
}

function OnlineDetection({ backend, onWebcam }: BackendProps & { onWebcam: () => void }) {
  const [image, setImage] = useState<string | null>(null)
  const [detector, setDetector] = useState<Detector>('yolov8n_tiles')
  const [confidence, setConfidence] = useState(0.25)
  const [nmsIou, setNmsIou] = useState(0.45)
  const [scaleFactor, setScaleFactor] = useState(1.1)
  const [neighbors, setNeighbors] = useState(5)
  const [result, setResult] = useState<DetectionResult | null>(null)
  const [busy, setBusy] = useState('')
  const [error, setError] = useState('')
  const caps = backend.capabilities ?? {}
  const online = backend.status === 'online'
  const available: Record<Detector, boolean> = {
    yolov8n: online && !!caps.ch5_detect, yolov8n_tiles: online && !!caps.ch5_detect,
    viola_jones: online && caps.ch5_viola_jones !== false, faster_rcnn: online && !!caps.ch5_faster_rcnn,
  }

  async function run(target = image) {
    if (!target) return
    setBusy(detector === 'faster_rcnn' ? 'Faster R-CNN 推理中（CPU 约 3–5 秒）…' : '推理中…')
    setError('')
    try {
      const body = detector === 'viola_jones' ? { image: target, model: 'viola_jones', scale_factor: scaleFactor, min_neighbors: neighbors }
        : { image: target, model: detector === 'faster_rcnn' ? 'faster_rcnn' : 'yolov8n', mode: detector === 'yolov8n_tiles' ? 'tiles' : 'full', threshold: confidence, nms_iou: nmsIou }
      setResult(await postJson<DetectionResult>('/api/ch5/detect', body))
    } catch (err) {
      setError(errorText(err))
    } finally {
      setBusy('')
    }
  }
  const counts = result ? Object.entries(result.class_counts ?? {}) : []
  return <BlueprintCard figNo="LIVE 05-B" tag="后端在线升级" title="上传图片：YOLOv8n / SAHI 切片 / Viola–Jones / Faster R-CNN" headerRight={<EngineBadge online={online} offlineText="需本机后端" />}>
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
      <div className="space-y-3 lg:col-span-4">
        <label className="block text-xs">上传图片（JPEG / PNG / WebP，≤ 8 MiB）
          <input type="file" accept={acceptImages} disabled={!online} className="mt-1 block w-full text-xs disabled:opacity-40" onChange={async event => {
            const file = event.currentTarget.files?.[0]
            event.currentTarget.value = ''
            if (!file) return
            try { const url = await readImageFile(file); setImage(url); setResult(null); await run(url) } catch (err) { setError(errorText(err)) }
          }} /></label>
        <button type="button" disabled={!online || !caps.ch5_detect} onClick={onWebcam}
          className="inline-flex w-full items-center justify-center gap-1.5 border-[1.5px] border-[#161615] bg-[#FF4D00] px-3 py-2 text-xs font-bold text-white shadow-[2px_2px_0_0_#161615] disabled:opacity-40">
          <Camera className="size-4" />开启摄像头实时识别</button>
        <div className="grid grid-cols-2 gap-1.5">
          {([['yolov8n', 'YOLOv8n 全图'], ['yolov8n_tiles', 'YOLOv8n + SAHI'], ['viola_jones', 'Viola–Jones 人脸'], ['faster_rcnn', 'Faster R-CNN']] as const).map(([id, label]) =>
            <button key={id} type="button" className={chipButton} aria-pressed={detector === id} disabled={!available[id]} onClick={() => { setDetector(id); setResult(null) }}>{label}</button>)}
        </div>
        {detector === 'viola_jones' ? <>
          <label className="block text-xs"><span className="font-mono-tech">scaleFactor = {scaleFactor.toFixed(2)}</span>
            <input type="range" className="bp-slider mt-2" min={1.05} max={1.4} step={0.05} value={scaleFactor} onChange={event => setScaleFactor(Number(event.target.value))} /></label>
          <label className="block text-xs"><span className="font-mono-tech">minNeighbors = {neighbors}</span>
            <input type="range" className="bp-slider bp-slider-cobalt mt-2" min={1} max={12} value={neighbors} onChange={event => setNeighbors(Number(event.target.value))} /></label>
        </> : <>
          <label className="block text-xs"><span className="font-mono-tech">置信度阈值 = {confidence.toFixed(2)}</span>
            <input type="range" className="bp-slider mt-2" min={0.05} max={0.95} step={0.05} value={confidence} onChange={event => setConfidence(Number(event.target.value))} /></label>
          <label className="block text-xs"><span className="font-mono-tech">NMS IoU 阈值 = {nmsIou.toFixed(2)}</span>
            <input type="range" className="bp-slider bp-slider-cobalt mt-2" min={0.1} max={0.9} step={0.05} value={nmsIou} onChange={event => setNmsIou(Number(event.target.value))} /></label>
        </>}
        <button type="button" className={`${labButton} w-full`} disabled={!image || !available[detector] || !!busy} onClick={() => run()}>{busy ? '推理中…' : '按当前参数重新检测'}</button>
        {result && <div className="grid grid-cols-2 gap-2">
          <MetricTile label="检出框" value={result.boxes.length} sub={result.model} accent="cobalt" />
          <MetricTile label="后端耗时" value={`${result.elapsed_ms} ms`} sub={`${result.tiles} 次输入 · ${result.device}`} accent="positive" />
          {result.new_count !== undefined && <MetricTile label="切片新增（绿框）" value={result.new_count} sub={`全图 ${result.full_count} 框 · ${result.full_elapsed_ms} ms`} accent="signal" />}
        </div>}
        <StatusLine busy={busy} error={error} />
        {!online && <p className="text-xs text-[#52514E]">后端未连接时上方离线实验台照常可用。</p>}
        {online && !caps.ch5_faster_rcnn && <p className="text-xs text-[#52514E]">Faster R-CNN 需要本机已缓存 torchvision 权重。</p>}
      </div>
      <div className="space-y-3 lg:col-span-8">
        {image && result ? <BoxOverlay src={image} width={result.width} height={result.height} alt="上传图像与检测框"
          boxes={result.boxes.map((row: Candidate) => ({ box: row.box, color: row.new_from_tiles ? GREEN : detector === 'viola_jones' ? BLUE : ORANGE, thick: row.new_from_tiles,
            title: detector === 'viola_jones' ? 'face' : `${row.new_from_tiles ? '新增 ' : ''}${row.label} ${row.score.toFixed(2)}` }))} />
          : image ? <img src={image} alt="待检测图像" className="block w-full border border-[#161615]/40" />
            : <div className="bp-stage flex h-64 items-center justify-center p-6 text-center text-xs text-[#52514E]">{online ? '上传一张图片开始检测。' : '启动本机后端后可上传自定义图片。'}</div>}
        {counts.length > 0 && <div className="border border-[#161615] bg-[#F6F4EE] p-3">
          <div className="mb-2 font-mono-tech text-[11px] font-bold">类别计数</div>
          <HorizontalBarList unit="" items={counts.map(([label, value], index) => ({ label, value, highlight: index === 0 }))} />
        </div>}
      </div>
    </div>
  </BlueprintCard>
}
