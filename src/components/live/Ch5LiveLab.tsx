import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { Camera, Download, Pause, Play, Square } from 'lucide-react'
import { expImgUrl, postJson } from '../../lib/api'
import { BIN_KEYS, GARBAGE_BINS, replayGarbagePreset } from '../../lib/garbageDecision'
import type { GarbageBinKey, GarbageDetectResponse, GarbageGraspStep, GarbagePresetsPayload, GarbageSettings, MaterialHintKey } from '../../types/advancedExperiments'
import { BlueprintCard } from '../blueprint/BlueprintCard'
import { MetricTile } from '../experiments/VisualWidgets'
import { LiveStatusBanner, type BackendProps } from './LiveStatusBanner'
import { acceptImages, BoxOverlay, chipButton, downloadUrl, errorText, ExperimentResource, labButton, ModeTabs, readImageFile, StatusLine } from './shared'
import { captureFrame, overlayContext, useSerialLoop, useWebcam, WebcamStage } from './webcam'

type Mode = 'preset' | 'upload' | 'webcam'
type RemoteResult = { settings: GarbageSettings; result: GarbageDetectResponse }
const DEFAULTS: GarbageSettings = { model: 'yolo44', conf: .25, nms_iou: .45, tau_c: .55, tau_d: .15, multimodal: true, material_hint: 'none' }
const HINTS: Record<MaterialHintKey, string> = { none: '仅 CLIP', metal: '金属感应', plastic_paper: '塑料·纸张', organic_wet: '湿重厨余', battery_chem: '电芯化学' }
const SLIDERS = [
  ['conf', 'Conf 置信度', .15, .85], ['nms_iou', 'NMS IoU', .15, .85],
  ['tau_c', '门控下限 τ_c', .30, .90], ['tau_d', '类间差值 τ_d', .05, .40],
] as const
const REVIEW_COLOR = '#FF4D00'
const stepColor = (step: GarbageGraspStep) => step.decision === 'review' ? REVIEW_COLOR : GARBAGE_BINS[step.bin].color
const detect = (image: string, settings: GarbageSettings, signal: AbortSignal) =>
  postJson<GarbageDetectResponse>('/api/ch5/garbage_detect', { image, ...settings }, signal)

export function Ch5LiveLab(props: BackendProps) {
  const [mode, setMode] = useState<Mode>('preset')
  const [settings, setSettings] = useState(DEFAULTS)
  const bench = { mode, settings, setSettings, backend: props.backend }
  return <div className="space-y-5">
    <LiveStatusBanner {...props}
      offline="可用 4 张竞赛实机样图和预计算的真实推理结果比较门控、CLIP 修缮与材质传感模拟。"
      online="可上传垃圾图片或开启摄像头进行本地推理，也可用预置样图比较不同门控设置。" />
    <p className="text-sm leading-relaxed text-[#52514E]">竞赛 YOLOv8 44 类模型定位目标并映射到四类仓位，CLIP 根据目标裁剪图修缮仓位。置信分或类间差低于门控阈值时，系统暂停抓取。可切换材质传感模拟，查看 4×4 阵列先验如何影响融合得分和抓取优先级。</p>
    <ModeTabs label="智净云联输入模式" value={mode} onChange={setMode} modes={[
      { id: 'preset', label: '竞赛实机样图', hint: '4 张离线可用' },
      { id: 'upload', label: '上传垃圾图片', hint: '调用本机后端' },
      { id: 'webcam', label: '摄像头模拟投放口', hint: '480 px 串行推理' },
    ]} />
    {mode === 'preset'
      ? <ExperimentResource<GarbagePresetsPayload> chapter="ch5" filename="garbage/presets.json">
        {library => <GarbageWorkbench {...bench} library={library} />}
      </ExperimentResource>
      : <GarbageWorkbench key={mode} {...bench} />}
    <BlueprintCard figNo="SYS 05" tag="智净云联 · 知融多模" title="算法原理、硬件实机与三视角同步分拣验证">
      <div className="grid items-start gap-4 sm:grid-cols-12">
        <figure className="grid gap-1.5 sm:col-span-12">
          <img src={expImgUrl('ch5', 'garbage/multimodal_arch.jpg')} width={1400} height={675} loading="lazy"
            alt="知融多模原版架构图，展示特征提取、模态对齐与融合流程" className="block w-full border border-[#161615]/40" />
          <figcaption className="text-xs leading-relaxed text-[#52514E]">完整架构由 RGB-D 视觉、4×4 材质传感阵列与 CLIP 文本编码器经模态适配、FiLM 调制与余弦注意力融合后送入 YOLOv8 检测头。网页在线与离线复现 YOLOv8 + CLIP 语义修缮主干，对缺失的 4×4 硬件传感提供门控拦截与先验模拟。</figcaption>
        </figure>
        <figure className="grid gap-1.5 sm:col-span-5">
          <img src={expImgUrl('ch5', 'garbage/device_real.jpg')} width={720} height={960} loading="lazy" alt="智净云联实机，包含桶体、机械臂和分拣机构" className="mx-auto aspect-[3/4] w-full max-w-64 border border-[#161615]/40 bg-[#ECE8DD] object-contain sm:max-w-none" />
          <figcaption className="text-xs leading-relaxed text-[#52514E]">竞赛实机。机械爪将识别后的目标送入对应仓位。</figcaption>
        </figure>
        <figure className="grid gap-1.5 sm:col-span-7">
          <video src={expImgUrl('ch5', 'garbage/demo_sorting.mp4')} controls playsInline muted loop preload="metadata" className="aspect-video w-full border border-[#161615]/40 bg-[#161615]" />
          <figcaption className="text-xs leading-relaxed text-[#52514E]">11.5 秒实机记录。上方为上位机检测画面，左下为桶内相机，右下为机械臂执行画面。</figcaption>
        </figure>
      </div>
    </BlueprintCard>
  </div>
}

function GarbageWorkbench({ mode, library, settings, setSettings, backend }: {
  mode: Mode; library?: GarbagePresetsPayload; settings: GarbageSettings; setSettings: (settings: GarbageSettings) => void; backend: BackendProps['backend']
}) {
  const [presetIndex, setPresetIndex] = useState(0)
  const [remote, setRemote] = useState<RemoteResult | null>(null)
  const [selected, setSelected] = useState<number | null>(null)
  const preset = library?.presets[presetIndex]
  const online = backend.status === 'online'
  const available = online && !!backend.capabilities?.ch5_garbage44
  const replay = useMemo(() => preset ? replayGarbagePreset(preset, settings) : null, [preset, settings])
  const output = replay ?? (available && remote?.settings === settings ? remote.result : null)
  const focused = selected !== null && output?.items[selected] ? selected : null
  const focusedItem = output?.items[focused ?? output.grasp_queue[0]?.item_index]
  const needsHardwareReview = output?.multimodal && output.material_hint === 'none'
    && (output.grasp_queue.some(step => step.decision === 'review') || (preset && !output.items.length))
  const change = (patch: Partial<GarbageSettings>) => { setSelected(null); setSettings({ ...settings, ...patch }) }

  function choose(index: number) {
    setPresetIndex(index)
    change({ material_hint: 'none' })
  }

  return <BlueprintCard figNo="实践 5" tag="竞赛项目迁移" title="桶内垃圾检测与多模态分拣决策">
    <div className="grid items-start gap-4 lg:grid-cols-12">
      <div className="min-w-0 space-y-2.5 lg:col-span-7">
        {preset && <div className="space-y-2">
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-4" aria-label="竞赛实机样图">
            {library?.presets.map((entry, index) => <button type="button" key={entry.id} aria-pressed={index === presetIndex}
              onClick={() => choose(index)} className="min-w-0 border border-[#161615]/40 bg-white p-1 text-left hover:border-[#161615] aria-pressed:border-[#161615] aria-pressed:bg-[#ECE8DD] aria-pressed:shadow-[2px_2px_0_0_#FF4D00]">
              <img src={expImgUrl('ch5', entry.image)} alt="" className="h-14 w-full border border-[#161615]/30 object-cover" />
              <span className="block px-1 pt-1 text-xs font-bold">{entry.title}</span>
              <span className="block px-1 text-[10px] text-[#52514E]">{entry.scene_tag}</span>
            </button>)}
          </div>
          <StillFrame image={expImgUrl('ch5', preset.image)} alt={preset.title} output={output} selected={focused} />
          <p className="text-xs leading-relaxed text-[#52514E]">{preset.description}</p>
        </div>}
        {mode === 'upload' && <UploadPanel available={available} settings={settings} output={output} selected={focused}
          onResult={setRemote} onInput={() => setSelected(null)} />}
        {mode === 'webcam' && <GarbageWebcam available={available} settings={settings} output={output} selected={focused} onResult={setRemote} />}
        {needsHardwareReview && <p role="status" className="border-l-2 border-[#FF4D00] bg-[#FF4D00]/5 px-2.5 py-2 text-xs leading-relaxed text-[#52514E]">
          网页使用 RGB（YOLOv8）与 CLIP，实机 4×4 材质传感阵列尚未接入。
          {output?.items.length
            ? '强反光、遮挡或近似材质可能使目标未通过门控，此类目标已拦截。'
            : '当前 Conf 阈值下未检出目标，可降至 0.15 查看低分候选。'}
          选择「材质传感模拟」可比较先验对已检出目标的影响。
        </p>}
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-[#52514E]">
          <span className="inline-flex items-center gap-1.5"><span className="h-3 w-5 border-2 border-[#1D4ED8]" />仓位色实框为自动分拣</span>
          <span className="inline-flex items-center gap-1.5"><span className="h-3 w-5 border-2 border-dashed border-[#FF4D00]" />橙色虚框为拦截复核</span>
          <span className="font-mono-tech">+ #n 为抓取中心与队列序号</span>
        </div>
        {settings.multimodal && <div className="space-y-1 border-l-2 border-[#1D4ED8] bg-[#1D4ED8]/5 px-2.5 py-2 text-xs text-[#52514E]">
          <p>融合得分 = 视觉权重 × 视觉分布 + CLIP 权重 × 语义分布 + 材质权重 × 传感先验</p>
          {focusedItem?.clip_top_bin && focusedItem.clip_top_score !== null && <p>当前目标 CLIP　{GARBAGE_BINS[focusedItem.clip_top_bin].label} {(focusedItem.clip_top_score * 100).toFixed(1)}%</p>}
          {focusedItem && <p className="font-mono-tech">当前目标权重　视觉 {focusedItem.weights.vision.toFixed(2)} / CLIP {focusedItem.weights.clip.toFixed(2)} / 材质 {focusedItem.weights.sensor.toFixed(2)}</p>}
          {output?.items.some(row => !row.clip_probs) && <p>当前有候选缺少 CLIP 得分，系统按该框可用的分数重新分配权重。</p>}
        </div>}
      </div>
      <div className="min-w-0 space-y-3 lg:col-span-5">
        <p className="border-l-2 border-[#161615]/40 pl-2 text-xs font-bold">竞赛 YOLOv8 · 44 类垃圾检测</p>
        {mode !== 'preset' && !available && <p className="text-xs text-[#52514E]">{online ? '当前后端缺少 YOLOv8 44 类垃圾检测权重。' : '此输入模式需要连接本机后端。'}</p>}
        <div className="grid grid-cols-2 gap-x-3 gap-y-2">
          {SLIDERS.map(([key, label, min, max]) => <label key={key} className="block text-xs font-mono-tech">
            <span className="flex justify-between gap-1"><span>{label}</span><strong>{settings[key].toFixed(2)}</strong></span>
            <input type="range" className={`bp-slider mt-1 ${key === 'conf' ? '' : 'bp-slider-cobalt'}`}
              min={min} max={max} step={.01} value={settings[key]} onChange={event => change({ [key]: Number(event.target.value) })} />
          </label>)}
        </div>
        <div className="space-y-2 border border-[#1D4ED8]/50 bg-[#1D4ED8]/5 p-2.5">
          <label className="flex items-start gap-2 text-xs font-bold">
            <input type="checkbox" className="mt-0.5 accent-[#1D4ED8]" checked={settings.multimodal} onChange={event => change({ multimodal: event.target.checked })} />
            启用 CLIP 语义修缮
          </label>
          <p className="text-xs font-bold">材质传感模拟</p>
          <div className="flex flex-wrap gap-1" role="group" aria-label="材质传感模拟">
            {(Object.keys(HINTS) as MaterialHintKey[]).map(key => <button type="button" key={key} className={chipButton} disabled={!settings.multimodal}
              aria-pressed={settings.material_hint === key} onClick={() => change({ material_hint: key })}>{HINTS[key]}</button>)}
          </div>
        </div>
        <GarbageMetrics output={output} mode={mode} />
      </div>
    </div>
    <QueueTable output={output} selected={focused} onSelect={index => setSelected(index === focused ? null : index)} />
  </BlueprintCard>
}

function GarbageMetrics({ output, mode }: { output: GarbageDetectResponse | null; mode: Mode }) {
  const auto = output?.grasp_queue.filter(row => row.decision === 'auto_sort').length ?? 0
  const counts: Record<GarbageBinKey, number> = { recyclable: 0, hazardous: 0, kitchen: 0, other: 0 }
  output?.grasp_queue.forEach(row => { counts[row.bin]++ })
  const rescued = output?.items.filter(row => row.rescued).length ?? 0
  const changed = output?.items.filter(row => row.bin_corrected).length ?? 0
  const changes = output?.multimodal && (rescued > 0 || changed > 0) ? `补盲救回 ${rescued} 件，仓位改判 ${changed} 件` : undefined
  return <>
    <div className="grid grid-cols-2 gap-2">
      <MetricTile label="检出总数" value={output?.items.length ?? '—'} accent="cobalt" />
      <MetricTile label="自动分拣" value={output ? auto : '—'} sub={changes} accent="positive" />
      <MetricTile label="拦截复核" value={output ? output.items.length - auto : '—'} accent="signal" />
      <MetricTile label={mode === 'preset' ? '预设生成耗时' : '本机推理耗时'}
        value={output ? `${(output.elapsed_ms + output.clip_ms).toFixed(1)} ms` : '—'}
        sub={output ? `${mode === 'preset' ? '预计算实测' : '本地实测'} ${output.device}，YOLO ${output.elapsed_ms} ms${output.clip_ms ? ` + CLIP ${output.clip_ms} ms` : ''}` : undefined} />
    </div>
    <div className="space-y-1.5">
      <h3 className="text-xs font-bold">国标四分类仓位</h3>
      <div className="grid grid-cols-2 gap-1.5 sm:grid-cols-4 lg:grid-cols-2 xl:grid-cols-4">
        {BIN_KEYS.map(key => <div key={key} className="flex items-center justify-between gap-1 border border-[#161615]/20 bg-white px-1.5 py-1 text-[11px]"
          style={{ borderTop: `2px solid ${GARBAGE_BINS[key].color}` }}>
          <span>{GARBAGE_BINS[key].label}</span><strong className="font-mono-tech" style={{ color: GARBAGE_BINS[key].color }}>{output ? counts[key] : '—'}</strong>
        </div>)}
      </div>
    </div>
  </>
}

function frameAnnotations(output: GarbageDetectResponse, selected: number | null) {
  return output.grasp_queue.map(step => {
    const row = output.items[step.item_index]
    const repairSource = row.weights.sensor > 0 ? '融合' : 'CLIP'
    const label = output.multimodal && row.bin_corrected
      ? `${GARBAGE_BINS[row.fused_bin].label}（${repairSource}修缮）`
      : output.multimodal && row.rescued ? `${row.label}（${repairSource}救回）` : row.label
    const score = output.multimodal ? row.fused_score : row.score
    return { box: row.box, color: stepColor(step), marker: `#${step.step}`, thick: step.item_index === selected,
      dashed: step.decision === 'review', title: `${label} ${(score * 100).toFixed(1)}%` }
  })
}

function StillFrame({ image, alt, output, selected }: { image: string; alt: string; output: GarbageDetectResponse | null; selected: number | null }) {
  return output ? <BoxOverlay src={image} width={output.width} height={output.height} boxes={frameAnnotations(output, selected)} alt={alt} />
    : <img src={image} alt={alt} className="block w-full border border-[#161615]/40 bg-[#ECE8DD]" />
}

function UploadPanel({ available, settings, output, selected, onResult, onInput }: {
  available: boolean; settings: GarbageSettings; output: GarbageDetectResponse | null; selected: number | null
  onResult: (result: RemoteResult | null) => void; onInput: () => void
}) {
  const [image, setImage] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [attempt, setAttempt] = useState(0)
  const picked = useRef(0)
  useEffect(() => () => { picked.current++ }, [])
  useEffect(() => {
    if (!available || !image) { setBusy(false); return }
    const request = new AbortController()
    setBusy(true)
    setError('')
    const timer = window.setTimeout(() => {
      void detect(image, settings, request.signal)
        .then(result => { if (!request.signal.aborted) onResult({ settings, result }) })
        .catch(cause => { if (!request.signal.aborted) setError(errorText(cause)) })
        .finally(() => { if (!request.signal.aborted) setBusy(false) })
    }, 250)
    return () => { window.clearTimeout(timer); request.abort() }
  }, [available, image, settings, attempt, onResult])

  return <div className="space-y-2">
    <label className="block border border-[#161615]/40 bg-white p-3 text-xs font-bold">上传垃圾图片（≤ 8 MiB）
      <input type="file" accept={acceptImages} disabled={!available} className="mt-2 block w-full text-xs disabled:opacity-45" onChange={async event => {
        const file = event.currentTarget.files?.[0]
        event.currentTarget.value = ''
        if (!file) return
        const current = ++picked.current
        try {
          const next = await readImageFile(file)
          if (current !== picked.current) return
          onInput()
          onResult(null)
          setImage(next)
          setAttempt(value => value + 1)
        } catch (cause) { if (current === picked.current) setError(errorText(cause)) }
      }} />
    </label>
    {image ? <StillFrame image={image} alt="上传的垃圾图片" output={output} selected={selected} />
      : <div className="grid aspect-video place-items-center border border-[#161615]/40 bg-[#ECE8DD] p-4 text-center text-xs text-[#52514E]">选择一张 JPEG、PNG、WebP 或 BMP 图片</div>}
    <StatusLine busy={busy ? '正在分析图片…' : ''} error={error} />
    {error && image && <button type="button" className={labButton} disabled={!available || busy} onClick={() => setAttempt(value => value + 1)}>重新检测</button>}
  </div>
}

function drawFrame(context: CanvasRenderingContext2D, output: GarbageDetectResponse, selected: number | null) {
  const annotations = frameAnnotations(output, selected).sort((a, b) => Number(a.thick) - Number(b.thick))
  context.save()
  context.font = 'bold 11px system-ui, sans-serif'
  context.textBaseline = 'top'
  for (const { box: [left, top, right, bottom], color, title, marker, dashed, thick } of annotations) {
    context.lineWidth = thick ? 3 : 2
    context.strokeStyle = color
    context.setLineDash(dashed ? [5, 3] : [])
    context.strokeRect(left, top, right - left, bottom - top)
    context.setLineDash([])
    const badgeWidth = Math.min(output.width, context.measureText(title).width + 8)
    const badgeLeft = Math.max(0, Math.min(left, output.width - badgeWidth))
    const badgeTop = top < 15 ? top : top - 15
    context.fillStyle = color
    context.fillRect(badgeLeft, badgeTop, badgeWidth, 15)
    context.fillStyle = '#FFFFFF'
    context.fillText(title, badgeLeft + 4, badgeTop + 2, badgeWidth - 8)
    const cx = (left + right) / 2, cy = (top + bottom) / 2
    context.beginPath()
    context.moveTo(cx - 5, cy)
    context.lineTo(cx + 5, cy)
    context.moveTo(cx, cy - 5)
    context.lineTo(cx, cy + 5)
    context.strokeStyle = '#161615'
    context.lineWidth = 3
    context.stroke()
    context.strokeStyle = '#FFFFFF'
    context.lineWidth = 1
    context.stroke()
    context.fillStyle = '#161615'
    context.fillRect(cx + 6, cy - 7, context.measureText(marker).width + 4, 14)
    context.fillStyle = '#FFFFFF'
    context.fillText(marker, cx + 8, cy - 6)
  }
  context.restore()
}

function GarbageWebcam({ available, settings, output, selected, onResult }: {
  available: boolean; settings: GarbageSettings; output: GarbageDetectResponse | null; selected: number | null
  onResult: (result: RemoteResult | null) => void
}) {
  const webcam = useWebcam()
  const overlay = useRef<HTMLCanvasElement>(null)
  const request = useRef<AbortController | null>(null)
  const lastFrame = useRef<{ url: string; result: GarbageDetectResponse } | null>(null)
  const [paused, setPaused] = useState(false)
  const [error, setError] = useState('')
  const live = webcam.state === 'live'
  const active = live && available && !paused

  useEffect(() => () => request.current?.abort(), [])
  const stop = webcam.stop
  useEffect(() => {
    if (!available && live) stop()
    if (!available || !live) {
      request.current?.abort()
      lastFrame.current = null
      onResult(null)
    }
  }, [available, live, onResult, stop])
  useLayoutEffect(() => {
    const canvas = overlay.current
    if (!output) { canvas?.getContext('2d')?.clearRect(0, 0, canvas.width, canvas.height); return }
    const context = overlayContext(canvas, output.width, output.height)
    if (context) drawFrame(context, output, selected)
  }, [output, selected])

  useSerialLoop(active, async () => {
    const video = webcam.video.current
    const frame = video ? captureFrame(video, 480) : null
    if (!frame) return
    const controller = new AbortController()
    request.current = controller
    try {
      const result = await detect(frame.url, settings, controller.signal)
      if (!controller.signal.aborted) {
        lastFrame.current = { url: frame.url, result }
        onResult({ settings, result })
      }
    } catch (cause) {
      if (!controller.signal.aborted) throw cause
    } finally {
      if (request.current === controller) request.current = null
    }
  }, cause => { setError(errorText(cause)); setPaused(true); webcam.video.current?.pause() })

  async function snapshot() {
    const frame = lastFrame.current
    if (!frame || frame.result !== output) return
    try {
      const image = new Image()
      image.src = frame.url
      await image.decode()
      const canvas = document.createElement('canvas')
      const context = overlayContext(canvas, frame.result.width, frame.result.height)
      if (!context) return
      context.drawImage(image, 0, 0)
      drawFrame(context, frame.result, selected)
      downloadUrl(canvas.toDataURL('image/png'), 'zhijing-garbage-frame.png')
    } catch (cause) { setError(errorText(cause)) }
  }

  return <div className="space-y-2">
    <WebcamStage webcam={webcam} overlay={overlay} idleText={available ? '开启摄像头，将垃圾放在镜头前模拟投放。' : '摄像头检测需要已连接的本机后端和垃圾检测权重。'}>
      {live && paused && <span className="absolute right-2 top-2 bg-[#161615] px-2 py-1 text-xs text-white">已暂停</span>}
    </WebcamStage>
    <div className="flex flex-wrap gap-1.5">
      {!live ? <button type="button" className={labButton} disabled={!available || webcam.state === 'starting'} onClick={() => {
        setError(''); setPaused(false); void webcam.start()
      }}><Camera className="mr-1 inline size-4" />开启摄像头</button> : <>
        <button type="button" className={labButton} onClick={() => {
          if (paused) {
            setError('')
            void webcam.video.current?.play().then(() => setPaused(false)).catch(cause => setError(errorText(cause)))
          } else {
            request.current?.abort()
            webcam.video.current?.pause()
            setPaused(true)
          }
        }}>{paused ? <Play className="mr-1 inline size-4" /> : <Pause className="mr-1 inline size-4" />}{paused ? '继续检测' : '暂停'}</button>
        <button type="button" className={labButton} disabled={!output} onClick={() => void snapshot()}><Download className="mr-1 inline size-4" />截帧下载</button>
        <button type="button" className={labButton} onClick={() => { request.current?.abort(); stop(); setError('') }}><Square className="mr-1 inline size-4" />停止</button>
      </>}
    </div>
    <StatusLine busy={active && !output ? '正在分析摄像头画面…' : ''} error={webcam.error || error} />
    <p className="text-xs text-[#52514E]">新的一帧会在上一帧返回后发送。下载图使用最后一张带检测结果的输入帧。</p>
  </div>
}

function QueueTable({ output, selected, onSelect }: { output: GarbageDetectResponse | null; selected: number | null; onSelect: (index: number) => void }) {
  return <section className="mt-4 space-y-2 border-t border-[#161615]/30 pt-3">
    <h3 className="text-sm font-bold">机械爪抓取优先级队列</h3>
    {!output?.grasp_queue.length ? <p className="text-xs text-[#52514E]">{output ? '当前 Conf 阈值下无检出，可下调阈值查看候选框。' : '检测完成后显示抓取队列和仓位明细。'}</p>
      : <div className="overflow-x-auto border border-[#161615]/40 bg-white">
        <table className="w-full min-w-[630px] text-left text-xs">
          <thead className="bg-[#ECE8DD] text-[#161615]"><tr>
            {['队列序号', 'YOLO 原判', 'CLIP / 多模态修缮结果', '中心 / 开度', '抓取与投放建议'].map(title => <th scope="col" key={title} className="px-2 py-2">{title}</th>)}
          </tr></thead>
          <tbody>{output.grasp_queue.map(step => {
            const row = output.items[step.item_index]
            const active = step.item_index === selected
            return <tr key={step.item_index} className={`border-t border-[#161615]/20 align-top ${active ? 'bg-[#1D4ED8]/10' : 'hover:bg-[#F6F4EE]'}`}
              onClick={() => onSelect(step.item_index)}>
              <th scope="row" className="px-2 py-1.5 font-normal">
                <button type="button" className={chipButton} aria-pressed={active} onClick={event => { event.stopPropagation(); onSelect(step.item_index) }}>
                  #{step.step}
                </button>
              </th>
              <td className="px-2 py-1.5"><strong>{row.label}</strong> {row.score.toFixed(2)}
                <div className="mt-0.5 text-[#52514E]">{GARBAGE_BINS[row.vision_bin].label} · {row.uncertain ? '复核' : '自动'} · Δs {row.vision_margin.toFixed(2)}</div></td>
              <td className="px-2 py-1.5">{output.multimodal ? <>
                <span style={{ color: GARBAGE_BINS[row.fused_bin].color }}>{GARBAGE_BINS[row.fused_bin].label}</span> {row.fused_score.toFixed(2)}
                <div className="mt-1 flex flex-wrap gap-1">
                  {[step.decision === 'auto_sort' ? '自动投放' : '拦截复核', ...(row.rescued ? ['救回'] : []), ...(row.bin_corrected ? ['仓位修缮'] : [])]
                    .map(status => <span key={status} className="border px-1 py-0.5 text-[10px] font-bold" style={{ color: stepColor(step) }}>{status}</span>)}
                </div>
              </> : <span className="text-[#52514E]">多模态已关闭</span>}</td>
              <td className="px-2 py-1.5 whitespace-nowrap font-mono-tech">({step.center.map(value => value.toFixed(2)).join(', ')})<div>{step.gripper_mm} mm</div></td>
              <td className="px-2 py-1.5"><strong>{step.action}</strong><div className="mt-0.5 text-[#52514E]">{step.tip}</div></td>
            </tr>
          })}</tbody>
        </table>
      </div>}
  </section>
}
