import { useEffect, useMemo, useRef, useState, type PointerEvent } from 'react'
import { Download, ImagePlus } from 'lucide-react'
import { expImgUrl, postJson } from '../../lib/api'
import type { Box, Point } from '../../types/advancedExperiments'
import { BlueprintCard } from '../blueprint/BlueprintCard'
import { SplitComparator } from '../blueprint/SplitComparator'
import { MetricTile } from '../experiments/VisualWidgets'
import { acceptImages, chipButton, downloadUrl, errorText, labButton, readImageFile, StatusLine, urlToDataUrl } from './shared'

const PRESETS = [
  ['无毛猫（默认）', '4h_cat_matting.jpg'],
  ['人像', '4h_sam_0_orig.png'],
  ['VOC 骑行', '4fg_s0_orig.png'],
] as const
const VIEWS = [
  ['cutout', '透明抠图'],
  ['bg_blue', '蓝底换底'],
  ['bg_red', '红底换底'],
  ['bg_white', '白底换底'],
  ['blur', '背景虚化'],
  ['color_pop', '局部留色'],
  ['inpaint', '一键擦除'],
  ['overlay', '选区预览'],
] as const
const OFFLINE_VIEWS = [
  ['透明抠图', '4h_cat_cutout.png'],
  ['蓝底换底', '4h_cat_bg_blue.jpg'],
  ['背景虚化', '4h_cat_blur.jpg'],
  ['局部留色', '4h_cat_color_pop.jpg'],
] as const

type View = (typeof VIEWS)[number][0]
type Tool = 'foreground' | 'background' | 'box'
type Prompt = { x: number; y: number; label: 0 | 1 }
type Request = { image: string; points: Prompt[]; box: Box | null; view: View; feather: number; blur_strength: number }
type Result = {
  result_image: string
  iou_score: number
  foreground_pct: number
  encoder_cached: boolean
  encoder_ms: number
  decoder_ms: number
}

const endpoint = '/api/ch4/mobilesam'
const checkerboard = 'bg-white [background-image:conic-gradient(#d9dee7_25%,transparent_0_50%,#d9dee7_0_75%,transparent_0)] [background-size:20px_20px]'
const samImage = (file: string) => expImgUrl('ch4', file)

function pointerPosition(event: PointerEvent<HTMLDivElement>): Point {
  const { left, top, width, height } = event.currentTarget.getBoundingClientRect()
  const clamp = (value: number) => Math.min(1, Math.max(0, value))
  return [clamp((event.clientX - left) / width), clamp((event.clientY - top) / height)]
}

function boxBetween([x1, y1]: Point, [x2, y2]: Point): Box {
  return [Math.min(x1, x2), Math.min(y1, y2), Math.max(x1, x2), Math.max(y1, y2)]
}

function OfflineGallery() {
  const [effect, setEffect] = useState(0)
  const [label, file] = OFFLINE_VIEWS[effect]

  return (
    <div className="space-y-4">
      <div className="space-y-2 border-l-2 border-[#1D4ED8] bg-[#F6F4EE] px-4 py-3 text-sm leading-relaxed text-[#52514E]">
        <p>这里是静态预览，可以拖动分隔线对比猫照的原图和成片。</p>
        <p>如果本机还开着旧版后端，先按 <kbd className="font-mono-tech font-semibold">Ctrl+C</kbd> 停止，再到项目目录运行下面的命令。启动后点上方「重新检测」，就能上传照片并实时点选抠图。</p>
        <code className="block select-all break-words font-mono-tech text-xs text-[#161615]">powershell -ExecutionPolicy Bypass -File scripts/start_backend.ps1</code>
      </div>
      <div className="mx-auto max-w-96">
        <div className="mb-3 grid grid-cols-2 gap-2 sm:grid-cols-4" role="group" aria-label="离线成片">
          {OFFLINE_VIEWS.map(([name], index) => (
            <button key={name} type="button" className={labButton} aria-pressed={effect === index} onClick={() => setEffect(index)}>{name}</button>
          ))}
        </div>
        <SplitComparator
          beforeLabel="原图"
          afterLabel={label}
          heightClass="h-auto"
          aspectRatio={3 / 4}
          beforeContent={<img src={samImage(PRESETS[0][1])} alt="穿条纹衣的无毛猫原图" className="size-full object-contain" />}
          afterContent={<img src={samImage(file)} alt={`无毛猫${label}成片`} className={`size-full object-contain ${effect === 0 ? checkerboard : ''}`} />}
        />
      </div>
    </div>
  )
}

function LiveEditor() {
  const [source, setSource] = useState(samImage(PRESETS[0][1]))
  const [prepared, setPrepared] = useState<{ source: string; image: string }>()
  const [filename, setFilename] = useState('')
  const [points, setPoints] = useState<Prompt[]>([])
  const [box, setBox] = useState<Box | null>(null)
  const [draft, setDraft] = useState<Box | null>(null)
  const [tool, setTool] = useState<Tool>('foreground')
  const [view, setView] = useState<View>('cutout')
  const [feather, setFeather] = useState(3)
  const [blurStrength, setBlurStrength] = useState(18)
  const [settled, setSettled] = useState<{ work: Request; result?: Result; error?: string }>()
  const [draggingFile, setDraggingFile] = useState(false)
  const [readingFile, setReadingFile] = useState(false)
  const [exporting, setExporting] = useState(false)
  const [imageError, setImageError] = useState('')
  const [exportError, setExportError] = useState('')
  const fileInput = useRef<HTMLInputElement>(null)
  const sourceRevision = useRef(0)
  const drag = useRef<{ id: number; start: Point } | null>(null)
  const active = useRef<AbortController | null>(null)
  const image = source.startsWith('data:') ? source : prepared?.source === source ? prepared.image : null

  useEffect(() => {
    if (source.startsWith('data:')) return
    let alive = true
    urlToDataUrl(source)
      .then(value => { if (alive) setPrepared({ source, image: value }) })
      .catch(() => { if (alive) setImageError('无法读取样图，请重新选择。') })
    return () => { alive = false }
  }, [source])

  const work = useMemo<Request | null>(() => image && (points.length || box)
    ? { image, points, box, view, feather, blur_strength: blurStrength } : null,
  [image, points, box, view, feather, blurStrength])

  useEffect(() => {
    // Keep one request in flight, then send the latest edit after it settles.
    if (!work || settled?.work === work || active.current || exporting) return
    const controller = new AbortController()
    active.current = controller
    const finish = (outcome: { result?: Result; error?: string }) => {
      if (controller.signal.aborted) return
      active.current = null
      setSettled({ work, ...outcome })
    }
    postJson<Result>(endpoint, work, controller.signal)
      .then(result => finish({ result }), cause => finish({ error: errorText(cause) }))
  }, [work, settled, exporting])

  useEffect(() => () => {
    active.current?.abort()
    active.current = null
    sourceRevision.current++
  }, [])

  function clear() {
    setPoints([])
    setBox(null)
    setDraft(null)
    drag.current = null
    setExportError('')
  }

  function select(next: string, name = '') {
    clear()
    setSource(next)
    setFilename(name)
    setImageError('')
    setReadingFile(false)
  }

  async function upload(file: File) {
    const revision = ++sourceRevision.current
    setReadingFile(true)
    setImageError('')
    try {
      const type = file.type || ({
        jpg: 'image/jpeg', jpeg: 'image/jpeg', png: 'image/png', webp: 'image/webp', bmp: 'image/bmp',
      } as Record<string, string>)[file.name.split('.').pop()?.toLowerCase() ?? '']
      if (!acceptImages.split(',').includes(type) && type !== 'image/x-ms-bmp') {
        throw new Error('请选择 JPG、PNG、WebP 或 BMP 图片。')
      }
      const data = await readImageFile(file.type ? file : new File([file], file.name, { type }))
      const preview = new Image()
      preview.src = data
      await preview.decode().catch(() => { throw new Error('这张照片无法打开，请换一张试试。') })
      if (revision === sourceRevision.current) select(data, file.name)
    } catch (cause) {
      if (revision === sourceRevision.current) setImageError(errorText(cause))
    } finally {
      if (revision === sourceRevision.current) setReadingFile(false)
    }
  }

  function startPrompt(event: PointerEvent<HTMLDivElement>) {
    if (!event.isPrimary || (event.button !== 0 && event.button !== 2)) return
    const [x, y] = pointerPosition(event)
    if (tool === 'box' && event.button === 0) {
      event.currentTarget.setPointerCapture(event.pointerId)
      drag.current = { id: event.pointerId, start: [x, y] }
      setDraft([x, y, x, y])
    } else {
      const label = tool === 'foreground' && event.button === 0 ? 1 : 0
      setPoints(previous => previous.length < 64 ? [...previous, { x, y, label }] : previous)
    }
  }

  function cancelBox(event: PointerEvent<HTMLDivElement>) {
    if (drag.current?.id !== event.pointerId) return
    drag.current = null
    setDraft(null)
  }

  function finishBox(event: PointerEvent<HTMLDivElement>) {
    if (drag.current?.id !== event.pointerId) return
    const next = boxBetween(drag.current.start, pointerPosition(event))
    if (next[2] - next[0] > .01 && next[3] - next[1] > .01) setBox(next)
    cancelBox(event)
  }

  async function exportCutout() {
    if (!work || exporting) return
    setExporting(true)
    setExportError('')
    const controller = new AbortController()
    active.current = controller
    try {
      const cutout = await postJson<Result>(endpoint, { ...work, view: 'cutout' }, controller.signal)
      downloadUrl(cutout.result_image, 'cv-atlas-mobilesam-cutout.png')
    } catch (cause) {
      if (!controller.signal.aborted) setExportError(errorText(cause))
    } finally {
      if (!controller.signal.aborted) {
        active.current = null
        setExporting(false)
      }
    }
  }

  const current = settled?.work === work ? settled?.result : undefined
  const preview = work && settled?.work.image === image && settled.work.view === view ? settled.result : undefined
  const busy = Boolean(work && settled?.work !== work)
  const drawnBox = draft ?? box
  const previewError = settled?.work === work ? settled?.error : undefined

  return (
    <div className="grid gap-6 lg:grid-cols-[minmax(0,2fr)_minmax(16rem,1fr)]">
      <div className="min-w-0 space-y-4">
        <input ref={fileInput} type="file" hidden accept={acceptImages} onChange={event => {
          const file = event.currentTarget.files?.[0]
          event.currentTarget.value = ''
          if (file) void upload(file)
        }} />
        <button
          type="button"
          className={`flex w-full items-center gap-3 border-2 border-dashed px-4 py-4 text-left transition-colors hover:border-[#1D4ED8] hover:bg-[#DBEAFE] ${draggingFile ? 'border-[#1D4ED8] bg-[#DBEAFE]' : 'border-[#1D4ED8]/55 bg-[#EFF6FF]'}`}
          onClick={() => fileInput.current?.click()}
          onDragOver={event => {
            if (!event.dataTransfer.types.includes('Files')) return
            event.preventDefault()
            event.dataTransfer.dropEffect = 'copy'
            setDraggingFile(true)
          }}
          onDragLeave={() => setDraggingFile(false)}
          onDrop={event => {
            event.preventDefault()
            setDraggingFile(false)
            const file = event.dataTransfer.files[0]
            if (file) void upload(file)
          }}
        >
          <ImagePlus aria-hidden="true" className="pointer-events-none size-7 shrink-0 text-[#1D4ED8]" />
          <span className="pointer-events-none min-w-0">
            <span className="block text-sm font-bold text-[#161615]">上传自定义照片</span>
            <span className="block text-xs leading-relaxed text-[#52514E]">点击选择或把照片拖到这里。支持 JPG、PNG、WebP 和 BMP，最大 8 MiB。</span>
          </span>
        </button>
        <StatusLine busy={readingFile ? '正在读取照片…' : undefined} error={imageError} />
        <div className="flex flex-wrap items-center gap-2" role="group" aria-label="预设样图">
          {PRESETS.map(([name, file]) => <button key={file} type="button" className={chipButton} aria-pressed={source === samImage(file)} onClick={() => {
            sourceRevision.current++
            select(samImage(file))
          }}>{name}</button>)}
          {filename && <span className="min-w-0 break-all text-xs text-[#52514E]">{filename}</span>}
        </div>
        <div className="space-y-2">
          <div className="flex flex-wrap gap-1.5" role="group" aria-label="提示工具">
            <button type="button" className={chipButton} aria-pressed={tool === 'foreground'} onClick={() => setTool('foreground')}>+ 点选主体</button>
            <button type="button" className={chipButton} aria-pressed={tool === 'background'} onClick={() => setTool('background')}>− 排除背景</button>
            <button type="button" className={chipButton} aria-pressed={tool === 'box'} onClick={() => setTool('box')}>框选目标</button>
            <button type="button" className={chipButton} disabled={!points.length} onClick={() => setPoints(previous => previous.slice(0, -1))}>撤销上一点</button>
            <button type="button" className={chipButton} disabled={!points.length && !box && !draft} onClick={clear}>清空</button>
          </div>
          <p className="text-xs leading-relaxed text-[#52514E]">先点一下主体。选多了可以右键标记背景，也可以切换到「框选目标」直接拖出一个框。</p>
        </div>
        <div className="bg-[#F6F4EE] p-2 text-center">
          <div
            aria-label="MobileSAM 提示画布"
            className={`relative inline-block max-w-full touch-none select-none align-top outline outline-1 outline-[#161615] ${tool === 'box' ? 'cursor-crosshair' : 'cursor-cell'} ${view === 'cutout' ? checkerboard : 'bg-[#ECE8DD]'}`}
            onContextMenu={event => event.preventDefault()}
            onPointerDown={startPrompt}
            onPointerMove={event => {
              if (drag.current?.id === event.pointerId) setDraft(boxBetween(drag.current.start, pointerPosition(event)))
            }}
            onPointerUp={finishBox}
            onPointerCancel={cancelBox}
            onLostPointerCapture={cancelBox}
          >
            <img
              src={source}
              alt="待抠图的照片"
              draggable={false}
              className={`block h-auto max-h-[34rem] w-auto max-w-full ${preview ? 'invisible' : ''}`}
            />
            {preview && <img src={preview.result_image} alt="当前效果预览" draggable={false} className="pointer-events-none absolute inset-0 size-full" />}
            {drawnBox && <div className="pointer-events-none absolute border-2 border-[#1D4ED8] shadow-[0_0_0_1px_white]" style={{
              left: `${drawnBox[0] * 100}%`,
              top: `${drawnBox[1] * 100}%`,
              width: `${(drawnBox[2] - drawnBox[0]) * 100}%`,
              height: `${(drawnBox[3] - drawnBox[1]) * 100}%`,
            }} />}
            {points.map((point, index) => <span key={index} className={`pointer-events-none absolute grid size-5 -translate-x-1/2 -translate-y-1/2 place-items-center border border-white font-bold leading-none text-white shadow-sm ${point.label ? 'rounded-full bg-[#047857]' : 'bg-[#B42318]'}`}
              style={{ left: `${point.x * 100}%`, top: `${point.y * 100}%` }}>{point.label ? '+' : '×'}</span>)}
          </div>
        </div>
      </div>
      <aside className="min-w-0 space-y-4 lg:border-l lg:border-[#161615]/15 lg:pl-5">
        <h4 className="text-sm font-bold text-[#161615]">效果工坊</h4>
        <div className="grid grid-cols-2 gap-2" role="group" aria-label="处理效果">
          {VIEWS.map(([id, name]) => <button key={id} type="button" className={labButton} aria-pressed={view === id} onClick={() => {
            setView(id)
            setExportError('')
          }}>{name}</button>)}
        </div>
        <div className="space-y-3 border-y border-[#161615]/15 py-4">
          <label className="block text-xs">
            <span className="flex justify-between gap-2 font-semibold">边缘羽化<span className="font-mono-tech">{feather} px</span></span>
            <input type="range" aria-label="边缘羽化" aria-describedby="ch4-feather-help" className="bp-slider mt-2 w-full" min={0} max={12} value={feather} onChange={event => setFeather(Number(event.target.value))} />
            <span id="ch4-feather-help" className="mt-1 block text-[#52514E]">柔化前景边缘，消除锯齿和白边。</span>
          </label>
          {view === 'blur' && <label className="block text-xs">
            <span className="flex justify-between gap-2 font-semibold">虚化强度<span className="font-mono-tech">{blurStrength}</span></span>
            <input type="range" aria-label="虚化强度" className="bp-slider mt-2 w-full" min={8} max={36} value={blurStrength} onChange={event => setBlurStrength(Number(event.target.value))} />
          </label>}
        </div>
        <div className="grid grid-cols-2 gap-2">
          <MetricTile label="图像编码" value={current ? `${current.encoder_ms} ms` : '—'}
            sub={current ? (current.encoder_cached ? '命中特征缓存' : '首次编码当前照片') : undefined} accent={current?.encoder_cached ? 'positive' : 'cobalt'} />
          <MetricTile label="交互解码" value={current ? `${current.decoder_ms} ms` : '—'} accent="cobalt" />
          <MetricTile label="置信度 IoU" value={current?.iou_score.toFixed(3) ?? '—'} />
          <MetricTile label="前景占比" value={current ? `${current.foreground_pct}%` : '—'} accent="signal" />
        </div>
        <div className="grid gap-2">
          <button type="button" className="inline-flex items-center justify-center gap-2 border border-[#1D4ED8] bg-[#1D4ED8] px-3 py-2.5 text-xs font-bold text-white hover:bg-[#1E40AF] disabled:cursor-not-allowed disabled:opacity-45"
            disabled={!current} onClick={() => { if (current) downloadUrl(current.result_image, `cv-atlas-mobilesam-${view}.png`) }}>
            <Download aria-hidden="true" className="size-4" />下载当前成片 PNG
          </button>
          {view !== 'cutout' && <button type="button" className={labButton} disabled={!current || exporting} onClick={() => void exportCutout()}>另存透明底 PNG</button>}
        </div>
        <StatusLine busy={exporting ? '正在导出透明底 PNG…' : busy ? '正在更新成片…' : undefined} error={previewError || exportError} />
        {previewError && <button type="button" className={labButton} onClick={() => setSettled(undefined)}>重试当前选区</button>}
      </aside>
    </div>
  )
}

export function MobileSamLab({ available }: { available: boolean }) {
  return (
    <BlueprintCard figNo="LIVE 04" tag="第 4 章实战 · 交互式抠图" title="智能抠图工坊（MobileSAM）"
      className="[&>header>div:first-child]:flex-wrap [&>header_h3]:whitespace-normal">
      {available ? <LiveEditor /> : <OfflineGallery />}
    </BlueprintCard>
  )
}
