import { useEffect, useMemo, useRef, useState, type PointerEvent } from 'react'
import { expImgUrl, postJson } from '../../lib/api'
import type { Box, Point } from '../../types/advancedExperiments'
import { BlueprintCard } from '../blueprint/BlueprintCard'
import { SplitComparator } from '../blueprint/SplitComparator'
import { MetricTile } from '../experiments/VisualWidgets'
import { acceptImages, chipButton, downloadUrl, EngineBadge, errorText, labButton, readImageFile, StatusLine, urlToDataUrl } from './shared'

const PRESETS = [
  ['VOC 骑行', '4fg_s0_orig.png'], ['VOC 火车', '4fg_s2_orig.png'], ['人像', '4h_sam_0_orig.png'],
] as const
const VIEWS = [['overlay', '彩色掩码叠加'], ['cutout', '透明前景抠图'], ['blur', '背景虚化']] as const
type View = (typeof VIEWS)[number][0]
type Prompt = { x: number; y: number; label: 0 | 1 }
type Request = { image: string; points: Prompt[]; box: Box | null; view: View }
type Result = { result_image: string; iou_score: number; foreground_pct: number; encoder_cached: boolean; encoder_ms: number; decoder_ms: number; total_ms: number }

const stageImage = 'block w-full select-none'
const checkerboard = 'bg-[#fff] [background-image:conic-gradient(#d9dee7_25%,transparent_0_50%,#d9dee7_0_75%,transparent_0)] [background-size:20px_20px]'
const samImage = (file: string) => expImgUrl('ch4', file)

function pointerPosition(event: PointerEvent<HTMLDivElement>): Point {
  const { left, top, width, height } = event.currentTarget.getBoundingClientRect()
  const clamp = (value: number) => Math.min(1, Math.max(0, value))
  return [clamp((event.clientX - left) / width), clamp((event.clientY - top) / height)]
}

function boxBetween([x1, y1]: Point, [x2, y2]: Point): Box {
  return [Math.min(x1, x2), Math.min(y1, y2), Math.max(x1, x2), Math.max(y1, y2)]
}

export function MobileSamLab({ available }: { available: boolean }) {
  const [source, setSource] = useState(samImage(PRESETS[0][1]))
  const [prepared, setPrepared] = useState<{ source: string; image: string }>()
  const [points, setPoints] = useState<Prompt[]>([])
  const [box, setBox] = useState<Box | null>(null)
  const [draft, setDraft] = useState<Box | null>(null)
  const drag = useRef<Point | null>(null)
  const [tool, setTool] = useState<'point' | 'box'>('point')
  const [label, setLabel] = useState<0 | 1>(1)
  const [view, setView] = useState<View>('overlay')
  const [settled, setSettled] = useState<{ work: Request; result?: Result; error?: string }>()
  const active = useRef<AbortController | null>(null)
  const [downloading, setDownloading] = useState(false)
  const [error, setError] = useState('')
  const image = prepared?.source === source ? prepared.image : null

  useEffect(() => {
    if (!available) return
    let alive = true
    const data = source.startsWith('data:') ? Promise.resolve(source) : urlToDataUrl(source)
    data.then(value => { if (alive) setPrepared({ source, image: value }) })
      .catch(cause => { if (alive) setError(errorText(cause)) })
    return () => { alive = false }
  }, [source, available])

  const work = useMemo<Request | null>(() => available && image && (points.length || box) ? { image, points, box, view } : null,
    [available, image, points, box, view])
  useEffect(() => {
    // Keep at most one request in flight. After it settles, submit the latest prompts.
    if (!work || settled?.work === work || active.current || downloading) return
    const request = new AbortController()
    active.current = request
    const finish = (outcome: { result?: Result; error?: string }) => {
      if (request.signal.aborted) return
      active.current = null
      setSettled({ work, ...outcome })
    }
    postJson<Result>('/api/ch4/mobilesam', work, request.signal)
      .then(result => finish({ result }), cause => finish({ error: errorText(cause) }))
  }, [work, settled, downloading])
  useEffect(() => () => { active.current?.abort(); active.current = null }, [])

  function clear() {
    setPoints([])
    setBox(null)
    setDraft(null)
    drag.current = null
  }
  function select(next: string) {
    clear()
    setSource(next)
    setError('')
  }
  async function download() {
    if (!work || settled?.work !== work || !settled.result) return
    setDownloading(true)
    setError('')
    try {
      const result = work.view === 'cutout' ? settled.result : await postJson<Result>('/api/ch4/mobilesam', { ...work, view: 'cutout' })
      downloadUrl(result.result_image, 'cv-atlas-mobilesam-cutout.png')
    } catch (cause) { setError(errorText(cause)) }
    finally { setDownloading(false) }
  }

  const current = settled?.work === work ? settled?.result : undefined
  const previous = work && settled?.work.image === image && settled.work.view === view ? settled.result : undefined
  const busy = Boolean(work && settled?.work !== work)
  const drawnBox = draft ?? box

  return <BlueprintCard figNo="LIVE 04-B" tag="提示式实例分割" title="MobileSAM · 点击与拉框" headerRight={<EngineBadge online={available} offlineText="静态实测演示" />}>
    {available ? <div className="grid gap-5 lg:grid-cols-[minmax(0,2fr)_minmax(0,1fr)]">
      <div className="min-w-0 space-y-3">
        <div className="flex flex-wrap gap-1.5">
          {PRESETS.map(([name, file]) => <button key={file} type="button" className={chipButton} aria-pressed={source === samImage(file)} onClick={() => select(samImage(file))}>{name}</button>)}
          <label className={`${chipButton} inline-flex items-center gap-1.5`}>上传图片
            <input type="file" accept={acceptImages} className="max-w-44 text-[11px]" onChange={async event => {
              const file = event.currentTarget.files?.[0]
              event.currentTarget.value = ''
              if (file) try { select(await readImageFile(file)) } catch (cause) { setError(errorText(cause)) }
            }} />
          </label>
        </div>
        <div className="flex flex-wrap gap-1.5" aria-label="提示工具">
          <button type="button" className={chipButton} aria-pressed={tool === 'point' && label === 1} onClick={() => { setTool('point'); setLabel(1) }}>+ 前景点</button>
          <button type="button" className={chipButton} aria-pressed={tool === 'point' && label === 0} onClick={() => { setTool('point'); setLabel(0) }}>− 背景点</button>
          <button type="button" className={chipButton} aria-pressed={tool === 'box'} onClick={() => setTool('box')}>拉框</button>
          <button type="button" className={chipButton} disabled={!points.length} onClick={() => setPoints(previous => previous.slice(0, -1))}>撤销上一点</button>
          <button type="button" className={chipButton} disabled={!points.length && !box} onClick={clear}>清空提示</button>
        </div>
        <div className="mx-auto max-w-2xl border border-[#161615]">
          <div aria-label="MobileSAM 提示画布" className={`relative touch-none select-none ${tool === 'box' ? 'cursor-crosshair' : 'cursor-cell'} ${view === 'cutout' ? checkerboard : 'bg-[#ECE8DD]'}`}
            onContextMenu={event => event.preventDefault()}
            onPointerDown={event => {
              if (event.button !== 0 && event.button !== 2) return
              const [x, y] = pointerPosition(event)
              if (tool === 'point' || event.button === 2) {
                const prompt = { x, y, label: event.button === 2 ? 0 as const : label }
                setPoints(previous => previous.length < 64 ? [...previous, prompt] : previous)
              } else {
                event.currentTarget.setPointerCapture(event.pointerId)
                drag.current = [x, y]
                setDraft([x, y, x, y])
              }
            }}
            onPointerMove={event => { if (drag.current) setDraft(boxBetween(drag.current, pointerPosition(event))) }}
            onPointerUp={event => {
              if (!drag.current) return
              const next = boxBetween(drag.current, pointerPosition(event))
              if (next[2] - next[0] > .01 && next[3] - next[1] > .01) setBox(next)
              drag.current = null
              setDraft(null)
            }}
            onPointerCancel={() => { drag.current = null; setDraft(null) }}>
            <img src={source} alt="待分割图像" draggable={false} className={`${stageImage} ${previous ? 'invisible' : ''}`} />
            {previous && <img src={previous.result_image} alt="MobileSAM 当前分割结果" draggable={false} className="pointer-events-none absolute inset-0 size-full" />}
            {drawnBox && <div className="pointer-events-none absolute border-2 border-[#1D4ED8] shadow-[0_0_0_1px_white]" style={{
              left: `${drawnBox[0] * 100}%`, top: `${drawnBox[1] * 100}%`, width: `${(drawnBox[2] - drawnBox[0]) * 100}%`, height: `${(drawnBox[3] - drawnBox[1]) * 100}%`,
            }} />}
            {points.map((point, index) => <span key={index} className={`pointer-events-none absolute grid size-5 -translate-x-1/2 -translate-y-1/2 place-items-center border border-white font-bold leading-none text-white shadow-sm ${point.label ? 'rounded-full bg-[#047857]' : 'bg-[#B42318]'}`}
              style={{ left: `${point.x * 100}%`, top: `${point.y * 100}%` }}>{point.label ? '+' : '×'}</span>)}
          </div>
        </div>
        <p className="text-xs text-[#52514E]">左键使用选定点类型，右键添加背景点。选择「拉框」后拖动鼠标或手指。</p>
      </div>
      <div className="space-y-3">
        <div className="flex flex-wrap gap-1.5" aria-label="输出方式">
          {VIEWS.map(([id, name]) => <button key={id} type="button" className={chipButton} aria-pressed={view === id} onClick={() => setView(id)}>{name}</button>)}
        </div>
        <div className="grid grid-cols-2 gap-2">
          <MetricTile label="Image Encoder" value={current ? `${current.encoder_ms} ms` : '—'} sub={current ? (current.encoder_cached ? '命中图像特征缓存' : '首次编码当前图像') : '添加提示后开始推理'} accent={current?.encoder_cached ? 'positive' : 'cobalt'} />
          <MetricTile label="Prompt + Mask Decoder" value={current ? `${current.decoder_ms} ms` : '—'} sub={current && `接口总计 ${current.total_ms} ms`} accent="cobalt" />
          <MetricTile label="预测 IoU 置信度" value={current?.iou_score.toFixed(3) ?? '—'} />
          <MetricTile label="前景占比" value={current ? `${current.foreground_pct}%` : '—'} accent="signal" />
        </div>
        <button type="button" className={`${labButton} w-full`} disabled={!current || downloading} onClick={download}>下载抠图 PNG</button>
        <StatusLine busy={busy ? '正在更新分割…' : downloading ? '正在导出透明 PNG…' : ''} error={error || (settled?.work === work ? settled?.error : '')} />
        {settled?.work === work && settled?.error && <button type="button" className={labButton} onClick={() => setSettled(undefined)}>重试当前提示</button>}
      </div>
    </div> : <div className="space-y-4">
      <p className="text-sm text-[#52514E]">以下为人像的点提示与框提示实测结果。进入项目的 <code>backend</code> 目录并运行下方命令，确认权重 <code>weights/mobile_sam.pt</code> 已就位，然后重新检查后端。</p>
      <pre className="overflow-x-auto border border-[#161615]/30 bg-[#F6F4EE] p-3 text-xs">{'python -m pip install ultralytics\npython -m uvicorn app:app --host 127.0.0.1 --port 8000'}</pre>
      <div className="mx-auto max-w-lg"><SplitComparator beforeLabel="点提示 · 实测" afterLabel="框提示 · 实测" heightClass="h-80"
        beforeContent={<img src={samImage('4h_sam_0_point.png')} alt="人像点提示分割" className="size-full object-contain" />}
        afterContent={<img src={samImage('4h_sam_0_box.png')} alt="人像框提示分割" className="size-full object-contain" />} /></div>
    </div>}
  </BlueprintCard>
}
