import { useEffect, useMemo, useRef, useState, type CSSProperties } from 'react'
import { expImgUrl, fetchExperimentJson, postJson } from '../../lib/api'
import { canny, dataToUrl, gammaRgb, gaussianRgb, grayToData, imageToData, loadImage, medianRgb, sobel, toGray } from '../../lib/imageOps'
import { SplitComparator } from '../blueprint/SplitComparator'
import { BlueprintCard } from '../blueprint/BlueprintCard'
import { MetricTile } from '../experiments/VisualWidgets'
import { LiveStatusBanner, type BackendProps } from './LiveStatusBanner'
import type { Point } from '../../types/advancedExperiments'
import { acceptImages, chipButton, downloadUrl, EngineBadge, errorText, ExperimentResource, labButton, ModeTabs, readImageFile, StatusLine, urlToDataUrl } from './shared'

const SAMPLES = [
  { id: 'lena', label: 'Lena（彩色）', url: expImgUrl('ch2', '2a_lena_orig.png') },
  { id: 'pout', label: 'Pout（低对比度）', url: expImgUrl('ch2', '2c_pout_orig.png') },
  { id: 'rice', label: 'Rice（光照不均）', url: expImgUrl('ch4', '4a_rice_orig.png') },
]

const OPS = [
  { id: 'gray', label: '加权灰度' },
  { id: 'gamma', label: 'Gamma 变换' },
  { id: 'gaussian', label: '高斯滤波' },
  { id: 'median', label: '中值滤波' },
  { id: 'sobel', label: 'Sobel 梯度' },
  { id: 'canny', label: 'Canny 边缘' },
] as const
type Op = (typeof OPS)[number]['id']
type Noise = 'none' | 'gaussian' | 'salt'

const DEFAULT_PARAM: Record<Op, number> = { gray: 0, gamma: 0.6, gaussian: 5, median: 3, sobel: 0, canny: 100 }

function seededNoise(source: ImageData, kind: Noise): ImageData {
  if (kind === 'none') return source
  let state = 2026
  const random = () => (state = (state * 1664525 + 1013904223) >>> 0) / 4294967296
  const out = new ImageData(new Uint8ClampedArray(source.data), source.width, source.height)
  for (let p = 0; p < out.data.length; p += 4) {
    if (kind === 'salt') {
      const r = random()
      if (r < 0.025) out.data[p] = out.data[p + 1] = out.data[p + 2] = 0
      else if (r < 0.05) out.data[p] = out.data[p + 1] = out.data[p + 2] = 255
    } else {
      for (let c = 0; c < 3; c++) {
        const gauss = Math.sqrt(-2 * Math.log(random() + 1e-12)) * Math.cos(2 * Math.PI * random())
        out.data[p + c] = out.data[p + c] + 20 * gauss
      }
    }
  }
  return out
}

function psnr(a: ImageData, b: ImageData) {
  let sum = 0
  for (let p = 0; p < a.data.length; p += 4) for (let c = 0; c < 3; c++) sum += (a.data[p + c] - b.data[p + c]) ** 2
  const mse = sum / (a.width * a.height * 3)
  return mse === 0 ? Infinity : 10 * Math.log10((255 * 255) / mse)
}

function runOp(input: ImageData, op: Op, param: number) {
  const { width, height } = input
  const started = performance.now()
  let output: ImageData
  let note = ''
  if (op === 'gray') { output = grayToData(toGray(input), width, height); note = 'Gray = 0.299R + 0.587G + 0.114B' }
  else if (op === 'gamma') { output = gammaRgb(input, param); note = `s = 255·(r/255)^γ，γ = ${param.toFixed(2)}` }
  else if (op === 'gaussian') { output = gaussianRgb(input, param); note = `${param}×${param} 高斯核，σ 按 OpenCV 默认` }
  else if (op === 'median') { output = medianRgb(input, param); note = `${param}×${param} 窗口取中值` }
  else if (op === 'sobel') {
    const { magnitude } = sobel(toGray(input), width, height)
    let max = 1
    for (const v of magnitude) max = Math.max(max, v)
    output = grayToData(magnitude.map(v => (255 * v) / max), width, height)
    note = '|G| = √(Gx² + Gy²)，按最大值归一化'
  } else {
    const edges = canny(toGray(input), width, height, param / 2, param, 1.0)
    let count = 0
    for (const v of edges) if (v) count++
    output = grayToData(edges, width, height)
    note = `双阈值 (${param / 2}, ${param})，σ = 1.0 · 边缘像素 ${(100 * count / edges.length).toFixed(2)}%`
  }
  return { output, note, ms: performance.now() - started }
}

type Mode = 'filter' | 'doc' | 'stitch'

export function Ch2LiveLab({ backend, onRecheckBackend, matchBenchmark }: BackendProps & { matchBenchmark?: MatchBenchmark }) {
  const [mode, setMode] = useState<Mode>('filter')
  const online = backend.status === 'online'
  const caps = backend.capabilities ?? {}
  const matchPanel = (benchmark: MatchBenchmark) =>
    <Ch2MatchPanel online={online && caps.ch2_match !== false} xfeatReady={caps.ch2_xfeat === true} benchmark={benchmark} />
  return <div className="space-y-6">
    <LiveStatusBanner backend={backend} onRecheckBackend={onRecheckBackend}
      offline="滤波与边缘处理可在浏览器运行，特征匹配与全景拼接可离线查看预设实测。连接后端后可实时匹配、矫正文档与拼接全景。"
      online="后端提供双图特征匹配、文档四角检测与透视矫正，以及全景拼接。" />
    <ModeTabs label="第 2 章实验模式" value={mode} onChange={setMode} modes={[
      { id: 'filter', label: '实时滤波与边缘处理', hint: '浏览器离线引擎 + 后端特征匹配' },
      { id: 'doc', label: '智能文档扫描矫正仪', hint: '四角拖拽 · 透视变换 · 去阴影' },
      { id: 'stitch', label: '交互式全景无缝拼接台', hint: 'SIFT / ORB · RANSAC · 多频段融合' },
    ]} />
    {mode === 'filter' && <>
      <FilterPanel />
      {matchBenchmark ? matchPanel(matchBenchmark) : <ExperimentResource<{ exp_2g: MatchBenchmark }> chapter="ch2">
        {data => matchPanel(data.exp_2g)}
      </ExperimentResource>}
    </>}
    {mode === 'doc' && <DocScanPanel online={online && caps.ch2_docscan !== false} />}
    {mode === 'stitch' && <StitchPanel online={online && caps.ch2_stitch !== false} />}
  </div>
}

type DocDetect = {
  corners: Point[]; auto_detected: boolean; edge_preview: string; width: number; height: number; canny: number[]
  strategy: string; candidates_scored: number; score: number; time_ms: number
}
type DocWarp = {
  warped_image: string; warped_raw: string; width: number; height: number; note: string
  contrast_before: number; contrast_after: number; contrast_gain_pct: number
  illumination_std_before: number; illumination_std_after: number; time_ms: number
}
type Enhance = 'color' | 'adaptive_bw' | 'otsu' | 'gamma'
const ENHANCE: Array<[Enhance, string]> = [['color', '原彩增强'], ['adaptive_bw', '自适应去阴影扫描'], ['otsu', 'Otsu 黑白'], ['gamma', 'Gamma 提亮（对照）']]
const DEFAULT_CORNERS: Point[] = [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]]
const CORNER_NAMES = ['左上', '右上', '右下', '左下']
const DOC_SAMPLES = [
  [expImgUrl('ch2', 'doc_sample_note.jpg'), '实拍手写笔记（默认）'],
  [expImgUrl('ch2', 'doc_sample_skewed.png'), '倾斜印刷讲义'],
] as const

function DocScanPanel({ online }: { online: boolean }) {
  const [source, setSource] = useState<string>(DOC_SAMPLES[0][0])
  const [image, setImage] = useState<{ url: string; width: number; height: number; encoded?: string } | null>(null)
  const [corners, setCorners] = useState<Point[]>(DEFAULT_CORNERS)
  const [warpCorners, setWarpCorners] = useState<Point[] | null>(null)
  const [detected, setDetected] = useState<DocDetect | null>(null)
  const [enhance, setEnhance] = useState<Enhance>('adaptive_bw')
  const [result, setResult] = useState<DocWarp | null>(null)
  const [compare, setCompare] = useState<'photo' | 'raw'>('photo')
  const [showEdges, setShowEdges] = useState(false)
  const [dragging, setDragging] = useState<number | null>(null)
  const [busy, setBusy] = useState('')
  const [error, setError] = useState('')
  const svg = useRef<SVGSVGElement>(null)

  useEffect(() => {
    const request = new AbortController()
    setError('')
    setResult(null)
    setDetected(null)
    setImage(null)
    setCorners(DEFAULT_CORNERS)
    setWarpCorners(null)
    setBusy(online ? '正在检测纸面四角（轮廓、Lab 分割与霍夫直线）…' : '')

    async function detect() {
      const picture = await loadImage(source)
      if (request.signal.aborted) return
      const preview = { url: source, width: picture.naturalWidth, height: picture.naturalHeight }
      setImage(preview)
      if (!online) return
      const encoded = source.startsWith('data:') ? source : await urlToDataUrl(source)
      if (request.signal.aborted) return
      setImage({ ...preview, encoded })
      const found = await postJson<DocDetect>('/api/ch2/doc_detect', { image: encoded }, request.signal)
      if (request.signal.aborted) return
      setDetected(found)
      setCorners(found.corners)
      setWarpCorners(found.corners)
    }
    void detect()
      .catch(err => { if (!request.signal.aborted) setError(errorText(err)) })
      .finally(() => { if (!request.signal.aborted) setBusy('') })
    return () => request.abort()
  }, [source, online])

  const encoded = image?.url === source ? image.encoded : undefined
  useEffect(() => {
    if (!online || !encoded || !warpCorners) return
    const request = new AbortController()
    setBusy('getPerspectiveTransform + warpPerspective + 增强…')
    postJson<DocWarp>('/api/ch2/doc_warp', { image: encoded, corners: warpCorners, enhance }, request.signal)
      .then(value => { if (!request.signal.aborted) { setResult(value); setError('') } })
      .catch(err => { if (!request.signal.aborted) setError(errorText(err)) })
      .finally(() => { if (!request.signal.aborted) setBusy('') })
    return () => request.abort()
  }, [encoded, online, warpCorners, enhance])

  function pointer(event: React.PointerEvent<SVGSVGElement>): Point {
    const rect = event.currentTarget.getBoundingClientRect()
    return [Math.min(1, Math.max(0, (event.clientX - rect.left) / rect.width)), Math.min(1, Math.max(0, (event.clientY - rect.top) / rect.height))]
  }
  const width = image?.width ?? 1, height = image?.height ?? 1
  const radius = Math.max(width, height) * 0.02
  const scan = result?.warped_image
  const lightDrop = result ? 100 * (result.illumination_std_before - result.illumination_std_after) / Math.max(result.illumination_std_before, 1e-6) : 0

  return <BlueprintCard figNo="LIVE 02-C" tag="综合应用 · 透视变换" title="智能文档扫描矫正：四角检测 → 拖拽微调 → 透视拉直 → 去阴影增强" headerRight={<EngineBadge online={online} offlineText="需本机后端" />}>
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
      <div className="space-y-3 lg:col-span-5">
        <div className="flex flex-wrap gap-1.5">
          {DOC_SAMPLES.map(([url, label]) => <button key={url} type="button" className={chipButton}
            aria-pressed={source === url} onClick={() => setSource(url)}>{label}</button>)}
          <label className={`${chipButton} inline-flex items-center`}>上传文档照片
            <input type="file" accept={acceptImages} className="sr-only" onChange={async event => {
              const file = event.currentTarget.files?.[0]
              event.currentTarget.value = ''
              if (file) { try { setSource(await readImageFile(file)) } catch (err) { setError(errorText(err)) } }
            }} /></label>
          {detected && <button type="button" className={chipButton} aria-pressed={showEdges} onClick={() => setShowEdges(value => !value)}>Canny 边缘叠加</button>}
        </div>
        <div className="relative select-none border-[1.5px] border-[#161615] bg-[#ECE8DD]">
          {image ? <img src={showEdges && detected ? detected.edge_preview : image.url} alt="待矫正的文档照片" className="block w-full" draggable={false} />
            : <div className="flex h-72 items-center justify-center text-xs text-[#52514E]">正在载入样图…</div>}
          {image && <svg ref={svg} viewBox={`0 0 ${width} ${height}`} preserveAspectRatio="none" className="absolute inset-0 size-full touch-none"
            onPointerMove={event => {
              if (dragging === null) return
              const [x, y] = pointer(event)
              setCorners(previous => previous.map((point, index) => index === dragging ? [x, y] : point))
            }}
            onPointerUp={() => { if (dragging !== null) { setDragging(null); setWarpCorners(corners) } }}
            onPointerCancel={() => setDragging(null)}>
            <polygon points={corners.map(([x, y]) => `${x * width},${y * height}`).join(' ')} fill="rgba(29,78,216,0.12)" stroke="#1D4ED8" strokeWidth={radius * 0.22} strokeLinejoin="round" />
            {corners.map(([x, y], index) => <g key={index} className={online ? 'cursor-grab active:cursor-grabbing' : ''}
              onPointerDown={event => { if (!online || !encoded || busy) return; svg.current?.setPointerCapture(event.pointerId); setDragging(index) }}>
              <circle cx={x * width} cy={y * height} r={radius * 1.9} fill="transparent" />
              <circle cx={x * width} cy={y * height} r={radius} fill={dragging === index ? '#FF4D00' : '#FFFFFF'} stroke="#161615" strokeWidth={radius * 0.3} />
              <text x={x * width + (x > 0.8 ? -1.4 : 1.4) * radius} y={y * height + (y < 0.1 ? 2.6 : -1.2) * radius} textAnchor={x > 0.8 ? 'end' : 'start'}
                fontSize={radius * 1.5} fontWeight={700} fill="#161615" stroke="#FFFFFF" strokeWidth={radius * 0.25} paintOrder="stroke">{CORNER_NAMES[index]}</text>
            </g>)}
          </svg>}
        </div>
        {detected && <div className="flex flex-wrap items-center gap-x-3 gap-y-2 font-mono-tech text-[11px]" aria-live="polite">
          <span className={`border px-2 py-0.5 font-semibold ${detected.auto_detected ? 'border-[#1D4ED8] bg-[#1D4ED8]/10 text-[#1D4ED8]' : 'border-[#161615]/35 bg-[#F6F4EE] text-[#52514E]'}`}>{detected.strategy}</span>
          <span>评估 {detected.candidates_scored} 个候选</span>
          <span>置信分 {detected.score} / 100</span>
          <span>{detected.time_ms} ms</span>
        </div>}
        <p className="text-[11px] leading-relaxed text-[#52514E]">{detected && !detected.auto_detected && '默认角点距图像边缘 10%。'}拖动四个控制柄微调顶点，松手后重新矫正。</p>
        <div className="space-y-2">
          <div className="font-mono-tech text-[11px] font-bold">增强模式</div>
          <div className="grid grid-cols-2 gap-1.5">{ENHANCE.map(([id, label]) => <button key={id} type="button" className={chipButton} aria-pressed={enhance === id} disabled={!online} onClick={() => setEnhance(id)}>{label}</button>)}</div>
        </div>
        <StatusLine busy={busy} error={error} />
        {!online && <p className="text-xs text-[#52514E]">四角检测与透视矫正在本机后端（OpenCV）运行。启动后端后可自动检测、拖拽并实时拉直。</p>}
      </div>
      <div className="space-y-3 lg:col-span-7">
        {scan ? <SplitComparator beforeLabel={compare === 'photo' ? '原始照片' : '仅透视拉直'} afterLabel={ENHANCE.find(([id]) => id === enhance)![1]} heightClass="h-[30rem]"
          beforeContent={<img src={compare === 'photo' ? image?.url : result.warped_raw} alt="对比底图" className="size-full object-contain" />}
          afterContent={<img src={scan} alt="矫正后的扫描件" className="size-full bg-white object-contain" />} />
          : <div className="bp-stage flex h-[30rem] items-center justify-center p-6 text-center text-xs text-[#52514E]">{online ? busy || '等待检测结果…' : '后端在线后在此显示拉直后的扫描件'}</div>}
        {result && <>
          <div className="flex flex-wrap items-center gap-2">
            <span className="font-mono-tech text-[11px] font-bold">左侧对比：</span>
            <button type="button" className={chipButton} aria-pressed={compare === 'photo'} onClick={() => setCompare('photo')}>原始照片</button>
            <button type="button" className={chipButton} aria-pressed={compare === 'raw'} onClick={() => setCompare('raw')}>仅透视拉直（未增强）</button>
            <button type="button" className={labButton} onClick={() => downloadUrl(result.warped_image, `cv-atlas-scan.${result.warped_image.startsWith('data:image/png') ? 'png' : 'jpg'}`)}>下载扫描件</button>
          </div>
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
            <MetricTile label="输出分辨率" value={`${result.width}×${result.height}`} sub="由四边长度推算" />
            <MetricTile label="光照不均度" value={`${result.illumination_std_before} → ${result.illumination_std_after}`} sub={`低频亮度标准差 ${lightDrop >= 0 ? '↓' : '↑'} ${Math.abs(lightDrop).toFixed(1)}%`} accent={lightDrop >= 0 ? 'positive' : 'signal'} />
            <MetricTile label="灰度对比度" value={`${result.contrast_before} → ${result.contrast_after}`} sub={`标准差变化 ${result.contrast_gain_pct > 0 ? '+' : ''}${result.contrast_gain_pct}%`} accent="cobalt" />
            <MetricTile label="矫正耗时" value={`${result.time_ms} ms`} sub="透视变换 + 增强" accent="signal" />
          </div>
          <p className="border border-[#161615]/25 bg-[#F6F4EE] px-3 py-2 font-mono-tech text-[11px] text-[#52514E]">{result.note}</p>
        </>}
        <p className="text-xs leading-relaxed text-[#52514E]">四个角点确定单应性 H（8 个自由度），warpPerspective 把纸面映射为正视矩形。台灯照明下纸面亮度不均：全局 Otsu 只有一个阈值，阴影区会整块变黑；先用膨胀 + 中值滤波估计纸面背景再相除，阴影被拉平，自适应阈值即可得到干净的黑白扫描件。</p>
      </div>
    </div>
  </BlueprintCard>
}

type StitchResult = {
  match_image: string; panorama_image: string; panorama_direct: string; fov_gain_pct: number
  homography: number[][]; kp1: number; kp2: number; matches: number; inliers: number
  inlier_ratio_pct: number; overlap_pct: number; seam_gradient_direct: number; seam_gradient_blend: number; seam_reduction_pct: number
  panorama_size: [number, number]; time_ms: number
}
type Blend = 'direct' | 'feather' | 'multiband'
type StitchScene = 'boat' | 'exposure' | 'building'
type PresetMetrics = Record<StitchScene, Record<Blend, Omit<StitchResult, 'match_image' | 'panorama_image' | 'panorama_direct'>>>
const BLENDS: Array<[Blend, string]> = [['direct', '直接覆盖'], ['feather', '线性羽化'], ['multiband', '多频段金字塔']]
const STITCH_SCENES: Array<[StitchScene, string, string]> = [
  ['boat', '海港帆船广角', 'OpenCV boat'],
  ['exposure', '曝光差异广角', 'OpenCV s1/s2'],
  ['building', '建筑透视广角', 'OpenCV a1/a2'],
]
const stitchAsset = (filename: string) => expImgUrl('ch2', `stitch_presets/${filename}`)

function StitchPanel({ online }: { online: boolean }) {
  const [scene, setScene] = useState<StitchScene>('boat')
  const [images, setImages] = useState<[string | null, string | null]>([null, null])
  const [detector, setDetector] = useState<'sift' | 'orb'>('sift')
  const [blend, setBlend] = useState<Blend>('multiband')
  const [ratio, setRatio] = useState(0.75)
  const [attempt, setAttempt] = useState(0)
  const [presets, setPresets] = useState<PresetMetrics | null>(null)
  const [presetError, setPresetError] = useState('')
  const [uploadError, setUploadError] = useState('')
  const params = useMemo(() => ({ scene, images, detector, blend, ratio, attempt }), [scene, images, detector, blend, ratio, attempt])
  const [live, setLive] = useState<{ params: typeof params; result?: StitchResult; error?: string } | null>(null)
  const usesPreset = !images[0] && !images[1]
  const inputUrls = [images[0] ?? stitchAsset(`${scene}_left.jpg`), images[1] ?? stitchAsset(`${scene}_right.jpg`)]

  useEffect(() => {
    const request = new AbortController()
    fetchExperimentJson<PresetMetrics>('ch2', 'stitch_presets/metrics.json', request.signal)
      .then(setPresets)
      .catch(err => { if (!request.signal.aborted) setPresetError(errorText(err)) })
    return () => request.abort()
  }, [])

  useEffect(() => {
    if (!online) return
    const request = new AbortController()
    // Let the slider settle before sending another panorama request.
    const timer = window.setTimeout(async () => {
      try {
        const { images, scene, detector, blend, ratio } = params
        const [image1, image2] = await Promise.all([
          images[0] ?? urlToDataUrl(stitchAsset(`${scene}_left.jpg`)),
          images[1] ?? urlToDataUrl(stitchAsset(`${scene}_right.jpg`)),
        ])
        if (request.signal.aborted) return
        const result = await postJson<StitchResult>('/api/ch2/stitch', { image1, image2, detector, blend, ratio }, request.signal)
        if (!request.signal.aborted) setLive({ params, result })
      } catch (err) {
        if (!request.signal.aborted) setLive({ params, error: errorText(err) })
      }
    }, 180)
    return () => { window.clearTimeout(timer); request.abort() }
  }, [online, params])

  const current = online && live?.params === params ? live : null
  const busy = online && !current
  const baseline = usesPreset ? presets?.[scene][blend] : undefined
  const result = current?.result ?? (baseline && {
    ...baseline,
    match_image: stitchAsset(`${scene}_matches.jpg`),
    panorama_image: stitchAsset(`${scene}_${blend}.jpg`),
    panorama_direct: stitchAsset(`${scene}_direct.jpg`),
  })
  const blendLabel = BLENDS.find(([id]) => id === blend)![1]

  return <BlueprintCard figNo="LIVE 02-D" tag="上机 2 · 图像拼接" title="交互式全景无缝拼接台" headerRight={<EngineBadge online={online} offlineText="离线全景预设" />}>
    <div className="space-y-5">
      <div className="flex flex-wrap gap-2" role="group" aria-label="广角全景预设">
        {STITCH_SCENES.map(([id, label, source]) => <button key={id} type="button" className={labButton} aria-pressed={scene === id && usesPreset}
          onClick={() => { setScene(id); setImages([null, null]); setUploadError('') }}>
          {label}<span className="ml-2 font-mono-tech text-[10px] font-normal">{source}</span>
        </button>)}
      </div>
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        <div className="grid grid-cols-2 gap-2 lg:col-span-7">
          {inputUrls.map((url, index) => <figure key={index} className="space-y-1">
            <img src={url} alt={index === 0 ? '拼接左图' : '拼接右图'} className="aspect-[16/9] w-full border border-[#161615]/40 bg-[#ECE8DD] object-contain" />
            <figcaption className="text-[11px] text-[#52514E]">{index === 0 ? '左图 · 参考平面' : '右图 · 透视变换'}{images[index] ? ' · 自定义' : scene === 'exposure' && index === 1 ? ' · 亮度 × 0.76' : ''}</figcaption>
          </figure>)}
        </div>
        <div className="space-y-3 lg:col-span-5">
          <div className="flex flex-wrap gap-1.5">
            {[0, 1].map(index => <label key={index} className={`${chipButton} inline-flex items-center focus-within:outline focus-within:outline-[#1D4ED8] ${online ? '' : 'pointer-events-none opacity-40'}`}>上传{index === 0 ? '左' : '右'}图
              <input type="file" accept={acceptImages} disabled={!online} className="sr-only" onChange={async event => {
                const file = event.currentTarget.files?.[0]
                event.currentTarget.value = ''
                if (!file) return
                try {
                  const url = await readImageFile(file)
                  setImages(previous => index === 0 ? [url, previous[1]] : [previous[0], url])
                  setUploadError('')
                } catch (err) { setUploadError(errorText(err)) }
              }} /></label>)}
          </div>
          <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="特征检测器">
            <span className="mr-1 font-mono-tech text-[11px] font-bold">特征检测器</span>
            {(['sift', 'orb'] as const).map(value => <button key={value} type="button" className={chipButton} aria-pressed={detector === value} disabled={!online} onClick={() => setDetector(value)}>{value.toUpperCase()}</button>)}
          </div>
          <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="融合方式">
            <span className="mr-1 font-mono-tech text-[11px] font-bold">融合方式</span>
            {BLENDS.map(([id, label]) => <button key={id} type="button" className={chipButton} aria-pressed={blend === id} onClick={() => setBlend(id)}>{label}</button>)}
          </div>
          <label className="block text-xs"><span className="font-mono-tech">Lowe 比值阈值 = {ratio.toFixed(2)}</span>
            <input type="range" className="bp-slider mt-2" min={0.5} max={0.9} step={0.05} value={ratio} disabled={!online} onChange={event => setRatio(Number(event.target.value))} /></label>
          <button type="button" className={`${labButton} w-full`} disabled={!online || busy} onClick={() => setAttempt(value => value + 1)}>{busy ? '拼接中…' : '运行全景拼接'}</button>
          <StatusLine busy={busy ? '正在匹配特征、估计单应性并融合…' : ''} error={uploadError || current?.error || (!result && usesPreset ? presetError : '')} />
        </div>
      </div>
      {result ? <div className="space-y-4">
        <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
          <MetricTile label="视野宽度扩展" value={`${result.fov_gain_pct >= 0 ? '+' : ''}${result.fov_gain_pct.toFixed(1)}%`} sub="相对左图的有效宽度" accent="cobalt" />
          <MetricTile label="RANSAC 内点" value={`${result.inliers} / ${result.matches}`} sub={`内点率 ${result.inlier_ratio_pct}%`} accent="positive" />
          <MetricTile label={result.seam_reduction_pct < 0 ? '接缝梯度上升' : '接缝梯度降低'} value={`${Math.abs(result.seam_reduction_pct)}%`} sub={`Sobel ${result.seam_gradient_direct} → ${result.seam_gradient_blend}`} accent="signal" />
          <MetricTile label="拼接耗时" value={`${result.time_ms} ms`} sub={current?.result ? `重叠区占左图 ${result.overlap_pct}%` : '预设实测 · SIFT'} />
        </div>
        <div style={{ '--panorama-aspect': `${result.panorama_size[0]} / ${result.panorama_size[1]}` } as CSSProperties}>
          <SplitComparator beforeLabel="直接覆盖" afterLabel={blendLabel} initialPercent={82} heightClass="aspect-[var(--panorama-aspect)] min-h-28"
            beforeContent={<img src={result.panorama_direct} alt="直接覆盖的全景图" className="size-full object-contain" draggable={false} />}
            afterContent={<img src={result.panorama_image} alt={`${blendLabel}的全景图`} className="size-full object-contain" draggable={false} />} />
        </div>
        <figure className="space-y-1">
          <img src={result.panorama_image} alt="拼接全景成品" className="w-full border-[1.5px] border-[#161615] bg-[#F6F4EE]" />
          <figcaption className="text-xs text-[#52514E]">完整全景 · {result.panorama_size.join('×')} · {blendLabel}</figcaption>
        </figure>
        <div className="grid gap-4 lg:grid-cols-12">
          <figure className="space-y-1 lg:col-span-8">
            <img src={result.match_image} alt="特征匹配内点与外点连线" className="w-full border border-[#161615]/40" />
            <figcaption className="text-xs text-[#52514E]">绿线为 RANSAC 内点，红线为外点。</figcaption>
          </figure>
          <div className="self-start border border-[#161615] bg-white p-3 lg:col-span-4">
            <div className="mb-1.5 font-mono-tech text-[11px] font-bold">单应性矩阵 H（右图 → 左图）</div>
            <table aria-label="3×3 单应性矩阵" className="w-full table-fixed border-collapse font-mono-tech text-[11px]"><tbody>
              {result.homography.map((row, r) => <tr key={r}>{row.map((value, c) => <td key={c} className="border border-[#161615]/20 px-1.5 py-1 text-right">{Math.abs(value) < 0.01 && value !== 0 ? value.toExponential(2) : value.toFixed(3)}</td>)}</tr>)}
            </tbody></table>
          </div>
        </div>
      </div> : usesPreset && !presetError && <p role="status" className="text-xs text-[#52514E]">正在载入预设结果…</p>}
    </div>
  </BlueprintCard>
}

function FilterPanel() {
  const [source, setSource] = useState<{ id: string; url: string }>({ id: SAMPLES[0].id, url: SAMPLES[0].url })
  const [image, setImage] = useState<ImageData | null>(null)
  const [op, setOp] = useState<Op>('gaussian')
  const [param, setParam] = useState(DEFAULT_PARAM.gaussian)
  const [noise, setNoise] = useState<Noise>('salt')
  const [error, setError] = useState('')

  useEffect(() => {
    let alive = true
    setError('')
    loadImage(source.url).then(img => { if (alive) setImage(imageToData(img, 420)) }).catch(err => setError(errorText(err)))
    return () => { alive = false }
  }, [source.url])

  const result = useMemo(() => {
    if (!image) return null
    const noisy = seededNoise(image, noise)
    const run = runOp(noisy, op, param)
    const filtering = op === 'gaussian' || op === 'median'
    return { ...run, input: dataToUrl(noisy), url: dataToUrl(run.output), psnrIn: noise === 'none' ? null : psnr(image, noisy), psnrOut: filtering ? psnr(image, run.output) : null }
  }, [image, noise, op, param])

  const range = op === 'gamma' ? { min: 0.3, max: 3, step: 0.05 } : op === 'canny' ? { min: 40, max: 220, step: 10 }
    : op === 'median' ? { min: 3, max: 7, step: 2 } : { min: 3, max: 15, step: 2 }

  return (
    <BlueprintCard figNo="LIVE 02-A" tag="上机 1 / 上机 2" title="图像变换、滤波去噪与边缘检测（浏览器即时计算）" headerRight={<EngineBadge online={false} />}>
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="space-y-4 lg:col-span-4">
          <div className="space-y-2">
            <div className="font-mono-tech text-[11px] font-bold">1. 输入图像</div>
            <div className="flex flex-wrap gap-1.5">
              {SAMPLES.map(sample => <button key={sample.id} type="button" className={chipButton} aria-pressed={source.id === sample.id} onClick={() => setSource(sample)}>{sample.label}</button>)}
            </div>
            <label className="block text-xs">上传自定义图片（长边缩放到 420 像素）
              <input type="file" accept={acceptImages} className="mt-1 block w-full text-xs" onChange={async event => {
                const file = event.currentTarget.files?.[0]
                event.currentTarget.value = ''
                if (!file) return
                try { setSource({ id: 'upload', url: await readImageFile(file) }) } catch (err) { setError(errorText(err)) }
              }} />
            </label>
          </div>
          <div className="space-y-2">
            <div className="font-mono-tech text-[11px] font-bold">2. 叠加噪声（检验滤波器）</div>
            <div className="flex flex-wrap gap-1.5">
              {([['none', '无噪声'], ['salt', '椒盐 5%'], ['gaussian', '高斯 σ=20']] as const).map(([id, label]) =>
                <button key={id} type="button" className={chipButton} aria-pressed={noise === id} onClick={() => setNoise(id)}>{label}</button>)}
            </div>
          </div>
          <div className="space-y-2">
            <div className="font-mono-tech text-[11px] font-bold">3. 处理算子</div>
            <div className="grid grid-cols-3 gap-1.5">
              {OPS.map(item => <button key={item.id} type="button" className={chipButton} aria-pressed={op === item.id} onClick={() => { setOp(item.id); setParam(DEFAULT_PARAM[item.id]) }}>{item.label}</button>)}
            </div>
            {op !== 'gray' && op !== 'sobel' && <label className="block text-xs">
              <span className="font-mono-tech">{op === 'gamma' ? `γ = ${param.toFixed(2)}` : op === 'canny' ? `高阈值 = ${param}（低阈值 = ${param / 2}）` : `核尺寸 = ${param}×${param}`}</span>
              <input type="range" className="bp-slider mt-2" min={range.min} max={range.max} step={range.step} value={param} onChange={event => setParam(Number(event.target.value))} />
            </label>}
          </div>
          {result && <div className="grid grid-cols-2 gap-2">
            <MetricTile label="浏览器耗时" value={`${result.ms.toFixed(1)} ms`} sub={`${image?.width}×${image?.height} 像素`} accent="positive" />
            <MetricTile label={result.psnrOut !== null ? 'PSNR（对干净原图）' : '输入 PSNR'} accent="cobalt"
              value={result.psnrOut !== null ? `${result.psnrOut.toFixed(2)} dB` : result.psnrIn !== null ? `${result.psnrIn.toFixed(2)} dB` : '—'}
              sub={result.psnrIn !== null ? `加噪后 ${result.psnrIn.toFixed(2)} dB` : '未加噪声'} />
          </div>}
        </div>
        <div className="space-y-3 lg:col-span-8">
          {result ? <SplitComparator beforeLabel={noise === 'none' ? '输入原图' : '加噪输入'} afterLabel={OPS.find(item => item.id === op)!.label} heightClass="h-[24rem]"
            beforeContent={<img src={result.input} alt="输入图像" className="size-full object-contain" />}
            afterContent={<img src={result.url} alt="处理结果" className="size-full object-contain" />} />
            : <div className="bp-stage flex h-[24rem] items-center justify-center text-xs text-[#52514E]">正在载入样图…</div>}
          {result && <p className="bg-[#F6F4EE] border border-[#161615]/25 px-3 py-2 font-mono-tech text-[11px] text-[#52514E]">{result.note}</p>}
          <StatusLine error={error} />
          <p className="text-xs leading-relaxed text-[#52514E]">对照上机 2：椒盐噪声下 3×3 中值滤波的 PSNR 明显高于同尺寸高斯滤波（课程实测 33.44 dB vs 高斯 5×5 去高斯噪声 29.06 dB）；高斯噪声则更适合线性高斯平滑。Canny 的高阈值越大，保留的弱边缘越少。</p>
        </div>
      </div>
    </BlueprintCard>
  )
}

const MATCH_METHODS = { sift: 'SIFT', orb: 'ORB', xfeat: 'XFeat (CVPR 2024)' }
const MATCH_PRESETS = [
  { id: 'pair3_lowlight', label: '暗光非线性剧变', images: ['match_presets/lowlight_1.jpg', 'match_presets/lowlight_2.jpg'] },
  { id: 'pair2_perspective', label: '大视角透视畸变', images: ['match_presets/perspective_1.jpg', 'match_presets/perspective_2.jpg'] },
  { id: 'pair1_eiffel', label: 'Eiffel 视角变化', images: ['match_presets/eiffel_1.jpg', 'match_presets/eiffel_2.jpg'] },
  { id: 'boat', label: '海港帆船广角', images: ['stitch_presets/boat_left.jpg', 'stitch_presets/boat_right.jpg'] },
]
type MatchMethod = keyof typeof MATCH_METHODS
type MatchStats = { matches: number; inliers: number; inlier_ratio_pct: number; time_ms: number }
type MatchResult = MatchStats & { kp1: number; kp2: number; match_image: string }
type MatchFigureData = MatchStats & { kp1?: number; kp2?: number; match_image: string }
type MatchCompare<T = MatchResult> = {
  sift: T; xfeat: T; device: string; inlier_gain: number; inlier_ratio_x: number; speed_ratio_x: number
}
type MatchRun = { compare: MatchCompare } | { single: MatchResult }
type BenchmarkStats = MatchStats & { image: string; reproj_err_px: number | null }
export type MatchBenchmark = {
  device: string
  pairs: Array<{ id: string; title: string; sift: BenchmarkStats; xfeat: BenchmarkStats }>
}

function MatchFigure({ method, result }: { method: MatchMethod; result: MatchFigureData }) {
  return <figure className={`min-w-0 space-y-2 border-[1.5px] bg-white p-3 ${method === 'xfeat' ? 'border-[#FF4D00]' : 'border-[#1D4ED8]'}`}>
    <figcaption className="font-mono-tech text-xs font-bold">{MATCH_METHODS[method]}</figcaption>
    <img src={result.match_image} alt={`${MATCH_METHODS[method]} 匹配连线`} className="block aspect-[2/1] w-full border border-[#161615]/35 bg-[#F6F4EE] object-contain" />
    <dl className="grid grid-cols-3 gap-x-3 gap-y-2 text-xs sm:grid-cols-5">
      <div><dt className="text-[#52514E]">关键点 1 / 2</dt><dd className="font-mono-tech font-bold">{result.kp1 === undefined ? '未记录' : `${result.kp1} / ${result.kp2}`}</dd></div>
      <div><dt className="text-[#52514E]">匹配数</dt><dd className="font-mono-tech font-bold">{result.matches}</dd></div>
      <div><dt className="text-[#52514E]">RANSAC 内点</dt><dd className="font-mono-tech font-bold text-[#047857]">{result.inliers}</dd></div>
      <div><dt className="text-[#52514E]">内点率</dt><dd className="font-mono-tech font-bold">{result.inlier_ratio_pct}%</dd></div>
      <div><dt className="text-[#52514E]">耗时</dt><dd className="font-mono-tech font-bold">{result.time_ms} ms</dd></div>
    </dl>
  </figure>
}

function MatchComparison({ data, single, source, deviceNote }: {
  data: MatchCompare<MatchFigureData>; single?: 'sift' | 'xfeat'; source: string; deviceNote: string
}) {
  if (single) return <div className="space-y-2">
    <p className="text-xs text-[#52514E]">{source} · {data.device}（{deviceNote}）</p>
    <MatchFigure method={single} result={data[single]} />
  </div>
  return <div className="space-y-3">
    <p className="text-xs font-semibold text-[#52514E]">{source}</p>
    <div className="grid grid-cols-2 gap-2 lg:grid-cols-4">
      <MetricTile label="RANSAC 内点" value={`${data.sift.inliers} → ${data.xfeat.inliers}`} sub="SIFT → XFeat" accent="positive" />
      <MetricTile label="XFeat 内点倍数" value={`${data.inlier_ratio_x.toFixed(2)}×`} sub={`增量 ${data.inlier_gain > 0 ? '+' : ''}${data.inlier_gain} 个`} accent="cobalt" />
      <MetricTile label="SIFT → XFeat 耗时" value={`${data.sift.time_ms} → ${data.xfeat.time_ms} ms`} sub={`SIFT / XFeat = ${data.speed_ratio_x.toFixed(2)}×`} accent="signal" />
      <MetricTile label="运行设备" value={data.device} sub={deviceNote} />
    </div>
    <div className="grid gap-3 md:grid-cols-2">
      <MatchFigure method="sift" result={data.sift} />
      <MatchFigure method="xfeat" result={data.xfeat} />
    </div>
  </div>
}

function Ch2MatchPanel({ online, xfeatReady, benchmark }: { online: boolean; xfeatReady: boolean; benchmark: MatchBenchmark }) {
  const [preset, setPreset] = useState(MATCH_PRESETS[0])
  const [images, setImages] = useState<[string | null, string | null]>([null, null])
  const [compare, setCompare] = useState(true)
  const [method, setMethod] = useState<MatchMethod>('sift')
  const [ratio, setRatio] = useState(0.75)
  const [result, setResult] = useState<MatchRun | null>(null)
  const [busy, setBusy] = useState('')
  const [error, setError] = useState('')

  const needsXFeat = compare || method === 'xfeat'
  const canRun = online && (!needsXFeat || xfeatReady)
  const custom = images.some(Boolean)
  const inputUrls = preset.images.map((image, index) => images[index] ?? expImgUrl('ch2', image))
  const offlinePair = benchmark.pairs.find(pair => pair.id === preset.id)
  const offlineMethod = compare || method === 'orb' ? undefined : method

  function clearResult() {
    setResult(null)
    setError('')
  }

  function restorePreset() {
    setImages([null, null])
    clearResult()
  }

  async function upload(index: number, file: File) {
    setBusy('正在读取图像…')
    setError('')
    try {
      const url = await readImageFile(file)
      setImages(previous => index === 0 ? [url, previous[1]] : [previous[0], url])
      clearResult()
    } catch (err) {
      setError(errorText(err))
    } finally {
      setBusy('')
    }
  }

  async function run() {
    setBusy(needsXFeat ? '正在运行匹配与 RANSAC，首次运行可能需要加载 XFeat 模型…' : '正在运行匹配与 RANSAC…')
    setError('')
    try {
      const [image1, image2] = await Promise.all(inputUrls.map((url, index) => images[index] ?? urlToDataUrl(url)))
      const body = { image1, image2, ratio }
      if (compare) setResult({ compare: await postJson<MatchCompare>('/api/ch2/match_compare', body) })
      else setResult({ single: await postJson<MatchResult>('/api/ch2/match', { ...body, method }) })
    } catch (err) {
      setError(errorText(err))
    } finally {
      setBusy('')
    }
  }

  const offlineSource = `离线预设实测 · ${preset.label}${custom ? '（当前输入含自定义图像）' : ''}`
  const onlineDevice = (device: string) => device === 'cuda' ? 'CUDA' : 'CPU'
  return <BlueprintCard figNo="LIVE 02-B" tag="上机 2 · 局部特征对比" title="双图特征匹配（SIFT / ORB / XFeat）+ RANSAC 内点筛选" headerRight={<EngineBadge online={online} offlineText="离线预设实测" />}>
    <div className="space-y-4">
      <fieldset disabled={!!busy} className="grid gap-4 lg:grid-cols-2">
        <div className="space-y-2">
          <div className="flex flex-wrap items-center gap-1.5" aria-label="预设图对" role="group">
            {MATCH_PRESETS.map(option => <button key={option.id} type="button" className={chipButton} aria-pressed={option.id === preset.id} onClick={() => {
              setPreset(option)
              restorePreset()
            }}>{option.label}</button>)}
            <button type="button" className={chipButton} disabled={!custom} onClick={restorePreset}>恢复预设</button>
          </div>
          <div className="grid grid-cols-2 gap-2">
            {inputUrls.map((url, index) => <label key={index} className="min-w-0 space-y-1 border border-[#161615]/35 bg-[#F6F4EE] p-2 text-xs">
              <img src={url} alt={`图像 ${index + 1}输入预览`} className="h-24 w-full object-contain sm:h-28" />
              <span className="block font-semibold">图像 {index + 1} · {images[index] ? '自定义' : '预设'}</span>
              <input type="file" accept={acceptImages} className="block w-full text-xs" onChange={event => {
                const file = event.currentTarget.files?.[0]
                event.currentTarget.value = ''
                if (file) void upload(index, file)
              }} />
            </label>)}
          </div>
        </div>
        <div className="space-y-2 border border-[#161615]/35 bg-[#F6F4EE] p-3">
          <button type="button" role="switch" aria-checked={compare} onClick={() => { setCompare(!compare); clearResult() }}
            className={`${labButton} flex w-full flex-wrap items-center justify-between gap-2 aria-checked:bg-[#161615] aria-checked:text-white`}>
            <span>SIFT vs XFeat 同图并排对比</span>
            <span aria-hidden="true" className="font-mono-tech">{compare ? '开启' : '关闭'}</span>
          </button>
          {!compare && <div className="flex flex-wrap gap-1.5" role="group" aria-label="匹配算子">
            {(Object.keys(MATCH_METHODS) as MatchMethod[]).map(value => <button key={value} type="button" className={chipButton} aria-pressed={method === value} onClick={() => {
              setMethod(value)
              clearResult()
            }}>{MATCH_METHODS[value]}</button>)}
          </div>}
          {(compare || method !== 'xfeat') && <label className="block text-xs">
            <span className="font-mono-tech">{compare ? 'SIFT 的 ' : ''}Lowe 比值阈值 = {ratio.toFixed(2)}</span>
            <input type="range" className="bp-slider mt-2" min={0.5} max={0.9} step={0.05} value={ratio} onChange={event => {
              setRatio(Number(event.target.value))
              clearResult()
            }} />
          </label>}
          {needsXFeat && <p className="text-xs text-[#52514E]">XFeat 提取深度特征并进行互为最近邻匹配，无需 Lowe 比值阈值。</p>}
          <button type="button" className={`${labButton} w-full border-[#1D4ED8]`} disabled={!canRun} onClick={run}>
            {compare ? '一键实时对比 SIFT vs XFeat' : '运行特征匹配'}
          </button>
          {online && !canRun && <p className="text-xs text-[#52514E]">当前后端尚未提供 XFeat。</p>}
        </div>
      </fieldset>
      <StatusLine busy={busy} error={error} />
      {!result && !compare && method === 'orb' && <p className="text-xs text-[#52514E]">ORB 结果通过实时运行生成。下方显示预设的 SIFT 与 XFeat 对比。</p>}
      {result && 'compare' in result
        ? <MatchComparison data={{ ...result.compare, device: onlineDevice(result.compare.device) }} source="现场实测" deviceNote={result.compare.device === 'cuda' ? 'SIFT 使用 CPU' : '两种方法均使用 CPU'} />
        : result && 'single' in result
          ? <div className="space-y-2"><p className="text-xs font-semibold text-[#52514E]">现场实测</p><MatchFigure method={method} result={result.single} /></div>
          : preset.id === 'boat'
            ? <ExperimentResource<MatchCompare> chapter="ch2" filename="match_presets/boat_metrics.json">
                {data => <MatchComparison data={{
                  ...data, device: onlineDevice(data.device),
                  sift: { ...data.sift, match_image: expImgUrl('ch2', data.sift.match_image) },
                  xfeat: { ...data.xfeat, match_image: expImgUrl('ch2', data.xfeat.match_image) },
                }} single={offlineMethod} source={offlineSource} deviceNote="两种方法均使用 CPU" />}
              </ExperimentResource>
            : offlinePair && <MatchComparison data={{
                device: benchmark.device === 'cuda' ? 'RTX 4090' : 'CPU',
                sift: { ...offlinePair.sift, match_image: expImgUrl('ch2', offlinePair.sift.image) },
                xfeat: { ...offlinePair.xfeat, match_image: expImgUrl('ch2', offlinePair.xfeat.image) },
                inlier_gain: offlinePair.xfeat.inliers - offlinePair.sift.inliers,
                inlier_ratio_x: offlinePair.xfeat.inliers / Math.max(offlinePair.sift.inliers, 1),
                speed_ratio_x: offlinePair.sift.time_ms / Math.max(offlinePair.xfeat.time_ms, 0.1),
              }} single={offlineMethod} source={`${offlineSource} · EXP. 2-G（Lowe 0.75，沿用原实验计时）`}
                deviceNote={benchmark.device === 'cuda' ? 'XFeat 用 GPU，SIFT 用 CPU' : '两种方法均使用 CPU'} />}
      <p className="text-xs text-[#52514E]"><span className="font-semibold text-[#047857]">绿线</span>为 RANSAC 内点，<span className="font-semibold text-[#B42318]">红线</span>为外点。实时耗时包含特征提取、匹配与 RANSAC，绘图和编码在计时结束后进行。</p>
    </div>
  </BlueprintCard>
}
