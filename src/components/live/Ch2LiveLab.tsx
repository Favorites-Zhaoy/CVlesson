import { useEffect, useMemo, useRef, useState } from 'react'
import { expImgUrl, postJson } from '../../lib/api'
import { canny, dataToUrl, gammaRgb, gaussianRgb, grayToData, imageToData, loadImage, medianRgb, sobel, toGray } from '../../lib/imageOps'
import { SplitComparator } from '../blueprint/SplitComparator'
import { BlueprintCard } from '../blueprint/BlueprintCard'
import { MetricTile } from '../experiments/VisualWidgets'
import { LiveStatusBanner, type BackendProps } from './LiveStatusBanner'
import type { Point } from '../../types/advancedExperiments'
import { acceptImages, chipButton, downloadUrl, EngineBadge, errorText, labButton, ModeTabs, readImageFile, StatusLine, urlToDataUrl } from './shared'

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

type MatchResult = { kp1: number; kp2: number; matches: number; inliers: number; inlier_ratio_pct: number; time_ms: number; match_image: string }
type Mode = 'filter' | 'doc' | 'stitch'

export function Ch2LiveLab({ backend, onRecheckBackend }: BackendProps) {
  const [mode, setMode] = useState<Mode>('filter')
  const online = backend.status === 'online'
  const caps = backend.capabilities ?? {}
  return <div className="space-y-6">
    <LiveStatusBanner backend={backend} onRecheckBackend={onRecheckBackend}
      offline="灰度、Gamma、高斯、中值、Sobel 与 Canny 在浏览器 Canvas 中逐像素计算，无需后端。启动后端后另可运行双图 SIFT / ORB 匹配、文档扫描矫正与全景拼接。"
      online="浏览器引擎照常可用；双图特征匹配、文档四角检测 + 透视矫正、SIFT / ORB 单应性全景拼接已解锁（OpenCV）。" />
    <ModeTabs label="第 2 章实验模式" value={mode} onChange={setMode} modes={[
      { id: 'filter', label: '实时滤波与边缘处理', hint: '浏览器离线引擎 + 后端特征匹配' },
      { id: 'doc', label: '智能文档扫描矫正仪', hint: '四角拖拽 · 透视变换 · 去阴影' },
      { id: 'stitch', label: '交互式全景无缝拼接台', hint: 'SIFT / ORB · RANSAC · 多频段融合' },
    ]} />
    {mode === 'filter' && <>
      <FilterPanel />
      <Ch2MatchPanel online={online && caps.ch2_match !== false} />
    </>}
    {mode === 'doc' && <DocScanner online={online && caps.ch2_docscan !== false} />}
    {mode === 'stitch' && <StitchPanel online={online && caps.ch2_stitch !== false} />}
  </div>
}

type DocDetect = { corners: Point[]; auto_detected: boolean; edge_preview: string; width: number; height: number; canny: number[]; time_ms: number }
type DocWarp = {
  warped_image: string; warped_raw: string; width: number; height: number; note: string
  contrast_before: number; contrast_after: number; contrast_gain_pct: number
  illumination_std_before: number; illumination_std_after: number; time_ms: number
}
type Enhance = 'color' | 'adaptive_bw' | 'otsu' | 'gamma'
const ENHANCE: Array<[Enhance, string]> = [['color', '原彩增强'], ['adaptive_bw', '自适应去阴影扫描'], ['otsu', 'Otsu 黑白'], ['gamma', 'Gamma 提亮（对照）']]
const DEFAULT_CORNERS: Point[] = [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]]
const CORNER_NAMES = ['左上', '右上', '右下', '左下']
const DOC_SAMPLE = expImgUrl('ch2', 'doc_sample_skewed.png')

function DocScanner({ online }: { online: boolean }) {
  const [image, setImage] = useState<{ url: string; width: number; height: number } | null>(null)
  const [corners, setCorners] = useState<Point[]>(DEFAULT_CORNERS)
  const [detected, setDetected] = useState<DocDetect | null>(null)
  const [enhance, setEnhance] = useState<Enhance>('adaptive_bw')
  const [result, setResult] = useState<DocWarp | null>(null)
  const [compare, setCompare] = useState<'photo' | 'raw'>('photo')
  const [showEdges, setShowEdges] = useState(false)
  const [dragging, setDragging] = useState<number | null>(null)
  const [revision, setRevision] = useState(0)
  const [busy, setBusy] = useState('')
  const [error, setError] = useState('')
  const svg = useRef<SVGSVGElement>(null)

  async function open(url: string) {
    setError('')
    setResult(null)
    setDetected(null)
    try {
      const picture = await loadImage(url)
      setImage({ url, width: picture.naturalWidth, height: picture.naturalHeight })
      setCorners(DEFAULT_CORNERS)
      if (!online) return
      setBusy('灰度 → 高斯 → Canny → 轮廓逼近最大四边形…')
      const found = await postJson<DocDetect>('/api/ch2/doc_detect', { image: url })
      setDetected(found)
      setCorners(found.corners)
      setRevision(value => value + 1)
    } catch (err) {
      setError(errorText(err))
    } finally {
      setBusy('')
    }
  }
  useEffect(() => { void urlToDataUrl(DOC_SAMPLE).then(open).catch(err => setError(errorText(err))) }, [online]) // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (!online || !image || revision === 0) return
    let alive = true
    setBusy('getPerspectiveTransform + warpPerspective + 增强…')
    postJson<DocWarp>('/api/ch2/doc_warp', { image: image.url, corners, enhance })
      .then(value => { if (alive) { setResult(value); setError('') } })
      .catch(err => { if (alive) setError(errorText(err)) })
      .finally(() => { if (alive) setBusy('') })
    return () => { alive = false }
  }, [revision, enhance]) // eslint-disable-line react-hooks/exhaustive-deps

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
          <button type="button" className={chipButton} disabled={!!busy} onClick={() => void urlToDataUrl(DOC_SAMPLE).then(open)}>预置倾斜讲义页</button>
          <label className={`${chipButton} inline-flex items-center`}>上传文档照片
            <input type="file" accept={acceptImages} className="sr-only" onChange={async event => {
              const file = event.currentTarget.files?.[0]
              event.currentTarget.value = ''
              if (file) { try { await open(await readImageFile(file)) } catch (err) { setError(errorText(err)) } }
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
            onPointerUp={() => { if (dragging !== null) { setDragging(null); setRevision(value => value + 1) } }}
            onPointerCancel={() => setDragging(null)}>
            <polygon points={corners.map(([x, y]) => `${x * width},${y * height}`).join(' ')} fill="rgba(29,78,216,0.12)" stroke="#1D4ED8" strokeWidth={radius * 0.22} strokeLinejoin="round" />
            {corners.map(([x, y], index) => <g key={index} className={online ? 'cursor-grab active:cursor-grabbing' : ''}
              onPointerDown={event => { if (!online) return; svg.current?.setPointerCapture(event.pointerId); setDragging(index) }}>
              <circle cx={x * width} cy={y * height} r={radius * 1.9} fill="transparent" />
              <circle cx={x * width} cy={y * height} r={radius} fill={dragging === index ? '#FF4D00' : '#FFFFFF'} stroke="#161615" strokeWidth={radius * 0.3} />
              <text x={x * width + (x > 0.8 ? -1.4 : 1.4) * radius} y={y * height + (y < 0.1 ? 2.6 : -1.2) * radius} textAnchor={x > 0.8 ? 'end' : 'start'}
                fontSize={radius * 1.5} fontWeight={700} fill="#161615" stroke="#FFFFFF" strokeWidth={radius * 0.25} paintOrder="stroke">{CORNER_NAMES[index]}</text>
            </g>)}
          </svg>}
        </div>
        <p className="text-[11px] leading-relaxed text-[#52514E]">{detected ? (detected.auto_detected ? `已自动检出文档四边形（Canny 阈值 ${detected.canny.join(' / ')}，${detected.time_ms} ms）。` : '未检出规整四边形，已回退为内缩 10% 的默认角点。') : ''}拖动四个控制柄（支持触控）微调顶点，松手后立即重新矫正。</p>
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
  match_image: string; panorama_image: string; homography: number[][]; kp1: number; kp2: number; matches: number; inliers: number
  inlier_ratio_pct: number; overlap_pct: number; seam_gradient_direct: number; seam_gradient_blend: number; seam_reduction_pct: number
  panorama_size: [number, number]; time_ms: number
}
type Blend = 'direct' | 'feather' | 'multiband'
const BLENDS: Array<[Blend, string, string]> = [['direct', '直接覆盖', '2e_stitch_avg.png'], ['feather', '线性羽化', '2e_stitch_feather.png'], ['multiband', '多频段金字塔', '2e_stitch_multiband.png']]

function StitchPanel({ online }: { online: boolean }) {
  const [images, setImages] = useState<[string | null, string | null]>([null, null])
  const [detector, setDetector] = useState<'sift' | 'orb'>('sift')
  const [blend, setBlend] = useState<Blend>('multiband')
  const [ratio, setRatio] = useState(0.75)
  const [result, setResult] = useState<StitchResult | null>(null)
  const [busy, setBusy] = useState('')
  const [error, setError] = useState('')
  const preset = !images[0] && !images[1]

  async function run(next = { detector, blend, ratio }) {
    setBusy('特征提取 → KNN 比值检验 → RANSAC 单应性 → 融合…')
    setError('')
    try {
      const pair = await Promise.all([images[0] ?? urlToDataUrl(expImgUrl('ch2', '2e_in1.png')), images[1] ?? urlToDataUrl(expImgUrl('ch2', '2e_in2.png'))])
      setResult(await postJson<StitchResult>('/api/ch2/stitch', { image1: pair[0], image2: pair[1], ...next }))
    } catch (err) {
      setError(errorText(err))
    } finally {
      setBusy('')
    }
  }
  function update(patch: Partial<{ detector: 'sift' | 'orb'; blend: Blend; ratio: number }>) {
    const next = { detector, blend, ratio, ...patch }
    setDetector(next.detector)
    setBlend(next.blend)
    setRatio(next.ratio)
    if (online && result) void run(next)
  }
  const offlineImage = BLENDS.find(([id]) => id === blend)![2]

  return <BlueprintCard figNo="LIVE 02-D" tag="上机 2 · 图像拼接" title="交互式全景拼接：特征匹配 → RANSAC 单应性 → 三种融合 → 自动裁边" headerRight={<EngineBadge online={online} offlineText="离线：课程实测结果" />}>
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
      <div className="space-y-3 lg:col-span-4">
        <div className="grid grid-cols-2 gap-2">
          {[0, 1].map(index => <figure key={index} className="space-y-1">
            <img src={images[index] ?? expImgUrl('ch2', `2e_in${index + 1}.png`)} alt={`拼接输入 ${index + 1}`} className="aspect-[4/3] w-full border border-[#161615]/40 object-cover" />
            <figcaption className="text-[10px] text-[#52514E]">{index === 0 ? '左图（参考平面）' : '右图（被变换）'}{images[index] ? ' · 自定义' : ' · 2e_in' + (index + 1)}</figcaption>
          </figure>)}
        </div>
        <div className="flex flex-wrap gap-1.5">
          <button type="button" className={chipButton} aria-pressed={preset} onClick={() => { setImages([null, null]); setResult(null) }}>课程拼接原图对</button>
          {[0, 1].map(index => <label key={index} className={`${chipButton} inline-flex items-center ${online ? '' : 'pointer-events-none opacity-40'}`}>上传{index === 0 ? '左' : '右'}图
            <input type="file" accept={acceptImages} disabled={!online} className="sr-only" onChange={async event => {
              const file = event.currentTarget.files?.[0]
              event.currentTarget.value = ''
              if (!file) return
              try {
                const url = await readImageFile(file)
                setImages(previous => index === 0 ? [url, previous[1]] : [previous[0], url])
                setResult(null)
              } catch (err) { setError(errorText(err)) }
            }} /></label>)}
        </div>
        <div className="space-y-2">
          <div className="font-mono-tech text-[11px] font-bold">特征检测器</div>
          <div className="flex gap-1.5">{(['sift', 'orb'] as const).map(value => <button key={value} type="button" className={chipButton} aria-pressed={detector === value} disabled={!online} onClick={() => update({ detector: value })}>{value.toUpperCase()}</button>)}</div>
          <div className="font-mono-tech text-[11px] font-bold">融合方式</div>
          <div className="grid grid-cols-3 gap-1.5">{BLENDS.map(([id, label]) => <button key={id} type="button" className={chipButton} aria-pressed={blend === id} onClick={() => update({ blend: id })}>{label}</button>)}</div>
        </div>
        <label className="block text-xs"><span className="font-mono-tech">Lowe 比值阈值 = {ratio.toFixed(2)}</span>
          <input type="range" className="bp-slider mt-2" min={0.5} max={0.9} step={0.05} value={ratio} disabled={!online} onChange={event => setRatio(Number(event.target.value))}
            onPointerUp={() => { if (online && result) void run() }} onKeyUp={() => { if (online && result) void run() }} /></label>
        <button type="button" className={`${labButton} w-full`} disabled={!online || !!busy} onClick={() => run()}>{busy ? '拼接中…' : '运行全景拼接'}</button>
        <StatusLine busy={busy} error={error} />
        {result && <div className="border border-[#161615] bg-white p-3">
          <div className="mb-1.5 font-mono-tech text-[11px] font-bold">单应性矩阵 H（右图 → 左图坐标）</div>
          <table className="w-full table-fixed border-collapse font-mono-tech text-[11px]"><tbody>
            {result.homography.map((row, r) => <tr key={r}>{row.map((value, c) => <td key={c} className="border border-[#161615]/20 px-1.5 py-1 text-right">{Math.abs(value) < 0.01 && value !== 0 ? value.toExponential(2) : value.toFixed(3)}</td>)}</tr>)}
          </tbody></table>
        </div>}
      </div>
      <div className="space-y-3 lg:col-span-8">
        {result ? <>
          <figure className="space-y-1">
            <img src={result.panorama_image} alt="拼接全景图" className="w-full border-[1.5px] border-[#161615] bg-[#F6F4EE]" />
            <figcaption className="text-xs text-[#52514E]">全景成品（{result.panorama_size[0]}×{result.panorama_size[1]}，已自动裁去黑边）· {BLENDS.find(([id]) => id === blend)![1]}</figcaption>
          </figure>
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
            <MetricTile label="RANSAC 内点" value={`${result.inliers} / ${result.matches}`} sub={`内点率 ${result.inlier_ratio_pct}% · 关键点 ${result.kp1}/${result.kp2}`} accent="positive" />
            <MetricTile label="接缝梯度（直接覆盖）" value={result.seam_gradient_direct} sub="接缝带平均 Sobel 幅值" />
            <MetricTile label="接缝梯度（当前融合）" value={result.seam_gradient_blend} sub={blend === 'direct' ? '与直接覆盖相同' : `下降 ${result.seam_reduction_pct}%`} accent="signal" />
            <MetricTile label="拼接耗时" value={`${result.time_ms} ms`} sub={`重叠区占左图 ${result.overlap_pct}%`} accent="cobalt" />
          </div>
          <figure className="space-y-1">
            <img src={result.match_image} alt="匹配连线" className="w-full border border-[#161615]/40" />
            <figcaption className="text-xs text-[#52514E]">绿线为 RANSAC 内点（最多画 150 条），红线为被剔除的外点。</figcaption>
          </figure>
        </> : <figure className="space-y-1.5">
          <img src={expImgUrl('ch2', offlineImage)} alt="课程拼接实测结果" className="w-full border-[1.5px] border-[#161615]" />
          <figcaption className="text-xs text-[#52514E]">{online ? '点击「运行全景拼接」实时计算；' : '后端未连接：'}当前显示上机 2 的课程实测拼接结果（{blend === 'direct' ? '平均融合' : BLENDS.find(([id]) => id === blend)![1]}）。</figcaption>
        </figure>}
        <p className="text-xs leading-relaxed text-[#52514E]">直接覆盖在接缝处留下亮度台阶；线性羽化按到各自边界的距离加权，过渡区变宽但重影可能更明显；多频段融合在拉普拉斯金字塔的低频层大范围过渡、高频层窄范围过渡，既消除亮度台阶又保持细节清晰。「接缝梯度」在左图边界穿过重叠区的条带上统计，数值越低说明接缝越不可见。</p>
      </div>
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

function Ch2MatchPanel({ online }: { online: boolean }) {
  const [images, setImages] = useState<[string | null, string | null]>([null, null])
  const [method, setMethod] = useState<'sift' | 'orb'>('sift')
  const [ratio, setRatio] = useState(0.75)
  const [result, setResult] = useState<MatchResult | null>(null)
  const [busy, setBusy] = useState('')
  const [error, setError] = useState('')

  async function run() {
    setBusy('OpenCV 正在提取特征并做 RANSAC…')
    setError('')
    try {
      const pair = await Promise.all([images[0] ?? urlToDataUrl(expImgUrl('ch2', '2e_in1.png')), images[1] ?? urlToDataUrl(expImgUrl('ch2', '2e_in2.png'))])
      setResult(await postJson<MatchResult>('/api/ch2/match', { image1: pair[0], image2: pair[1], method, ratio }))
    } catch (err) {
      setError(errorText(err))
    } finally {
      setBusy('')
    }
  }

  return <BlueprintCard figNo="LIVE 02-B" tag="上机 2 · 图像拼接" title="双图 SIFT / ORB 特征匹配 + RANSAC 内点筛选" headerRight={<EngineBadge online={online} offlineText="需本机后端" />}>
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
      <div className="space-y-3 lg:col-span-4">
        <div className="flex gap-1.5">
          {(['sift', 'orb'] as const).map(value => <button key={value} type="button" className={chipButton} aria-pressed={method === value} onClick={() => setMethod(value)}>{value.toUpperCase()}</button>)}
        </div>
        <label className="block text-xs"><span className="font-mono-tech">Lowe 比值阈值 = {ratio.toFixed(2)}</span>
          <input type="range" className="bp-slider mt-2" min={0.5} max={0.9} step={0.05} value={ratio} onChange={event => setRatio(Number(event.target.value))} /></label>
        {[0, 1].map(index => <label key={index} className="block text-xs">图像 {index + 1}（默认课程拼接样例 2e_in{index + 1}.png）
          <input type="file" accept={acceptImages} disabled={!online} className="mt-1 block w-full text-xs disabled:opacity-40" onChange={async event => {
            const file = event.currentTarget.files?.[0]
            event.currentTarget.value = ''
            if (!file) return
            try {
              const url = await readImageFile(file)
              setImages(previous => index === 0 ? [url, previous[1]] : [previous[0], url])
            } catch (err) { setError(errorText(err)) }
          }} /></label>)}
        <button type="button" className={`${labButton} w-full`} disabled={!online || !!busy} onClick={run}>{busy ? '匹配中…' : '运行特征匹配'}</button>
        {result && <div className="grid grid-cols-2 gap-2">
          <MetricTile label="关键点" value={`${result.kp1} / ${result.kp2}`} />
          <MetricTile label="比值检验后匹配" value={result.matches} accent="cobalt" />
          <MetricTile label="RANSAC 内点" value={result.inliers} sub={`内点率 ${result.inlier_ratio_pct}%`} accent="positive" />
          <MetricTile label="后端耗时" value={`${result.time_ms} ms`} />
        </div>}
        <StatusLine busy={busy} error={error} />
      </div>
      <div className="lg:col-span-8">
        {result ? <img src={result.match_image} alt="特征匹配连线" className="w-full border border-[#161615] bg-[#F6F4EE]" />
          : <figure className="space-y-1.5">
            <img src={expImgUrl('ch2', '2e_stitch_matches.png')} alt="课程拼接样例的 SIFT 匹配实测图" className="w-full border border-[#161615]" />
            <figcaption className="text-xs text-[#52514E]">{online ? '点击“运行特征匹配”实时计算；当前显示上机 2 拼接实验的 SIFT 匹配实测结果。' : '后端未连接：当前显示上机 2 拼接实验的 SIFT 匹配实测结果。绿线为 RANSAC 内点，红线为外点。'}</figcaption>
          </figure>}
      </div>
    </div>
  </BlueprintCard>
}
