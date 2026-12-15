import { useEffect, useMemo, useRef, useState, type CSSProperties } from 'react'
import { expImgUrl, fetchExperimentJson, postJson } from '../../lib/api'
import { loadImage } from '../../lib/imageOps'
import { SplitComparator } from '../blueprint/SplitComparator'
import { BlueprintCard } from '../blueprint/BlueprintCard'
import { MetricTile } from '../experiments/VisualWidgets'
import { LiveStatusBanner, type BackendProps } from './LiveStatusBanner'
import type { Point } from '../../types/advancedExperiments'
import { acceptImages, chipButton, downloadUrl, EngineBadge, errorText, labButton, ModeTabs, readImageFile, StatusLine, urlToDataUrl } from './shared'

type Mode = 'doc' | 'stitch'

export function Ch2LiveLab({ backend, onRecheckBackend }: BackendProps) {
  const [mode, setMode] = useState<Mode>('doc')
  const online = backend.status === 'online'
  const caps = backend.capabilities ?? {}

  return <div className="space-y-6">
    <LiveStatusBanner backend={backend} onRecheckBackend={onRecheckBackend}
      offline="全景拼接可离线浏览三组广角预设与多频段融合对比；连接后端后可实时执行文档四角检测矫正，以及 SIFT / ORB / XFeat 全景拼接。"
      online="后端已就绪：可实时运行文档四角检测与透视去阴影，以及 SIFT / ORB / XFeat 特征匹配与全景无缝拼接。" />
    <ModeTabs label="第 2 章实时应用" value={mode} onChange={setMode} modes={[
      { id: 'doc', label: '智能文档扫描矫正', hint: '四角检测 · 透视变换 · 去阴影' },
      { id: 'stitch', label: '交互式全景无缝拼接', hint: 'SIFT / ORB / XFeat · RANSAC · 多频段融合' },
    ]} />
    {mode === 'doc' && <DocScanPanel online={online && caps.ch2_docscan !== false} />}
    {mode === 'stitch' && <StitchPanel online={online && caps.ch2_stitch !== false} xfeatReady={caps.ch2_xfeat === true} />}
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

  return <BlueprintCard figNo="LIVE 02-A" tag="综合应用 · 透视变换" title="智能文档扫描矫正" headerRight={<EngineBadge online={online} offlineText="需本机后端" />}>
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

type StitchDetector = 'sift' | 'orb' | 'xfeat'
type StitchResult = {
  match_image: string; panorama_image: string; panorama_direct: string; fov_gain_pct: number
  homography: number[][]; kp1: number; kp2: number; matches: number; inliers: number
  inlier_ratio_pct: number; overlap_pct: number; seam_gradient_direct: number; seam_gradient_blend: number; seam_reduction_pct: number
  panorama_size: [number, number]; detector?: StitchDetector; time_ms: number
}
type Blend = 'direct' | 'feather' | 'multiband'
type StitchScene = 'boat' | 'exposure' | 'building'
type PresetMetrics = Record<StitchScene, Record<Blend, Omit<StitchResult, 'match_image' | 'panorama_image' | 'panorama_direct'>>>
const DETECTORS: Array<[StitchDetector, string]> = [['sift', 'SIFT'], ['orb', 'ORB'], ['xfeat', 'XFeat (CVPR 2024)']]
const BLENDS: Array<[Blend, string]> = [['direct', '直接覆盖'], ['feather', '线性羽化'], ['multiband', '多频段金字塔']]
const STITCH_SCENES: Array<[StitchScene, string, string]> = [
  ['boat', '海港帆船广角', 'OpenCV boat'],
  ['exposure', '曝光差异广角', 'OpenCV s1/s2'],
  ['building', '建筑透视广角', 'OpenCV a1/a2'],
]
const stitchAsset = (filename: string) => expImgUrl('ch2', `stitch_presets/${filename}`)

function StitchPanel({ online, xfeatReady }: { online: boolean; xfeatReady: boolean }) {
  const [scene, setScene] = useState<StitchScene>('boat')
  const [images, setImages] = useState<[string | null, string | null]>([null, null])
  const [detector, setDetector] = useState<StitchDetector>('sift')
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
    if (detector === 'xfeat' && !xfeatReady) return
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
  }, [online, xfeatReady, params, detector])

  const detectorBlocked = detector === 'xfeat' && !xfeatReady
  const current = online && !detectorBlocked && live?.params === params ? live : null
  const busy = online && !detectorBlocked && !current
  const baseline = usesPreset ? presets?.[scene][blend] : undefined
  const result = current?.result ?? (baseline && {
    ...baseline,
    match_image: stitchAsset(`${scene}_matches.jpg`),
    panorama_image: stitchAsset(`${scene}_${blend}.jpg`),
    panorama_direct: stitchAsset(`${scene}_direct.jpg`),
  })
  const blendLabel = BLENDS.find(([id]) => id === blend)![1]
  const detectorLabel = DETECTORS.find(([id]) => id === (result?.detector ?? detector))?.[1] ?? 'SIFT'

  return <BlueprintCard figNo="LIVE 02-B" tag="上机 2 · 图像拼接" title="交互式全景无缝拼接台" headerRight={<EngineBadge online={online} offlineText="离线全景预设" />}>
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
            {DETECTORS.map(([value, label]) => <button key={value} type="button" className={chipButton}
              aria-pressed={detector === value} disabled={!online || (value === 'xfeat' && !xfeatReady)}
              onClick={() => setDetector(value)}>{label}</button>)}
          </div>
          <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="融合方式">
            <span className="mr-1 font-mono-tech text-[11px] font-bold">融合方式</span>
            {BLENDS.map(([id, label]) => <button key={id} type="button" className={chipButton} aria-pressed={blend === id} onClick={() => setBlend(id)}>{label}</button>)}
          </div>
          {detector === 'xfeat' ? (
            <p className="border border-[#161615]/25 bg-[#F6F4EE] px-3 py-2 text-xs text-[#52514E]">
              XFeat 使用深度局部特征进行互为最近邻匹配，无需调节 Lowe 比值阈值。
            </p>
          ) : (
            <label className="block text-xs"><span className="font-mono-tech">Lowe 比值阈值 = {ratio.toFixed(2)}</span>
              <input type="range" className="bp-slider mt-2" min={0.5} max={0.9} step={0.05} value={ratio} disabled={!online} onChange={event => setRatio(Number(event.target.value))} /></label>
          )}
          <button type="button" className={`${labButton} w-full`} disabled={!online || detectorBlocked || busy} onClick={() => setAttempt(value => value + 1)}>{busy ? '拼接中…' : '运行全景拼接'}</button>
          <StatusLine busy={busy ? (detector === 'xfeat' ? '正在运行 XFeat 匹配、RANSAC 与融合（首次加载模型约需数秒）…' : '正在匹配特征、估计单应性并融合…') : ''} error={uploadError || current?.error || (!result && usesPreset ? presetError : '')} />
        </div>
      </div>
      {result ? <div className="space-y-4">
        <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
          <MetricTile label="视野宽度扩展" value={`${result.fov_gain_pct >= 0 ? '+' : ''}${result.fov_gain_pct.toFixed(1)}%`} sub="相对左图的有效宽度" accent="cobalt" />
          <MetricTile label="RANSAC 内点" value={`${result.inliers} / ${result.matches}`} sub={`内点率 ${result.inlier_ratio_pct}%`} accent="positive" />
          <MetricTile label={result.seam_reduction_pct < 0 ? '接缝梯度上升' : '接缝梯度降低'} value={`${Math.abs(result.seam_reduction_pct)}%`} sub={`Sobel ${result.seam_gradient_direct} → ${result.seam_gradient_blend}`} accent="signal" />
          <MetricTile label="拼接耗时" value={`${result.time_ms} ms`} sub={current?.result ? `${detectorLabel} · 重叠 ${result.overlap_pct}%` : '预设实测 · SIFT'} />
        </div>
        <div style={{ '--panorama-aspect': `${result.panorama_size[0]} / ${result.panorama_size[1]}` } as CSSProperties}>
          <SplitComparator beforeLabel="直接覆盖" afterLabel={blendLabel} initialPercent={82} heightClass="aspect-[var(--panorama-aspect)] min-h-28"
            beforeContent={<img src={result.panorama_direct} alt="直接覆盖的全景图" className="size-full object-contain" draggable={false} />}
            afterContent={<img src={result.panorama_image} alt={`${blendLabel}的全景图`} className="size-full object-contain" draggable={false} />} />
        </div>
        <figure className="space-y-1">
          <img src={result.panorama_image} alt="拼接全景成品" className="w-full border-[1.5px] border-[#161615] bg-[#F6F4EE]" />
          <figcaption className="text-xs text-[#52514E]">完整全景 · {result.panorama_size.join('×')} · {detectorLabel} · {blendLabel}</figcaption>
        </figure>
        <div className="grid gap-4 lg:grid-cols-12">
          <figure className="space-y-1 lg:col-span-8">
            <img src={result.match_image} alt="特征匹配内点与外点连线" className="w-full border border-[#161615]/40" />
            <figcaption className="text-xs text-[#52514E]">绿线为 RANSAC 内点，红线为外点（当前检测器：{detectorLabel}）。</figcaption>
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
