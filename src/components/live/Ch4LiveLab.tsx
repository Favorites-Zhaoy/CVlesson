import { useEffect, useMemo, useState } from 'react'
import { expImgUrl, postJson } from '../../lib/api'
import { adaptiveThreshold, canny, countRegions, dataToUrl, grayToData, imageToData, kmeansRgbXY, loadImage, otsu, overlayMask, toGray } from '../../lib/imageOps'
import { BlueprintCard } from '../blueprint/BlueprintCard'
import { SplitComparator } from '../blueprint/SplitComparator'
import { MetricTile } from '../experiments/VisualWidgets'
import { LiveStatusBanner, type BackendProps } from './LiveStatusBanner'
import { MobileSamLab } from './MobileSamLab'
import { acceptImages, chipButton, EngineBadge, errorText, labButton, ModeTabs, readImageFile, StatusLine, urlToDataUrl } from './shared'

const SAMPLES = [
  { id: 'rice', label: 'Rice（光照不均）', url: expImgUrl('ch4', '4a_rice_orig.png') },
  { id: 'lena', label: 'Lena', url: expImgUrl('ch4', '4c_slic_orig.png') },
  { id: 'voc', label: 'VOC 样图（骑行）', url: expImgUrl('ch4', '4fg_s0_orig.png') },
  { id: 'voc2', label: 'VOC 样图（火车）', url: expImgUrl('ch4', '4fg_s2_orig.png') },
]
const METHODS = [
  { id: 'otsu', label: 'Otsu 自动阈值' },
  { id: 'adaptive', label: '局部自适应阈值' },
  { id: 'canny', label: 'Canny 边缘' },
  { id: 'kmeans', label: 'K-Means（RGB+XY）' },
] as const
type Method = (typeof METHODS)[number]['id']
type Mode = 'classic' | 'mobilesam' | 'deeplab'
type Source = { id: string; url: string }
type SegResult = { result_image: string; time_ms: number; info: { detected_classes?: string[] } }

function Histogram({ histogram, threshold }: { histogram: number[]; threshold: number }) {
  const max = Math.max(...histogram, 1)
  return <svg viewBox="0 0 256 70" className="block h-16 w-full border border-[#161615]/40 bg-white" role="img" aria-label={`灰度直方图，Otsu 阈值 ${threshold}`}>
    {histogram.map((value, index) => <rect key={index} x={index} y={70 - (value / max) * 64} width={1} height={(value / max) * 64} fill={index > threshold ? '#FF4D00' : '#1D4ED8'} />)}
    <line x1={threshold} x2={threshold} y1={0} y2={70} stroke="#161615" strokeWidth={1.5} strokeDasharray="3 2" />
  </svg>
}

export function Ch4LiveLab({ backend, onRecheckBackend }: BackendProps) {
  const [mode, setMode] = useState<Mode>('classic')
  const [source, setSource] = useState<Source>(SAMPLES[0])
  const online = backend.status === 'online'
  return <div className="space-y-6">
    <LiveStatusBanner backend={backend} onRecheckBackend={onRecheckBackend}
      offline="经典分割在浏览器中运行。MobileSAM 和 DeepLabv3 可先查看静态实测，再连接本机后端进行交互。"
      online="本机后端已连接。MobileSAM 支持点与框提示，DeepLabv3 支持 VOC 21 类自动分割。" />
    <ModeTabs label="图像分割实验模式" value={mode} onChange={setMode} modes={[
      { id: 'classic', label: '经典分割', hint: '浏览器离线即跑' },
      { id: 'mobilesam', label: 'MobileSAM 交互分割', hint: '点击 / 拉框 · 图像特征缓存' },
      { id: 'deeplab', label: 'DeepLabv3 语义分割', hint: 'VOC 21 类' },
    ]} />
    {mode === 'classic' && <ClassicPanel source={source} setSource={setSource} />}
    {mode === 'mobilesam' && <MobileSamLab available={online && backend.capabilities?.ch4_mobilesam === true} />}
    {mode === 'deeplab' && <DeepLabPanel source={source} setSource={setSource} online={online} cached={backend.capabilities?.ch4_deeplab !== false} />}
  </div>
}

function SourcePicker({ source, setSource, onError }: { source: Source; setSource: (source: Source) => void; onError: (error: string) => void }) {
  return <div className="space-y-2">
    <div className="font-mono-tech text-[11px] font-bold">输入图像</div>
    <div className="flex flex-wrap gap-1.5">
      {SAMPLES.map(sample => <button key={sample.id} type="button" className={chipButton} aria-pressed={source.id === sample.id} onClick={() => setSource(sample)}>{sample.label}</button>)}
    </div>
    <label className="block text-xs">上传自定义图片
      <input type="file" accept={acceptImages} className="mt-1 block w-full text-xs" onChange={async event => {
        const file = event.currentTarget.files?.[0]
        event.currentTarget.value = ''
        if (file) try { setSource({ id: 'upload', url: await readImageFile(file) }) } catch (cause) { onError(errorText(cause)) }
      }} />
    </label>
  </div>
}

function ClassicPanel({ source, setSource }: { source: Source; setSource: (source: Source) => void }) {
  const [image, setImage] = useState<ImageData | null>(null)
  const [method, setMethod] = useState<Method>('otsu')
  const [block, setBlock] = useState(31)
  const [offset, setOffset] = useState(5)
  const [high, setHigh] = useState(90)
  const [k, setK] = useState(4)
  const [spatial, setSpatial] = useState(120)
  const [overlay, setOverlay] = useState(false)
  const [error, setError] = useState('')

  useEffect(() => {
    let alive = true
    setError('')
    loadImage(source.url).then(img => { if (alive) setImage(imageToData(img, 420)) }).catch(err => { if (alive) setError(errorText(err)) })
    return () => { alive = false }
  }, [source.url])

  const result = useMemo(() => {
    if (!image) return null
    const { width, height } = image
    const started = performance.now()
    const gray = toGray(image)
    let output: ImageData
    const stats: Array<[string, string, string?]> = []
    let histogram: { values: number[]; threshold: number } | null = null
    if (method === 'otsu') {
      const value = otsu(gray)
      output = overlay ? overlayMask(image, value.mask) : grayToData(value.mask, width, height)
      stats.push(['Otsu 阈值 T*', String(value.threshold), '最大化类间方差'], ['前景占比', `${(100 * value.foregroundRatio).toFixed(1)}%`])
      histogram = { values: value.histogram, threshold: value.threshold }
    } else if (method === 'adaptive') {
      const mask = adaptiveThreshold(gray, width, height, block, offset)
      let on = 0
      for (const v of mask) if (v) on++
      output = overlay ? overlayMask(image, mask) : grayToData(mask, width, height)
      stats.push(['邻域块大小', `${block}×${block}`, `T = 均值 − ${offset}`], ['前景占比', `${(100 * on / mask.length).toFixed(1)}%`])
    } else if (method === 'canny') {
      const edges = canny(gray, width, height, high / 2, high, 1.0)
      let on = 0
      for (const v of edges) if (v) on++
      output = overlay ? overlayMask(image, edges, [16, 185, 129]) : grayToData(edges, width, height)
      stats.push(['双阈值', `(${high / 2}, ${high})`, 'σ = 1.0'], ['边缘像素', `${(100 * on / edges.length).toFixed(2)}%`])
    } else {
      const value = kmeansRgbXY(image, k, spatial)
      output = value.out
      stats.push(['聚类数 K', String(k), `坐标权重 ${spatial}`], ['连通区域（≥20 px）', String(countRegions(value.labels, width)), `${value.iterations} 轮收敛`])
    }
    return { url: dataToUrl(output), original: dataToUrl(image), ms: performance.now() - started, stats, histogram, size: `${width}×${height}` }
  }, [image, method, block, offset, high, k, spatial, overlay])

  return <BlueprintCard figNo="LIVE 04-A" tag="上机 4 · 传统分割" title="阈值、边缘与聚类分割（浏览器即时计算 + 滑动对比）" headerRight={<EngineBadge online={false} />}>
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="space-y-4 lg:col-span-4">
          <SourcePicker source={source} setSource={setSource} onError={setError} />
          <div className="space-y-2">
            <div className="font-mono-tech text-[11px] font-bold">分割方法</div>
            <div className="grid grid-cols-2 gap-1.5">
              {METHODS.map(item => <button key={item.id} type="button" className={chipButton} aria-pressed={method === item.id} onClick={() => setMethod(item.id)}>{item.label}</button>)}
            </div>
          </div>
          <div className="space-y-3 border border-[#161615]/25 bg-[#F6F4EE] p-3 text-xs">
            {method === 'otsu' && <p className="text-[#52514E]">Otsu 无需手调参数：遍历 0–255，选使前景/背景类间方差最大的阈值。</p>}
            {method === 'adaptive' && <>
              <label className="block"><span className="font-mono-tech">邻域块大小 = {block}×{block}</span>
                <input type="range" className="bp-slider mt-2" min={11} max={61} step={2} value={block} onChange={event => setBlock(Number(event.target.value))} /></label>
              <label className="block"><span className="font-mono-tech">偏移常数 C = {offset}</span>
                <input type="range" className="bp-slider bp-slider-cobalt mt-2" min={0} max={15} value={offset} onChange={event => setOffset(Number(event.target.value))} /></label>
            </>}
            {method === 'canny' && <label className="block"><span className="font-mono-tech">高阈值 = {high}（低阈值 {high / 2}）</span>
              <input type="range" className="bp-slider mt-2" min={40} max={220} step={10} value={high} onChange={event => setHigh(Number(event.target.value))} /></label>}
            {method === 'kmeans' && <>
              <label className="block"><span className="font-mono-tech">聚类数 K = {k}</span>
                <input type="range" className="bp-slider mt-2" min={2} max={10} value={k} onChange={event => setK(Number(event.target.value))} /></label>
              <label className="block"><span className="font-mono-tech">坐标 (x, y) 权重 = {spatial}（0 即纯 RGB）</span>
                <input type="range" className="bp-slider bp-slider-cobalt mt-2" min={0} max={240} step={20} value={spatial} onChange={event => setSpatial(Number(event.target.value))} /></label>
            </>}
            {method !== 'kmeans' && <label className="flex items-center gap-2"><input type="checkbox" checked={overlay} onChange={event => setOverlay(event.target.checked)} />叠加到原图显示</label>}
          </div>
          {result && <div className="grid grid-cols-2 gap-2">
            <MetricTile label="浏览器耗时" value={`${result.ms.toFixed(1)} ms`} sub={result.size} accent="positive" />
            {result.stats.map(([label, value, sub]) => <MetricTile key={label} label={label} value={value} sub={sub} accent="cobalt" />)}
          </div>}
          {result?.histogram && <div className="space-y-1"><div className="font-mono-tech text-[10px] text-[#52514E]">灰度直方图（蓝 ≤ T* &lt; 橙）</div><Histogram histogram={result.histogram.values} threshold={result.histogram.threshold} /></div>}
        </div>
        <div className="space-y-3 lg:col-span-8">
          {result ? <SplitComparator beforeLabel="输入原图" afterLabel={METHODS.find(item => item.id === method)!.label} heightClass="h-[26rem]"
            beforeContent={<img src={result.original} alt="输入原图" className="size-full object-contain" />}
            afterContent={<img src={result.url} alt="分割结果" className="size-full object-contain" />} />
            : <div className="bp-stage flex h-[26rem] items-center justify-center text-xs text-[#52514E]">正在载入样图…</div>}
          <StatusLine error={error} />
          <p className="text-xs leading-relaxed text-[#52514E]">对照上机 4：Rice 图下半部偏暗，全局 Otsu 会漏掉暗区米粒，局部自适应阈值能补回；K-Means 把坐标权重调到 0 时碎片明显增多，加入 (x, y) 后区域更连贯，对应基础原理中的“仅 RGB vs RGB+XY”对照。</p>
        </div>
      </div>
    </BlueprintCard>
}

function DeepLabPanel({ source, setSource, online, cached }: { source: Source; setSource: (source: Source) => void; online: boolean; cached: boolean }) {
  const [result, setResult] = useState<SegResult | null>(null)
  const [busy, setBusy] = useState('')
  const [error, setError] = useState('')
  useEffect(() => { setResult(null) }, [source])
  async function run() {
    setBusy(cached ? 'DeepLabv3 推理中（CPU 约 1–3 秒）…' : '首次调用：正在下载并加载 DeepLabv3 权重（约 160 MB），请稍候…')
    setError('')
    try {
      const image = source.url.startsWith('data:') ? source.url : await urlToDataUrl(source.url)
      setResult(await postJson<SegResult>('/api/ch4/segment', { image, method: 'deeplabv3' }))
    } catch (err) {
      setError(errorText(err))
    } finally {
      setBusy('')
    }
  }
  return <BlueprintCard figNo="LIVE 04-C" tag="上机 4 拓展 · 语义分割" title="DeepLabv3-ResNet50（ASPP，PASCAL VOC 21 类）" headerRight={<EngineBadge online={online} offlineText="需本机后端" />}>
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
      <div className="space-y-3 lg:col-span-4">
        <SourcePicker source={source} setSource={setSource} onError={setError} />
        <p className="text-xs leading-relaxed text-[#52514E]">DeepLabv3 用空洞卷积保持特征分辨率，ASPP 并行聚合多尺度上下文。</p>
        <button type="button" className={`${labButton} w-full`} disabled={!online || !!busy} onClick={run}>{busy ? '推理中…' : '对当前图像运行 DeepLabv3'}</button>
        {result && <>
          <MetricTile label="后端推理耗时" value={`${result.time_ms} ms`} accent="signal" />
          <div className="flex flex-wrap gap-1.5">{(result.info.detected_classes ?? []).map(name => <span key={name} className="border border-[#161615] bg-[#FF4D00] px-2 py-0.5 font-mono-tech text-[11px] font-bold text-white">{name}</span>)}</div>
        </>}
        <StatusLine busy={busy} error={error} />
        {!online && <p className="text-xs text-[#52514E]">后端未连接：右侧为上机 4 在 VOC 验证样例上的 DeepLabv3 实测输出。</p>}
      </div>
      <div className="lg:col-span-8">
        {result ? <SplitComparator beforeLabel="输入" afterLabel="DeepLabv3 类别着色" heightClass="h-80"
          beforeContent={<img src={source.url} alt="输入图像" className="size-full object-contain" />}
          afterContent={<img src={result.result_image} alt="DeepLabv3 分割结果" className="size-full object-contain" />} />
          : <SplitComparator beforeLabel="VOC 样图" afterLabel="DeepLabv3 实测掩码" heightClass="h-80"
            beforeContent={<img src={expImgUrl('ch4', '4fg_s0_orig.png')} alt="VOC 样图" className="size-full object-contain" />}
            afterContent={<img src={expImgUrl('ch4', '4fg_s0_deeplab.png')} alt="DeepLabv3 实测掩码" className="size-full object-contain" />} />}
      </div>
    </div>
  </BlueprintCard>
}
