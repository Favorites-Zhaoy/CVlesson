import { useEffect, useRef, useState } from 'react'
import { Eraser, Play } from 'lucide-react'
import { expImgUrl, postJson } from '../../lib/api'
import { BlueprintCard } from '../blueprint/BlueprintCard'
import { loadImage } from '../../lib/imageOps'
import { HorizontalBarList, MetricTile } from '../experiments/VisualWidgets'
import { LiveStatusBanner, type BackendProps } from './LiveStatusBanner'
import { acceptImages, chipButton, EngineBadge, errorText, ExperimentResource, field, labButton, ModeTabs, StatusLine, urlToDataUrl } from './shared'

type Top = { label: string; prob: number }
type MnistResult = { input_28x28: string; lenet5: { pred: number; probs: number[] }; lenet_plus: { pred: number; probs: number[] }; conv1_fmaps: string[]; time_ms: number }
type ClassifyResult = { top5: Top[]; gradcam_image: string; input_32x32: string; time_ms: number }
type Ch3Data = {
  exp_3c: { lenet5: { test_acc_pct: number; params: number }; lenet_plus: { test_acc_pct: number; params: number }; images: { misclassified: string; conv1_fmaps: string } }
  exp_3def: {
    clip_comparison: Array<{ id: string; title: string; image: string; cam_image: string; resnet18_top5: Top[]; clip_results: Array<{ prompt: string; prob: number }> }>
  }
}

export function Ch3LiveLab(props: BackendProps) {
  const [mode, setMode] = useState<'mnist' | 'compare'>('mnist')
  return <div className="space-y-6">
    <LiveStatusBanner {...props}
      offline="离线可浏览 LeNet 的特征图与误分类样本，以及 ResNet18 与 CLIP 对同一张照片的课程实测结果。"
      online="手写画板可同时运行 LeNet-5 与 LeNet-Plus。同图对照可在一张照片上运行 ResNet18 与 CLIP，也可修改候选标签后只重算 CLIP。" />
    <ModeTabs label="第 3 章实验模式" value={mode} onChange={setMode} modes={[
      { id: 'mnist', label: '手写数字画板', hint: 'LeNet-5 vs LeNet-Plus' },
      { id: 'compare', label: '闭集 ResNet18 vs 开放词汇 CLIP', hint: '同图对照 · Top-5、Grad-CAM 与零样本排序' },
    ]} />
    <ExperimentResource<Ch3Data> chapter="ch3">{data => mode === 'mnist' ? <MnistBoard data={data} {...props} />
      : <ClosedOpenComparison data={data} {...props} />}</ExperimentResource>
  </div>
}

function MnistBoard({ data, backend }: { data: Ch3Data } & BackendProps) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const drawing = useRef(false)
  const [result, setResult] = useState<MnistResult | null>(null)
  const [busy, setBusy] = useState('')
  const [error, setError] = useState('')
  const ready = backend.status === 'online' && backend.capabilities?.ch3_mnist !== false

  function clear() {
    const context = canvas.current?.getContext('2d')
    if (!context) return
    context.fillStyle = '#000'
    context.fillRect(0, 0, 224, 224)
    setResult(null)
  }
  useEffect(clear, [])
  function position(event: React.PointerEvent<HTMLCanvasElement>) {
    const rect = event.currentTarget.getBoundingClientRect()
    return [((event.clientX - rect.left) / rect.width) * 224, ((event.clientY - rect.top) / rect.height) * 224] as const
  }
  async function run() {
    if (!canvas.current) return
    setBusy('正在比较 LeNet-5 与 LeNet-Plus 的识别结果…')
    setError('')
    try { setResult(await postJson<MnistResult>('/api/ch3/mnist', { image: canvas.current.toDataURL('image/png'), auto_center: true })) }
    catch (err) { setError(errorText(err)) }
    finally { setBusy('') }
  }
  const { lenet5, lenet_plus, images } = data.exp_3c
  return <BlueprintCard figNo="实践 3.1" tag="上机 3 · MNIST" title="手写数字识别：LeNet-5 基线 vs LeNet-Plus 改良" headerRight={<EngineBadge online={ready} offlineText="离线：展示实测样例" />}>
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
      <div className="space-y-3 lg:col-span-4">
        <div className="font-mono-tech text-[11px] text-[#52514E]">在黑色画布中书写 0–9 单个数字（鼠标或触控）</div>
        <canvas ref={canvas} width={224} height={224} className="mx-auto block size-56 touch-none cursor-crosshair border-2 border-[#161615] bg-black"
          onPointerDown={event => {
            drawing.current = true
            const context = event.currentTarget.getContext('2d')!
            const [x, y] = position(event)
            Object.assign(context, { strokeStyle: '#fff', lineWidth: 18, lineCap: 'round', lineJoin: 'round' })
            context.beginPath()
            context.moveTo(x, y)
          }}
          onPointerMove={event => {
            if (!drawing.current) return
            const context = event.currentTarget.getContext('2d')!
            const [x, y] = position(event)
            context.lineTo(x, y)
            context.stroke()
          }}
          onPointerUp={() => { drawing.current = false }} onPointerLeave={() => { drawing.current = false }} />
        <div className="flex gap-2">
          <button type="button" disabled={!ready || !!busy} onClick={run} className="inline-flex flex-1 items-center justify-center gap-1.5 border border-[#161615] bg-[#FF4D00] px-3 py-2 text-xs font-bold text-white disabled:opacity-40"><Play className="size-3.5" />{busy ? '推理中…' : '实时识别'}</button>
          <button type="button" onClick={clear} className="inline-flex items-center gap-1 border border-[#161615] bg-[#F6F4EE] px-3 py-2 text-xs font-semibold"><Eraser className="size-3.5" />清空</button>
        </div>
        <div className="grid grid-cols-2 gap-2">
          <MetricTile label="LeNet-5 测试准确率" value={`${lenet5.test_acc_pct}%`} sub={`${lenet5.params.toLocaleString()} 参数`} accent="cobalt" />
          <MetricTile label="LeNet-Plus 测试准确率" value={`${lenet_plus.test_acc_pct}%`} sub={`${lenet_plus.params.toLocaleString()} 参数`} accent="signal" />
        </div>
        <StatusLine busy={busy} error={error} />
      </div>
      <div className="space-y-4 lg:col-span-8">
        {result ? <>
          <div className="grid grid-cols-3 gap-3">
            <MetricTile label="LeNet-5 预测" value={result.lenet5.pred} sub={`置信度 ${result.lenet5.probs[result.lenet5.pred]}%`} accent="cobalt" />
            <MetricTile label="LeNet-Plus 预测" value={result.lenet_plus.pred} sub={`置信度 ${result.lenet_plus.probs[result.lenet_plus.pred]}%`} accent="signal" />
            <MetricTile label="端到端耗时" value={`${result.time_ms} ms`} sub="含裁剪居中预处理" />
          </div>
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            {([['LeNet-5', result.lenet5, '#1D4ED8'], ['LeNet-Plus', result.lenet_plus, '#FF4D00']] as const).map(([name, output, color]) =>
              <div key={name} className="border border-[#161615] bg-[#F6F4EE] p-3">
                <div className="mb-2 font-mono-tech text-[11px] font-bold">{name} · 0–9 概率</div>
                <HorizontalBarList unit="%" maxVal={100} items={output.probs.map((p, d) => ({ label: `数字 ${d}`, value: p, color: d === output.pred ? color : '#7C7A74' }))} />
              </div>)}
          </div>
          <div className="border border-[#161615] bg-white p-3">
            <div className="mb-2 font-mono-tech text-[11px] font-bold">28×28 模型输入与 LeNet-5 Conv1 六通道激活</div>
            <div className="grid grid-cols-7 gap-2">
              <img src={result.input_28x28} alt="28×28 输入" className="aspect-square w-full border border-[#161615]" />
              {result.conv1_fmaps.map((src, index) => <img key={index} src={src} alt={`Conv1 通道 ${index + 1}`} className="aspect-square w-full border border-[#161615]/50" />)}
            </div>
          </div>
        </> : <div className="space-y-3">
          <figure className="border border-[#161615] bg-white p-3">
            <img src={expImgUrl('ch3', images.conv1_fmaps)} alt="LeNet-5 Conv1 特征图实测" className="mx-auto max-h-56 w-full object-contain" />
            <figcaption className="mt-1.5 text-xs text-[#52514E]">上机 3 实测：LeNet-5 Conv1 六个 5×5 卷积核对测试样本的响应，分别对横、竖、斜向笔画敏感。</figcaption>
          </figure>
          <figure className="border border-[#161615] bg-white p-3">
            <img src={expImgUrl('ch3', images.misclassified)} alt="LeNet-5 误分类样本" className="mx-auto max-h-48 w-full object-contain" />
            <figcaption className="mt-1.5 text-xs text-[#52514E]">{ready ? '在左侧书写后点击“实时识别”。' : '此处展示独立测试集中的典型误判。连接本地计算服务后，可比较两个模型对同一手写数字的预测。'}</figcaption>
          </figure>
        </div>}
      </div>
    </div>
  </BlueprintCard>
}

type ClipScore = { label: string; prompt_used: string; mapped: boolean; prob_pct: number; cosine: number }
type ClipResult = { scores: ClipScore[]; time_ms: number }
type ComparisonSample = Ch3Data['exp_3def']['clip_comparison'][number]

const SAMPLE_NAMES: Record<string, string> = {
  eiffel_tower: '埃菲尔铁塔',
  portrait: '人物肖像',
  bovw_sample1: '城市实景',
}
const LABEL_GROUPS = [
  { title: '地标 / 人像通用', labels: ['埃菲尔铁塔', 'a portrait photo of a woman wearing a hat', '城市天际线', '桥', 'forest'] },
  { title: '安全合规', labels: ['戴安全帽', '未戴安全帽', '反光背心', '施工现场'] },
  { title: '垃圾分类 / 校园', labels: ['塑料瓶', '果皮厨余', '废纸箱', '废旧电池', '校园建筑', '教室上课'] },
]
const recordedLabels = (sample: ComparisonSample) => sample.clip_results.map(row => row.prompt).join('，')
const splitLabels = (text: string) => [...new Set(text.split(/[,，、;；\n]+/).map(value => value.trim().replace(/\s+/g, ' ')).filter(Boolean))]
const statusLabel = (live: boolean, recorded: boolean) => live ? '本次推理' : recorded ? '课程实测' : '等待推理'

async function encodePhoto(file: File) {
  const url = URL.createObjectURL(file)
  try {
    const image = await loadImage(url)
    const scale = Math.min(1, 1920 / Math.max(image.naturalWidth, image.naturalHeight))
    const canvas = document.createElement('canvas')
    canvas.width = Math.max(1, Math.round(image.naturalWidth * scale))
    canvas.height = Math.max(1, Math.round(image.naturalHeight * scale))
    const context = canvas.getContext('2d', { alpha: false })!
    context.fillStyle = '#fff'
    context.fillRect(0, 0, canvas.width, canvas.height)
    context.drawImage(image, 0, 0, canvas.width, canvas.height)
    return canvas.toDataURL('image/jpeg', 0.92)
  } finally {
    URL.revokeObjectURL(url)
  }
}

function CifarInput({ source, actual }: { source: string; actual?: string }) {
  const canvas = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    if (actual) return
    const context = canvas.current?.getContext('2d')
    if (!context) return
    let current = true
    context.clearRect(0, 0, 32, 32)
    context.imageSmoothingQuality = 'high'
    void loadImage(source).then(image => {
      if (current) context.drawImage(image, 0, 0, 32, 32)
    }).catch(() => { /* Leave the preview blank if the image cannot be decoded. */ })
    return () => { current = false }
  }, [actual, source])

  return actual
    ? <img src={actual} alt="ResNet18 实际 32×32 输入" className="size-full object-contain [image-rendering:pixelated]" />
    : <canvas ref={canvas} width={32} height={32} role="img" aria-label="浏览器生成的 32×32 缩放预览"
        className="size-full object-contain [image-rendering:pixelated]" />
}

function ClosedOpenComparison({ data, backend }: { data: Ch3Data } & BackendProps) {
  const samples = data.exp_3def.clip_comparison.filter(row => Object.hasOwn(SAMPLE_NAMES, row.id))
  const [sample, setSample] = useState(samples[0])
  const [upload, setUpload] = useState<{ image: string; name: string } | null>(null)
  const [text, setText] = useState(() => recordedLabels(samples[0]))
  const [resnet, setResnet] = useState<ClassifyResult | null>(null)
  const [clip, setClip] = useState<ClipResult | null>(null)
  const [busy, setBusy] = useState('')
  const [error, setError] = useState('')
  const resnetReady = backend.status === 'online' && backend.capabilities?.ch3_classify !== false
  const clipReady = backend.status === 'online' && !!backend.capabilities?.ch3_clip
  const recorded = upload ? null : sample
  const source = upload?.image ?? expImgUrl('ch3', sample.image)
  const cam = resnet?.gradcam_image ?? (recorded && expImgUrl('ch3', recorded.cam_image))
  const top5 = resnet?.top5 ?? recorded?.resnet18_top5 ?? []
  const scores = clip?.scores.map(row => ({ label: row.label, probability: row.prob_pct, cosine: row.cosine, prompt: row.prompt_used, mapped: row.mapped }))
    ?? recorded?.clip_results.map(row => ({ label: row.prompt, probability: row.prob, cosine: null, prompt: row.prompt, mapped: true }))
    ?? []

  function selectSample(next: ComparisonSample) {
    setSample(next)
    setUpload(null)
    setText(recordedLabels(next))
    setResnet(null)
    setClip(null)
    setError('')
  }

  function changeLabels(value: string) {
    setText(value)
    setClip(null)
    setError('')
  }

  async function run(clipOnly: boolean) {
    const labels = splitLabels(text)
    if (labels.length < 2 || labels.length > 20 || labels.some(label => Array.from(label).length > 120)) {
      setError('请输入 2–20 个不同的类别词，每项最多 120 字符。')
      return
    }
    setBusy(backend.capabilities?.ch3_clip_cached
      ? (clipOnly ? 'CLIP 正在重新计算图文匹配…' : '两个模型正在处理同一张图像…')
      : 'CLIP 首次加载权重，可能需要数十秒…')
    setError('')
    try {
      const image = upload?.image ?? await urlToDataUrl(source)
      const jobs = [
        ...(clipOnly ? [] : [postJson<ClassifyResult>('/api/ch3/classify', { image }).then(setResnet)
          .catch(err => { throw new Error(`ResNet18 · ${errorText(err)}`) })]),
        postJson<ClipResult>('/api/ch3/clip_zero_shot', { image, labels }).then(setClip)
          .catch(err => { throw new Error(`CLIP · ${errorText(err)}`) }),
      ]
      const outcomes = await Promise.allSettled(jobs)
      setError(outcomes.flatMap(outcome => outcome.status === 'rejected' ? [errorText(outcome.reason)] : []).join(' / '))
    } catch (err) {
      setError(errorText(err))
    } finally {
      setBusy('')
    }
  }

  return <BlueprintCard figNo="实践 3.2" tag="图像分类 · 同图对照" title="闭集 ResNet18 vs 开放词汇 CLIP"
    headerRight={<EngineBadge online={resnetReady && clipReady} offlineText="课程实测可离线浏览" />}>
    <div className="space-y-4">
      <div className="grid gap-4 lg:grid-cols-2">
        <section aria-label="对照图像" className="grid gap-3 border border-[#161615] bg-white p-3 sm:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
          <figure className="min-w-0">
            <img src={source} alt={upload ? '上传的对照图像' : SAMPLE_NAMES[sample.id]} className="bp-stage h-44 w-full object-contain" />
            <figcaption className="mt-1.5 break-all text-xs text-[#52514E]">{upload?.name ?? SAMPLE_NAMES[sample.id]}</figcaption>
          </figure>
          <div className="space-y-3">
            <h3 className="font-mono-tech text-xs font-bold">对照样图</h3>
            <div className="grid grid-cols-3 gap-1.5">
              {samples.map(row => <button key={row.id} type="button" disabled={!!busy} aria-pressed={!upload && sample.id === row.id}
                onClick={() => selectSample(row)} className="overflow-hidden border border-[#161615]/35 text-[11px] aria-pressed:border-[#FF4D00] aria-pressed:bg-[#F6F4EE]">
                <img src={expImgUrl('ch3', row.image)} alt="" className="aspect-square w-full object-cover" />
                <span className="block px-1 py-1 leading-tight">{SAMPLE_NAMES[row.id]}</span>
              </button>)}
            </div>
            <label className="block text-xs font-semibold">上传自定义照片
              <input type="file" accept={acceptImages} disabled={!!busy || !(resnetReady && clipReady)}
                className="mt-1 block w-full text-xs disabled:opacity-50" onChange={async event => {
                  const file = event.currentTarget.files?.[0]
                  event.currentTarget.value = ''
                  if (!file) return
                  setBusy('正在读取照片…')
                  setError('')
                  try {
                    const image = await encodePhoto(file)
                    setUpload({ image, name: file.name })
                    setResnet(null)
                    setClip(null)
                  } catch (err) { setError(errorText(err)) }
                  finally { setBusy('') }
                }} />
            </label>
          </div>
        </section>
        <section aria-label="CLIP 候选标签" className="space-y-3 border border-[#161615] bg-white p-3">
          <label htmlFor="ch3-clip-labels" className="block font-mono-tech text-xs font-bold">CLIP 候选标签</label>
          <div className="flex flex-wrap gap-1.5">
            {LABEL_GROUPS.map(group => <button key={group.title} type="button" className={chipButton} disabled={!!busy || !clipReady}
              aria-pressed={text === group.labels.join('，')} onClick={() => changeLabels(group.labels.join('，'))}>{group.title}</button>)}
          </div>
          <textarea id="ch3-clip-labels" className={`${field} h-20 resize-y`} value={text} disabled={!!busy || !clipReady}
            onChange={event => changeLabels(event.target.value)} aria-describedby="ch3-label-help" />
          <p id="ch3-label-help" className="text-xs text-[#52514E]">{clipReady
            ? '输入 2–20 个中英文类别词，用逗号、顿号或换行分隔。'
            : '右栏展示实测候选词及其排名。连接本地计算服务后，可修改候选词并重新计算相似度。'}</p>
        </section>
      </div>

      <div className="flex flex-wrap gap-2">
        <button type="button" disabled={!!busy || !(resnetReady && clipReady)} onClick={() => void run(false)}
          className="inline-flex items-center gap-1.5 border border-[#161615] bg-[#FF4D00] px-3 py-2 text-xs font-bold text-white disabled:opacity-40">
          <Play className="size-3.5" /> 同时运行两个模型
        </button>
        <button type="button" className={labButton} disabled={!!busy || !clipReady} onClick={() => void run(true)}>仅重算 CLIP</button>
      </div>
      <StatusLine busy={busy} error={error} />

      <div className="grid items-stretch gap-4 md:grid-cols-2">
        <section aria-label="闭集 ResNet18 结果" className="flex min-w-0 flex-col gap-3 border border-t-4 border-[#161615] border-t-[#1D4ED8] bg-white p-3">
          <header>
            <h3 className="text-sm font-bold">闭集分类 · CIFAR-100 ResNet18 + Grad-CAM</h3>
            <p className="mt-1 font-mono-tech text-[11px] text-[#52514E]">{statusLabel(!!resnet, !!recorded)}{resnet && ` · ${resnet.time_ms} ms`}</p>
          </header>
          <div className="grid grid-cols-2 gap-2">
            <figure className="min-w-0">
              <div className="bp-stage h-32"><CifarInput source={source} actual={resnet?.input_32x32} /></div>
              <figcaption className="mt-1 text-[11px] text-[#52514E]">{resnet ? '32×32 模型输入' : '32×32 缩放预览'}</figcaption>
            </figure>
            <figure className="min-w-0">
              <div className="bp-stage flex h-32 items-center justify-center text-xs text-[#52514E]">
                {cam ? <img src={cam} alt="Grad-CAM 热力图" className="size-full object-contain" /> : '运行后显示'}
              </div>
              <figcaption className="mt-1 text-[11px] text-[#52514E]">末层卷积 Grad-CAM 激活图</figcaption>
            </figure>
          </div>
          <div className="space-y-2">
            <h4 className="font-mono-tech text-xs font-bold">Top-5 概率</h4>
            {top5.length ? <HorizontalBarList maxVal={100} items={top5.map((row, index) => ({ label: row.label, value: row.prob, highlight: index === 0 }))} />
              : <p className="text-xs text-[#52514E]">运行后显示闭集分类结果。</p>}
          </div>
          <p className="mt-auto border-t border-[#161615]/20 pt-2 text-xs leading-relaxed text-[#52514E]">固定 100 类闭集，输入为 32×32。域外类别或高清实拍中的细节丢失都可能导致语义偏移。</p>
        </section>
        <section aria-label="开放词汇 CLIP 结果" className="flex min-w-0 flex-col gap-3 border border-t-4 border-[#161615] border-t-[#FF4D00] bg-white p-3">
          <header>
            <h3 className="text-sm font-bold">开放词汇零样本 · CLIP ViT-B/32</h3>
            <p className="mt-1 font-mono-tech text-[11px] text-[#52514E]">{statusLabel(!!clip, !!recorded)}{clip && ` · ${clip.time_ms} ms`}</p>
          </header>
          {scores.length ? <div className="max-h-[28rem] overflow-auto border border-[#161615]/25">
            <table className="w-full table-fixed border-collapse text-left text-xs">
              <thead className="sticky top-0 bg-[#ECE8DD] font-mono-tech">
                <tr><th scope="col" className="p-2">候选词</th>
                  {clip && <th scope="col" className="w-20 p-2 text-right">余弦相似度</th>}
                  <th scope="col" className="w-24 p-2 text-right">Softmax</th>
                </tr>
              </thead>
              <tbody>{scores.map((row, index) => <tr key={row.label} className={`border-t border-[#161615]/15 ${index === 0 ? 'bg-[#FF4D00]/8 font-bold' : ''}`}>
                <th scope="row" className="break-words p-2 text-left" title={row.prompt}>
                  {row.label}
                  {!row.mapped && <span className="block text-[10px] font-normal text-[#52514E]">按原词直接编码</span>}
                </th>
                {row.cosine !== null && <td className="p-2 text-right font-mono-tech tabular-nums">{row.cosine.toFixed(4)}</td>}
                <td className="p-2 text-right font-mono-tech tabular-nums">
                  {row.probability}%
                  <div className="mt-1 h-1 bg-[#ECE8DD]" aria-hidden="true">
                    <div className={`h-full ${index === 0 ? 'bg-[#FF4D00]' : 'bg-[#1D4ED8]'}`} style={{ width: `${row.probability}%` }} />
                  </div>
                </td>
              </tr>)}</tbody>
            </table>
          </div> : <p className="text-xs text-[#52514E]">运行后显示候选标签的相似度与概率。</p>}
          {!clip && recorded && <p className="text-xs text-[#52514E]">课程记录包含候选词与概率。实时推理会同时显示余弦相似度。</p>}
          <p className="mt-auto border-t border-[#161615]/20 pt-2 text-xs leading-relaxed text-[#52514E]">直接添加新类别词即可匹配，无需重新训练。Softmax 概率随候选词改变，未映射的中文词可尝试用英文复算。</p>
        </section>
      </div>
    </div>
  </BlueprintCard>
}
