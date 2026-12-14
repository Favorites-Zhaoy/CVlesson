import { useEffect, useRef, useState } from 'react'
import { Eraser, Play } from 'lucide-react'
import { expImgUrl, postJson } from '../../lib/api'
import { BlueprintCard } from '../blueprint/BlueprintCard'
import { SplitComparator } from '../blueprint/SplitComparator'
import { HorizontalBarList, MetricTile } from '../experiments/VisualWidgets'
import { LiveStatusBanner, type BackendProps } from './LiveStatusBanner'
import { acceptImages, chipButton, EngineBadge, errorText, ExperimentResource, field, ModeTabs, readImageFile, StatusLine, urlToDataUrl } from './shared'

type Top = { label: string; prob: number }
type MnistResult = { input_28x28: string; lenet5: { pred: number; probs: number[] }; lenet_plus: { pred: number; probs: number[] }; conv1_fmaps: string[]; time_ms: number }
type ClassifyResult = { top5: Top[]; gradcam_image: string; input_32x32: string; time_ms: number }
type Ch3Data = {
  exp_3c: { lenet5: { test_acc_pct: number; params: number }; lenet_plus: { test_acc_pct: number; params: number }; images: { misclassified: string; conv1_fmaps: string } }
  exp_3def: {
    resnet18: { best_top1_pct: number; best_top5_pct: number }
    gradcam_cases: Array<{ kind: string; true_label: string; pred_label: string; top5: Top[]; orig_image: string; cam_image: string }>
    clip_comparison: Array<{ id: string; title: string; image: string; cam_image: string; resnet18_top5: Top[]; clip_results?: Array<{ prompt: string; prob: number }> }>
  }
}

export function Ch3LiveLab(props: BackendProps) {
  const [mode, setMode] = useState<'mnist' | 'cifar' | 'clip'>('mnist')
  return <div className="space-y-6">
    <LiveStatusBanner {...props}
      offline="离线时可浏览上机 3 的实测输出：LeNet Conv1 特征图、误分类样本、CIFAR-100 ResNet18 的 Grad-CAM 与 Top-5 概率，以及 CLIP 对课外图像的实测零样本结果。启动后端后可现场手写、上传图片或输入任意类别词推理。"
      online="已连接本机后端：手写画板调用 LeNet-5 / LeNet-Plus，上传图片调用 CIFAR-100 ResNet18 并实时计算 Grad-CAM，CLIP ViT-B/32 支持任意中英文类别词的零样本分类。" />
    <ModeTabs label="第 3 章实验模式" value={mode} onChange={setMode} modes={[
      { id: 'mnist', label: '手写数字画板', hint: 'LeNet-5 vs LeNet-Plus' },
      { id: 'cifar', label: 'CIFAR-100 ResNet18 + Grad-CAM', hint: '闭集 100 类 · 类激活图' },
      { id: 'clip', label: 'CLIP 开放词汇零样本分类', hint: '任意类别词 · 无需训练' },
    ]} />
    <ExperimentResource<Ch3Data> chapter="ch3">{data => mode === 'mnist' ? <MnistBoard data={data} {...props} />
      : mode === 'cifar' ? <CifarCam data={data} {...props} /> : <ClipZeroShot data={data} {...props} />}</ExperimentResource>
  </div>
}

type ClipScore = { label: string; prompt_used: string; mapped: boolean; prob_pct: number; cosine: number }
type ClipResult = { scores: ClipScore[]; model: string; logit_scale: number; time_ms: number; load_ms: number; weights_source: string }
const CLIP_GROUPS = [
  { id: 'safety', label: '① 安全合规', labels: ['戴安全帽', '未戴安全帽', '反光背心', '施工现场'] },
  { id: 'waste', label: '② 垃圾分类', labels: ['塑料瓶', '果皮厨余', '废纸箱', '废旧电池'] },
  { id: 'campus', label: '③ 校园生活', labels: ['教室上课', '操场运动', '图书馆自习', '校园建筑'] },
] as const
const CLIP_SAMPLES = [
  { id: 'eiffel_tower', label: '埃菲尔铁塔', url: expImgUrl('ch3', '3f_ext_eiffel_tower.png') },
  { id: 'portrait', label: '人物肖像', url: expImgUrl('ch3', '3f_ext_portrait.png') },
  { id: 'bovw_sample1', label: '城市街景', url: expImgUrl('ch3', '3f_ext_bovw_sample1.png') },
  { id: 'bovw_sample2', label: '海景', url: expImgUrl('ch3', '3f_ext_bovw_sample2.png') },
  { id: 'cats', label: '草地上的猫', url: expImgUrl('ch5', 'scene.jpg') },
  { id: 'voc', label: '骑车人（VOC）', url: expImgUrl('ch4', '4fg_s0_orig.png') },
  { id: 'doc', label: '倾斜讲义页', url: expImgUrl('ch2', 'doc_sample_skewed.png') },
]
const splitLabels = (text: string) => [...new Set(text.split(/[,，、;；\n]+/).map(value => value.trim()).filter(Boolean))].slice(0, 20)

function ClipZeroShot({ data, backend }: { data: Ch3Data } & BackendProps) {
  const [sample, setSample] = useState<string>(CLIP_SAMPLES[0].id)
  const [upload, setUpload] = useState<string | null>(null)
  const [text, setText] = useState('埃菲尔铁塔，桥，高楼，森林，a photo of a bicycle')
  const [result, setResult] = useState<ClipResult | null>(null)
  const [busy, setBusy] = useState('')
  const [error, setError] = useState('')
  const ready = backend.status === 'online' && !!backend.capabilities?.ch3_clip
  const cached = !!backend.capabilities?.ch3_clip_cached
  const labels = splitLabels(text)
  const current = CLIP_SAMPLES.find(row => row.id === sample) ?? CLIP_SAMPLES[0]
  const image = upload ?? current.url
  const offline = !upload ? data.exp_3def.clip_comparison.find(row => row.id === sample)?.clip_results : undefined

  async function classify(nextLabels = labels, target = image) {
    if (nextLabels.length < 2) { setError('请至少输入两个不同的类别词（用逗号、顿号或换行分隔）'); return }
    setBusy(cached ? 'CLIP 编码图像与文本…' : 'CLIP 首次加载权重（约 600 MB，可能需要数十秒）…')
    setError('')
    try {
      const encoded = target.startsWith('data:') ? target : await urlToDataUrl(target)
      setResult(await postJson<ClipResult>('/api/ch3/clip_zero_shot', { image: encoded, labels: nextLabels }))
    } catch (err) {
      setError(errorText(err))
    } finally {
      setBusy('')
    }
  }
  function applyGroup(group: readonly string[]) {
    const next = group.join('，')
    setText(next)
    if (ready) void classify([...group])
  }

  return <BlueprintCard figNo="LIVE 03-C" tag="开放词汇 · 零样本" title="CLIP ViT-B/32：图像与任意类别词的余弦相似度 → 温度缩放 Softmax" headerRight={<EngineBadge online={ready} offlineText="离线：课程实测结果" />}>
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
      <div className="space-y-3 lg:col-span-5">
        <div className="font-mono-tech text-[11px] font-bold">1. 选择图像</div>
        <div className="grid grid-cols-4 gap-1.5">
          {CLIP_SAMPLES.map(row => <button key={row.id} type="button" title={row.label} aria-pressed={!upload && sample === row.id}
            onClick={() => { setSample(row.id); setUpload(null); setResult(null) }} className="aspect-square border-2 border-transparent aria-pressed:border-[#FF4D00]">
            <img src={row.url} alt={row.label} className="size-full object-cover" /></button>)}
        </div>
        <label className="block text-xs">上传任意图片（需后端）
          <input type="file" accept={acceptImages} disabled={!ready} className="mt-1 block w-full text-xs disabled:opacity-40" onChange={async event => {
            const file = event.currentTarget.files?.[0]
            event.currentTarget.value = ''
            if (!file) return
            try { const url = await readImageFile(file); setUpload(url); setResult(null); await classify(labels, url) } catch (err) { setError(errorText(err)) }
          }} /></label>
        <div className="font-mono-tech text-[11px] font-bold">2. 类别词（最多 20 个，逗号 / 顿号 / 换行分隔）</div>
        <div className="flex flex-wrap gap-1.5">
          {CLIP_GROUPS.map(group => <button key={group.id} type="button" className={chipButton} aria-pressed={text === group.labels.join('，')} onClick={() => applyGroup(group.labels)}>{group.label}</button>)}
        </div>
        <textarea className={`${field} h-24 resize-y font-mono-tech text-xs`} value={text} maxLength={600} onChange={event => setText(event.target.value)}
          aria-label="自定义类别词" placeholder="例如：猫，狗，汽车，a photo of a red apple" />
        <div className="flex items-center gap-2">
          <button type="button" disabled={!ready || !!busy} onClick={() => classify()} className="inline-flex flex-1 items-center justify-center gap-1.5 border border-[#161615] bg-[#FF4D00] px-3 py-2 text-xs font-bold text-white disabled:opacity-40"><Play className="size-3.5" />{busy ? '推理中…' : `零样本分类（${labels.length} 个类别）`}</button>
        </div>
        <StatusLine busy={busy} error={error} />
        {!ready && <p className="text-xs text-[#52514E]">CLIP 推理需要本机后端（transformers + 用户目录缓存的 clip-vit-base-patch32 权重）。离线时右侧显示上机 3 对课外图像的实测 CLIP 结果。</p>}
      </div>
      <div className="space-y-3 lg:col-span-7">
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
          <img src={image} alt="待分类图像" className="aspect-square w-full border-[1.5px] border-[#161615] bg-[#ECE8DD] object-contain" />
          <div className="border border-[#161615] bg-[#F6F4EE] p-3">
            <div className="mb-2 font-mono-tech text-xs font-bold">{result ? '匹配概率（本次实时，括号内为余弦相似度）' : offline ? '课程实测 CLIP 结果（上机 3）' : '匹配概率'}</div>
            {result ? <HorizontalBarList unit="%" maxVal={100} items={result.scores.map((row, index) => ({ label: row.label, value: row.prob_pct, sub: `cos ${row.cosine.toFixed(3)}`, highlight: index === 0 }))} />
              : offline ? <HorizontalBarList unit="%" maxVal={100} items={offline.slice(0, 6).map((row, index) => ({ label: row.prompt, value: row.prob, highlight: index === 0 }))} />
                : <p className="text-xs text-[#52514E]">{ready ? '选择标签组或输入类别词后点击「零样本分类」。' : '后端在线后显示。'}</p>}
          </div>
        </div>
        {result && <>
          <div className="grid grid-cols-3 gap-2">
            <MetricTile label="推理耗时" value={`${result.time_ms} ms`} sub={result.load_ms > 50 ? `含首次加载 ${(result.load_ms / 1000).toFixed(1)} s` : '模型已常驻内存'} accent="positive" />
            <MetricTile label="温度 exp(t)" value={result.logit_scale} sub="logits = exp(t)·cos" accent="cobalt" />
            <MetricTile label="权重来源" value={result.weights_source} sub={result.model} />
          </div>
          <div className="overflow-x-auto border border-[#161615]/30 bg-white">
            <table className="w-full border-collapse text-left text-[11px]">
              <thead><tr className="bg-[#ECE8DD] font-mono-tech"><th className="px-2 py-1">类别词</th><th className="px-2 py-1">实际送入 CLIP 的英文提示词</th><th className="px-2 py-1 text-right">概率</th></tr></thead>
              <tbody>{result.scores.map(row => <tr key={row.label} className="border-t border-[#161615]/10">
                <td className="px-2 py-1 font-semibold">{row.label}</td>
                <td className={`px-2 py-1 font-mono-tech ${row.mapped ? 'text-[#52514E]' : 'text-[#B42318]'}`}>{row.prompt_used}{!row.mapped && '（未命中中文映射，效果有限，建议改用英文）'}</td>
                <td className="px-2 py-1 text-right font-mono-tech">{row.prob_pct}%</td>
              </tr>)}</tbody>
            </table>
          </div>
        </>}
        <p className="text-xs leading-relaxed text-[#52514E]">CLIP 把图像和文本编码到同一个 512 维空间，类别就是一句话：分类时计算图像与每个提示词的余弦相似度，乘以学习到的温度 exp(t) ≈ 100 后做 Softmax。ViT-B/32 只在英文图文对上训练，所以中文类别先经内置词表映射为英文提示词；概率只在给定的候选词之间归一化，候选词里没有正确答案时，最高概率也可能毫无意义。</p>
      </div>
    </div>
  </BlueprintCard>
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
    setBusy('LeNet-5 与 LeNet-Plus 同步前向…')
    setError('')
    try { setResult(await postJson<MnistResult>('/api/ch3/mnist', { image: canvas.current.toDataURL('image/png'), auto_center: true })) }
    catch (err) { setError(errorText(err)) }
    finally { setBusy('') }
  }
  const { lenet5, lenet_plus, images } = data.exp_3c
  return <BlueprintCard figNo="LIVE 03-A" tag="上机 3 · MNIST" title="手写数字识别：LeNet-5 基线 vs LeNet-Plus 改良" headerRight={<EngineBadge online={ready} offlineText="离线：展示实测样例" />}>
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
            <figcaption className="mt-1.5 text-xs text-[#52514E]">{ready ? '在左侧书写后点击“实时识别”。' : '后端未连接：显示 10000 张测试集中的误分类样本。启动后端即可现场手写测试。'}</figcaption>
          </figure>
        </div>}
      </div>
    </div>
  </BlueprintCard>
}

type Preset = { id: string; title: string; image: string; cam: string; top5: Top[]; note: string }

function CifarCam({ data, backend }: { data: Ch3Data } & BackendProps) {
  const presets: Preset[] = [
    ...data.exp_3def.gradcam_cases.map((row, index) => ({
      id: `cifar-${index}`, title: `CIFAR-100 测试样本 · ${row.true_label}`, image: row.orig_image, cam: row.cam_image, top5: row.top5,
      note: row.kind === 'correct' ? `预测正确：${row.pred_label}` : `误分类：真值 ${row.true_label} → 预测 ${row.pred_label}`,
    })),
    ...data.exp_3def.clip_comparison.map(row => ({ id: row.id, title: row.title, image: row.image, cam: row.cam_image, top5: row.resnet18_top5, note: '课外图像：超出 CIFAR-100 类别时概率分散' })),
  ]
  const [active, setActive] = useState(presets[0].id)
  const [upload, setUpload] = useState<string | null>(null)
  const [result, setResult] = useState<ClassifyResult | null>(null)
  const [busy, setBusy] = useState('')
  const [error, setError] = useState('')
  const ready = backend.status === 'online' && backend.capabilities?.ch3_classify !== false
  const preset = presets.find(row => row.id === active) ?? presets[0]

  async function classify(image: string) {
    setBusy('ResNet18 前向 + Grad-CAM 反向传播…')
    setError('')
    try { setResult(await postJson<ClassifyResult>('/api/ch3/classify', { image })) }
    catch (err) { setError(errorText(err)) }
    finally { setBusy('') }
  }
  const before = upload ?? expImgUrl('ch3', preset.image)
  const after = result?.gradcam_image ?? (upload ? null : expImgUrl('ch3', preset.cam))
  const top5 = result?.top5 ?? (upload ? [] : preset.top5)

  return <BlueprintCard figNo="LIVE 03-B" tag="上机 3 · CIFAR-100" title={`ResNet18 Top-5 分类 + Grad-CAM（Top-1 ${data.exp_3def.resnet18.best_top1_pct}%）`} headerRight={<EngineBadge online={ready} offlineText="离线：预置实测结果" />}>
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
      <div className="space-y-3 lg:col-span-4">
        <div className="font-mono-tech text-[11px] font-bold">预置真实样图（离线可切换）</div>
        <div className="grid grid-cols-4 gap-1.5">
          {presets.map(row => <button key={row.id} type="button" aria-pressed={!upload && active === row.id} title={row.title} onClick={() => { setActive(row.id); setUpload(null); setResult(null) }}
            className="aspect-square border-2 border-transparent aria-pressed:border-[#FF4D00]"><img src={expImgUrl('ch3', row.image)} alt={row.title} className="size-full object-cover" /></button>)}
        </div>
        <label className="block text-xs">上传自定义图片（需后端）
          <input type="file" accept={acceptImages} disabled={!ready} className="mt-1 block w-full text-xs disabled:opacity-40" onChange={async event => {
            const file = event.currentTarget.files?.[0]
            event.currentTarget.value = ''
            if (!file) return
            try { const image = await readImageFile(file); setUpload(image); setResult(null); await classify(image) } catch (err) { setError(errorText(err)) }
          }} /></label>
        <button type="button" className={`${chipButton} w-full py-2`} disabled={!ready || !!busy || !!upload} onClick={async () => classify(await urlToDataUrl(expImgUrl('ch3', preset.image)))}>对当前样图实时重算</button>
        <StatusLine busy={busy} error={error} />
        {result && <MetricTile label="后端耗时" value={`${result.time_ms} ms`} sub="前向 + Grad-CAM" accent="positive" />}
      </div>
      <div className="space-y-3 lg:col-span-8">
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
          {after ? <SplitComparator beforeLabel="输入" afterLabel="Grad-CAM（layer4）" heightClass="h-64"
            beforeContent={<img src={before} alt="输入图像" className="size-full object-contain" />}
            afterContent={<img src={after} alt="Grad-CAM 热力图" className="size-full object-contain" />} />
            : <div className="bp-stage flex h-64 items-center justify-center text-xs text-[#52514E]">{busy || '等待推理结果…'}</div>}
          <div className="border border-[#161615] bg-[#F6F4EE] p-3">
            <div className="mb-2 font-mono-tech text-xs font-bold">Top-5 概率{result ? '（本次实时）' : upload ? '' : '（实测）'}</div>
            {top5.length ? <HorizontalBarList unit="%" maxVal={100} items={top5.map((row, index) => ({ label: row.label, value: row.prob, highlight: index === 0 }))} />
              : <p className="text-xs text-[#52514E]">上传后显示</p>}
          </div>
        </div>
        {!upload && !result && <p className="text-xs text-[#52514E]"><strong className="text-[#161615]">{preset.title}</strong> · {preset.note}</p>}
      </div>
    </div>
  </BlueprintCard>
}
