import { useState } from 'react'
import { expImgUrl, postJson, type BackendHealth } from '../../lib/api'
import type { Box, DetectionMetrics, DetectionMode, DetectionResult, FaceMetrics } from '../../types/advancedExperiments'

export const labButton = 'rounded-none border border-[#161615] bg-white px-3 py-2 text-xs font-bold text-[#161615] hover:bg-[#ECE8DD] disabled:cursor-not-allowed disabled:opacity-40 aria-pressed:bg-[#161615] aria-pressed:text-white'
const field = 'w-full rounded-none border border-[#161615]/50 bg-white px-3 py-2 text-sm'
const acceptImages = 'image/jpeg,image/png,image/webp,image/bmp'

async function readImage(file: File) {
  if (file.size > 8 * 1024 * 1024) throw new Error('图片大小上限为 8 MiB')
  return new Promise<string>((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => resolve(String(reader.result))
    reader.onerror = () => reject(new Error('无法读取图片'))
    reader.readAsDataURL(file)
  })
}

function imageError(error: unknown) {
  return error instanceof Error ? error.message : String(error)
}

function BoxImage({ src, width, height, boxes, truth = [] }: { src: string; width: number; height: number; boxes: Array<{ box: Box; title: string }>; truth?: Box[] }) {
  const placement = ([x1, y1, x2, y2]: Box) => ({ left: `${x1 / width * 100}%`, top: `${y1 / height * 100}%`, width: `${(x2 - x1) / width * 100}%`, height: `${(y2 - y1) / height * 100}%` })
  return (
    <div className="relative overflow-hidden border border-[#161615]/25 bg-[#ECE8DD]">
      <img src={src} alt="实验输入及预测框" className="block w-full" />
      {truth.map((box, index) => <div key={`truth-${index}`} className="pointer-events-none absolute border-2 border-dashed border-[#1D4ED8]" style={placement(box)} />)}
      {boxes.map(({ box, title }, index) => (
        <div key={index} className="pointer-events-none absolute border-2 border-[#FF4D00]" style={placement(box)}>
          <span className="absolute start-0 top-0 max-w-[min(25vw,8rem)] -translate-y-full truncate bg-[#161615] px-1 text-[9px] text-white">{title}</span>
        </div>
      ))}
    </div>
  )
}

export function DetectionLab({ data, backend }: { data: DetectionMetrics; backend: BackendHealth }) {
  const [mode, setMode] = useState<DetectionMode>('full')
  const [image, setImage] = useState<string | null>(null)
  const [results, setResults] = useState<Partial<Record<DetectionMode, DetectionResult>>>({})
  const [threshold, setThreshold] = useState(0.25)
  const [nmsIou, setNmsIou] = useState(0.45)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const result = image ? results[mode] : data.results[mode]
  const source = image ?? expImgUrl('ch5', data.image)

  async function run() {
    if (!image || busy) return
    setBusy(true)
    setError('')
    try {
      const body = { image, threshold, nms_iou: nmsIou }
      const full = await postJson<DetectionResult>('/api/ch5/detect', { ...body, mode: 'full' })
      const tiles = await postJson<DetectionResult>('/api/ch5/detect', { ...body, mode: 'tiles' })
      setResults({ full, tiles })
    } catch (err) {
      setError(imageError(err))
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center gap-2">
        {(['full', 'tiles'] as const).map(value => <button className={labButton} key={value} type="button" aria-pressed={mode === value} onClick={() => setMode(value)}>{value === 'full' ? '全图推理' : '切片推理'}</button>)}
        <button className={labButton} type="button" disabled={!image || busy} onClick={() => { setImage(null); setResults({}); setError('') }}>恢复公开样例</button>
      </div>
      {result ? <BoxImage src={source} width={result.width} height={result.height} truth={image ? [] : data.truth} boxes={result.boxes.map(box => ({ box: box.box, title: `${box.label} ${box.score.toFixed(2)}` }))} />
        : <img src={source} alt="待检测上传图像" className="block w-full border border-[#161615]/25" />}
      {result && <p className="text-sm text-[#52514E]" aria-live="polite">{result.model} · {result.boxes.length} 个预测框 · {result.tiles} 张输入 · {image ? result.elapsed_ms : data.results[mode].p50_ms} ms {image ? '（本次）' : '（预热后 p50）'}</p>}
      {!image && <p className="text-xs text-[#52514E]">蓝色虚线表示参考框。样本由同一张 Chelsea 照片按比例放置而成。 <a href="https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.chelsea" className="underline">图像来源与许可</a></p>}
      <fieldset className="grid gap-3 border-t border-[#161615]/20 pt-4 sm:grid-cols-2" disabled={busy || !backend.capabilities?.ch5_detect}>
        <label className="text-sm">上传图片<input type="file" accept={acceptImages} className={`${field} mt-1`} onChange={async event => {
          const file = event.currentTarget.files?.[0]
          event.currentTarget.value = ''
          if (!file) return
          try { setImage(await readImage(file)); setResults({}); setError('') } catch (err) { setError(imageError(err)) }
        }} /></label>
        <label className="text-sm">置信度阈值 <output>{threshold.toFixed(2)}</output><input className="mt-2 block w-full accent-[#1D4ED8]" type="range" min={0.05} max={0.95} step={0.05} value={threshold} onChange={event => { setThreshold(Number(event.target.value)); setResults({}) }} /></label>
        <label className="text-sm">NMS IoU 阈值 <output>{nmsIou.toFixed(2)}</output><input className="mt-2 block w-full accent-[#1D4ED8]" type="range" min={0.1} max={0.9} step={0.05} value={nmsIou} onChange={event => { setNmsIou(Number(event.target.value)); setResults({}) }} /></label>
        <button className={`${labButton} sm:col-span-2 sm:justify-self-start`} type="button" disabled={!image} onClick={run}>{busy ? '正在推理…' : '对上传图像运行两种模式'}</button>
      </fieldset>
      {!backend.capabilities?.ch5_detect && <p className="text-sm text-[#52514E]">接入含 YOLO 权重的本机后端即可上传推理。公开样例可直接切换。</p>}
      {error && <p className="text-sm font-semibold text-[#B42318]" role="alert">{error}</p>}
    </div>
  )
}

type Face = { box: Box; embedding: number[] }
type Faces = { faces: Face[]; width: number; height: number }
type Decision = { face: Face; id: string; score: number; accepted: boolean }

export function FaceLab({ data, backend }: { data: FaceMetrics; backend: BackendHealth }) {
  const [threshold, setThreshold] = useState(data.reference_threshold)
  const [gallery, setGallery] = useState<Array<{ id: string; embedding: number[] }>>([])
  const [name, setName] = useState('')
  const [probe, setProbe] = useState<{ image: string; result: Faces } | null>(null)
  const [claimed, setClaimed] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const canUpload = backend.capabilities?.ch6_embed
  const oneToOneNeedsSingleFace = Boolean(claimed && probe && probe.result.faces.length !== 1)
  const decisions: Decision[] = (oneToOneNeedsSingleFace ? [] : (probe?.result.faces ?? [])).flatMap(face => {
    const scored = gallery.filter(person => !claimed || claimed === person.id).map(person => ({
      id: person.id,
      score: person.embedding.reduce((sum, value, index) => sum + value * face.embedding[index], 0),
    })).sort((a, b) => b.score - a.score)
    return scored[0] ? [{ face, ...scored[0], accepted: scored[0].score >= threshold }] : []
  })

  async function handleImage(file: File | undefined, enrollment: boolean) {
    if (!file || busy) return
    setBusy(true)
    setError('')
    if (!enrollment) setProbe(null)
    try {
      const image = await readImage(file)
      const result = await postJson<Faces>('/api/ch6/embeddings', { image })
      if (enrollment) {
        const id = name.trim()
        if (!id) throw new Error('请输入注册代号')
        if (result.faces.length !== 1) throw new Error('注册图像需要恰好一张人脸')
        setGallery(previous => [...previous.filter(person => person.id !== id), { id, embedding: result.faces[0].embedding }])
        setName('')
      } else {
        if (!result.faces.length) throw new Error('这张图片未检出人脸')
        setProbe({ image, result })
      }
    } catch (err) {
      setError(imageError(err))
    } finally {
      setBusy(false)
    }
  }

  function download() {
    const rows = [['face', 'accepted_id', 'cosine', 'accepted'], ...decisions.map((decision, index) => [index + 1, decision.accepted ? decision.id : '', decision.score.toFixed(4), decision.accepted])]
    const csv = rows.map(row => row.map(value => {
      const cell = String(value)
      return `"${(/^[=+\-@\t\r]/.test(cell) ? `'${cell}` : cell).replaceAll('"', '""')}"`
    }).join(',')).join('\r\n')
    const url = URL.createObjectURL(new Blob(['\uFEFF', csv], { type: 'text/csv;charset=utf-8' }))
    const anchor = document.createElement('a')
    anchor.href = url
    anchor.download = 'cv-atlas-attendance.csv'
    anchor.click()
    window.setTimeout(() => URL.revokeObjectURL(url), 1000)
  }

  return (
    <div className="space-y-4">
      <label className="block text-sm">余弦相似度阈值 <output>{threshold.toFixed(3)}</output><input type="range" className="mt-2 block w-full accent-[#1D4ED8]" min={0} max={1} step={0.001} value={threshold} onChange={event => setThreshold(Number(event.target.value))} /></label>
      <ul className="grid gap-2 sm:grid-cols-2" aria-live="polite">
        {data.samples.map(sample => <li className="border border-[#161615]/30 bg-[#F6F4EE] p-3 text-xs" key={sample.pair.join('/')}><strong>{sample.pair.join(' / ')}</strong><div className="mt-1">{sample.truth === 'same' ? '同一身份' : '不同身份'} · {sample.score.toFixed(3)} · {sample.score >= threshold ? '通过' : '拒绝'}</div></li>)}
      </ul>
      <p className="text-xs text-[#52514E]">两人四组图片对用于查看阈值行为。0.363 取自 OpenCV SFace 示例。 <a className="underline" href="https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface">SFace 来源</a></p>
      <fieldset className="grid gap-3 border-t border-[#161615]/20 pt-4 md:grid-cols-2" disabled={!canUpload || busy}>
        <label className="text-sm">注册代号<input className={`${field} mt-1`} maxLength={40} value={name} onChange={event => setName(event.target.value)} /></label>
        <label className="text-sm">选择单人注册照<input type="file" accept={acceptImages} className={`${field} mt-1`} disabled={!name.trim()} onChange={event => {
          const file = event.currentTarget.files?.[0]; event.currentTarget.value = ''; void handleImage(file, true)
        }} /></label>
        <label className="text-sm">比对方式<select className={`${field} mt-1`} value={claimed} onChange={event => setClaimed(event.target.value)}><option value="">从全部注册人识别</option>{gallery.map(person => <option key={person.id} value={person.id}>核验 {person.id}</option>)}</select></label>
        <label className="text-sm">上传待比对图片<input type="file" accept={acceptImages} className={`${field} mt-1`} disabled={!gallery.length} onChange={event => {
          const file = event.currentTarget.files?.[0]; event.currentTarget.value = ''; void handleImage(file, false)
        }} /></label>
      </fieldset>
      {!canUpload && <p className="text-sm text-[#52514E]">接入含 YuNet 和 SFace 权重的本机后端即可注册和识别。</p>}
      {canUpload && <p className="text-xs text-[#52514E]">请使用获授权的照片。注册代号和描述子保存在当前页面内存。</p>}
      {busy && <p role="status" className="text-sm">正在处理图片…</p>}
      {error && <p role="alert" className="text-sm font-semibold text-[#B42318]">{error}</p>}
      {oneToOneNeedsSingleFace && <p role="alert" className="text-sm font-semibold text-[#B42318]">一对一核验需要上传只含一张人脸的图片。</p>}
      {!!gallery.length && <p className="text-sm">已注册 {gallery.map(person => person.id).join('、')} <button className={labButton} type="button" disabled={busy} onClick={() => { setGallery([]); setProbe(null); setClaimed(''); setError('') }}>清空本次会话</button></p>}
      {probe && <BoxImage src={probe.image} width={probe.result.width} height={probe.result.height} boxes={decisions.map(row => ({ box: row.face.box, title: `${row.accepted ? row.id : '未知'} ${row.score.toFixed(2)}` }))} />}
      {!!decisions.length && <button className={labButton} type="button" onClick={download}>下载本次比对 CSV</button>}
    </div>
  )
}
