import { useEffect, useMemo, useRef, useState } from 'react'
import { expImgUrl, postJson } from '../../lib/api'
import type { Box, FaceMetrics, GalleryFace, Point } from '../../types/advancedExperiments'
import { BlueprintCard } from '../blueprint/BlueprintCard'
import { MetricTile } from '../experiments/VisualWidgets'
import { ClassAttendance } from './ClassAttendance'
import { LiveStatusBanner, type BackendProps } from './LiveStatusBanner'
import { acceptImages, chipButton, downloadCsv, EngineBadge, errorText, ExperimentResource, field, labButton, ModeTabs, readImageFile, StatusLine, urlToDataUrl } from './shared'

const LANDMARK_COLORS = ['#E11D48', '#1D4ED8', '#10B981', '#D946EF', '#F59E0B']
const LANDMARK_NAMES = ['右眼', '左眼', '鼻尖', '右嘴角', '左嘴角']
type ApiFace = { box: Box; embedding: number[]; confidence: number; landmarks: Point[]; aligned_crop?: string }
type Faces = { faces: ApiFace[]; width: number; height: number }
type Person = { id: string; embedding: number[]; thumb?: string; preset?: boolean }
type Mode = 'class' | 'offline' | 'session'

const dot = (a: number[], b: number[]) => a.reduce((sum, value, index) => sum + value * b[index], 0)

export function Ch6LiveLab(props: BackendProps) {
  const classReady = props.backend.status === 'online' && !!props.backend.capabilities?.ch6_class
  const [mode, setMode] = useState<Mode>(classReady ? 'class' : 'offline')
  const switched = useRef(classReady)
  // The health check usually resolves after mount: open the class tab once when the local roster turns out to be ready.
  useEffect(() => {
    if (classReady && !switched.current) { switched.current = true; setMode('class') }
  }, [classReady])
  return <div className="space-y-6">
    <LiveStatusBanner {...props}
      offline="离线模式：5 张真实人脸（LFW Anthony Hopkins 两张 + PASCAL VOC 合照 3 人）的 SFace 特征已预先计算，拖动阈值即可查看 1:1 判决、FAR / FRR 与开集拒识。班级出勤库仅存本机，连接本地后端后载入。"
      online="后端在线：班级出勤系统可用德智体美劳活动合照或摄像头抓拍做整班点名；临时注册库支持 1:N 识别与 1:1 核验，结果图同时绘制人脸框与 5 个面部关键点，并可导出考勤 CSV。" />
    <ModeTabs label="人脸识别实验模式" value={mode} onChange={setMode} modes={[
      { id: 'class', label: '班级出勤系统（本地实测）', hint: classReady ? '合照聚类建库 · 一键点名 · 名册管理' : '仅本机后端可载入' },
      { id: 'offline', label: '离线阈值与 5×5 距离矩阵', hint: '预计算 SFace 特征 · 无需后端' },
      { id: 'session', label: '自定义临时注册库', hint: '1:1 核验 & 1:N 识别' },
    ]} />
    {mode === 'class' ? <ClassAttendance {...props} />
      : <ExperimentResource<FaceMetrics> chapter="ch6">{data => data.visuals
        ? mode === 'offline' ? <OfflineVerification data={data} /> : <OnlineRecognition data={data} {...props} />
        : <p className="text-sm">缺少 visuals 资产，请先运行 experiments/ch5_8/build_visual_assets.py。</p>}</ExperimentResource>}
  </div>
}

function CosineMatrix({ faces, cosine, threshold }: { faces: GalleryFace[]; cosine: number[][]; threshold: number }) {
  return <div className="overflow-x-auto">
    <table className="border-collapse text-center font-mono-tech text-[11px]">
      <thead><tr><th />{faces.map(face => <th key={face.file} className="p-1"><Thumb file={face.file} label={face.label} /></th>)}</tr></thead>
      <tbody>{faces.map((row, i) => <tr key={row.file}>
        <th className="p-1"><Thumb file={row.file} label={row.label} /></th>
        {faces.map((column, j) => {
          const value = cosine[i][j]
          const accepted = i !== j && value >= threshold
          const same = row.identity === column.identity
          return <td key={column.file} title={`${row.label} · ${column.label}`} className={`size-14 border border-[#161615]/15 ${i === j ? 'bg-[#ECE8DD] text-[#7C7A74]'
            : accepted === same ? accepted ? 'bg-[#DCFCE7] font-bold text-[#047857]' : 'bg-white text-[#52514E]' : 'bg-[#FFE4E6] font-bold text-[#B42318]'}`}>{value.toFixed(2)}</td>
        })}
      </tr>)}</tbody>
    </table>
    <p className="mt-1.5 text-[11px] text-[#52514E]">绿 = 同一身份且 ≥ T（正确接受），红 = 判决错误（误接受或误拒），白 = 不同身份且 &lt; T（正确拒绝）。</p>
  </div>
}

function Thumb({ file, label }: { file: string; label: string }) {
  return <img src={expImgUrl('ch6', file)} alt={label} title={label} className="size-14 border border-[#161615]/40 object-cover" />
}

function OfflineVerification({ data }: { data: FaceMetrics }) {
  const gallery = data.visuals!.face_gallery
  const faces = gallery.faces
  const [threshold, setThreshold] = useState(data.reference_threshold)
  const pairs = useMemo(() => {
    const rows: Array<{ a: string; b: string; la: string; lb: string; score: number; same: boolean }> = []
    for (let i = 0; i < faces.length; i++) for (let j = i + 1; j < faces.length; j++)
      rows.push({ a: faces[i].file, b: faces[j].file, la: faces[i].label, lb: faces[j].label, score: gallery.cosine[i][j], same: faces[i].identity === faces[j].identity })
    const mirror = data.visuals!.demo_pairs.pairs.find(pair => pair.a === '6e_face_mirror.jpg')
    if (mirror) rows.push({ a: mirror.a, b: mirror.b, la: '合照人物 1（镜像+亮度）', lb: '合照人物 1', score: mirror.score, same: true })
    return rows.sort((x, y) => y.score - x.score)
  }, [data, faces, gallery.cosine])
  const genuine = pairs.filter(row => row.same)
  const impostor = pairs.filter(row => !row.same)
  const frr = genuine.filter(row => row.score < threshold).length / genuine.length
  const far = impostor.filter(row => row.score >= threshold).length / impostor.length
  const enrolled = [0, 2, 3].map(index => faces[index])
  const probes = [1, 4].map(index => faces[index])
  const identify = (probe: GalleryFace) => {
    const scored = enrolled.map(person => ({ person, score: dot(probe.embedding, person.embedding) })).sort((x, y) => y.score - x.score)
    return { ...scored[0], accepted: scored[0].score >= threshold }
  }
  const lfw = data.lfw?.results.aligned
  return <BlueprintCard figNo="LIVE 06-A" tag="离线即用" title="1:1 核验阈值、FAR / FRR 与开集陌生人拒识" headerRight={<EngineBadge online={false} offlineText="预计算 SFace 特征" />}>
    <div className="space-y-5">
      <label className="block text-xs"><span className="font-mono-tech font-bold">余弦相似度阈值 T = {threshold.toFixed(3)}</span><span className="ml-2 text-[#52514E]">（OpenCV SFace 参考值 0.363）</span>
        <input type="range" className="bp-slider mt-2" min={0} max={1} step={0.005} value={threshold} onChange={event => setThreshold(Number(event.target.value))} /></label>
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        <MetricTile label="样例 FAR（误接受率）" value={`${(100 * far).toFixed(1)}%`} sub={`${impostor.filter(row => row.score >= threshold).length} / ${impostor.length} 个异人对被接受`} accent="signal" />
        <MetricTile label="样例 FRR（误拒率）" value={`${(100 * frr).toFixed(1)}%`} sub={`${genuine.filter(row => row.score < threshold).length} / ${genuine.length} 个同人对被拒绝`} accent="cobalt" />
        <MetricTile label="LFW 6000 对十折准确率" value={lfw ? `${(100 * lfw.accuracy).toFixed(2)}%` : '—'} sub="五点对齐，阈值在训练折拟合" accent="positive" />
        <MetricTile label="LFW TAR @ FAR 0.1%" value={lfw ? `${(100 * lfw.tar).toFixed(2)}%` : '—'} sub={lfw ? `实测误接受 ${lfw.false_accepts} / ${lfw.negative_count}` : ''} />
      </div>
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        <div className="lg:col-span-7">
          <div className="mb-2 font-mono-tech text-[11px] font-bold">全部验证对（按相似度排序，绿 = 判决正确，红 = 判决错误）</div>
          <ul className="max-h-[26rem] space-y-1.5 overflow-auto pr-1" aria-live="polite">
            {pairs.map(row => {
              const accepted = row.score >= threshold
              const correct = accepted === row.same
              return <li key={row.a + row.b} className={`flex items-center gap-3 border-l-4 bg-[#F6F4EE] p-1.5 ${correct ? 'border-l-[#10B981]' : 'border-l-[#E11D48]'}`}>
                <Thumb file={row.a} label={row.la} /><Thumb file={row.b} label={row.lb} />
                <div className="min-w-0 flex-1 text-xs">
                  <div className="truncate font-semibold">{row.la} · {row.lb}</div>
                  <div className="text-[#52514E]">真值：{row.same ? '同一身份' : '不同身份'}</div>
                </div>
                <div className="text-right font-mono-tech text-xs">
                  <div className="font-bold">{row.score.toFixed(3)}</div>
                  <div className={accepted ? 'text-[#047857]' : 'text-[#B42318]'}>{accepted ? '接受' : '拒绝'}</div>
                </div>
              </li>
            })}
          </ul>
        </div>
        <div className="space-y-3 lg:col-span-5">
          <div className="font-mono-tech text-[11px] font-bold">5×5 余弦相似度矩阵（随阈值 T 实时着色）</div>
          <CosineMatrix faces={faces} cosine={gallery.cosine} threshold={threshold} />
          <div className="font-mono-tech text-[11px] font-bold">开集 1:N 辨识：底库 3 人，探针 2 张</div>
          <div className="flex flex-wrap gap-2 border border-[#161615]/25 bg-white p-2">
            {enrolled.map(person => <figure key={person.file} className="text-center"><Thumb file={person.file} label={person.label} /><figcaption className="mt-0.5 text-[10px]">{person.label}</figcaption></figure>)}
          </div>
          {probes.map(probe => {
            const result = identify(probe)
            return <div key={probe.file} className={`flex items-center gap-3 border-[1.5px] p-2 ${result.accepted ? 'border-[#10B981] bg-[#ECFDF5]' : 'border-[#E11D48] bg-[#FFF1F2]'}`}>
              <Thumb file={probe.file} label={probe.label} />
              <div className="text-xs">
                <div className="font-semibold">探针：{probe.label}</div>
                <div>最相似：{result.person.label}（cos {result.score.toFixed(3)}）</div>
                <div className={`font-bold ${result.accepted ? 'text-[#047857]' : 'text-[#B42318]'}`}>{result.accepted ? `识别为 ${result.person.label}` : 'Unknown · 拒识为陌生人'}</div>
              </div>
            </div>
          })}
          <p className="text-xs leading-relaxed text-[#52514E]">开集识别先找最近邻，再用阈值决定接受或拒识。合照人物 3 不在底库中，最高相似度也只有约 0.19，低于 T 时被正确拒识；把 T 拉到 0.19 以下就会把陌生人误认成库内人员。</p>
        </div>
      </div>
    </div>
  </BlueprintCard>
}

function FaceCanvas({ image, result, labels }: { image: string; result: Faces; labels: Array<{ text: string; accepted: boolean } | null> }) {
  const canvas = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const node = canvas.current
    const context = node?.getContext('2d')
    if (!node || !context) return
    const picture = new Image()
    picture.onload = () => {
      const scale = Math.min(1, 960 / result.width)
      node.width = Math.round(result.width * scale)
      node.height = Math.round(result.height * scale)
      context.drawImage(picture, 0, 0, node.width, node.height)
      const size = Math.max(11, Math.round(node.width / 60))
      context.font = `bold ${size}px "Microsoft YaHei", sans-serif`
      result.faces.forEach((face, index) => {
        const [x1, y1, x2, y2] = face.box.map(v => v * scale)
        const label = labels[index]
        const color = !label ? '#1D4ED8' : label.accepted ? '#16A34A' : '#E11D48'
        context.lineWidth = Math.max(2, node.width / 320)
        context.strokeStyle = color
        context.strokeRect(x1, y1, x2 - x1, y2 - y1)
        face.landmarks.forEach(([x, y], k) => {
          context.beginPath()
          context.arc(x * scale, y * scale, Math.max(2.5, node.width / 280), 0, Math.PI * 2)
          context.fillStyle = LANDMARK_COLORS[k]
          context.fill()
        })
        const text = label ? label.text : `${face.confidence.toFixed(2)}`
        const width = context.measureText(text).width + 8
        context.fillStyle = color
        context.fillRect(x1, Math.max(0, y1 - size - 6), width, size + 6)
        context.fillStyle = '#fff'
        context.fillText(text, x1 + 4, Math.max(size, y1 - 4))
      })
    }
    picture.src = image
  }, [image, result, labels])
  return <canvas ref={canvas} role="img" aria-label="人脸框、5 个关键点与识别结果" className="block w-full border border-[#161615]/40 bg-[#ECE8DD]" />
}

function OnlineRecognition({ data, backend }: { data: FaceMetrics } & BackendProps) {
  const gallery = data.visuals!.face_gallery
  const [threshold, setThreshold] = useState(data.reference_threshold)
  const [people, setPeople] = useState<Person[]>([])
  const [name, setName] = useState('')
  const [claimed, setClaimed] = useState('')
  const [probe, setProbe] = useState<{ image: string; result: Faces } | null>(null)
  const [busy, setBusy] = useState('')
  const [error, setError] = useState('')
  const ready = backend.status === 'online' && !!backend.capabilities?.ch6_embed
  const needsSingle = !!claimed && !!probe && probe.result.faces.length !== 1

  const decisions = useMemo(() => (probe?.result.faces ?? []).map(face => {
    if (needsSingle) return null
    const scored = people.filter(person => !claimed || person.id === claimed).map(person => ({ id: person.id, score: dot(face.embedding, person.embedding) })).sort((a, b) => b.score - a.score)
    return scored[0] ? { ...scored[0], accepted: scored[0].score >= threshold } : null
  }), [probe, needsSingle, people, claimed, threshold])
  const labels = useMemo(() => decisions.map(row => row && { text: `${row.accepted ? row.id : 'Unknown'} ${row.score.toFixed(2)}`, accepted: row.accepted }), [decisions])

  function importPresets() {
    const presets = [0, 2, 3].map(index => gallery.faces[index])
    setPeople(previous => [...previous.filter(person => !person.preset), ...presets.map(face => ({
      id: face.identity === 'hopkins' ? 'Anthony Hopkins' : face.label, embedding: face.embedding, thumb: expImgUrl('ch6', face.file), preset: true,
    }))])
  }
  async function analyse(image: string) {
    setBusy('YuNet 检测 + SFace 特征提取…')
    setError('')
    try {
      const result = await postJson<Faces>('/api/ch6/embeddings', { image })
      if (!result.faces.length) throw new Error('这张图片未检出人脸')
      return result
    } finally {
      setBusy('')
    }
  }
  async function enroll(file: File) {
    try {
      const id = name.trim()
      if (!id) throw new Error('请先输入注册姓名或代号')
      const result = await analyse(await readImageFile(file))
      if (result.faces.length !== 1) throw new Error(`注册照需要恰好一张人脸，当前检出 ${result.faces.length} 张`)
      setPeople(previous => [...previous.filter(person => person.id !== id), { id, embedding: result.faces[0].embedding, thumb: result.faces[0].aligned_crop }])
      setName('')
    } catch (err) { setError(errorText(err)) }
  }
  async function loadProbe(image: string) {
    try { setProbe({ image, result: await analyse(image) }) } catch (err) { setError(errorText(err)) }
  }
  function download() {
    downloadCsv([['face', 'identity', 'cosine', 'accepted', 'threshold'],
      ...decisions.map((row, index) => [index + 1, row?.accepted ? row.id : 'Unknown', row?.score.toFixed(4) ?? '', row?.accepted ?? false, threshold.toFixed(3)])],
    'cv-atlas-attendance.csv')
  }

  return <BlueprintCard figNo="LIVE 06-B" tag="后端在线解锁" title="注册底库 · 1:N 合照识别 / 1:1 核验 · 5 关键点 · 考勤导出" headerRight={<EngineBadge online={ready} offlineText="需本机后端" />}>
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
      <fieldset className="space-y-3 lg:col-span-4" disabled={!ready}>
        <div className="font-mono-tech text-[11px] font-bold">1. 注册底库</div>
        <button type="button" className={`${chipButton} w-full py-2`} onClick={importPresets}>一键导入样例人物（Hopkins 0001 + 合照人物 1、2）</button>
        <label className="block text-xs">注册姓名 / 代号<input className={`${field} mt-1`} maxLength={40} value={name} onChange={event => setName(event.target.value)} /></label>
        <label className="block text-xs">上传单人注册照
          <input type="file" accept={acceptImages} disabled={!name.trim()} className="mt-1 block w-full text-xs disabled:opacity-40" onChange={event => {
            const file = event.currentTarget.files?.[0]; event.currentTarget.value = ''; if (file) void enroll(file)
          }} /></label>
        {people.length > 0 && <div className="flex flex-wrap gap-2 border border-[#161615]/25 bg-white p-2">
          {people.map(person => <figure key={person.id} className="w-16 text-center">
            {person.thumb ? <img src={person.thumb} alt={person.id} className="size-14 border border-[#161615]/40 object-cover" /> : <div className="size-14 bg-[#ECE8DD]" />}
            <figcaption className="truncate text-[10px]" title={person.id}>{person.id}</figcaption>
          </figure>)}
          <button type="button" className={labButton} onClick={() => { setPeople([]); setClaimed(''); setProbe(null) }}>清空</button>
        </div>}
        <div className="font-mono-tech text-[11px] font-bold">2. 比对方式与阈值</div>
        <select className={field} value={claimed} onChange={event => setClaimed(event.target.value)}>
          <option value="">1:N 辨识（从全部注册人中搜索）</option>
          {people.map(person => <option key={person.id} value={person.id}>1:1 核验：声称是 {person.id}</option>)}
        </select>
        <label className="block text-xs"><span className="font-mono-tech">阈值 T = {threshold.toFixed(3)}</span>
          <input type="range" className="bp-slider mt-2" min={0} max={1} step={0.005} value={threshold} onChange={event => setThreshold(Number(event.target.value))} /></label>
        <div className="font-mono-tech text-[11px] font-bold">3. 待识别图片</div>
        <div className="flex flex-wrap gap-1.5">
          {gallery.probe_images.map(item => <button key={item.file} type="button" className={chipButton} disabled={!people.length || !!busy}
            onClick={async () => loadProbe(await urlToDataUrl(expImgUrl('ch6', item.file)))}>{item.label}</button>)}
        </div>
        <label className="block text-xs">或上传合照 / 单人照
          <input type="file" accept={acceptImages} disabled={!people.length} className="mt-1 block w-full text-xs disabled:opacity-40" onChange={async event => {
            const file = event.currentTarget.files?.[0]; event.currentTarget.value = ''
            if (file) { try { await loadProbe(await readImageFile(file)) } catch (err) { setError(errorText(err)) } }
          }} /></label>
        <StatusLine busy={busy} error={error || (needsSingle ? '1:1 核验需要只含一张人脸的图片' : '')} />
        {!ready && <p className="text-xs text-[#52514E]">需要本机后端与 YuNet / SFace 权重。离线可使用上方预计算实验台。</p>}
      </fieldset>
      <div className="space-y-3 lg:col-span-8">
        {probe ? <FaceCanvas image={probe.image} result={probe.result} labels={labels} />
          : <figure className="space-y-1">
            <img src={expImgUrl('ch6', data.visuals!.landmarks.group.image)} alt="YuNet 5 关键点实测图" className="w-full border border-[#161615]/40" />
            <figcaption className="text-xs text-[#52514E]">{ready ? '导入底库后选择或上传待识别图片。' : '后端未连接：显示 YuNet 在合照上的实测人脸框与 5 关键点。'}</figcaption>
          </figure>}
        <div className="flex flex-wrap items-center gap-3 text-[11px] text-[#52514E]">
          {LANDMARK_NAMES.map((label, index) => <span key={label} className="inline-flex items-center gap-1"><span className="size-2.5 rounded-full" style={{ backgroundColor: LANDMARK_COLORS[index] }} />{label}</span>)}
          <span className="inline-flex items-center gap-1"><span className="h-2.5 w-4 border-2 border-[#16A34A]" />已识别</span>
          <span className="inline-flex items-center gap-1"><span className="h-2.5 w-4 border-2 border-[#E11D48]" />Unknown 拒识</span>
        </div>
        {probe && <div className="flex flex-wrap gap-2">
          {probe.result.faces.map((face, index) => <figure key={index} className="w-20 text-center text-[10px]">
            {face.aligned_crop && <img src={face.aligned_crop} alt={`对齐人脸 ${index + 1}`} className={`size-20 border-2 ${decisions[index]?.accepted ? 'border-[#16A34A]' : 'border-[#E11D48]'}`} />}
            <figcaption className="truncate">{decisions[index] ? `${decisions[index]!.accepted ? decisions[index]!.id : 'Unknown'} · ${decisions[index]!.score.toFixed(2)}` : '—'}</figcaption>
          </figure>)}
        </div>}
        {probe && decisions.some(Boolean) && <button type="button" className={labButton} onClick={download}>导出考勤 CSV</button>}
      </div>
    </div>
  </BlueprintCard>
}
