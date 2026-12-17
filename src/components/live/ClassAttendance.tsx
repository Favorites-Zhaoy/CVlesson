import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Camera, Download, GitMerge, Lock, RefreshCw, Save, Trash2, UserPlus } from 'lucide-react'
import { deleteJson, getJson, postJson } from '../../lib/api'
import { BlueprintCard } from '../blueprint/BlueprintCard'
import { MetricTile } from '../experiments/VisualWidgets'
import type { BackendProps } from './LiveStatusBanner'
import { acceptImages, chipButton, downloadCsv, EngineBadge, errorText, field, labButton, readImageFile, StatusLine } from './shared'
import { captureFrame, useWebcam, WebcamStage } from './webcam'

type CategoryStat = { present: number; total: number; rate_pct: number | null }
type ClassMember = {
  id: string; name: string; count: number; source: 'cluster' | 'registered'; categories: string[]; history: Record<string, CategoryStat>
  intra_sim: number | null; overall_rate_pct: number | null; photo_indices: number[]; avatar_b64s: string[]
}
type ClassPhoto = { index: number; category: string; label: string; faces: number; width: number; height: number }
type ClusterStats = {
  photos_scanned: number; photos_with_faces: number; faces_detected: number; faces_in_members: number; members: number; members_multi: number
  intra_mean: number | null; inter_max: number | null; inter_mean: number | null; nearest_inter_mean: number | null
  loo_trials: number; loo_top1_pct: number | null; loo_accept_pct: number | null
  clusters_raw: number; conflicts_before: number; conflicts_after: number; fragments_dropped: number
}
type ClassSummary = {
  built_at: string; params: { distance_threshold: number; similarity_threshold: number; min_count: number }
  cluster_stats: ClusterStats; categories: string[]; photos: ClassPhoto[]; category_photos: Record<string, number>
  members: ClassMember[]; reference_threshold: number; merge_suggestions: Array<{ target_id: string; source_id: string; cosine: number }>
}
type PresentRow = { id: string; name: string; score: number; crop: string }
type UnknownRow = { best_score: number; best_name: string | null; reason: string; crop: string }
type Rollcall = {
  annotated_image: string; faces_detected: number; detect_passes: number; threshold: number; present_members: PresentRow[]
  absent_members: Array<{ id: string; name: string; count: number; avatar: string | null }>; unknown_faces: UnknownRow[]
  roster_size: number; attendance_rate_pct: number; duplicate_claims_prevented: number; elapsed_ms: number
}

const CATEGORY_COLORS: Record<string, string> = { '德': '#B91C1C', '智': '#1D4ED8', '体': '#059669', '美': '#DB2777', '劳': '#D97706', '其他': '#7C7A74' }

export function ClassAttendance({ backend }: BackendProps) {
  const online = backend.status === 'online'
  const ready = online && !!backend.capabilities?.ch6_class
  const [summary, setSummary] = useState<ClassSummary | null>(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)
  const load = useCallback(async () => {
    setLoading(true)
    try {
      setSummary(await getJson<ClassSummary>('/api/ch6/class/summary'))
      setError('')
    } catch (err) {
      setError(errorText(err))
    } finally {
      setLoading(false)
    }
  }, [])
  useEffect(() => { if (ready) void load(); else setSummary(null) }, [ready, load])

  const intro = <p className="mb-4 text-xs leading-relaxed text-[#52514E]">建库实验从 38 张真实班级合照中提取五点对齐后的人脸特征，以余弦距离和平均链接进行层次聚类，再用同图互斥约束拆分同框冲突。留一验证用其余样本构建身份原型并核验匹配效果，点名时再通过开集阈值拒识陌生人，并避免同一身份被重复登记。</p>

  if (!ready) return <BlueprintCard figNo="实践 6.1" tag="本地隐私保护" title="班级出勤点名系统" headerRight={<EngineBadge online={false} offlineText="需本地班级名册" />}>
    {intro}
    <div className="flex flex-col items-start gap-3 border-[1.5px] border-dashed border-[#161615]/50 bg-[#F6F4EE] p-6 sm:flex-row sm:items-center">
      <Lock className="size-8 shrink-0 text-[#1D4ED8]" />
      <p className="text-xs leading-relaxed text-[#52514E]">{online
        ? '本地推理服务已连接，班级名册尚未就绪。名册准备完成后可重新检测服务状态。'
        : '为保护隐私，班级照片、头像、姓名与人脸特征仅在本机保存和使用。'}</p>
    </div>
  </BlueprintCard>

  if (!summary) return <BlueprintCard figNo="实践 6.1" tag="本地隐私保护" title="班级出勤点名系统" headerRight={<EngineBadge online />}>
    {intro}
    <StatusLine busy={loading ? '正在读取本机名册…' : ''} error={error} />
    {error && <button type="button" className={labButton} onClick={() => void load()}>重试</button>}
  </BlueprintCard>

  return <div className="space-y-6">
    <ClassOverview summary={summary} />
    <RollcallPanel summary={summary} intro={intro} />
    <RosterPanel summary={summary} reload={load} />
  </div>
}

function ClassOverview({ summary }: { summary: ClassSummary }) {
  const stats = summary.cluster_stats
  return <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
    <MetricTile label="名册人数" value={`${summary.members.length} 人`} sub={`${stats.members_multi} 组至少出现在 ${summary.params.min_count} 张合照中，已剔除 ${stats.fragments_dropped} 个零散分组`} accent="signal" />
    <MetricTile label="留一验证准确率" value={stats.loo_top1_pct === null ? '—' : `${stats.loo_top1_pct}%`} sub={`比对 ${stats.loo_trials} 次，通过 0.363 阈值的占 ${stats.loo_accept_pct ?? '—'}%`} accent="positive" />
    <MetricTile label="组内平均相似度" value={stats.intra_mean?.toFixed(3) ?? '—'} sub={`组间相似度最高 ${stats.inter_max?.toFixed(3) ?? '—'}，平均 ${stats.inter_mean?.toFixed(3) ?? '—'}`} accent="cobalt" />
    <MetricTile label="活动合照数" value={`${stats.photos_scanned} 张`} sub={`其中 ${stats.photos_with_faces} 张有人脸，共检出 ${stats.faces_detected} 张有效人脸`} />
  </div>
}

function RollcallPanel({ summary, intro }: { summary: ClassSummary; intro: React.ReactNode }) {
  const [threshold, setThreshold] = useState(summary.reference_threshold)
  const [input, setInput] = useState<{ image: string; source: string } | null>(null)
  const [result, setResult] = useState<Rollcall | null>(null)
  const [category, setCategory] = useState('德')
  const [zoom, setZoom] = useState(false)
  const [busy, setBusy] = useState('')
  const [error, setError] = useState('')
  const webcam = useWebcam()
  const request = useRef(0)

  const run = useCallback(async (image: string, source: string, value: number) => {
    const ticket = ++request.current
    setBusy('正在识别照片中的人脸并与名册比对…')
    setError('')
    try {
      const response = await postJson<Rollcall>('/api/ch6/class/rollcall', { image, threshold: value })
      if (ticket === request.current) { setResult(response); setInput({ image, source }) }
    } catch (err) {
      if (ticket === request.current) setError(errorText(err))
    } finally {
      if (ticket === request.current) setBusy('')
    }
  }, [])
  // Re-run the same photo 300 ms after the threshold slider stops moving.
  useEffect(() => {
    if (!input) return
    const timer = window.setTimeout(() => void run(input.image, input.source, threshold), 300)
    return () => window.clearTimeout(timer)
  }, [threshold]) // eslint-disable-line react-hooks/exhaustive-deps

  async function preset(photo: ClassPhoto) {
    setBusy(`读取本机合照 ${photo.label}…`)
    try {
      const data = await getJson<{ image: string; label: string }>(`/api/ch6/class/sample_photo/${photo.index}`)
      await run(data.image, `${data.label}（本地活动合照）`, threshold)
    } catch (err) {
      setError(errorText(err))
      setBusy('')
    }
  }
  function snap() {
    const video = webcam.video.current
    const frame = video && captureFrame(video, 1280, 0.9)
    if (frame) void run(frame.url, `摄像头抓拍 ${new Date().toLocaleTimeString()}`, threshold)
  }
  function exportCsv() {
    if (!result) return
    const time = new Date().toLocaleString()
    downloadCsv([
      ['编号', '姓名', '状态', '余弦相似度', '阈值 T', '来源', '时间'],
      ...result.present_members.map(row => [row.id, row.name, '实到', row.score.toFixed(4), threshold.toFixed(3), input?.source ?? '', time]),
      ...result.absent_members.map(row => [row.id, row.name, '缺勤', '', threshold.toFixed(3), input?.source ?? '', time]),
      ...result.unknown_faces.map((row, index) => [`U${index + 1}`, 'Unknown', `库外人员（最近似 ${row.best_name ?? '—'}）`, row.best_score.toFixed(4), threshold.toFixed(3), input?.source ?? '', time]),
    ], 'cv-atlas-class-rollcall.csv')
  }
  const photos = summary.photos.filter(photo => photo.category === category)
  const categories = [...summary.categories, ...(summary.category_photos['其他'] ? ['其他'] : [])]

  return <BlueprintCard figNo="实践 6.1" tag="合照点名" title="班级照片点名" headerRight={<EngineBadge online onlineText="本机班级库" />}>
    {intro}
    <p className="mb-4 text-xs text-[#52514E]">选择活动合照、上传照片或开启摄像头拍摄，查看实到、缺勤和未登记人员。</p>
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
      <div className="space-y-4 lg:col-span-4">
        <div className="space-y-2">
          <div className="font-mono-tech text-[11px] font-bold">选择活动合照</div>
          <div className="flex flex-wrap gap-1.5">{categories.map(name => <button key={name} type="button" className={chipButton} aria-pressed={category === name} onClick={() => setCategory(name)}>
            {name}（{summary.category_photos[name] ?? 0} 张）</button>)}</div>
          <div className="flex max-h-32 flex-wrap gap-1.5 overflow-auto">
            {photos.map(photo => <button key={photo.index} type="button" className={chipButton} disabled={!photo.faces || !!busy} onClick={() => void preset(photo)}
              title={photo.faces ? `${photo.faces} 张人脸` : '这张照片没有检出人脸'}>{photo.label.split(' · ')[1]}（{photo.faces} 人）</button>)}
          </div>
        </div>
        <label className="block text-xs"><span className="font-mono-tech text-[11px] font-bold">上传合照</span>
          <input type="file" accept={acceptImages} disabled={!!busy} className="mt-1 block w-full text-xs disabled:opacity-40" onChange={async event => {
            const file = event.currentTarget.files?.[0]
            event.currentTarget.value = ''
            if (file) { try { await run(await readImageFile(file), file.name, threshold) } catch (err) { setError(errorText(err)) } }
          }} /></label>
        <div className="space-y-2">
          <div className="font-mono-tech text-[11px] font-bold">用摄像头拍照</div>
          {/* One always-mounted <video>: the stream is attached to this element when the camera starts. */}
          <div className={webcam.state === 'live' ? '' : 'hidden'}><WebcamStage webcam={webcam} idleText="" /></div>
          {webcam.state === 'live' ? <div className="flex gap-2">
            <button type="button" disabled={!!busy} onClick={snap} className="inline-flex flex-1 items-center justify-center gap-1.5 border-[1.5px] border-[#161615] bg-[#FF4D00] px-3 py-2 text-xs font-bold text-white disabled:opacity-40"><Camera className="size-4" />抓拍并点名</button>
            <button type="button" className={labButton} onClick={() => webcam.stop()}>关闭摄像头</button>
          </div> : <button type="button" className={`${labButton} inline-flex w-full items-center justify-center gap-1.5`} disabled={webcam.state === 'starting'} onClick={() => void webcam.start()}><Camera className="size-4" />开启摄像头</button>}
          <StatusLine error={webcam.error} />
        </div>
        <label className="block text-xs"><span className="font-mono-tech font-bold">相似度阈值 T = {threshold.toFixed(3)}</span>
          <span className="ml-2 text-[#52514E]">（参考值 0.363，松开滑块后自动重新点名）</span>
          <input type="range" className="bp-slider mt-2" min={0.2} max={0.7} step={0.005} value={threshold} onChange={event => setThreshold(Number(event.target.value))} /></label>
        <StatusLine busy={busy} error={error} />
      </div>
      <div className="space-y-4 lg:col-span-8">
        {result ? <>
          <figure className="space-y-1">
            <div className={zoom ? 'max-h-[80vh] overflow-auto border-[1.5px] border-[#161615]' : ''}>
              <img src={result.annotated_image} alt="点名标注结果" title={zoom ? '点击恢复适应宽度' : '点击按原始分辨率放大查看'} onClick={() => setZoom(value => !value)}
                className={zoom ? 'max-w-none cursor-zoom-out' : 'w-full cursor-zoom-in border-[1.5px] border-[#161615]'} />
            </div>
            <figcaption className="flex flex-wrap items-center justify-between gap-2 text-xs text-[#52514E]">
              <span>{input?.source}。绿框标出已签到人员的姓名和相似度，红框标出未入库人员，彩点标出五个面部关键点。{result.detect_passes > 1 ? '已对较小的人脸做了二次检测。' : ''}</span>
              <button type="button" className={`${labButton} inline-flex items-center gap-1.5`} onClick={exportCsv}><Download className="size-3.5" />导出考勤 CSV</button>
            </figcaption>
          </figure>
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
            <MetricTile label="实到 / 应到" value={`${result.present_members.length} / ${result.roster_size}`} sub={`出勤率 ${result.attendance_rate_pct}%`} accent="positive" />
            <MetricTile label="检出人脸" value={result.faces_detected} sub={`未入库 ${result.unknown_faces.length} 张`} accent="signal" />
            <MetricTile label="防重签拦截" value={`${result.duplicate_claims_prevented} 次`} sub="避免同一张合照里多张脸签成同一人" accent="cobalt" />
            <MetricTile label="点名耗时" value={`${result.elapsed_ms} ms`} sub="包含检测、对齐、比对和标注" />
          </div>
          <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
            <Column title={`实到 ${result.present_members.length}`} color="#16A34A">
              {result.present_members.map(row => <Person key={row.id} image={row.crop} name={row.name} detail={`${row.id}，相似度 ${row.score.toFixed(3)}`} color="#16A34A" />)}
            </Column>
            <Column title={`缺勤 ${result.absent_members.length}`} color="#7C7A74">
              {result.absent_members.map(row => <Person key={row.id} image={row.avatar} name={row.name} detail={`${row.id}，历史合照 ${row.count} 张`} color="#7C7A74" />)}
            </Column>
            <Column title={`未入库 ${result.unknown_faces.length}`} color="#E11D48">
              {result.unknown_faces.map((row, index) => <Person key={index} image={row.crop} name={`未入库人员 ${index + 1}`}
                detail={`最相似：${row.best_name ?? '—'}（${row.best_score.toFixed(3)}），${row.reason}`} color="#E11D48" />)}
            </Column>
          </div>
        </> : <div className="bp-stage flex min-h-80 flex-col items-center justify-center gap-2 p-6 text-center text-xs leading-relaxed text-[#52514E]">
          <p className="text-sm font-bold text-[#161615]">选好照片后，点名结果会显示在这里。</p>
        </div>}
      </div>
    </div>
  </BlueprintCard>
}

function Column({ title, color, children }: { title: string; color: string; children: React.ReactNode }) {
  return <div className="border border-[#161615]/30 bg-white">
    <div className="border-b-2 px-2.5 py-1.5 font-mono-tech text-[11px] font-bold" style={{ borderColor: color, color }}>{title}</div>
    <ul className="max-h-80 space-y-1 overflow-auto p-1.5">{children}</ul>
  </div>
}

function Person({ image, name, detail, color }: { image: string | null; name: string; detail: string; color: string }) {
  return <li className="flex items-center gap-2 bg-[#F6F4EE] p-1">
    {image ? <img src={image} alt={name} className="size-10 shrink-0 border-2 object-cover" style={{ borderColor: color }} /> : <div className="size-10 shrink-0 bg-[#ECE8DD]" />}
    <div className="min-w-0 text-[11px]">
      <div className="truncate font-semibold text-[#161615]">{name}</div>
      <div className="truncate text-[#52514E]" title={detail}>{detail}</div>
    </div>
  </li>
}

function RosterPanel({ summary, reload }: { summary: ClassSummary; reload: () => Promise<void> }) {
  const [busy, setBusy] = useState('')
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [query, setQuery] = useState('')
  const [expanded, setExpanded] = useState(false)
  const byId = useMemo(() => new Map(summary.members.map(member => [member.id, member])), [summary])

  async function act(label: string, task: () => Promise<unknown>, done: string) {
    setBusy(label)
    setError('')
    setNotice('')
    try {
      await task()
      await reload()
      setNotice(done)
    } catch (err) {
      setError(errorText(err))
    } finally {
      setBusy('')
    }
  }
  const rename = (member: ClassMember, name: string) => act('保存姓名…', () => postJson('/api/ch6/class/rename', { member_id: member.id, new_name: name }), `已将 ${member.id} 的姓名改为「${name}」`)
  const remove = (member: ClassMember) => {
    if (!window.confirm(`确认移除「${member.name}」（${member.id}）？\n后续重建名册时将不再计入。`)) return
    void act('正在移除成员…', () => deleteJson(`/api/ch6/class/member/${member.id}`), `已移除 ${member.id}`)
  }
  async function merge(sourceId: string, targetId: string) {
    const source = byId.get(sourceId), target = byId.get(targetId)
    if (!source || !target) return
    setBusy('正在合并名册记录…')
    setError('')
    setNotice('')
    try {
      await postJson('/api/ch6/class/merge', { source_id: sourceId, target_id: targetId })
    } catch (err) {
      const message = errorText(err)
      if (!message.includes('同图互斥') || !window.confirm(`${message}\n\n仍要强制合并吗？`)) { setError(message); setBusy(''); return }
      try { await postJson('/api/ch6/class/merge', { source_id: sourceId, target_id: targetId, force: true }) } catch (cause) { setError(errorText(cause)); setBusy(''); return }
    }
    await reload()
    setNotice(`已将「${source.name}」合并到「${target.name}」，并更新了出勤记录`)
    setBusy('')
  }
  const keyword = query.trim()
  const filtered = summary.members.filter(member => !keyword || member.name.includes(keyword) || member.id.includes(keyword.toUpperCase()))
  const shown = expanded || keyword ? filtered : filtered.slice(0, 18)
  const suggestions = summary.merge_suggestions.filter(row => byId.has(row.source_id) && byId.has(row.target_id))

  return <BlueprintCard figNo="实践 6.2" tag="名册与统计" title="班级名册与出勤记录" headerRight={<EngineBadge online onlineText="本机班级库" />}>
    <div className="space-y-5">
      <div className="flex flex-wrap items-center gap-2">
        <input className={`${field} max-w-xs`} value={query} onChange={event => setQuery(event.target.value)} placeholder="按姓名或编号筛选" aria-label="筛选成员" />
        <button type="button" className={`${labButton} inline-flex items-center gap-1.5`} disabled={!!busy} onClick={() => void act('刷新…', async () => undefined, '名册已刷新')}><RefreshCw className="size-3.5" />刷新</button>
        <span className="text-[11px] text-[#52514E]">名册建于 {summary.built_at.replace('T', ' ')}，余弦距离阈值为 {summary.params.distance_threshold}（相似度 ≥ {summary.params.similarity_threshold}），同框冲突从 {summary.cluster_stats.conflicts_before} 处降至 {summary.cluster_stats.conflicts_after} 处。</span>
      </div>
      <StatusLine busy={busy} error={error}>{notice && <p role="status" className="text-xs font-semibold text-[#047857]">{notice}</p>}</StatusLine>

      {suggestions.length > 0 && <div className="border-[1.5px] border-[#1D4ED8]/60 bg-[#EEF2FF] p-3">
        <div className="mb-2 font-mono-tech text-[11px] font-bold text-[#1D4ED8]">疑似同一位同学（照片高度相似且未同框，请确认后合并）</div>
        <div className="grid grid-cols-1 gap-2 md:grid-cols-2 xl:grid-cols-3">
          {suggestions.slice(0, 6).map(row => {
            const target = byId.get(row.target_id)!, source = byId.get(row.source_id)!
            return <div key={row.source_id + row.target_id} className="flex items-center gap-2 bg-white p-1.5">
              {[target, source].map(member => <figure key={member.id} className="w-14 text-center text-[10px]">
                {member.avatar_b64s[0] && <img src={member.avatar_b64s[0]} alt={member.name} className="size-12 border border-[#161615]/40" />}
                <figcaption className="truncate">{member.name}</figcaption>
              </figure>)}
              <div className="flex-1 text-[11px]"><div className="font-mono-tech font-bold">cos {row.cosine.toFixed(3)}</div>
                <button type="button" className={`${chipButton} mt-1 inline-flex items-center gap-1`} disabled={!!busy} onClick={() => void merge(row.source_id, row.target_id)}><GitMerge className="size-3" />合并到 {target.id}</button></div>
            </div>
          })}
        </div>
      </div>}

      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-3">
        {shown.map(member => <MemberCard key={member.id} member={member} members={summary.members} categories={summary.categories} busy={!!busy}
          onRename={name => void rename(member, name)} onMerge={target => void merge(member.id, target)} onDelete={() => remove(member)} />)}
      </div>
      {!keyword && filtered.length > 18 && <button type="button" className={labButton} onClick={() => setExpanded(value => !value)}>{expanded ? '收起' : `展开全部 ${filtered.length} 位成员`}</button>}

      <Register busy={!!busy} onDone={async name => { await reload(); setNotice(`已注册「${name}」，可立即参与点名`) }} />
      <AttendanceMatrix summary={summary} />
    </div>
  </BlueprintCard>
}

function MemberCard({ member, members, categories, busy, onRename, onMerge, onDelete }: {
  member: ClassMember; members: ClassMember[]; categories: string[]; busy: boolean
  onRename: (name: string) => void; onMerge: (targetId: string) => void; onDelete: () => void
}) {
  const [name, setName] = useState(member.name)
  const [target, setTarget] = useState('')
  useEffect(() => setName(member.name), [member.name])
  const dirty = name.trim() && name.trim() !== member.name
  return <div className="space-y-2 border border-[#161615]/40 bg-[#F6F4EE] p-2.5">
    <div className="flex items-start gap-2">
      <div className="flex shrink-0 gap-1">{member.avatar_b64s.map((src, index) => <img key={index} src={src} alt={`${member.name} 样本 ${index + 1}`} className="size-12 border border-[#161615]/40" />)}</div>
      <div className="min-w-0 flex-1 text-[11px]">
        <div className="font-mono-tech font-bold text-[#52514E]">{member.id}{member.source === 'registered' ? '（现场注册）' : ''}</div>
        <div className="text-[#52514E]">出现在 {member.count} 张合照中，组内相似度 {member.intra_sim?.toFixed(3) ?? '—'}</div>
        {member.overall_rate_pct !== null && member.source === 'cluster' && <div className="text-[#52514E]">总出勤率 {member.overall_rate_pct}%</div>}
      </div>
    </div>
    <form className="flex gap-1" onSubmit={event => { event.preventDefault(); if (dirty) onRename(name.trim()) }}>
      <input className="min-w-0 flex-1 border border-[#161615]/40 bg-white px-2 py-1 text-xs" maxLength={24} value={name} onChange={event => setName(event.target.value)} aria-label={`${member.id} 的姓名`} />
      <button type="submit" disabled={!dirty || busy} className={`${labButton} inline-flex items-center gap-1 px-2 py-1`}><Save className="size-3" />保存</button>
    </form>
    <div className="flex flex-wrap gap-1">{categories.map(category => {
      const stat = member.history[category]
      const present = !!stat?.present
      return <span key={category} title={stat ? `${category}：${stat.present} / ${stat.total} 张${stat.rate_pct !== null ? `（${stat.rate_pct}%）` : ''}` : category}
        className="border px-1.5 py-0.5 font-mono-tech text-[10px] font-bold"
        style={present ? { backgroundColor: CATEGORY_COLORS[category], borderColor: CATEGORY_COLORS[category], color: '#FFFFFF' } : { borderColor: '#16161533', color: '#7C7A74' }}>
        {category}{stat?.total ? ` ${stat.present}/${stat.total}` : ''}</span>
    })}</div>
    <div className="flex gap-1">
      <select className="min-w-0 flex-1 border border-[#161615]/40 bg-white px-1 py-1 text-[11px]" value={target} disabled={member.source !== 'cluster'} onChange={event => setTarget(event.target.value)} aria-label="合并目标">
        <option value="">合并到…</option>
        {members.filter(other => other.id !== member.id && other.source === 'cluster').map(other => <option key={other.id} value={other.id}>{other.id} {other.name}</option>)}
      </select>
      <button type="button" disabled={!target || busy} className={`${labButton} inline-flex items-center gap-1 px-2 py-1`} onClick={() => { onMerge(target); setTarget('') }}><GitMerge className="size-3" />合并</button>
      <button type="button" disabled={busy} className={`${labButton} inline-flex items-center gap-1 px-2 py-1 text-[#B42318]`} onClick={onDelete} aria-label={`移除 ${member.name}`}><Trash2 className="size-3" /></button>
    </div>
  </div>
}

function Register({ busy, onDone }: { busy: boolean; onDone: (name: string) => Promise<void> }) {
  const [name, setName] = useState('')
  const [status, setStatus] = useState('')
  const [error, setError] = useState('')
  const [preview, setPreview] = useState<string | null>(null)
  const webcam = useWebcam()
  async function submit(image: string) {
    const value = name.trim()
    if (!value) { setError('请先输入姓名'); return }
    setStatus('正在识别照片中最大的人脸…')
    setError('')
    try {
      const response = await postJson<{ aligned_crop: string; warning: string | null }>('/api/ch6/class/register', { name: value, image })
      setPreview(response.aligned_crop)
      setName('')
      webcam.stop()
      await onDone(value)
      if (response.warning) setError(response.warning)
    } catch (err) {
      setError(errorText(err))
    } finally {
      setStatus('')
    }
  }
  return <div className="border border-[#161615]/40 bg-white p-3">
    <div className="mb-2 flex items-center gap-1.5 font-mono-tech text-[11px] font-bold"><UserPlus className="size-3.5" />添加同学（上传单人照或用摄像头拍照，取画面中最大的人脸）</div>
    <div className="grid grid-cols-1 gap-3 md:grid-cols-12">
      <div className="space-y-2 md:col-span-5">
        <input className={field} maxLength={24} value={name} onChange={event => setName(event.target.value)} placeholder="姓名" aria-label="注册姓名" />
        <label className="block text-xs">上传单人照
          <input type="file" accept={acceptImages} disabled={!name.trim() || busy || !!status} className="mt-1 block w-full text-xs disabled:opacity-40" onChange={async event => {
            const file = event.currentTarget.files?.[0]
            event.currentTarget.value = ''
            if (file) { try { await submit(await readImageFile(file)) } catch (err) { setError(errorText(err)) } }
          }} /></label>
        <div className="flex gap-2">
          {webcam.state === 'live'
            ? <button type="button" disabled={!name.trim() || !!status} className={`${labButton} inline-flex flex-1 items-center justify-center gap-1.5`} onClick={() => {
              const frame = webcam.video.current && captureFrame(webcam.video.current, 960, 0.92)
              if (frame) void submit(frame.url)
            }}><Camera className="size-3.5" />抓拍注册</button>
            : <button type="button" className={`${labButton} inline-flex flex-1 items-center justify-center gap-1.5`} onClick={() => void webcam.start()}><Camera className="size-3.5" />用摄像头注册</button>}
          {webcam.state === 'live' && <button type="button" className={labButton} onClick={() => webcam.stop()}>关闭</button>}
        </div>
        <StatusLine busy={status} error={webcam.error || error} />
      </div>
      <div className="md:col-span-4"><div className={webcam.state === 'live' ? '' : 'hidden'}><WebcamStage webcam={webcam} idleText="" /></div></div>
      <div className="md:col-span-3">{preview && <figure className="text-center text-[10px] text-[#52514E]"><img src={preview} alt="注册对齐人脸" className="mx-auto size-24 border-2 border-[#16A34A]" /><figcaption>112×112 对齐人脸</figcaption></figure>}</div>
    </div>
  </div>
}

function AttendanceMatrix({ summary }: { summary: ClassSummary }) {
  const photos = summary.photos.filter(photo => photo.faces > 0)
  const members = summary.members.filter(member => member.source === 'cluster')
  const groups = summary.categories.map(category => ({ category, photos: photos.filter(photo => photo.category === category) })).filter(group => group.photos.length)
  return <div className="space-y-2">
    <div className="font-mono-tech text-[11px] font-bold">德智体美劳出勤统计表</div>
    <div className="max-h-[28rem] overflow-auto border border-[#161615]/40 bg-white">
      <table className="border-collapse text-[10px]">
        <thead className="sticky top-0 z-10 bg-white">
          <tr>
            <th className="sticky left-0 z-20 bg-white px-2 py-1 text-left font-mono-tech" rowSpan={2}>成员</th>
            {groups.map(group => <th key={group.category} colSpan={group.photos.length} className="border-b-2 px-1 py-0.5 font-bold" style={{ borderColor: CATEGORY_COLORS[group.category], color: CATEGORY_COLORS[group.category] }}>{group.category}</th>)}
            <th className="px-2 py-1 font-mono-tech" rowSpan={2}>合计</th>
          </tr>
          <tr>{groups.flatMap(group => group.photos.map(photo => <th key={photo.index} className="w-4 px-0 py-0.5 font-mono-tech font-normal text-[#7C7A74]" title={`${photo.label}（${photo.faces} 张人脸）`}>{photo.label.slice(-2)}</th>))}</tr>
        </thead>
        <tbody>{members.map(member => {
          const seen = new Set(member.photo_indices)
          return <tr key={member.id} className="hover:bg-[#F6F4EE]">
            <td className="sticky left-0 z-[1] whitespace-nowrap bg-white px-2 py-0.5 font-semibold" title={member.id}>{member.name}</td>
            {groups.flatMap(group => group.photos.map(photo => <td key={photo.index} className="p-[1.5px]">
              <div className="size-3.5 border" title={`${member.name}，${photo.label}`} style={seen.has(photo.index) ? { backgroundColor: CATEGORY_COLORS[group.category], borderColor: CATEGORY_COLORS[group.category] } : { borderColor: '#16161522' }} />
            </td>))}
            <td className="px-2 text-right font-mono-tech">{member.count}</td>
          </tr>
        })}</tbody>
      </table>
    </div>
    <p className="text-[11px] leading-relaxed text-[#52514E]">每行是一位同学，每个活动列是一张检测到人脸的合照。实心格表示在这张照片中认出了该同学。出勤率按出镜合照数除以同类含人脸的合照数计算。劳育照片多为宿舍门牌，因此没有可统计的出勤列。遮挡、侧脸或后排小脸可能漏检，表中统计的是可识别的出镜记录。</p>
  </div>
}
