import { useEffect, useRef, useState, type ReactNode } from 'react'
import { expImgUrl, fetchExperimentJson, postJson, type ExperimentChapter } from '../../lib/api'
import type { Box, Point } from '../../types/advancedExperiments'

export const labButton = 'rounded-none border border-[#161615] bg-white px-3 py-2 text-xs font-bold text-[#161615] hover:bg-[#ECE8DD] disabled:cursor-not-allowed disabled:opacity-40 aria-pressed:bg-[#161615] aria-pressed:text-white'
export const chipButton = 'border px-2.5 py-1 font-mono-tech text-[11px] cursor-pointer disabled:cursor-not-allowed disabled:opacity-40 border-[#161615]/35 bg-[#F6F4EE] text-[#161615] aria-pressed:border-[#161615] aria-pressed:bg-[#161615] aria-pressed:text-[#F6F4EE]'
export const field = 'w-full rounded-none border border-[#161615]/50 bg-white px-3 py-2 text-sm'
export const acceptImages = 'image/jpeg,image/png,image/webp,image/bmp'

export function errorText(error: unknown) {
  return error instanceof Error ? error.message : String(error)
}

export async function readImageFile(file: File) {
  if (file.size > 8 * 1024 * 1024) throw new Error('图片大小上限为 8 MiB')
  return new Promise<string>((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => resolve(String(reader.result))
    reader.onerror = () => reject(new Error('无法读取图片'))
    reader.readAsDataURL(file)
  })
}

export async function urlToDataUrl(url: string, signal?: AbortSignal): Promise<string> {
  const response = await fetch(url, { signal })
  if (!response.ok) throw new Error('无法读取样例图')
  const blob = await response.blob()
  return new Promise((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => resolve(String(reader.result))
    reader.onerror = () => reject(new Error('无法读取样例图'))
    reader.readAsDataURL(blob)
  })
}

export function ExperimentResource<T>({ chapter, filename = 'metrics.json', children }: { chapter: ExperimentChapter; filename?: string; children: (value: T) => ReactNode }) {
  const [state, setState] = useState<{ data?: T; error?: string }>({})
  const [attempt, setAttempt] = useState(0)
  useEffect(() => {
    const request = new AbortController()
    setState({})
    fetchExperimentJson<T>(chapter, filename, request.signal).then(data => setState({ data })).catch(error => {
      if (!request.signal.aborted) setState({ error: errorText(error) })
    })
    return () => request.abort()
  }, [chapter, filename, attempt])
  if (state.error) return <div role="alert" className="text-sm">{state.error} <button type="button" className={labButton} onClick={() => setAttempt(value => value + 1)}>重试</button></div>
  if (!state.data) return <div role="status" className="p-4 text-sm text-[#52514E]">正在读取实验结果…</div>
  return children(state.data)
}

/** 实验台顶部的模式切换栏。 */
export function ModeTabs<T extends string>({ modes, value, onChange, label }: {
  modes: ReadonlyArray<{ id: T; label: string; hint?: string; disabled?: boolean }>; value: T; onChange: (value: T) => void; label: string
}) {
  return <div role="tablist" aria-label={label} className="flex flex-wrap gap-2">
    {modes.map(mode => <button key={mode.id} type="button" role="tab" aria-selected={value === mode.id} disabled={mode.disabled} onClick={() => onChange(mode.id)}
      className={`border-[1.5px] px-3.5 py-2 text-left text-xs font-bold disabled:cursor-not-allowed disabled:opacity-45 ${value === mode.id
        ? 'border-[#161615] bg-[#161615] text-[#F6F4EE] shadow-[2px_2px_0_0_#FF4D00]' : 'border-[#161615]/40 bg-white text-[#161615] hover:border-[#161615]'}`}>
      {mode.label}
      {mode.hint && <span className={`block font-mono-tech text-[10px] font-normal ${value === mode.id ? 'text-[#CFC9B8]' : 'text-[#52514E]'}`}>{mode.hint}</span>}
    </button>)}
  </div>
}

/** 导出 CSV：UTF-8 BOM 便于 Excel 打开；以 = + - @ 开头的单元格加前缀，防止公式注入。 */
export function downloadCsv(rows: Array<Array<string | number | boolean>>, filename: string) {
  const csv = rows.map(row => row.map(value => {
    const cell = String(value)
    return `"${(/^[=+\-@\t\r]/.test(cell) ? `'${cell}` : cell).replaceAll('"', '""')}"`
  }).join(',')).join('\r\n')
  const url = URL.createObjectURL(new Blob(['﻿', csv], { type: 'text/csv;charset=utf-8' }))
  downloadUrl(url, filename)
  window.setTimeout(() => URL.revokeObjectURL(url), 1000)
}

export function downloadUrl(url: string, filename: string) {
  const anchor = document.createElement('a')
  anchor.href = url
  anchor.download = filename
  anchor.click()
}

/** 小标题 + 引擎徽章：区分浏览器离线引擎与后端推理。 */
export function EngineBadge({ online, offlineText = '浏览器离线引擎', onlineText = '本机后端推理' }: { online: boolean; offlineText?: string; onlineText?: string }) {
  return <span className={`inline-flex items-center gap-1.5 border px-2 py-0.5 font-mono-tech text-[10px] font-semibold ${online ? 'border-[#059669] bg-[#059669]/10 text-[#047857]' : 'border-[#1D4ED8] bg-[#1D4ED8]/10 text-[#1D4ED8]'}`}>
    <span className={`size-1.5 rounded-full ${online ? 'bg-[#10B981]' : 'bg-[#1D4ED8]'}`} />{online ? onlineText : offlineText}
  </span>
}

export function StatusLine({ busy, error, children }: { busy?: string; error?: string; children?: ReactNode }) {
  return <>
    {busy && <p role="status" className="text-xs font-mono-tech text-[#1D4ED8]">{busy}</p>}
    {error && <p role="alert" className="border border-[#F43F5E] bg-[#F43F5E]/10 px-3 py-2 text-xs font-semibold text-[#B42318]">{error}</p>}
    {children}
  </>
}

export function strokePath(context: CanvasRenderingContext2D, points: Point[], close = false) {
  context.beginPath()
  points.forEach(([x, y], index) => index === 0 ? context.moveTo(x, y) : context.lineTo(x, y))
  if (close) context.closePath()
  context.stroke()
}

/** 在图像上用百分比定位叠加检测框。 */
export function BoxOverlay({ src, width, height, boxes, alt, className = '' }: {
  src: string; width: number; height: number; alt: string; className?: string
  boxes: Array<{ box: Box; title?: string; color: string; dashed?: boolean; thick?: boolean; marker?: string }>
}) {
  const place = ([x1, y1, x2, y2]: Box) => ({ left: `${x1 / width * 100}%`, top: `${y1 / height * 100}%`, width: `${(x2 - x1) / width * 100}%`, height: `${(y2 - y1) / height * 100}%` })
  return <div className={`relative overflow-hidden border border-[#161615]/40 bg-[#ECE8DD] ${className}`}>
    <img src={src} alt={alt} className="block w-full" />
    {boxes.map(({ box, title, color, dashed, thick, marker }, index) => (
      <div key={index} className={`pointer-events-none absolute ${thick && marker ? 'z-10 outline outline-1 outline-white' : ''}`} style={{ ...place(box), border: `${thick ? 3 : 2}px ${dashed ? 'dashed' : 'solid'} ${color}` }}>
        {title && <span className={`absolute start-0 top-0 max-w-[min(30vw,10rem)] truncate px-1 text-[9px] font-semibold text-white ${marker && box[1] < height * .06 ? '' : '-translate-y-full'}`} style={{ backgroundColor: color }}>{title}</span>}
        {marker && <span className="absolute left-1/2 top-1/2 flex -translate-x-[6px] -translate-y-1/2 items-center gap-0.5 font-mono-tech text-[10px] font-bold text-white">
          <span className="relative size-3 shrink-0 drop-shadow-[0_0_1px_#161615] before:absolute before:left-1/2 before:h-full before:w-px before:bg-white after:absolute after:top-1/2 after:h-px after:w-full after:bg-white" />
          <span className="bg-[#161615] px-0.5">{marker}</span>
        </span>}
      </div>
    ))}
  </div>
}

/** 预加载视频背景帧，供 Canvas 同步绘制。 */
export function useFrameImages(urls: string[] | undefined) {
  const images = useRef<HTMLImageElement[]>([])
  const [loaded, setLoaded] = useState(0)
  useEffect(() => {
    if (!urls?.length) { images.current = []; setLoaded(0); return }
    let alive = true
    let count = 0
    setLoaded(0)
    images.current = urls.map(url => {
      const image = new Image()
      image.decoding = 'async'
      image.onload = () => { if (alive) setLoaded(++count) }
      image.src = url
      return image
    })
    return () => { alive = false }
  }, [urls])
  return { images, loaded }
}

export function frameUrls(chapter: ExperimentChapter, folder: string, count: number) {
  return Array.from({ length: count }, (_, index) => expImgUrl(chapter, `${folder}/f_${String(index).padStart(3, '0')}.jpg`))
}

export function usePlayback(length: number, fps: number) {
  const [index, setIndex] = useState(0)
  const [playing, setPlaying] = useState(false)
  useEffect(() => {
    if (!playing || length < 2) return
    const timer = window.setInterval(() => setIndex(value => (value + 1) % length), 1000 / fps)
    return () => window.clearInterval(timer)
  }, [length, fps, playing])
  useEffect(() => { setIndex(value => Math.min(value, Math.max(0, length - 1))) }, [length])
  return { index, setIndex, playing, setPlaying }
}

export function Playback({ length, fps, player, caption }: { length: number; fps: number; player: ReturnType<typeof usePlayback>; caption: string }) {
  return <div className="flex flex-wrap items-center gap-3">
    <button className={labButton} type="button" onClick={() => player.setPlaying(!player.playing)}>{player.playing ? '暂停' : '播放'}</button>
    <button className={labButton} type="button" onClick={() => { player.setPlaying(false); player.setIndex(Math.max(0, player.index - 1)) }}>上一帧</button>
    <button className={labButton} type="button" onClick={() => { player.setPlaying(false); player.setIndex(Math.min(length - 1, player.index + 1)) }}>下一帧</button>
    <input type="range" className="bp-slider min-w-36 flex-1" aria-label="播放位置" min={0} max={length - 1} value={player.index} onChange={event => { player.setPlaying(false); player.setIndex(Number(event.target.value)) }} />
    <span className="font-mono-tech text-xs">{(player.index / fps).toFixed(2)} s · {caption}</span>
  </div>
}

function mediaEvent(video: HTMLVideoElement, event: 'loadeddata' | 'seeked') {
  return new Promise<void>((resolve, reject) => {
    function cleanup() {
      video.removeEventListener(event, finish)
      video.removeEventListener('error', fail)
      window.clearTimeout(timeout)
    }
    function finish() { cleanup(); resolve() }
    function fail() { cleanup(); reject(new Error('浏览器无法读取此视频')) }
    const timeout = window.setTimeout(fail, 8000)
    video.addEventListener(event, finish)
    video.addEventListener('error', fail)
  })
}

export async function sampleVideo(file: File, progress: (count: number) => void, fps = 5, signal?: AbortSignal) {
  if (file.size > 30 * 1024 * 1024) throw new Error('请选择 30 MiB 以内的视频')
  const url = URL.createObjectURL(file)
  const video = document.createElement('video')
  try {
    const loaded = mediaEvent(video, 'loadeddata')
    video.muted = true
    video.preload = 'auto'
    video.src = url
    await loaded
    if (!Number.isFinite(video.duration) || video.duration <= 0 || video.duration > 15.01) throw new Error('请选择 15 秒以内的视频')
    const scale = Math.min(1, 640 / Math.max(video.videoWidth, video.videoHeight))
    const canvas = document.createElement('canvas')
    canvas.width = Math.round(video.videoWidth * scale)
    canvas.height = Math.round(video.videoHeight * scale)
    if (Math.min(canvas.width, canvas.height) < 16) throw new Error('视频宽度或高度过小')
    const context = canvas.getContext('2d')
    if (!context) throw new Error('浏览器无法生成采样帧')
    const frames: string[] = []
    for (let index = 0; index < Math.min(15 * fps, Math.ceil(video.duration * fps)); index++) {
      signal?.throwIfAborted()
      if (index > 0) {
        const seek = mediaEvent(video, 'seeked')
        video.currentTime = index / fps
        await seek
      }
      context.drawImage(video, 0, 0, canvas.width, canvas.height)
      frames.push(canvas.toDataURL('image/jpeg', 0.72))
      progress(index + 1)
    }
    return { frames, fps, duration: video.duration, width: canvas.width, height: canvas.height }
  } finally {
    video.removeAttribute('src')
    video.load()
    URL.revokeObjectURL(url)
  }
}

/** 课程样例回放 + 本机短视频上传（浏览器 5 FPS 采样后交给后端）。 */
export function SequenceUpload<T>({ baseline, baselineFrames, endpoint, ready, notReady, children }: {
  baseline: T; baselineFrames?: string[]; endpoint: string; ready: boolean; notReady: string
  children: (replay: T, frames: string[] | undefined, uploaded: boolean) => ReactNode
}) {
  const [uploaded, setUploaded] = useState<{ replay: T; frames: string[] } | null>(null)
  const [revision, setRevision] = useState(0)
  const [status, setStatus] = useState('')
  const [error, setError] = useState('')
  async function process(file: File) {
    setStatus('正在读取视频…')
    setError('')
    try {
      const data = await sampleVideo(file, count => setStatus(`已采样 ${count} 帧…`))
      setStatus('本机后端正在逐帧推理…')
      const result = await postJson<T>(endpoint, { frames: data.frames, fps: data.fps })
      setUploaded({ replay: result, frames: data.frames })
      setRevision(value => value + 1)
    } catch (cause) {
      setError(errorText(cause))
    } finally {
      setStatus('')
    }
  }
  return <div className="space-y-4">
    <div className="flex flex-wrap items-center gap-3 border border-[#161615]/25 bg-[#F6F4EE] px-3 py-2">
      <label className="text-xs font-semibold">上传 15 秒内短视频实测
        <input type="file" accept="video/mp4,video/webm,video/quicktime" disabled={!ready || !!status} className="ml-2 max-w-full text-xs disabled:opacity-40" onChange={event => {
          const file = event.currentTarget.files?.[0]
          event.currentTarget.value = ''
          if (file) void process(file)
        }} />
      </label>
      {uploaded && <button type="button" className={labButton} disabled={!!status} onClick={() => { setUploaded(null); setRevision(value => value + 1) }}>恢复课程视频</button>}
      <span className="text-[11px] text-[#52514E]">{ready ? '浏览器按 5 FPS 采样（最多 75 帧），原视频不离开本机。' : notReady}</span>
    </div>
    <StatusLine busy={status} error={error} />
    <div key={revision}>{children(uploaded?.replay ?? baseline, uploaded?.frames ?? baselineFrames, !!uploaded)}</div>
  </div>
}
