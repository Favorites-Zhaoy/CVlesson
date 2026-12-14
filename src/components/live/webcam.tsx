import { useCallback, useEffect, useLayoutEffect, useRef, useState, type ReactNode, type RefObject } from 'react'
import { errorText } from './shared'

function cameraError(cause: unknown) {
  const name = cause instanceof DOMException ? cause.name : ''
  if (name === 'NotAllowedError' || name === 'SecurityError') return '摄像头权限被拒绝：请在地址栏左侧的站点设置中允许使用摄像头，然后重新开启。'
  if (name === 'NotFoundError' || name === 'OverconstrainedError') return '没有找到可用的摄像头，请检查设备连接。'
  if (name === 'NotReadableError' || name === 'AbortError') return '摄像头正被其他程序占用（如会议软件），请关闭后重试。'
  return `无法打开摄像头：${errorText(cause)}`
}

export type Webcam = ReturnType<typeof useWebcam>

/**
 * 摄像头生命周期：start() 请求 640×480 前置画面；stop()、组件卸载或页面切到后台时逐个 track.stop()，
 * 释放硬件指示灯。getUserMedia 尚未返回时组件已卸载，也会在返回后立即关闭。
 */
export function useWebcam() {
  const video = useRef<HTMLVideoElement>(null)
  const stream = useRef<MediaStream | null>(null)
  const mounted = useRef(true)
  const [state, setState] = useState<'idle' | 'starting' | 'live' | 'error'>('idle')
  const [error, setError] = useState('')
  const release = useCallback(() => {
    stream.current?.getTracks().forEach(track => track.stop())
    stream.current = null
    if (video.current) video.current.srcObject = null
  }, [])
  const stop = useCallback((message = '') => {
    release()
    setState('idle')
    setError(message)
  }, [release])
  const start = useCallback(async () => {
    if (!navigator.mediaDevices?.getUserMedia) {
      setError(window.isSecureContext ? '当前浏览器不支持摄像头访问。' : '摄像头只能在 https 或 localhost 页面中使用。')
      setState('error')
      return
    }
    setState('starting')
    setError('')
    try {
      const media = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' }, audio: false })
      if (!mounted.current) { media.getTracks().forEach(track => track.stop()); return }
      release()
      stream.current = media
      const node = video.current
      if (node) {
        node.srcObject = media
        await node.play()
      }
      setState('live')
    } catch (cause) {
      release()
      if (mounted.current) { setError(cameraError(cause)); setState('error') }
    }
  }, [release])
  useEffect(() => {
    mounted.current = true
    const hide = () => { if (document.hidden && stream.current) stop('页面切到后台，已自动关闭摄像头；回到页面后可重新开启。') }
    document.addEventListener('visibilitychange', hide)
    return () => {
      mounted.current = false
      document.removeEventListener('visibilitychange', hide)
      release()
    }
  }, [release, stop])
  return { video, state, error, start, stop }
}

const frameCanvas = typeof document === 'undefined' ? null : document.createElement('canvas')

/** 从 <video> 截取一帧，长边缩到 maxSide 后编码为 JPEG data URL。 */
export function captureFrame(video: HTMLVideoElement, maxSide = 480, quality = 0.72) {
  if (!frameCanvas || !video.videoWidth) return null
  const scale = Math.min(1, maxSide / Math.max(video.videoWidth, video.videoHeight))
  frameCanvas.width = Math.round(video.videoWidth * scale)
  frameCanvas.height = Math.round(video.videoHeight * scale)
  const context = frameCanvas.getContext('2d')
  if (!context) return null
  context.drawImage(video, 0, 0, frameCanvas.width, frameCanvas.height)
  return { url: frameCanvas.toDataURL('image/jpeg', quality), width: frameCanvas.width, height: frameCanvas.height }
}

/**
 * 串行推理循环：上一帧请求返回之前绝不发送下一帧（inFlight 防堆积）；
 * 页面不可见时空转，step 抛错时停止循环并交给 onError。
 */
export function useSerialLoop(active: boolean, step: () => Promise<void>, onError: (error: unknown) => void) {
  const stepRef = useRef(step)
  const errorRef = useRef(onError)
  const inFlight = useRef(false)
  useLayoutEffect(() => { stepRef.current = step; errorRef.current = onError })
  useEffect(() => {
    if (!active) return
    let alive = true
    let frame = 0
    const tick = async () => {
      if (!alive) return
      if (!inFlight.current && !document.hidden) {
        inFlight.current = true
        try {
          await stepRef.current()
        } catch (error) {
          alive = false
          errorRef.current(error)
        } finally {
          inFlight.current = false
        }
      }
      if (alive) frame = window.requestAnimationFrame(() => void tick())
    }
    void tick()
    return () => { alive = false; window.cancelAnimationFrame(frame) }
  }, [active])
  return inFlight
}

/** 指数滑动平均的帧率与单帧往返耗时。 */
export function useRateMeter() {
  const last = useRef(0)
  const [stats, setStats] = useState({ fps: 0, ms: 0, frames: 0 })
  const tick = useCallback((ms: number) => {
    const now = performance.now()
    const gap = last.current ? now - last.current : 0
    last.current = now
    setStats(previous => ({
      fps: gap > 0 ? (previous.fps ? previous.fps * 0.8 + (1000 / gap) * 0.2 : 1000 / gap) : previous.fps,
      ms: previous.ms ? previous.ms * 0.8 + ms * 0.2 : ms,
      frames: previous.frames + 1,
    }))
  }, [])
  const reset = useCallback(() => { last.current = 0; setStats({ fps: 0, ms: 0, frames: 0 }) }, [])
  return { stats, tick, reset }
}

/** 摄像头画面 + 透明叠加画布；画布像素尺寸由调用方设为视频分辨率，CSS 尺寸随容器缩放。 */
export function WebcamStage({ webcam, overlay, idleText, children }: {
  webcam: Webcam; overlay?: RefObject<HTMLCanvasElement | null>; idleText: string; children?: ReactNode
}) {
  const live = webcam.state === 'live'
  return <div className="relative aspect-[4/3] w-full overflow-hidden border-[1.5px] border-[#161615] bg-[#161615]">
    <video ref={webcam.video} muted playsInline className={`absolute inset-0 size-full object-contain ${live ? '' : 'invisible'}`} />
    {overlay && <canvas ref={overlay} className={`pointer-events-none absolute inset-0 size-full object-contain ${live ? '' : 'invisible'}`} />}
    {!live && <div className="absolute inset-0 flex items-center justify-center p-6 text-center text-xs leading-relaxed text-[#CFC9B8]">
      {webcam.state === 'starting' ? '正在请求摄像头权限…' : idleText}
    </div>}
    {children}
  </div>
}

/** 叠加画布与视频帧保持同一像素坐标系，返回 2D 上下文（尺寸变化时重设画布）。 */
export function overlayContext(canvas: HTMLCanvasElement | null, width: number, height: number) {
  if (!canvas) return null
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width
    canvas.height = height
  }
  const context = canvas.getContext('2d')
  context?.clearRect(0, 0, width, height)
  return context
}
