import { useEffect, useRef } from 'react'

interface Curve {
  label: string
  color: string
  values: Array<number | null>
  dashed?: boolean
}

export function TimelineCanvas({ label, curves, index, fps, max, unit = '', onSeek }: {
  label: string; curves: Curve[]; index: number; fps: number; max: number; unit?: string; onSeek?: (index: number) => void
}) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const length = curves[0]?.values.length ?? 0
  const left = 45, right = 815
  const x = (frame: number) => left + (right - left) * frame / Math.max(1, length - 1)

  useEffect(() => {
    const context = canvas.current?.getContext('2d')
    if (!context) return
    const y = (value: number) => 12 + 116 * (1 - value / max)
    context.clearRect(0, 0, 840, 154)
    context.font = '12px monospace'
    context.fillStyle = '#52514E'
    context.strokeStyle = '#D6D2C7'
    context.lineWidth = 1
    for (const value of [0, max / 3, max * 2 / 3, max]) {
      context.fillText(`${Number(value.toFixed(2))}${unit}`, 4, y(value) + 4)
      context.beginPath()
      context.moveTo(left, y(value))
      context.lineTo(right, y(value))
      context.stroke()
    }
    const lastFrame = Math.max(0, length - 1)
    for (const frame of [0, lastFrame / 3, lastFrame * 2 / 3, lastFrame]) {
      context.fillText(`${(frame / fps).toFixed(1)} s`, Math.min(right - 32, x(frame)), 148)
    }
    for (const curve of curves) {
      context.beginPath()
      context.strokeStyle = curve.color
      context.lineWidth = 2
      context.setLineDash(curve.dashed ? [5, 4] : [])
      curve.values.forEach((value, frame) => {
        if (value == null) return
        if (frame === 0 || curve.values[frame - 1] == null) context.moveTo(x(frame), y(value))
        else context.lineTo(x(frame), y(value))
      })
      context.stroke()
    }
    context.setLineDash([])
    context.beginPath()
    context.strokeStyle = '#161615'
    context.lineWidth = 1.5
    context.moveTo(x(index), 8)
    context.lineTo(x(index), 132)
    context.stroke()
  })

  return <div className="min-w-0 space-y-2">
    <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs">
      <strong>{label}</strong>
      {curves.map(curve => <span key={curve.label} className="inline-flex items-center gap-1.5">
        <span className="w-4 border-t-2" style={{ borderColor: curve.color, borderStyle: curve.dashed ? 'dashed' : 'solid' }} />
        {curve.label}
      </span>)}
    </div>
    <canvas ref={canvas} width={840} height={154} role="img" aria-label={label}
      className={`block w-full border border-[#161615]/30 bg-white ${onSeek ? 'cursor-crosshair' : ''}`}
      onClick={onSeek ? event => {
        const rect = event.currentTarget.getBoundingClientRect()
        const position = ((event.clientX - rect.left) * 840 / rect.width - left) / (right - left)
        onSeek(Math.round(Math.max(0, Math.min(1, position)) * Math.max(0, length - 1)))
      } : undefined} />
  </div>
}
