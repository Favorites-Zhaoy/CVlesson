import { useState } from 'react'

export function MetricTile({
  label,
  value,
  sub,
  accent = 'ink',
}: {
  label: string
  value: string | number
  sub?: string
  accent?: 'ink' | 'cobalt' | 'signal' | 'positive'
}) {
  const colorMap = {
    ink: 'text-[#161615]',
    cobalt: 'text-[#1D4ED8]',
    signal: 'text-[#FF4D00]',
    positive: 'text-[#059669]',
  }
  return (
    <div className="bg-[#F6F4EE] border border-[#161615] px-3.5 py-2.5">
      <div className="font-mono-tech text-[10px] uppercase tracking-wider text-[#52514E]">
        {label}
      </div>
      <div className={`font-mono-tech text-lg font-bold mt-0.5 ${colorMap[accent]}`}>
        {value}
      </div>
      {sub && <div className="text-[11px] text-[#52514E] mt-0.5">{sub}</div>}
    </div>
  )
}

export interface SeriesItem {
  name: string
  color: string
  dashed?: boolean
  /** false：只画散点（如带噪声观测）。 */
  line?: boolean
  dots?: boolean
  /** y 为 null 时折线断开（如遮挡缺测）。 */
  values: { x: number; y: number | null }[]
}

export function LineChartSVG({
  title,
  yLabel,
  xLabel = 'Epoch',
  series,
  height = 210,
  bands = [],
  yMin,
  yMax,
}: {
  title: string
  yLabel: string
  xLabel?: string
  series: SeriesItem[]
  height?: number
  bands?: { from: number; to: number; label: string; color?: string }[]
  yMin?: number
  yMax?: number
}) {
  const allPts = series.flatMap((s) => s.values.filter((p): p is { x: number; y: number } => p.y !== null))
  if (allPts.length === 0) return null

  const minX = Math.min(...allPts.map((p) => p.x))
  const maxX = Math.max(...allPts.map((p) => p.x))
  const rawMinY = Math.min(...allPts.map((p) => p.y))
  const rawMaxY = Math.max(...allPts.map((p) => p.y))
  const padY = Math.max((rawMaxY - rawMinY) * 0.12, 0.05)
  const minY = yMin ?? Math.max(0, rawMinY - padY)
  const maxY = yMax ?? rawMaxY + padY

  const W = 480
  const H = height
  const padL = 48
  const padR = 16
  const padT = 18
  const padB = 34
  const plotW = W - padL - padR
  const plotH = H - padT - padB

  const sx = (x: number) => padL + ((x - minX) / Math.max(maxX - minX, 1e-6)) * plotW
  const sy = (y: number) => padT + plotH - ((y - minY) / Math.max(maxY - minY, 1e-6)) * plotH

  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((t) => minY + t * (maxY - minY))
  const xTicks = series[0]?.values.filter((_, i, arr) => i === 0 || i === arr.length - 1 || i % Math.max(1, Math.floor(arr.length / 4)) === 0) ?? []

  return (
    <div className="bg-[#FFFFFF] border border-[#161615] p-3">
      <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
        <span className="font-mono-tech text-xs font-bold text-[#161615]">{title}</span>
        <div className="flex flex-wrap items-center gap-3">
          {series.map((s) => (
            <span key={s.name} className="inline-flex items-center gap-1.5 text-[11px] text-[#52514E]">
              {s.line === false ? (
                <span className="w-2 h-2 rounded-full inline-block" style={{ backgroundColor: s.color }} />
              ) : (
                <span
                  className="w-3.5 h-0.5 inline-block"
                  style={{
                    backgroundColor: s.dashed ? 'transparent' : s.color,
                    borderTop: s.dashed ? `2px dashed ${s.color}` : 'none',
                  }}
                />
              )}
              {s.name}
            </span>
          ))}
          {bands.map((b) => (
            <span key={b.label} className="inline-flex items-center gap-1.5 text-[11px] text-[#52514E]">
              <span className="w-3 h-2.5 inline-block" style={{ backgroundColor: b.color ?? 'rgba(124,122,116,0.22)' }} />
              {b.label}
            </span>
          ))}
        </div>
      </div>

      <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto block">
        {bands.map((b) => (
          <rect
            key={b.label}
            x={sx(b.from)}
            y={padT}
            width={Math.max(1, sx(b.to) - sx(b.from))}
            height={plotH}
            fill={b.color ?? 'rgba(124,122,116,0.22)'}
          />
        ))}
        {yTicks.map((yt, idx) => (
          <g key={idx}>
            <line
              x1={padL}
              x2={W - padR}
              y1={sy(yt)}
              y2={sy(yt)}
              stroke="#161615"
              strokeOpacity={0.12}
              strokeDasharray="3 3"
            />
            <text
              x={padL - 6}
              y={sy(yt) + 3}
              textAnchor="end"
              className="fill-[#52514E] font-mono-tech"
              fontSize="9.5"
            >
              {Math.abs(yt) >= 10 ? yt.toFixed(0) : yt.toFixed(2)}
            </text>
          </g>
        ))}

        {/* Axes */}
        <line x1={padL} x2={padL} y1={padT} y2={H - padB} stroke="#161615" strokeWidth="1.2" />
        <line x1={padL} x2={W - padR} y1={H - padB} y2={H - padB} stroke="#161615" strokeWidth="1.2" />

        {xTicks.map((p, idx) => (
          <text
            key={idx}
            x={sx(p.x)}
            y={H - padB + 14}
            textAnchor="middle"
            className="fill-[#52514E] font-mono-tech"
            fontSize="9.5"
          >
            {p.x}
          </text>
        ))}
        <text
          x={padL + plotW / 2}
          y={H - 4}
          textAnchor="middle"
          className="fill-[#52514E] font-mono-tech"
          fontSize="9.5"
        >
          {xLabel}
        </text>
        <text
          x={12}
          y={padT + plotH / 2}
          textAnchor="middle"
          transform={`rotate(-90 12 ${padT + plotH / 2})`}
          className="fill-[#52514E] font-mono-tech"
          fontSize="9.5"
        >
          {yLabel}
        </text>

        {series.map((s) => {
          let d = ''
          let pen = false
          for (const p of s.values) {
            if (p.y === null) { pen = false; continue }
            d += `${pen ? 'L' : 'M'} ${sx(p.x).toFixed(1)} ${sy(p.y).toFixed(1)} `
            pen = true
          }
          const radius = s.line === false ? 2.6 : s.values.length > 60 ? 1.4 : 2.8
          return (
            <g key={s.name}>
              {s.line !== false && (
                <path
                  d={d}
                  fill="none"
                  stroke={s.color}
                  strokeWidth={s.values.length > 60 ? 1.8 : 2.2}
                  strokeDasharray={s.dashed ? '5 3' : undefined}
                />
              )}
              {s.dots !== false && s.values.map((p, idx) => p.y === null ? null : (
                <circle key={idx} cx={sx(p.x)} cy={sy(p.y)} r={radius} fill={s.color} fillOpacity={s.line === false ? 0.75 : 1} />
              ))}
            </g>
          )
        })}
      </svg>
    </div>
  )
}

export function HorizontalBarList({
  items,
  unit = '%',
  maxVal,
}: {
  items: { label: string; value: number; sub?: string; highlight?: boolean; color?: string }[]
  unit?: string
  maxVal?: number
}) {
  const max = maxVal ?? Math.max(...items.map((i) => i.value), 1)
  return (
    <div className="space-y-2.5">
      {items.map((item) => {
        const pct = Math.max(2, Math.min(100, (item.value / max) * 100))
        const barColor = item.color ?? (item.highlight ? '#FF4D00' : '#1D4ED8')
        return (
          <div key={item.label}>
            <div className="flex items-center justify-between text-xs mb-1 gap-2">
              <span className={`truncate ${item.highlight ? 'font-bold text-[#161615]' : 'text-[#52514E]'}`}>
                {item.label}
                {item.sub && <span className="ml-1.5 font-mono-tech text-[10px] text-[#7C7A74]">({item.sub})</span>}
              </span>
              <span className="font-mono-tech font-bold text-[#161615] shrink-0">
                {item.value}
                {unit}
              </span>
            </div>
            <div className="h-3 bg-[#ECE8DD] border border-[#161615]/60 overflow-hidden">
              <div className="h-full transition-all duration-300" style={{ width: `${pct}%`, backgroundColor: barColor }} />
            </div>
          </div>
        )
      })}
    </div>
  )
}

export function ConfusionMatrixView({
  labels,
  matrix,
  title,
}: {
  labels: string[]
  matrix: number[][]
  title?: string
}) {
  const [hovered, setHovered] = useState<{ r: number; c: number; v: number } | null>(null)
  const maxVal = Math.max(...matrix.flat(), 1)

  return (
    <div className="bg-[#FFFFFF] border border-[#161615] p-3">
      <div className="flex items-center justify-between mb-2">
        <span className="font-mono-tech text-xs font-bold text-[#161615]">{title ?? '混淆矩阵'}</span>
        <span className="font-mono-tech text-[11px] text-[#52514E]">
          {hovered
            ? `真实: ${labels[hovered.r]} → 预测: ${labels[hovered.c]} (${hovered.v})`
            : '悬停单元格查看真实/预测统计'}
        </span>
      </div>
      <div className="overflow-x-auto">
        <table className="border-collapse text-[10px] font-mono-tech mx-auto">
          <thead>
            <tr>
              <th className="p-1 text-[#7C7A74] text-left">GT\Pred</th>
              {labels.map((l) => (
                <th key={l} className="p-1 text-[#52514E] font-medium max-w-[54px] truncate" title={l}>
                  {l.slice(0, 6)}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {matrix.map((row, r) => (
              <tr key={r}>
                <td className="p-1 pr-2 font-semibold text-[#161615] whitespace-nowrap">{labels[r].slice(0, 8)}</td>
                {row.map((v, c) => {
                  const alpha = v === 0 ? 0.03 : 0.15 + 0.85 * (v / maxVal)
                  const isDiag = r === c
                  const bg = isDiag
                    ? `rgba(29, 78, 216, ${alpha.toFixed(2)})`
                    : v > 0
                      ? `rgba(244, 63, 94, ${Math.min(0.85, alpha).toFixed(2)})`
                      : '#F6F4EE'
                  const textCol = alpha > 0.55 && (isDiag || v > 0) ? '#FFFFFF' : '#161615'
                  return (
                    <td
                      key={c}
                      onMouseEnter={() => setHovered({ r, c, v })}
                      onMouseLeave={() => setHovered(null)}
                      style={{ backgroundColor: bg, color: textCol }}
                      className="w-7 h-7 text-center border border-[#161615]/15 cursor-crosshair select-none"
                    >
                      {v}
                    </td>
                  )
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}
