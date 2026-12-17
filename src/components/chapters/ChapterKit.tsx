import type { ReactNode } from 'react'
import { expImgUrl, type ExperimentChapter } from '../../lib/api'

export type ChapterTab = 'basic' | 'lab' | 'upgrade' | 'live'

export function ChapterTabs({ tab, onChange, items }: { tab: ChapterTab; onChange: (tab: ChapterTab) => void; items: Array<{ id: ChapterTab; label: string; desc: string }> }) {
  return <div className="flex flex-wrap gap-2 border-b-[1.5px] border-[#161615] pb-3" role="tablist" aria-label="章节栏目">
    {items.map(item => <button key={item.id} type="button" role="tab" aria-selected={tab === item.id} onClick={() => onChange(item.id)}
      className={`cursor-pointer border-[1.5px] px-4 py-2 text-left transition-all ${tab === item.id
        ? 'border-[#161615] bg-[#161615] text-[#F6F4EE] shadow-[3px_3px_0_0_#FF4D00]'
        : 'border-[#161615]/40 bg-[#FFFFFF] text-[#161615] hover:border-[#161615]'}`}>
      <div className="text-xs font-bold sm:text-sm">{item.label}</div>
      <div className={`mt-0.5 font-mono-tech text-[10px] ${tab === item.id ? 'text-[#CFC9B8]' : 'text-[#52514E]'}`}>{item.desc}</div>
    </button>)}
  </div>
}

export function PrincipleNote({ title, children }: { title: string; children: ReactNode }) {
  return <div className="border border-[#161615]/30 bg-[#ECE8DD]/65 px-4 py-2.5 text-xs leading-relaxed text-[#52514E]">
    <strong className="text-[#161615]">{title}：</strong>{children}
  </div>
}

export function AnalysisNote({ title = '实验结果分析', children }: { title?: string; children: ReactNode }) {
  return <div className="border-y border-r border-l-4 border-[#161615]/40 border-l-[#1D4ED8] bg-[#F6F4EE] px-4 py-3 text-xs leading-relaxed text-[#161615]">
    <div className="mb-2 font-mono-tech text-[11px] font-bold text-[#1D4ED8]">[{title}]</div>
    <ol className="list-outside list-[analysis-circled] space-y-1.5 pl-5 text-[#52514E] marker:font-bold marker:text-[#1D4ED8]">{children}</ol>
  </div>
}

/** 通栏或栏内图片：白底黑框，标题在上、说明在下。 */
export function Figure({ chapter, file, title, caption, alt, className = '', imgClass = 'w-full' }: {
  chapter: ExperimentChapter; file: string; title?: string; caption?: ReactNode; alt: string; className?: string; imgClass?: string
}) {
  return <figure className={`flex flex-col gap-2 ${className}`}>
    {title && <div className="font-mono-tech text-xs font-bold text-[#161615]">{title}</div>}
    <div className="flex flex-1 items-center justify-center border border-[#161615] bg-white p-2">
      <img src={expImgUrl(chapter, file)} alt={alt} loading="lazy" className={`block ${imgClass}`} />
    </div>
    {caption && <figcaption className="text-xs leading-relaxed text-[#52514E]">{caption}</figcaption>}
  </figure>
}

export function DataTable({ label, columns, rows, highlight, wrapCells = false }: {
  label: string; columns: string[]; rows: Array<Array<ReactNode>>; highlight?: number; wrapCells?: boolean
}) {
  const cellWrapping = wrapCells ? 'whitespace-normal [overflow-wrap:anywhere]' : 'whitespace-nowrap'
  return <div className="overflow-x-auto border border-[#161615]">
    <table aria-label={label} className="w-full border-collapse text-left text-xs tabular-nums">
      <thead className="bg-[#ECE8DD]"><tr>{columns.map(column => <th key={column} scope="col" className={cellWrapping + ' border-b border-[#161615] px-2.5 py-2 font-mono-tech text-[11px]'}>{column}</th>)}</tr></thead>
      <tbody>{rows.map((row, index) => <tr key={index} className={`border-b border-[#161615]/15 last:border-0 ${index === highlight ? 'bg-[#FF4D00]/8 font-semibold' : 'bg-white'}`}>
        {row.map((cell, column) => column === 0
          ? <th key={column} scope="row" className={cellWrapping + ' px-2.5 py-1.5 text-left font-semibold'}>{cell}</th>
          : <td key={column} className={cellWrapping + ' px-2.5 py-1.5'}>{cell}</td>)}
      </tr>)}</tbody>
    </table>
  </div>
}

/** 方法对照卡：标题、要点列表、代表模型。 */
export function ParadigmCard({ tone, title, subtitle, points, footer }: { tone: 'cobalt' | 'signal' | 'positive' | 'ink'; title: string; subtitle: string; points: string[]; footer?: string }) {
  const colors = { cobalt: '#1D4ED8', signal: '#FF4D00', positive: '#059669', ink: '#161615' }
  return <div className="flex flex-col gap-2 border border-[#161615] bg-white p-4" style={{ borderTop: `4px solid ${colors[tone]}` }}>
    <div className="font-mono-tech text-xs font-bold" style={{ color: colors[tone] }}>{title}</div>
    <div className="text-sm font-bold text-[#161615]">{subtitle}</div>
    <ul className="flex-1 list-disc space-y-1 pl-4 text-xs leading-relaxed text-[#52514E]">{points.map(point => <li key={point}>{point}</li>)}</ul>
    {footer && <div className="border-t border-[#161615]/15 pt-2 font-mono-tech text-[10.5px] text-[#52514E]">{footer}</div>}
  </div>
}

export const pct = (value: number, digits = 2) => `${(100 * value).toFixed(digits)}%`
export const pp = (after: number, before: number) => `${after - before >= 0 ? '+' : ''}${(100 * (after - before)).toFixed(2)} 个百分点`
/** 正文用：不带正负号的百分点差值。 */
export const gain = (after: number, before: number) => `${Math.abs(100 * (after - before)).toFixed(2)} 个百分点`
