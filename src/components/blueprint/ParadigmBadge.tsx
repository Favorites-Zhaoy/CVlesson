import type { Paradigm } from '../../types/curriculum'

interface ParadigmBadgeProps {
  paradigm: Paradigm
  compact?: boolean
}

export function ParadigmBadge({ paradigm, compact = false }: ParadigmBadgeProps) {
  if (paradigm === 'classical') {
    return (
      <span className="inline-flex items-center gap-1.5 font-mono-tech text-[10px] font-semibold tracking-wider uppercase px-2 py-0.5 border border-[#1D4ED8] bg-[#1D4ED8]/10 text-[#1D4ED8]">
        <span className="w-1.5 h-1.5 bg-[#1D4ED8]" />
        {compact ? 'CLASSICAL' : 'CLASSICAL / GEOMETRY'}
      </span>
    )
  }

  if (paradigm === 'deep') {
    return (
      <span className="inline-flex items-center gap-1.5 font-mono-tech text-[10px] font-semibold tracking-wider uppercase px-2 py-0.5 border border-[#FF4D00] bg-[#FF4D00]/10 text-[#FF4D00]">
        <span className="w-1.5 h-1.5 bg-[#FF4D00]" />
        {compact ? 'DEEP LEARNING' : 'DEEP LEARNING / END-TO-END'}
      </span>
    )
  }

  return (
    <span className="inline-flex items-center gap-1.5">
      <span className="inline-flex items-center gap-1 font-mono-tech text-[10px] font-semibold tracking-wider uppercase px-1.5 py-0.5 border border-[#1D4ED8] bg-[#1D4ED8]/10 text-[#1D4ED8]">
        <span className="w-1.5 h-1.5 bg-[#1D4ED8]" />
        CLASSICAL
      </span>
      <span className="inline-flex items-center gap-1 font-mono-tech text-[10px] font-semibold tracking-wider uppercase px-1.5 py-0.5 border border-[#FF4D00] bg-[#FF4D00]/10 text-[#FF4D00]">
        <span className="w-1.5 h-1.5 bg-[#FF4D00]" />
        DEEP
      </span>
    </span>
  )
}
