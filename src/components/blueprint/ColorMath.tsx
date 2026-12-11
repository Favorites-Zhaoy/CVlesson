import { useMemo } from 'react'
import katex from 'katex'
import type { FormulaToken } from '../../types/curriculum'

interface ColorMathProps {
  latex: string
  caption?: string
  tokens?: FormulaToken[]
  displayMode?: boolean
}

const TOKEN_STYLES: Record<FormulaToken['color'], string> = {
  signal: 'border-[#FF4D00] bg-[#FF4D00]/10 text-[#FF4D00]',
  cobalt: 'border-[#1D4ED8] bg-[#1D4ED8]/10 text-[#1D4ED8]',
  positive: 'border-[#10B981] bg-[#10B981]/10 text-[#059669]',
  negative: 'border-[#F43F5E] bg-[#F43F5E]/10 text-[#E11D48]',
  focus: 'border-[#D97706] bg-[#D97706]/10 text-[#B45309]',
}

export function ColorMath({
  latex,
  caption,
  tokens = [],
  displayMode = true,
}: ColorMathProps) {
  const html = useMemo(() => {
    try {
      return katex.renderToString(latex, {
        displayMode,
        throwOnError: false,
        trust: true,
        strict: false,
      })
    } catch {
      return latex
    }
  }, [latex, displayMode])

  return (
    <div className="bg-[#ECE8DD] border-l-4 border-l-[#1D4ED8] border-y border-r border-[#161615] p-4 my-4">
      <div
        className="text-[#161615] overflow-x-auto"
        dangerouslySetInnerHTML={{ __html: html }}
      />
      {caption && (
        <p className="mt-2 font-mono-tech text-[11px] text-[#52514E]">
          // {caption}
        </p>
      )}
      {tokens.length > 0 && (
        <div className="mt-3 pt-3 border-t border-[#161615]/15 flex flex-wrap gap-2">
          {tokens.map((token) => (
            <div
              key={`${token.symbol}-${token.label}`}
              className={`inline-flex items-center gap-1.5 px-2 py-0.5 text-xs border ${TOKEN_STYLES[token.color]}`}
            >
              <span className="font-mono-tech font-bold">{token.symbol}</span>
              <span className="text-[#161615] font-medium">{token.label}</span>
              <span className="text-[#52514E] hidden sm:inline">· {token.meaning}</span>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}
