import type { ReactNode } from 'react'

interface BlueprintCardProps {
  figNo?: string
  tag?: string
  title?: string
  interactive?: boolean
  showCrosshairs?: boolean
  className?: string
  headerRight?: ReactNode
  children: ReactNode
}

export function BlueprintCard({
  figNo,
  tag,
  title,
  interactive = false,
  showCrosshairs = true,
  className = '',
  headerRight,
  children,
}: BlueprintCardProps) {
  return (
    <section
      className={`relative ${interactive ? 'bp-card-interactive' : 'bp-card'} ${className}`}
    >
      {showCrosshairs && (
        <>
          <span
            aria-hidden
            className="pointer-events-none select-none absolute top-1 left-1.5 font-mono-tech text-[10px] leading-none text-[#52514E]/60"
          >
            +
          </span>
          <span
            aria-hidden
            className="pointer-events-none select-none absolute top-1 right-1.5 font-mono-tech text-[10px] leading-none text-[#52514E]/60"
          >
            +
          </span>
          <span
            aria-hidden
            className="pointer-events-none select-none absolute bottom-1 left-1.5 font-mono-tech text-[10px] leading-none text-[#52514E]/60"
          >
            +
          </span>
          <span
            aria-hidden
            className="pointer-events-none select-none absolute bottom-1 right-1.5 font-mono-tech text-[10px] leading-none text-[#52514E]/60"
          >
            +
          </span>
        </>
      )}

      {(figNo || tag || title || headerRight) && (
        <header className="flex flex-wrap items-center justify-between gap-2 border-b border-[#161615]/15 px-5 py-3">
          <div className="flex items-center gap-2.5 min-w-0">
            {figNo && (
              <span className="font-mono-tech text-[11px] font-semibold tracking-wider uppercase px-1.5 py-0.5 bg-[#ECE8DD] border border-[#161615] text-[#161615]">
                {figNo}
              </span>
            )}
            {tag && (
              <span className="font-mono-tech text-[11px] tracking-wide text-[#52514E]">
                {tag}
              </span>
            )}
            {title && (
              <h3 className="text-base font-bold text-[#161615] truncate">
                {title}
              </h3>
            )}
          </div>
          {headerRight && <div className="flex items-center gap-2">{headerRight}</div>}
        </header>
      )}

      <div className="p-5">{children}</div>
    </section>
  )
}
