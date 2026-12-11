import type { ReactNode } from 'react'
import { Layers, Minimize2, RotateCcw } from 'lucide-react'
import type { StageParam } from '../../types/curriculum'

interface IsometricStageProps {
  figNo: string
  title: string
  subtitle?: string
  exploded: boolean
  onToggleExploded: () => void
  params?: StageParam[]
  values?: Record<string, number>
  onParamChange?: (id: string, value: number) => void
  onResetParams?: () => void
  statusReadout?: string
  children: ReactNode
}

export function IsometricStage({
  figNo,
  title,
  subtitle,
  exploded,
  onToggleExploded,
  params = [],
  values = {},
  onParamChange,
  onResetParams,
  statusReadout,
  children,
}: IsometricStageProps) {
  return (
    <div className="bp-card flex flex-col overflow-hidden">
      {/* 顶部图注栏与 2.5D 展开切换 */}
      <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-2.5 bg-[#FFFFFF] border-b border-[#161615]">
        <div className="flex items-center gap-2 min-w-0">
          <span className="font-mono-tech text-[11px] font-semibold px-1.5 py-0.5 bg-[#161615] text-[#F6F4EE]">
            {figNo}
          </span>
          <div className="min-w-0">
            <div className="text-xs font-bold text-[#161615] truncate">{title}</div>
            {subtitle && (
              <div className="font-mono-tech text-[10px] text-[#52514E] truncate">
                {subtitle}
              </div>
            )}
          </div>
        </div>

        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={onToggleExploded}
            className={`inline-flex items-center gap-1.5 px-2.5 py-1 font-mono-tech text-[11px] font-medium border border-[#161615] transition-colors cursor-pointer ${
              exploded
                ? 'bg-[#FF4D00] text-white'
                : 'bg-[#F6F4EE] text-[#161615] hover:bg-[#ECE8DD]'
            }`}
          >
            {exploded ? <Minimize2 className="w-3.5 h-3.5" /> : <Layers className="w-3.5 h-3.5" />}
            {exploded ? '聚合 Compact' : '爆炸展开 Exploded'}
          </button>
          {onResetParams && params.length > 0 && (
            <button
              type="button"
              onClick={onResetParams}
              title="重置参数"
              className="p-1 border border-[#161615] bg-[#F6F4EE] hover:bg-[#ECE8DD] text-[#161615] cursor-pointer"
            >
              <RotateCcw className="w-3.5 h-3.5" />
            </button>
          )}
        </div>
      </div>

      {/* 2.5D 等距画布舞台 */}
      <div className="relative bp-stage border-0 border-b border-[#161615] min-h-[300px] sm:min-h-[340px] flex items-center justify-center p-5 overflow-hidden">
        <span className="pointer-events-none select-none absolute top-2 left-2.5 font-mono-tech text-[10px] text-[#52514E]">
          ISO-30° PROJECTION · {exploded ? 'EXPLODED LAYER MODE' : 'COMPACT MODE'}
        </span>
        {statusReadout && (
          <span className="pointer-events-none select-none absolute bottom-2 right-2.5 font-mono-tech text-[10px] px-2 py-0.5 bg-[#FFFFFF]/90 border border-[#161615]/30 text-[#161615]">
            {statusReadout}
          </span>
        )}
        <div className="w-full flex items-center justify-center">{children}</div>
      </div>

      {/* 底部精密控制台滑块 */}
      {params.length > 0 && onParamChange && (
        <div className="bg-[#FFFFFF] p-4 space-y-3">
          <div className="flex items-center justify-between">
            <span className="font-mono-tech text-[10px] uppercase tracking-wider text-[#52514E]">
              PARAMETER BENCH // 实时交互控制
            </span>
            <span className="font-mono-tech text-[10px] text-[#52514E]">
              {params.length} ACTIVE CONTROLS
            </span>
          </div>
          <div className="grid grid-cols-1 gap-3">
            {params.map((param) => {
              const current = values[param.id] ?? param.defaultValue
              const isCobalt = param.accent === 'cobalt'
              return (
                <label key={param.id} className="block">
                  <div className="flex items-center justify-between mb-1">
                    <span className="text-xs font-medium text-[#161615]">{param.label}</span>
                    <span
                      className={`font-mono-tech text-xs font-semibold px-1.5 py-0.5 border border-[#161615]/20 ${
                        isCobalt ? 'text-[#1D4ED8] bg-[#1D4ED8]/8' : 'text-[#FF4D00] bg-[#FF4D00]/8'
                      }`}
                    >
                      {current}
                      {param.unit ? ` ${param.unit}` : ''}
                    </span>
                  </div>
                  <input
                    type="range"
                    min={param.min}
                    max={param.max}
                    step={param.step}
                    value={current}
                    onChange={(e) => onParamChange(param.id, Number(e.target.value))}
                    className={`bp-slider ${isCobalt ? 'bp-slider-cobalt' : ''}`}
                  />
                </label>
              )
            })}
          </div>
        </div>
      )}
    </div>
  )
}
