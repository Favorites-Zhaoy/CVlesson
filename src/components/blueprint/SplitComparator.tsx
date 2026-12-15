import { useState, type ReactNode } from 'react'
import { MoveHorizontal } from 'lucide-react'

interface SplitComparatorProps {
  beforeLabel?: string
  afterLabel?: string
  beforeContent: ReactNode
  afterContent: ReactNode
  initialPercent?: number
  heightClass?: string
  aspectRatio?: number
}

export function SplitComparator({
  beforeLabel = 'BEFORE · 输入原图',
  afterLabel = 'AFTER · 算法输出',
  beforeContent,
  afterContent,
  initialPercent = 52,
  heightClass = 'h-60',
  aspectRatio,
}: SplitComparatorProps) {
  const [split, setSplit] = useState(initialPercent)

  return (
    <div className="space-y-2">
      <div className={`relative w-full ${heightClass} border-[1.5px] border-[#161615] bg-[#ECE8DD] overflow-hidden select-none`} style={{ aspectRatio }}>
        {/* 右侧 / 底层：After */}
        <div className="absolute inset-0">{afterContent}</div>

        {/* 左侧 / 裁剪层：Before */}
        <div
          className="absolute inset-0 overflow-hidden"
          style={{ clipPath: `inset(0 ${100 - split}% 0 0)` }}
        >
          {beforeContent}
        </div>

        {/* 顶部状态标签 */}
        <span className="pointer-events-none absolute top-2.5 left-2.5 font-mono-tech text-[10px] font-semibold px-2 py-0.5 bg-[#161615] text-[#F6F4EE]">
          {beforeLabel}
        </span>
        <span className="pointer-events-none absolute top-2.5 right-2.5 font-mono-tech text-[10px] font-semibold px-2 py-0.5 bg-[#FF4D00] text-white">
          {afterLabel}
        </span>

        {/* 垂直分屏分割线与手柄 */}
        <div
          className="pointer-events-none absolute top-0 bottom-0 w-0.5 bg-[#161615]"
          style={{ left: `${split}%` }}
        >
          <div className="absolute top-1/2 -translate-x-1/2 -translate-y-1/2 w-8 h-8 bg-[#FFFFFF] border-[1.5px] border-[#161615] shadow-[2px_2px_0_0_#161615] flex items-center justify-center">
            <MoveHorizontal className="w-4 h-4 text-[#FF4D00]" />
          </div>
        </div>

        {/* 透明全宽滑块，保证桌面端与触控拖拽均零阻力 */}
        <input
          type="range"
          min={5}
          max={95}
          value={split}
          aria-label="分屏对比滑块"
          onChange={(e) => setSplit(Number(e.target.value))}
          className="absolute inset-0 w-full h-full opacity-0 cursor-ew-resize"
        />
      </div>

      <div className="flex items-center justify-between font-mono-tech text-[11px] text-[#52514E]">
        <span>拖动分屏标尺对比处理前后视觉差异</span>
        <span>SPLIT: {split}% / {100 - split}%</span>
      </div>
    </div>
  )
}
