import type { ReactNode } from 'react'
import { NavLink, Link, useLocation } from 'react-router-dom'
import { BarChart3, BookOpen, Cpu, Layers, Map } from 'lucide-react'
import type { BackendHealth } from '../../lib/api'

interface AppShellProps {
  backend: BackendHealth
  children: ReactNode
}

export function AppShell({ backend, children }: AppShellProps) {
  const location = useLocation()

  const navItems = [
    { to: '/', label: '课程全景', en: 'CH.01 MAP', icon: Map, end: true },
    { to: '/chapter/ch2', label: '章节实验', en: 'CH.02–04', icon: BookOpen, matchPrefix: '/chapter' },
    { to: '/live', label: '实时实验台', en: 'LIVE LAB', icon: Cpu, end: false },
    { to: '/benchmarks', label: '实验数据总览', en: 'METRICS', icon: BarChart3, end: false },
  ]

  const isOnline = backend.status === 'online'

  return (
    <div className="min-h-screen flex flex-col">
      {/* 顶部工程图鉴导航栏（响应式防溢出） */}
      <header className="sticky top-0 z-40 bg-[#F6F4EE]/95 backdrop-blur-sm border-b-[1.5px] border-[#161615]">
        <div className="max-w-7xl mx-auto px-3 sm:px-6 min-h-16 py-2 flex flex-wrap items-center justify-between gap-2 sm:gap-4">
          {/* 品牌标识 */}
          <Link to="/" className="flex items-center gap-2.5 group shrink-0">
            <div className="w-8 h-8 sm:w-9 sm:h-9 bg-[#161615] text-[#F6F4EE] flex items-center justify-center border border-[#161615] shadow-[2px_2px_0_0_#FF4D00] group-hover:bg-[#FF4D00] transition-colors">
              <Layers className="w-4 h-4 sm:w-5 sm:h-5" />
            </div>
            <div className="leading-tight">
              <div className="font-serif-title font-bold text-sm sm:text-base tracking-tight text-[#161615]">
                CV ATLAS
              </div>
              <div className="font-mono-tech text-[9.5px] tracking-widest text-[#52514E] uppercase">
                计算机视觉课程图鉴
              </div>
            </div>
          </Link>

          {/* 四大核心导航 */}
          <nav className="flex flex-wrap items-center gap-1.5">
            {navItems.map((item) => {
              const Icon = item.icon
              return (
                <NavLink
                  key={item.en}
                  to={item.to}
                  end={item.end}
                  className={({ isActive }) => {
                    const active = item.matchPrefix
                      ? location.pathname.startsWith(item.matchPrefix)
                      : isActive
                    return `inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs sm:text-sm font-medium border transition-all whitespace-nowrap ${
                      active
                        ? 'bg-[#161615] text-[#F6F4EE] border-[#161615] shadow-[2px_2px_0_0_#FF4D00]'
                        : 'bg-[#FFFFFF] text-[#161615] border-[#161615]/30 hover:border-[#161615] hover:bg-[#ECE8DD]'
                    }`
                  }}
                >
                  <Icon className="w-3.5 h-3.5 shrink-0" />
                  <span>{item.label}</span>
                  <span className="hidden xl:inline font-mono-tech text-[10px] opacity-65">
                    {item.en}
                  </span>
                </NavLink>
              )
            })}
          </nav>

          {/* 轻量后端运行状态指示 */}
          <Link
            to="/live"
            title={isOnline ? `本地推理后端在线 (${backend.device ?? 'cpu'})` : '本地后端未启动，当前使用离线真实实验数据'}
            className="hidden sm:inline-flex items-center gap-2 px-2.5 py-1 border border-[#161615] bg-[#FFFFFF] font-mono-tech text-[10px] shrink-0 hover:bg-[#ECE8DD] transition-colors"
          >
            <span
              className={`w-2 h-2 rounded-full ${
                isOnline ? 'bg-[#10B981]' : 'bg-[#7C7A74]'
              }`}
            />
            <span className="font-semibold text-[#161615]">
              {isOnline ? 'BACKEND ONLINE' : 'STATIC MODE'}
            </span>
          </Link>
        </div>
      </header>

      {/* 主内容容器 */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-3 sm:px-6 py-6 sm:py-8">
        {children}
      </main>

      {/* 工程制图页脚 */}
      <footer className="border-t-[1.5px] border-[#161615] bg-[#FFFFFF]/80 mt-12">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 py-4 flex flex-wrap items-center justify-between gap-2 font-mono-tech text-[11px] text-[#52514E]">
          <span>CV ATLAS · 中国石油大学（华东）计算机视觉课程可视化平台（第 1–4 章）</span>
          <span>基础理论 + 上机实验 + 拓展提升 · 静态数据兜底 + 轻量 FastAPI 推理</span>
        </div>
      </footer>
    </div>
  )
}
