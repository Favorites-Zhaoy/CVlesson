import { useState } from 'react'
import { RefreshCw, Server } from 'lucide-react'
import { DEFAULT_API_BASE, getApiBase, setApiBase, type BackendHealth } from '../../lib/api'

export type BackendProps = { backend: BackendHealth; onRecheckBackend: () => void }

/** 统一的后端状态条：在线设备、可切换的后端地址、重新检测按钮与一行启动命令。 */
export function LiveStatusBanner({ backend, onRecheckBackend, offline, online }: BackendProps & { offline: string; online: string }) {
  const [address, setAddress] = useState(getApiBase)
  const [editing, setEditing] = useState(false)
  const isOnline = backend.status === 'online'
  const tracker = backend.engines?.ch7_track
  function save(value: string | null) {
    setApiBase(value)
    setAddress(getApiBase())
    setEditing(false)
    onRecheckBackend()
  }
  return <div className={`border-[1.5px] px-4 py-3 ${isOnline ? 'border-[#059669] bg-[#ECFDF5]' : 'border-[#161615] bg-[#FFFFFF]'}`}>
    <div className="flex flex-col gap-3 lg:flex-row lg:items-start lg:justify-between">
      <div className="min-w-0 space-y-1">
        <div className="flex flex-wrap items-center gap-2 font-mono-tech text-xs">
          <span className={`size-2.5 rounded-full ${isOnline ? 'bg-[#10B981]' : 'bg-[#F59E0B]'}`} />
          <strong className="text-[#161615]">{isOnline ? `本机后端在线 · ${backend.device ?? 'cpu'}` : '后端未连接 · 离线引擎已就绪'}</strong>
          <span className="text-[#52514E]">{getApiBase()}</span>
          {isOnline && tracker && <span className="border border-[#161615]/30 px-1.5 text-[10px] text-[#52514E]">跟踪：{tracker === 'builtin' ? '内置 SORT / ByteTrack-Lite' : 'Deep SORT / ByteTrack'}</span>}
        </div>
        <p className="text-xs leading-relaxed text-[#52514E]">{isOnline ? online : offline}</p>
        {!isOnline && <p className="text-[11px] text-[#52514E]">启动后端：<code className="select-all bg-[#ECE8DD] px-1.5 py-0.5 font-mono-tech text-[10.5px] text-[#161615]">powershell -ExecutionPolicy Bypass -File scripts/start_backend.ps1</code>
          <span className="mx-1">或</span><code className="select-all bg-[#ECE8DD] px-1.5 py-0.5 font-mono-tech text-[10.5px] text-[#161615]">cd backend && uvicorn app:app --port 8000</code></p>}
      </div>
      <div className="flex shrink-0 flex-wrap items-center gap-2">
        {editing ? <form className="flex items-center gap-1.5" onSubmit={event => { event.preventDefault(); save(address) }}>
          <input aria-label="后端地址" className="w-56 border border-[#161615]/50 bg-white px-2 py-1 font-mono-tech text-xs" value={address} onChange={event => setAddress(event.target.value)} placeholder={DEFAULT_API_BASE} />
          <button type="submit" className="border border-[#161615] bg-[#161615] px-2 py-1 text-xs font-semibold text-white">保存</button>
          <button type="button" className="border border-[#161615]/40 bg-white px-2 py-1 text-xs" onClick={() => save(null)}>恢复默认</button>
        </form> : <button type="button" onClick={() => setEditing(true)} className="inline-flex items-center gap-1.5 border border-[#161615]/40 bg-white px-2.5 py-1.5 text-xs font-semibold hover:border-[#161615]">
          <Server className="size-3.5" />后端地址
        </button>}
        <button type="button" onClick={onRecheckBackend} className="inline-flex items-center gap-1.5 border-[1.5px] border-[#161615] bg-[#F6F4EE] px-2.5 py-1.5 font-mono-tech text-xs font-semibold hover:bg-[#ECE8DD]">
          <RefreshCw className="size-3.5" />重新检测
        </button>
      </div>
    </div>
  </div>
}
