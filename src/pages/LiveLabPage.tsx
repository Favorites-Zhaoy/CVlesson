import { Link, useSearchParams } from 'react-router-dom'
import { Ch2LiveLab } from '../components/live/Ch2LiveLab'
import { Ch3LiveLab } from '../components/live/Ch3LiveLab'
import { Ch4LiveLab } from '../components/live/Ch4LiveLab'
import { Ch5LiveLab } from '../components/live/Ch5LiveLab'
import { Ch6LiveLab } from '../components/live/Ch6LiveLab'
import { Ch7LiveLab } from '../components/live/Ch7LiveLab'
import { Ch8LiveLab } from '../components/live/Ch8LiveLab'
import type { BackendProps } from '../components/live/LiveStatusBanner'

const LABS = [
  { id: 'ch2', no: '第 02 章', title: '文档扫描 · 全景拼接', offline: true, Lab: Ch2LiveLab },
  { id: 'ch3', no: '第 03 章', title: '手写数字 · Grad-CAM · CLIP', offline: true, Lab: Ch3LiveLab },
  { id: 'ch4', no: '第 04 章', title: '智能抠图工坊', offline: true, Lab: Ch4LiveLab },
  { id: 'ch5', no: '第 05 章', title: '智净云联 · 桶内垃圾识别', offline: true, Lab: Ch5LiveLab },
  { id: 'ch6', no: '第 06 章', title: '班级合照点名', offline: false, Lab: Ch6LiveLab },
  { id: 'ch7', no: '第 07 章', title: '单目标交互追踪（SOT）', offline: true, Lab: Ch7LiveLab },
  { id: 'ch8', no: '第 08 章', title: '舞蹈动作拆解与跟练', offline: true, Lab: Ch8LiveLab },
] as const

export function LiveLabPage(props: BackendProps) {
  const [query] = useSearchParams()
  const active = LABS.find(lab => lab.id === query.get('chapter')) ?? LABS[0]
  const { Lab } = active
  return <div className="space-y-6">
    <div className="border-b-[1.5px] border-[#161615] pb-4">
      <div className="font-mono-tech text-[11px] text-[#52514E]">汇集第 2–8 章的交互式视觉应用，离线状态可直接浏览预置实测结果，连接本地计算服务后支持自定义上传与实时推理。</div>
      <h1 className="mt-0.5 font-serif-title text-2xl font-bold text-[#161615] sm:text-3xl">实时实验台</h1>
    </div>
    <nav aria-label="实验台选择" className="grid grid-cols-2 gap-2 sm:grid-cols-4 lg:grid-cols-7">
      {LABS.map(lab => <Link key={lab.id} to={`/live?chapter=${lab.id}`} aria-current={lab.id === active.id ? 'page' : undefined}
        className={`border-[1.5px] px-3 py-2 text-left transition-colors ${lab.id === active.id
          ? 'border-[#161615] bg-[#161615] text-[#F6F4EE] shadow-[2px_2px_0_0_#FF4D00]'
          : 'border-[#161615]/40 bg-white text-[#161615] hover:border-[#161615]'}`}>
        <div className="font-mono-tech text-[11px] font-bold">{lab.no}</div>
        <div className="text-xs font-semibold">{lab.title}</div>
        <div className={`mt-0.5 font-mono-tech text-[10px] ${lab.id === active.id ? 'text-[#CFC9B8]' : 'text-[#52514E]'}`}>{lab.offline ? '支持离线演示与实时推理' : '支持本地实时推理'}</div>
      </Link>)}
    </nav>
    <Lab key={active.id} {...props} />
  </div>
}
