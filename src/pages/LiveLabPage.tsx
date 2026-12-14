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
  { id: 'ch2', no: 'Ch.02', title: '滤波 · 文档扫描 · 全景拼接', offline: true, Lab: Ch2LiveLab },
  { id: 'ch3', no: 'Ch.03', title: '手写数字 · Grad-CAM · CLIP', offline: false, Lab: Ch3LiveLab },
  { id: 'ch4', no: 'Ch.04', title: '阈值 · 聚类 · DeepLabv3', offline: true, Lab: Ch4LiveLab },
  { id: 'ch5', no: 'Ch.05', title: 'NMS · SAHI · 摄像头检测', offline: true, Lab: Ch5LiveLab },
  { id: 'ch6', no: 'Ch.06', title: '班级出勤 · 人脸核验', offline: true, Lab: Ch6LiveLab },
  { id: 'ch7', no: 'Ch.07', title: '越线与电子围栏', offline: true, Lab: Ch7LiveLab },
  { id: 'ch8', no: 'Ch.08', title: '骨架回放 · 摄像头计数', offline: true, Lab: Ch8LiveLab },
] as const

export function LiveLabPage(props: BackendProps) {
  const [query] = useSearchParams()
  const active = LABS.find(lab => lab.id === query.get('chapter')) ?? LABS[0]
  const { Lab } = active
  return <div className="space-y-6">
    <div className="border-b-[1.5px] border-[#161615] pb-4">
      <div className="font-mono-tech text-[11px] text-[#52514E]">LIVE LAB · 第 2–8 章实时实验台（与各章第 4 个栏目为同一组件）</div>
      <h1 className="mt-0.5 font-serif-title text-2xl font-bold text-[#161615] sm:text-3xl">实时实验台</h1>
    </div>
    <nav aria-label="实验台选择" className="grid grid-cols-2 gap-2 sm:grid-cols-4 lg:grid-cols-7">
      {LABS.map(lab => <Link key={lab.id} to={`/live?chapter=${lab.id}`} aria-current={lab.id === active.id ? 'page' : undefined}
        className={`border-[1.5px] px-3 py-2 text-left transition-colors ${lab.id === active.id
          ? 'border-[#161615] bg-[#161615] text-[#F6F4EE] shadow-[2px_2px_0_0_#FF4D00]'
          : 'border-[#161615]/40 bg-white text-[#161615] hover:border-[#161615]'}`}>
        <div className="font-mono-tech text-[11px] font-bold">{lab.no}</div>
        <div className="text-xs font-semibold">{lab.title}</div>
        <div className={`mt-0.5 font-mono-tech text-[10px] ${lab.id === active.id ? 'text-[#CFC9B8]' : 'text-[#52514E]'}`}>{lab.offline ? '离线可用 · 后端增强' : '离线看实测 · 后端推理'}</div>
      </Link>)}
    </nav>
    <Lab key={active.id} {...props} />
  </div>
}
