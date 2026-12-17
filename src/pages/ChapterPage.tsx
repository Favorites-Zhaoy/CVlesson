import { useEffect, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import { Chapter2View, type Ch2Metrics } from '../components/chapters/Chapter2View'
import { Chapter3View, type Ch3Metrics } from '../components/chapters/Chapter3View'
import { Chapter4View, type Ch4Metrics } from '../components/chapters/Chapter4View'
import { Chapter5View } from '../components/chapters/Chapter5View'
import { Chapter6View } from '../components/chapters/Chapter6View'
import { Chapter7View } from '../components/chapters/Chapter7View'
import { Chapter8View } from '../components/chapters/Chapter8View'
import type { BackendProps } from '../components/live/LiveStatusBanner'
import { ADVANCED_CHAPTERS, ADVANCED_IDS } from '../data/advancedChapters'
import { fetchExperimentJson } from '../lib/api'
import type { ActionMetrics, DetectionMetrics, FaceMetrics, TrackingMetrics } from '../types/advancedExperiments'

const CHAPTER_META = [
  { id: 'ch2', no: '第 02 章', title: '视觉基础与图像拼接', hw: '上机 1、上机 2',
    intro: '从颜色表示、空域滤波和局部特征出发，通过上机实验完成图像配准与拼接。针对曝光接缝和困难视角下的匹配误差，依次考察多频段融合、XFeat 和亚像素精修，再将几何变换用于文档矫正与全景拼接。' },
  { id: 'ch3', no: '第 03 章', title: '图像分类', hw: '上机 3（BoVW / LeNet / ResNet18）',
    intro: '从词袋模型的手工特征融合过渡到卷积网络的分层特征学习，并用 MNIST 与 CIFAR-100 比较分类表现。随后围绕部署开销、判别依据与类别范围比较改进方法，并在实验台上观察手写数字识别与同图分类差异。' },
  { id: 'ch4', no: '第 04 章', title: '图像语义分割', hw: '上机 4（聚类 / 边缘 / FCN）',
    intro: '先用聚类和边缘实验观察区域与轮廓，再通过 FCN 把判别细化到像素。以 FCN 为基线，比较 DeepLabv3 与 SegFormer-B2 的精度和计算开销，最后用 MobileSAM 的点、框提示完成交互抠图。' },
  ...ADVANCED_IDS.map(id => ({ id, ...ADVANCED_CHAPTERS[id] })),
] as const

type ChapterId = (typeof CHAPTER_META)[number]['id']
type MetricsMap = {
  ch2: Ch2Metrics; ch3: Ch3Metrics; ch4: Ch4Metrics
  ch5: DetectionMetrics; ch6: FaceMetrics; ch7: TrackingMetrics; ch8: ActionMetrics
}

function isChapter(value: string | undefined): value is ChapterId {
  return CHAPTER_META.some(chapter => chapter.id === value)
}

export function ChapterPage(backend: BackendProps) {
  const { chapterId } = useParams()
  const activeId: ChapterId = isChapter(chapterId) ? chapterId : 'ch2'
  const [dataMap, setDataMap] = useState<Partial<MetricsMap>>({})
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    setError(null)
    if (dataMap[activeId]) return
    const request = new AbortController()
    fetchExperimentJson<MetricsMap[typeof activeId]>(activeId, undefined, request.signal)
      .then(res => setDataMap(prev => ({ ...prev, [activeId]: res })))
      .catch(err => { if (!request.signal.aborted) setError(String(err)) })
    return () => request.abort()
  }, [activeId, dataMap])

  const currentMeta = CHAPTER_META.find(c => c.id === activeId)!
  const view = (() => {
    switch (activeId) {
      case 'ch2': return dataMap.ch2 && <Chapter2View data={dataMap.ch2} {...backend} />
      case 'ch3': return dataMap.ch3 && <Chapter3View data={dataMap.ch3} {...backend} />
      case 'ch4': return dataMap.ch4 && <Chapter4View data={dataMap.ch4} {...backend} />
      case 'ch5': return dataMap.ch5 && <Chapter5View data={dataMap.ch5} {...backend} />
      case 'ch6': return dataMap.ch6 && <Chapter6View data={dataMap.ch6} {...backend} />
      case 'ch7': return dataMap.ch7 && <Chapter7View data={dataMap.ch7} {...backend} />
      case 'ch8': return dataMap.ch8 && <Chapter8View data={dataMap.ch8} {...backend} />
    }
  })()

  return (
    <div className="space-y-6">
      {/* 顶部章节切换栏 */}
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4 pb-4 border-b-[1.5px] border-[#161615]">
        <div>
          <div className="font-mono-tech text-[11px] text-[#52514E]">
            {currentMeta.no} · 关联上机：{currentMeta.hw}
          </div>
          <h1 className="font-serif-title text-2xl sm:text-3xl font-bold text-[#161615] mt-0.5">
            {currentMeta.title}
          </h1>
          <p className="mt-2 text-sm leading-relaxed text-[#52514E]">{currentMeta.intro}</p>
        </div>

        <div className="flex flex-wrap gap-1.5">
          {CHAPTER_META.map(c => (
            <Link
              key={c.id}
              to={`/chapter/${c.id}`}
              className={`px-3 py-1.5 text-xs font-semibold border transition-colors ${
                c.id === activeId
                  ? 'bg-[#161615] text-[#F6F4EE] border-[#161615] shadow-[2px_2px_0_0_#FF4D00]'
                  : 'bg-[#FFFFFF] text-[#161615] border-[#161615]/35 hover:border-[#161615]'
              }`}
            >
              {c.no} {c.title}
            </Link>
          ))}
        </div>
      </div>

      {error && (
        <div className="bp-card p-5 bg-[#FFFFFF] border-[#F43F5E] text-sm text-[#E11D48]">
          实验数据载入失败：{error}
        </div>
      )}

      {!error && !dataMap[activeId] && (
        <div className="bp-card p-10 bg-[#FFFFFF] text-center font-mono-tech text-xs text-[#52514E]">
          正在载入{currentMeta.no}实验数据与图表...
        </div>
      )}

      <div key={activeId}>{view}</div>
    </div>
  )
}
