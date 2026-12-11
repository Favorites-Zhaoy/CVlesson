import { useEffect, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import { Chapter2View, type Ch2Metrics } from '../components/chapters/Chapter2View'
import { Chapter3View, type Ch3Metrics } from '../components/chapters/Chapter3View'
import { Chapter4View, type Ch4Metrics } from '../components/chapters/Chapter4View'
import { fetchExperimentJson } from '../lib/api'

const CHAPTER_META = [
  { id: 'ch2', no: 'Ch.02', title: '视觉基础与图像拼接', hw: '上机 1 + 上机 2' },
  { id: 'ch3', no: 'Ch.03', title: '图像分类', hw: '上机 3（BoVW / LeNet / ResNet18）' },
  { id: 'ch4', no: 'Ch.04', title: '图像语义分割', hw: '上机 4（聚类 / 边缘 / FCN）' },
] as const

type ValidCh = 'ch2' | 'ch3' | 'ch4'

export function ChapterPage() {
  const { chapterId } = useParams()
  const activeId: ValidCh =
    chapterId === 'ch3' || chapterId === 'ch4' ? chapterId : 'ch2'

  const [dataMap, setDataMap] = useState<{
    ch2?: Ch2Metrics
    ch3?: Ch3Metrics
    ch4?: Ch4Metrics
  }>({})
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    setError(null)
    if (dataMap[activeId]) return
    fetchExperimentJson<any>(activeId)
      .then((res) => setDataMap((prev) => ({ ...prev, [activeId]: res })))
      .catch((err) => setError(String(err)))
  }, [activeId, dataMap])

  const currentMeta = CHAPTER_META.find((c) => c.id === activeId)!

  return (
    <div className="space-y-6">
      {/* 顶部章节切换栏 */}
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4 pb-4 border-b-[1.5px] border-[#161615]">
        <div>
          <div className="font-mono-tech text-[11px] text-[#52514E]">
            {currentMeta.no} · 对应作业：{currentMeta.hw}
          </div>
          <h1 className="font-serif-title text-2xl sm:text-3xl font-bold text-[#161615] mt-0.5">
            {currentMeta.no} {currentMeta.title}
          </h1>
        </div>

        <div className="flex flex-wrap gap-1.5">
          {CHAPTER_META.map((c) => (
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
          实验数据尚未同步或加载失败：{error}
        </div>
      )}

      {!error && !dataMap[activeId] && (
        <div className="bp-card p-10 bg-[#FFFFFF] text-center font-mono-tech text-xs text-[#52514E]">
          正在加载 {currentMeta.no} 真实实验指标与图像资产...
        </div>
      )}

      {activeId === 'ch2' && dataMap.ch2 && <Chapter2View data={dataMap.ch2} />}
      {activeId === 'ch3' && dataMap.ch3 && <Chapter3View data={dataMap.ch3} />}
      {activeId === 'ch4' && dataMap.ch4 && <Chapter4View data={dataMap.ch4} />}
    </div>
  )
}
