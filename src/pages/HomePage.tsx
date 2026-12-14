import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { ArrowRight, CheckCircle2, Cpu, Layers } from 'lucide-react'
import { BlueprintCard } from '../components/blueprint/BlueprintCard'
import { VisionTaskMap, type Ch1Metrics } from '../components/map/VisionTaskMap'
import { HISTORY_STAGES, PARADIGM_COMPARISON } from '../data/taskMap'
import { ADVANCED_CHAPTERS, ADVANCED_IDS } from '../data/advancedChapters'
import { fetchExperimentJson } from '../lib/api'

const CHAPTER_CARDS = [
  {
    id: 'ch2',
    no: 'CHAPTER 02',
    title: '视觉基础与图像拼接',
    flow: '图像表示与预处理 → 空域滤波与梯度 → 手工特征 → SIFT 拼接 → 融合改进与 XFeat',
    hw: '上机 1 全套 + 上机 2 全套',
    upgrade: '多频段拉普拉斯金字塔无缝融合 + XFeat (CVPR 2024) 对比',
    accent: 'cobalt',
  },
  {
    id: 'ch3',
    no: 'CHAPTER 03',
    title: '图像分类',
    flow: '分类粒度 → 词袋模型与多特征融合 → LeNet-5 改良 → CIFAR-100 ResNet18 → Grad-CAM 与 CLIP',
    hw: '上机 3 全套（含课后多特征作业与 LeNet 选做）',
    upgrade: 'MobileNetV2 轻量对比 + Grad-CAM 热力图 + CLIP 零样本开放分类',
    accent: 'signal',
  },
  {
    id: 'ch4',
    no: 'CHAPTER 04',
    title: '图像语义分割',
    flow: '传统聚类/阈值/分水岭/超像素 → Canny 边缘 → 反卷积与 FCN 跳跃连接 → DeepLabv3+ 与 SAM',
    hw: '上机 4 全套（含 Mean Shift 图像分割选做与 FCN 32/16/8）',
    upgrade: 'K-Means/自适应阈值/标记分水岭补齐 + DeepLabv3+ (ASPP) + MobileSAM',
    accent: 'signal',
  },
  ...ADVANCED_IDS.map(id => {
    const chapter = ADVANCED_CHAPTERS[id]
    return { id, no: chapter.no, title: chapter.title, hw: chapter.hw, flow: chapter.summary, upgrade: chapter.lab, accent: 'cobalt' }
  }),
]

export function HomePage() {
  const [ch1Data, setCh1Data] = useState<Ch1Metrics | null>(null)

  useEffect(() => {
    fetchExperimentJson<Ch1Metrics>('ch1')
      .then(setCh1Data)
      .catch(() => setCh1Data(null))
  }, [])

  return (
    <div className="space-y-8">
      {/* 精简课程导语横幅 */}
      <section className="bp-card p-6 sm:p-8 bg-[#FFFFFF] relative overflow-hidden">
        <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-6">
          <div className="space-y-3 max-w-3xl">
            <div className="flex flex-wrap items-center gap-2 font-mono-tech text-[11px]">
              <span className="px-2 py-0.5 bg-[#161615] text-[#F6F4EE] font-semibold">
                CH.01 OVERVIEW
              </span>
              <span className="px-2 py-0.5 bg-[#ECE8DD] border border-[#161615]/40 text-[#161615]">
                计算机视觉课程知识与实验可视化平台
              </span>
            </div>
            <h1 className="font-serif-title text-2xl sm:text-3xl font-bold text-[#161615] leading-snug">
              计算机视觉：从像素信号表示到语义理解与密集预测
            </h1>
            <p className="text-sm text-[#52514E] leading-relaxed">
              依据课程课件逻辑与上机实验任务，按
              <strong className="text-[#161615]">“基础原理 + 上机实验 + 拓展提升”</strong>
              呈现第 1–8 章学习内容。实验图表标明样例、指标或评测范围，后半章另附检测、识别、跟踪与动作识别实验台。
            </p>
          </div>

          <div className="flex flex-wrap gap-3 shrink-0">
            <Link
              to="/chapter/ch2"
              className="inline-flex items-center gap-2 px-4 py-2.5 bg-[#161615] text-[#F6F4EE] text-xs sm:text-sm font-semibold border border-[#161615] shadow-[3px_3px_0_0_#FF4D00] hover:bg-[#FF4D00] transition-colors"
            >
              <Layers className="w-4 h-4" />
              进入章节实验
              <ArrowRight className="w-4 h-4" />
            </Link>
            <Link
              to="/live"
              className="inline-flex items-center gap-2 px-4 py-2.5 bg-[#F6F4EE] text-[#161615] text-xs sm:text-sm font-semibold border-[1.5px] border-[#161615] hover:bg-[#ECE8DD] transition-colors"
            >
              <Cpu className="w-4 h-4 text-[#1D4ED8]" />
              打开实时实验台
            </Link>
          </div>
        </div>
      </section>

      {/* 第 1 章核心：计算机视觉任务全景图 */}
      <VisionTaskMap ch1Data={ch1Data} />

      {/* 第 2-4 章快速进入卡片 */}
      <section className="space-y-4">
        <div className="flex items-end justify-between gap-4">
          <div>
            <div className="font-mono-tech text-[11px] text-[#52514E] uppercase tracking-wider">
              第 2–8 章
            </div>
            <h2 className="font-serif-title text-xl font-bold text-[#161615] mt-0.5">
              分章知识主线与真实实验入口
            </h2>
          </div>
          <Link
            to="/benchmarks"
            className="font-mono-tech text-xs text-[#1D4ED8] hover:underline inline-flex items-center gap-1"
          >
            查看全章定量评测总表 <ArrowRight className="w-3.5 h-3.5" />
          </Link>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
          {CHAPTER_CARDS.map((card) => (
            <Link key={card.id} to={`/chapter/${card.id}`} className="block group">
              <div className="bp-card-interactive h-full p-5 flex flex-col justify-between gap-4">
                <div className="space-y-3">
                  <div className="flex items-center justify-between">
                    <span
                      className={`font-mono-tech text-[11px] font-bold px-2 py-0.5 border ${
                        card.accent === 'cobalt'
                          ? 'bg-[#1D4ED8]/10 text-[#1D4ED8] border-[#1D4ED8]'
                          : 'bg-[#FF4D00]/10 text-[#FF4D00] border-[#FF4D00]'
                      }`}
                    >
                      {card.no}
                    </span>
                    <CheckCircle2 className="w-4 h-4 text-[#10B981]" />
                  </div>
                  <h3 className="font-serif-title text-lg font-bold text-[#161615] group-hover:text-[#FF4D00] transition-colors">
                    {card.title}
                  </h3>
                  <p className="text-xs text-[#52514E] leading-relaxed bg-[#F6F4EE] border border-[#161615]/20 p-2.5">
                    <span className="font-mono-tech text-[10px] font-bold text-[#161615] block mb-0.5">
                      技术演进主线：
                    </span>
                    {card.flow}
                  </p>
                  <div className="space-y-1.5 text-xs">
                    <div className="text-[#52514E]">
                      <span className="font-semibold text-[#161615]">上机覆盖：</span>
                      {card.hw}
                    </div>
                    <div className="text-[#52514E]">
                      <span className="font-semibold text-[#161615]">拓展提升：</span>
                      {card.upgrade}
                    </div>
                  </div>
                </div>
                <div className="pt-3 border-t border-[#161615]/15 flex items-center justify-between font-mono-tech text-xs font-semibold text-[#161615]">
                  <span>进入章节</span>
                  <ArrowRight className="w-4 h-4 text-[#FF4D00] group-hover:translate-x-1 transition-transform" />
                </div>
              </div>
            </Link>
          ))}
        </div>
      </section>

      {/* 第 1 章理论基础：发展历史与传统/深度方法对比 */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-5">
          <BlueprintCard figNo="FIG. 01.2" tag="HISTORY" title="计算机视觉发展历程（PPT 1.2）">
            <div className="space-y-3">
              {HISTORY_STAGES.map((st, idx) => (
                <div key={st.period} className="flex gap-3 items-start">
                  <div className="flex flex-col items-center shrink-0">
                    <span className="w-6 h-6 bg-[#161615] text-[#F6F4EE] font-mono-tech text-[10px] font-bold flex items-center justify-center">
                      0{idx + 1}
                    </span>
                    {idx < HISTORY_STAGES.length - 1 && (
                      <span className="w-px h-8 bg-[#161615]/25 my-0.5" />
                    )}
                  </div>
                  <div className="pb-1">
                    <div className="flex items-center gap-2">
                      <span className="font-mono-tech text-[11px] font-bold text-[#1D4ED8]">
                        {st.period}
                      </span>
                      <span className="text-xs font-bold text-[#161615]">{st.title}</span>
                    </div>
                    <p className="text-xs text-[#52514E] mt-0.5 leading-relaxed">{st.keyPoints}</p>
                  </div>
                </div>
              ))}
            </div>
          </BlueprintCard>
        </div>

        <div className="lg:col-span-7">
          <BlueprintCard figNo="TAB. 01.6" tag="PARADIGM SHIFT" title="传统视觉方法与深度学习方法对比（PPT 1.6）">
            <div className="overflow-x-auto">
              <table className="w-full text-xs border-collapse">
                <thead>
                  <tr className="bg-[#ECE8DD] border-b-[1.5px] border-[#161615]">
                    <th className="text-left p-2.5 font-mono-tech font-bold text-[#161615] w-28">
                      对比维度
                    </th>
                    <th className="text-left p-2.5 font-mono-tech font-bold text-[#1D4ED8]">
                      传统机器学习方法
                    </th>
                    <th className="text-left p-2.5 font-mono-tech font-bold text-[#FF4D00]">
                      深度学习方法
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {PARADIGM_COMPARISON.map((row) => (
                    <tr key={row.dim} className="border-b border-[#161615]/15">
                      <td className="p-2.5 font-semibold text-[#161615] bg-[#F6F4EE]/70">
                        {row.dim}
                      </td>
                      <td className="p-2.5 text-[#52514E] leading-relaxed">{row.classical}</td>
                      <td className="p-2.5 text-[#161615] leading-relaxed">{row.deep}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="mt-3 text-xs text-[#52514E] bg-[#F6F4EE] border-l-3 border-l-[#1D4ED8] px-3 py-2">
              说明：上述范式差异将在第 2 章（SIFT vs XFeat）、第 3 章（BoVW+SVM vs LeNet/ResNet18）与第 4 章（聚类/Canny vs FCN/DeepLabv3+）中通过真实实验数据逐一验证。
            </p>
          </BlueprintCard>
        </div>
      </div>
    </div>
  )
}
