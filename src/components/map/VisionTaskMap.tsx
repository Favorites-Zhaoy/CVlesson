import { useState } from 'react'
import { Link } from 'react-router-dom'
import { ArrowRight, Eye, Grid3X3, Layers } from 'lucide-react'
import { BlueprintCard } from '../blueprint/BlueprintCard'
import { CV_TASK_NODES, INDUSTRY_PIPELINES, type CvTaskNode } from '../../data/taskMap'
import { expImgUrl } from '../../lib/api'

export interface Ch1Metrics {
  source: string
  patch_8x8_gray: number[][]
  sift_count: number
  cls_scores: { label: string; prob: number }[]
  seg_classes: string[]
  detections: { label: string; score: number; box: number[] }[]
  pose_persons: number
  images: Record<'orig' | 'ch2' | 'ch4' | 'ch5' | 'ch6' | 'ch7' | 'ch8' | 'ch9', string>
}

export function VisionTaskMap({ ch1Data }: { ch1Data: Ch1Metrics | null }) {
  const [selectedId, setSelectedId] = useState<string>('ch4')
  const [pipelineId, setPipelineId] = useState<string>('all')
  const [showMatrix, setShowMatrix] = useState(false)

  const activeNode: CvTaskNode =
    CV_TASK_NODES.find((n) => n.id === selectedId) ?? CV_TASK_NODES[0]
  const activePipeline =
    INDUSTRY_PIPELINES.find((p) => p.id === pipelineId) ?? INDUSTRY_PIPELINES[0]

  const isNodeHighlighted = (id: string) => activePipeline.nodeIds.includes(id)
  const isDependencyOfSelected = (id: string) => activeNode.dependencies.includes(id)

  const anchorImgFile = ch1Data?.images?.[activeNode.anchorLayerKey]

  return (
    <BlueprintCard
      figNo="MAP. 01"
      tag="COURSE TASK TOPOLOGY // 计算机视觉任务全景图"
      title="同一实景输入下的视觉任务分层与血缘依赖"
      headerRight={
        <div className="flex items-center gap-2">
          <span className="font-mono-tech text-[11px] px-2 py-0.5 bg-[#1D4ED8]/10 text-[#1D4ED8] border border-[#1D4ED8]">
            Ch.01–04 含完整实测
          </span>
          <span className="font-mono-tech text-[11px] px-2 py-0.5 bg-[#ECE8DD] text-[#52514E] border border-[#161615]/40">
            Ch.05–09 预留扩展
          </span>
        </div>
      }
    >
      {/* 应用场景链路筛选器 */}
      <div className="mb-5 pb-4 border-b border-[#161615]/15">
        <div className="flex flex-wrap items-center gap-2 mb-2.5">
          <span className="font-mono-tech text-[11px] font-semibold text-[#52514E] mr-1">
            应用场景链路高亮：
          </span>
          {INDUSTRY_PIPELINES.map((pipe) => {
            const active = pipe.id === pipelineId
            return (
              <button
                key={pipe.id}
                type="button"
                onClick={() => {
                  setPipelineId(pipe.id)
                  if (!pipe.nodeIds.includes(selectedId)) {
                    setSelectedId(pipe.nodeIds[0])
                  }
                }}
                className={`px-2.5 py-1 text-xs font-medium border transition-colors cursor-pointer ${
                  active
                    ? 'bg-[#161615] text-[#F6F4EE] border-[#161615] shadow-[2px_2px_0_0_#FF4D00]'
                    : 'bg-[#F6F4EE] text-[#161615] border-[#161615]/35 hover:border-[#161615]'
                }`}
              >
                {pipe.label}
              </button>
            )
          })}
        </div>
        <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-[#52514E] bg-[#F6F4EE] border border-[#161615]/25 px-3 py-2">
          <span>{activePipeline.description}</span>
          <div className="flex flex-wrap gap-1.5">
            {activePipeline.constraints.map((c) => (
              <span
                key={c}
                className="font-mono-tech text-[10px] px-1.5 py-0.5 bg-[#FFFFFF] border border-[#161615]/30 text-[#161615]"
              >
                {c}
              </span>
            ))}
          </div>
        </div>
      </div>

      {/* 主体两栏：左任务拓扑图谱 + 右同图多任务输出观察窗 */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* 左栏 7 列：课程任务层次网格 */}
        <div className="lg:col-span-7 space-y-3">
          <div className="flex items-center justify-between font-mono-tech text-[11px] text-[#52514E]">
            <span>认知层次：底层信号表示 → 语义定性 → 空间与像素解构 → 时空动态 → 跨模态推理</span>
            <span>点击任一节点联动右侧实景图</span>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            {CV_TASK_NODES.map((node) => {
              const selected = node.id === selectedId
              const inPipe = isNodeHighlighted(node.id)
              const isDep = isDependencyOfSelected(node.id)

              return (
                <button
                  key={node.id}
                  type="button"
                  onClick={() => {
                    setSelectedId(node.id)
                    setShowMatrix(false)
                  }}
                  className={`text-left p-3.5 border-[1.5px] transition-all cursor-pointer relative ${
                    selected
                      ? 'bg-[#FFFFFF] border-[#161615] shadow-[4px_4px_0_0_#FF4D00] -translate-x-0.5 -translate-y-0.5'
                      : inPipe
                        ? 'bg-[#FFFFFF] border-[#161615] shadow-[2px_2px_0_0_#161615] hover:bg-[#F6F4EE]'
                        : 'bg-[#F6F4EE]/60 border-[#161615]/25 opacity-55 hover:opacity-90'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2 mb-1">
                    <span
                      className={`font-mono-tech text-[11px] font-bold px-1.5 py-0.5 border ${
                        selected
                          ? 'bg-[#FF4D00] text-white border-[#161615]'
                          : 'bg-[#ECE8DD] text-[#161615] border-[#161615]/50'
                      }`}
                    >
                      {node.chapterNo}
                    </span>
                    <div className="flex items-center gap-1.5">
                      {isDep && (
                        <span className="font-mono-tech text-[10px] px-1.5 py-0.5 bg-[#1D4ED8]/10 text-[#1D4ED8] border border-[#1D4ED8]">
                          前置依赖
                        </span>
                      )}
                      <span
                        className={`font-mono-tech text-[10px] px-1.5 py-0.5 border ${
                          node.status === 'ready'
                            ? 'bg-[#10B981]/12 text-[#059669] border-[#10B981]'
                            : 'bg-[#ECE8DD] text-[#7C7A74] border-[#161615]/25'
                        }`}
                      >
                        {node.status === 'ready' ? '已实测' : '待扩展'}
                      </span>
                    </div>
                  </div>

                  <div className="font-serif-title font-bold text-sm text-[#161615]">
                    {node.title}
                  </div>
                  <div className="text-[11px] text-[#52514E] mt-1 line-clamp-2 leading-relaxed">
                    {node.question}
                  </div>

                  <div className="mt-2.5 pt-2 border-t border-[#161615]/10 flex flex-wrap gap-1">
                    <span className="font-mono-tech text-[9.5px] px-1.5 py-0.5 bg-[#1D4ED8]/8 text-[#1D4ED8]">
                      传统: {node.classicalMethods[0]}
                    </span>
                    <span className="font-mono-tech text-[9.5px] px-1.5 py-0.5 bg-[#FF4D00]/8 text-[#FF4D00]">
                      深度: {node.deepMethods[0]}
                    </span>
                  </div>
                </button>
              )
            })}
          </div>
        </div>

        {/* 右栏 5 列：同一实景图多任务输出观察窗 + 工程规格详情 */}
        <div className="lg:col-span-5 space-y-4">
          <div className="bp-stage p-3.5 space-y-3">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-1.5">
                <Layers className="w-4 h-4 text-[#FF4D00]" />
                <span className="font-mono-tech text-xs font-bold text-[#161615]">
                  {activeNode.chapterNo} · {activeNode.title} 输出层
                </span>
              </div>
              <button
                type="button"
                onClick={() => setShowMatrix((v) => !v)}
                className={`inline-flex items-center gap-1 px-2 py-1 font-mono-tech text-[10px] border border-[#161615] cursor-pointer ${
                  showMatrix ? 'bg-[#1D4ED8] text-white' : 'bg-[#FFFFFF] text-[#161615] hover:bg-[#F6F4EE]'
                }`}
              >
                {showMatrix ? <Eye className="w-3 h-3" /> : <Grid3X3 className="w-3 h-3" />}
                {showMatrix ? '返回视觉层' : '查看像素矩阵'}
              </button>
            </div>

            {showMatrix && ch1Data ? (
              <div className="bg-[#FFFFFF] border border-[#161615] p-3">
                <div className="font-mono-tech text-[10px] text-[#52514E] mb-2">
                  // 对应 PPT 1.1 节：人眼看到场景语义，计算机看到 0–255 像素强度矩阵（中心 8×8 区域采样）
                </div>
                <div className="grid grid-cols-8 gap-1 font-mono-tech text-[10px]">
                  {ch1Data.patch_8x8_gray.flat().map((v, idx) => (
                    <div
                      key={idx}
                      style={{
                        backgroundColor: `rgb(${v}, ${v}, ${v})`,
                        color: v > 128 ? '#161615' : '#F6F4EE',
                      }}
                      className="aspect-square flex items-center justify-center border border-[#161615]/20 font-semibold"
                    >
                      {v}
                    </div>
                  ))}
                </div>
              </div>
            ) : (
              <div className="relative bg-[#FFFFFF] border border-[#161615] overflow-hidden">
                {anchorImgFile ? (
                  <img
                    src={expImgUrl('ch1', anchorImgFile)}
                    alt={`${activeNode.title} 真实输出`}
                    className="w-full h-56 object-cover block"
                  />
                ) : (
                  <div className="h-56 flex items-center justify-center font-mono-tech text-xs text-[#52514E]">
                    等待 PASCAL VOC 2012 锚点实景图同步...
                  </div>
                )}
                <div className="absolute bottom-2 left-2 right-2 bg-[#161615]/85 text-[#F6F4EE] px-2.5 py-1.5 font-mono-tech text-[10px] flex flex-wrap items-center justify-between gap-1">
                  <span>数据源: {ch1Data?.source ?? 'PASCAL VOC 2012'}</span>
                  {ch1Data && activeNode.id === 'ch2' && <span>SIFT 关键点: {ch1Data.sift_count}</span>}
                  {ch1Data && activeNode.id === 'ch4' && <span>分割类别: {ch1Data.seg_classes.join(', ')}</span>}
                  {ch1Data && activeNode.id === 'ch5' && <span>检测目标: {ch1Data.detections.length} 个实例</span>}
                  {ch1Data && activeNode.id === 'ch8' && <span>检测骨架: {ch1Data.pose_persons} 人 (17关节点)</span>}
                </div>
              </div>
            )}

            {/* 当选中第 3 章时补充展示该场景的真实分类 Top-5 概率 */}
            {activeNode.id === 'ch3' && ch1Data && (
              <div className="bg-[#FFFFFF] border border-[#161615] p-2.5 space-y-1.5">
                <div className="font-mono-tech text-[10px] text-[#52514E]">
                  场景分类输出（CLIP 语义打分 Top-3）：
                </div>
                {ch1Data.cls_scores.slice(0, 3).map((s) => (
                  <div key={s.label} className="flex items-center justify-between text-[11px] gap-2">
                    <span className="truncate text-[#161615]">{s.label}</span>
                    <span className="font-mono-tech font-bold text-[#FF4D00]">{s.prob}%</span>
                  </div>
                ))}
              </div>
            )}
          </div>

          {/* 工程规格详情卡 */}
          <div className="bg-[#FFFFFF] border-[1.5px] border-[#161615] p-4 space-y-3">
            <div className="text-xs text-[#52514E] leading-relaxed">{activeNode.summary}</div>

            <div className="grid grid-cols-1 gap-2 text-xs">
              <div className="bg-[#F6F4EE] border border-[#161615]/25 px-3 py-2">
                <span className="font-mono-tech text-[10px] text-[#1D4ED8] font-bold block">INPUT → OUTPUT</span>
                <span className="text-[#161615]">
                  {activeNode.inputSpec} <span className="font-bold text-[#FF4D00]">→</span> {activeNode.outputSpec}
                </span>
              </div>
              <div className="bg-[#F6F4EE] border border-[#161615]/25 px-3 py-2">
                <span className="font-mono-tech text-[10px] text-[#52514E] font-bold block">课程上机对应</span>
                <span className="text-[#161615]">{activeNode.courseHomework}</span>
              </div>
            </div>

            <div className="space-y-1.5 text-[11px]">
              <div>
                <span className="font-mono-tech font-bold text-[#1D4ED8] mr-1.5">传统方法:</span>
                <span className="text-[#52514E]">{activeNode.classicalMethods.join(' · ')}</span>
              </div>
              <div>
                <span className="font-mono-tech font-bold text-[#FF4D00] mr-1.5">深度学习:</span>
                <span className="text-[#52514E]">{activeNode.deepMethods.join(' · ')}</span>
              </div>
              <div>
                <span className="font-mono-tech font-bold text-[#059669] mr-1.5">前沿拓展:</span>
                <span className="text-[#52514E]">{activeNode.frontierMethods.join(' · ')}</span>
              </div>
            </div>

            {activeNode.route ? (
              <Link
                to={activeNode.route}
                className="w-full inline-flex items-center justify-center gap-2 px-4 py-2 bg-[#161615] text-[#F6F4EE] text-xs font-semibold border border-[#161615] shadow-[3px_3px_0_0_#FF4D00] hover:bg-[#FF4D00] transition-colors"
              >
                进入 {activeNode.chapterNo} {activeNode.title} 完整实验
                <ArrowRight className="w-3.5 h-3.5" />
              </Link>
            ) : (
              <div className="w-full text-center px-4 py-2 bg-[#ECE8DD] text-[#52514E] font-mono-tech text-[11px] border border-[#161615]/30">
                {activeNode.chapterNo} 将在下一阶段接入实验数据与交互
              </div>
            )}
          </div>
        </div>
      </div>
    </BlueprintCard>
  )
}
