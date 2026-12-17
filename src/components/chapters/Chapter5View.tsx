import { ChapterKnowledgeDeck } from './ChapterKnowledgeDeck'
import { useMemo, useState } from 'react'
import { expImgUrl } from '../../lib/api'
import { iou } from '../../lib/detection'
import type { Box, CocoDetectorScores, DetectionMetrics, SahiScene } from '../../types/advancedExperiments'
import { BlueprintCard } from '../blueprint/BlueprintCard'
import { ColorMath } from '../blueprint/ColorMath'
import { SplitComparator } from '../blueprint/SplitComparator'
import { HorizontalBarList, MetricTile } from '../experiments/VisualWidgets'
import { Ch5LiveLab } from '../live/Ch5LiveLab'
import { Ch5SceneComparison } from '../live/Ch5SceneComparison'
import type { BackendProps } from '../live/LiveStatusBanner'
import { chipButton } from '../live/shared'
import { AnalysisNote, ChapterTabs, DataTable, Figure, gain, ParadigmCard, pct, pp, PrincipleNote, type ChapterTab } from './ChapterKit'

const GT: Box = [90, 50, 230, 170]
const GT2: Box = [236, 96, 304, 190]
const NMS_CANDIDATES: Array<{ box: Box; score: number }> = [
  { box: [86, 46, 226, 168], score: 0.92 }, { box: [98, 58, 240, 176], score: 0.85 }, { box: [80, 40, 214, 160], score: 0.71 },
  { box: [140, 70, 252, 186], score: 0.55 }, { box: [238, 92, 300, 186], score: 0.81 }, { box: [228, 100, 298, 196], score: 0.62 },
]

function Rect({ box, stroke, dashed, fill = 'none', width = 2.5 }: { box: Box; stroke: string; dashed?: boolean; fill?: string; width?: number }) {
  return <rect x={box[0]} y={box[1]} width={box[2] - box[0]} height={box[3] - box[1]} fill={fill} stroke={stroke} strokeWidth={width} strokeDasharray={dashed ? '6 4' : undefined} />
}

/** IoU / NMS / Anchor 三合一交互图解。 */
function DetectionPrimer() {
  const [mode, setMode] = useState<'iou' | 'nms' | 'anchor'>('iou')
  const [dx, setDx] = useState(28)
  const [dy, setDy] = useState(-12)
  const [scale, setScale] = useState(1.1)
  const [nmsIou, setNmsIou] = useState(0.5)
  const pred: Box = [160 + dx - 70 * scale, 110 + dy - 60 * scale, 160 + dx + 70 * scale, 110 + dy + 60 * scale]
  const value = iou(pred, GT)
  const inter: Box = [Math.max(pred[0], GT[0]), Math.max(pred[1], GT[1]), Math.min(pred[2], GT[2]), Math.min(pred[3], GT[3])]
  const kept = useMemo(() => {
    const order = NMS_CANDIDATES.map((row, index) => ({ ...row, index })).sort((a, b) => b.score - a.score)
    const keep: number[] = []
    for (const row of order) if (!keep.some(k => iou(NMS_CANDIDATES[k].box, row.box) > nmsIou)) keep.push(row.index)
    return new Set(keep)
  }, [nmsIou])
  const anchors = ([[1, 2], [1, 1], [2, 1]] as const).map(([w, h]) => {
    const aw = 120 * Math.sqrt(w / h), ah = 120 * Math.sqrt(h / w)
    const box: Box = [160 - aw / 2, 110 - ah / 2, 160 + aw / 2, 110 + ah / 2]
    const v = iou(box, GT)
    return { box, ratio: `${w}:${h}`, iou: v, label: v >= 0.7 ? '正样本' : v < 0.3 ? '负样本' : '忽略' }
  })
  return <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
    <div className="space-y-3 lg:col-span-5">
      <div className="flex gap-1.5">
        {([['iou', 'IoU 交并比'], ['nms', 'NMS 非极大值抑制'], ['anchor', 'Anchor 匹配']] as const).map(([id, label]) =>
          <button key={id} type="button" className={chipButton} aria-pressed={mode === id} onClick={() => setMode(id)}>{label}</button>)}
      </div>
      {mode === 'iou' && <>
        <label className="block text-xs"><span className="font-mono-tech">水平偏移 Δx = {dx}</span><input type="range" className="bp-slider mt-2" min={-80} max={80} value={dx} onChange={event => setDx(Number(event.target.value))} /></label>
        <label className="block text-xs"><span className="font-mono-tech">垂直偏移 Δy = {dy}</span><input type="range" className="bp-slider mt-2" min={-60} max={60} value={dy} onChange={event => setDy(Number(event.target.value))} /></label>
        <label className="block text-xs"><span className="font-mono-tech">尺度 s = {scale.toFixed(2)}</span><input type="range" className="bp-slider bp-slider-cobalt mt-2" min={0.5} max={1.6} step={0.05} value={scale} onChange={event => setScale(Number(event.target.value))} /></label>
        <div className="grid grid-cols-2 gap-2">
          <MetricTile label="IoU" value={value.toFixed(3)} accent="signal" />
          <MetricTile label="IoU ≥ 0.5 判定" value={value >= 0.5 ? 'TP' : 'FP'} sub="COCO AP50 的匹配阈值" accent={value >= 0.5 ? 'positive' : 'cobalt'} />
        </div>
      </>}
      {mode === 'nms' && <>
        <label className="block text-xs"><span className="font-mono-tech">NMS IoU 阈值 = {nmsIou.toFixed(2)}</span><input type="range" className="bp-slider mt-2" min={0.1} max={0.9} step={0.05} value={nmsIou} onChange={event => setNmsIou(Number(event.target.value))} /></label>
        <ol className="space-y-1 text-xs">
          {NMS_CANDIDATES.map((row, index) => ({ ...row, index })).sort((a, b) => b.score - a.score).map(row =>
            <li key={row.index} className={`flex justify-between border px-2 py-1 font-mono-tech ${kept.has(row.index) ? 'border-[#FF4D00] bg-[#FF4D00]/10' : 'border-[#161615]/20 text-[#7C7A74] line-through'}`}>
              <span>候选 {row.index + 1} · score {row.score.toFixed(2)}</span><span>{kept.has(row.index) ? '保留' : '抑制'}</span></li>)}
        </ol>
        <p className="text-xs text-[#52514E]">阈值越低抑制越狠：0.2 以下连相邻的第二只目标也可能被误删；0.8 以上同一目标会残留多个重复框。</p>
      </>}
      {mode === 'anchor' && <>
        <ul className="space-y-1 text-xs">
          {anchors.map(anchor => <li key={anchor.ratio} className="flex justify-between border border-[#161615]/25 bg-[#F6F4EE] px-2 py-1 font-mono-tech">
            <span>宽高比 {anchor.ratio}</span><span>IoU {anchor.iou.toFixed(3)} · <strong className={anchor.label === '正样本' ? 'text-[#059669]' : anchor.label === '负样本' ? 'text-[#E11D48]' : ''}>{anchor.label}</strong></span></li>)}
        </ul>
        <p className="text-xs text-[#52514E]">Faster R-CNN 的 RPN 在每个特征图位置放置多尺度、多宽高比的 anchor，与真值 IoU ≥ 0.7 记正样本、&lt; 0.3 记负样本，其余不参与训练，再回归中心偏移与宽高缩放。</p>
      </>}
    </div>
    <div className="lg:col-span-7">
      <svg viewBox="0 0 320 220" className="block w-full border-[1.5px] border-[#161615] bg-[#F6F4EE]" role="img" aria-label="检测框几何图解">
        <defs><pattern id="grid5" width="20" height="20" patternUnits="userSpaceOnUse"><path d="M 20 0 L 0 0 0 20" fill="none" stroke="#161615" strokeOpacity="0.06" /></pattern></defs>
        <rect width="320" height="220" fill="url(#grid5)" />
        <Rect box={GT} stroke="#1D4ED8" dashed />
        <text x={GT[0]} y={GT[1] - 4} fontSize="9" className="fill-[#1D4ED8] font-mono-tech">真值 GT</text>
        {mode === 'iou' && <>
          {inter[2] > inter[0] && inter[3] > inter[1] && <Rect box={inter} stroke="none" fill="rgba(255,77,0,0.25)" />}
          <Rect box={pred} stroke="#FF4D00" />
          <text x={pred[0]} y={pred[3] + 11} fontSize="9" className="fill-[#FF4D00] font-mono-tech">预测框 · IoU {value.toFixed(2)}</text>
        </>}
        {mode === 'nms' && <>
          <Rect box={GT2} stroke="#1D4ED8" dashed />
          {NMS_CANDIDATES.map((row, index) => <g key={index}>
            <Rect box={row.box} stroke={kept.has(index) ? '#FF4D00' : '#7C7A74'} dashed={!kept.has(index)} width={kept.has(index) ? 2.5 : 1.2} />
            {kept.has(index) && <text x={row.box[0] + 2} y={row.box[1] + 10} fontSize="8.5" className="fill-[#FF4D00] font-mono-tech">{row.score.toFixed(2)}</text>}
          </g>)}
        </>}
        {mode === 'anchor' && anchors.map((anchor, index) => <g key={anchor.ratio}>
          <Rect box={anchor.box} stroke={['#7340A9', '#10963F', '#D97706'][index]} width={2} dashed={anchor.label !== '正样本'} />
          <text x={anchor.box[2] + 2} y={anchor.box[1] + 10 + index * 10} fontSize="8.5" fill={['#7340A9', '#10963F', '#D97706'][index]} className="font-mono-tech">{anchor.ratio}</text>
        </g>)}
      </svg>
    </div>
  </div>
}

const SAHI_SCENES: Record<SahiScene, string> = { dense_traffic: '十字路口密集车流 / 行人', dense_herd: '远景草场密集目标' }

interface DetectorStyle {
  name: string
  paradigm: string
  color: string
  labelPosition: 'left' | 'right' | 'below'
}

const DETECTOR_STYLES: Partial<Record<string, DetectorStyle>> = {
  YOLOv8n: { name: 'YOLOv8n', paradigm: '轻量单阶段', color: '#FF4D00', labelPosition: 'right' },
  'Faster R-CNN R50-FPN v2': { name: 'Faster R-CNN', paradigm: '经典两阶段', color: '#1D4ED8', labelPosition: 'below' },
  'Mask R-CNN R50-FPN v2': { name: 'Mask R-CNN', paradigm: '两阶段+掩码', color: '#7340A9', labelPosition: 'left' },
  YOLOv8l: { name: 'YOLOv8l', paradigm: '同量级单阶段', color: '#D97706', labelPosition: 'left' },
  'RT-DETR-L': { name: 'RT-DETR-L', paradigm: '端到端免 NMS', color: '#047857', labelPosition: 'right' },
}

type DetectorResult = CocoDetectorScores & DetectorStyle

const parameterLabel = (count?: number) => count === undefined ? '—' : `${(count / 1e6).toFixed(2)} M`

function SpeedAccuracyPlot({ models, device }: { models: DetectorResult[]; device: string }) {
  const left = 46, right = 552, top = 42, bottom = 243
  const maxMs = Math.ceil(Math.max(20, ...models.map(model => model.p50_ms)) / 20) * 20
  const apTicks = [38, 44, 50, 56, 62]
  const x = (ms: number) => left + (ms / maxMs) * (right - left)
  const y = (ap: number) => bottom - (ap - apTicks[0]) / (apTicks[4] - apTicks[0]) * (bottom - top)
  return <figure className="border border-[#161615] bg-white p-3 sm:p-4">
    <figcaption className="flex flex-wrap items-baseline justify-between gap-1 text-xs">
      <strong>精度与速度权衡</strong><span className="text-[#52514E]">气泡面积表示参数量</span>
    </figcaption>
    <svg viewBox="0 0 580 284" className="mx-auto block w-full max-w-3xl font-mono-tech" role="img" aria-label={`COCO AP50:95 与 ${device} 单图中位耗时（p50）散点图`}>
      <text x="13" y="22" fontSize="12" fill="#161615">AP50:95 (%)</text>
      {apTicks.map(value => <g key={value}>
        <line x1={left} x2={right} y1={y(value)} y2={y(value)} stroke="#CFC9B8" strokeDasharray="4 3" />
        <text x={left - 9} y={y(value) + 4} textAnchor="end" fill="#52514E" fontSize="12">{value}</text>
      </g>)}
      {[0, .25, .5, .75, 1].map(fraction => <g key={fraction}>
        <line x1={x(fraction * maxMs)} x2={x(fraction * maxMs)} y1={top} y2={bottom} stroke="#CFC9B8" strokeDasharray="4 3" />
        <text x={x(fraction * maxMs)} y={bottom + 17} textAnchor="middle" fontSize="12" fill="#52514E">{fraction * maxMs}</text>
      </g>)}
      <path d={`M${left} ${top}V${bottom}H${right}`} fill="none" stroke="#161615" strokeWidth="1.4" />
      <text x={(left + right) / 2} y="278" textAnchor="middle" fontSize="12" fill="#161615">单图中位耗时（p50，ms）</text>
      {models.map(model => {
        const radius = model.parameters === undefined ? 0 : 3 * Math.sqrt(model.parameters / 1e6)
        const offset = radius + 8
        const labels = {
          left: { x: -offset, y: -11, anchor: 'end' },
          right: { x: offset, y: -3, anchor: 'start' },
          below: { x: 0, y: offset + 7, anchor: 'middle' },
        } as const
        const label = labels[model.labelPosition]
        return <g key={model.model} transform={`translate(${x(model.p50_ms)} ${y(model.ap * 100)})`}>
          <title>{`${model.model}，AP50:95 ${pct(model.ap)}，中位耗时（p50）${model.p50_ms} ms，参数量 ${parameterLabel(model.parameters)}`}</title>
          <circle r={radius} fill={model.color} fillOpacity=".2" stroke={model.color} strokeWidth="1.7" />
          <circle r="2.5" fill={model.color} />
          <text x={label.x} y={label.y} textAnchor={label.anchor} fill="#161615" fontSize="13" fontWeight="700">{model.name}</text>
          <text x={label.x} y={label.y + 19} textAnchor={label.anchor} fill="#52514E" fontSize="11">{pct(model.ap)} / {model.p50_ms} ms</text>
        </g>
      })}
    </svg>
  </figure>
}

export function Chapter5View({ data, ...backend }: { data: DetectionMetrics } & BackendProps) {
  const [tab, setTab] = useState<ChapterTab>('basic')
  const [scene, setScene] = useState<SahiScene>('dense_traffic')
  const [streetModel, setStreetModel] = useState<'rtdetr' | 'faster'>('rtdetr')
  const v = data.visuals
  const coco = data.coco
  const { full, tiles, fused } = coco?.results ?? {}
  const sahiResult = fused ?? tiles
  const tileArea = fused?.tile_max_px_area
  const tileSide = tileArea === undefined ? undefined : Math.sqrt(tileArea)
  const recovered = fused ? fused.small_recovered : coco?.small_recovered
  const lost = fused ? fused.small_lost : coco?.small_lost
  const netRecovered = recovered !== undefined && lost !== undefined ? recovered - lost : undefined
  const samples = v?.coco_samples
  const sahi = samples?.sahi[scene]
  const street = samples?.street
  const streetRtdetr = streetModel === 'rtdetr' ? street?.rtdetr : undefined
  const streetRightName = streetRtdetr ? 'RT-DETR-L' : 'Faster R-CNN'
  const streetRightCount = streetRtdetr ? street?.rtdetr_count : street?.faster_count
  const benchmark = data.twostage
  const benchmarkScope = benchmark ? `COCO val2017 固定 ${benchmark.image_count} 张图像` : undefined
  const detectors: DetectorResult[] = (benchmark?.results ?? []).map(result => ({
    ...result,
    parameters: result.parameters ?? (result.model === 'YOLOv8n' ? samples?.yolo_parameters : undefined),
    ...(DETECTOR_STYLES[result.model] ?? { name: result.model, paradigm: '—', color: '#52514E', labelPosition: 'right' }),
  }))
  const yolo = detectors.find(model => model.model === 'YOLOv8n')
  const faster = detectors.find(model => model.name === 'Faster R-CNN')
  const mask = detectors.find(model => model.name === 'Mask R-CNN')
  const yoloLarge = detectors.find(model => model.model === 'YOLOv8l')
  const rtdetr = detectors.find(model => model.model === 'RT-DETR-L')
  const runs = v?.viola_jones_ablation.runs ?? []
  return <div className="space-y-6">
    <ChapterTabs tab={tab} onChange={setTab} items={[
      { id: 'basic', label: '01 / 基础原理', desc: 'IoU · NMS · Anchor 交互图解与三代检测范式' },
      { id: 'lab', label: '02 / 上机实验（上机 5 全套 + 6-1/6-2）', desc: 'HOG+SVM、Viola–Jones、Faster/Mask R-CNN、YOLOv1/v3' },
      { id: 'upgrade', label: '03 / 改进与对比', desc: 'SAHI 尺度门控、检测器对比与工业微缺拓展' },
      { id: 'live', label: '04 / 实时实验台', desc: '智净云联 · 桶内垃圾检测与多模态分拣决策台' },
    ]} />

    {tab === 'basic' && <div className="space-y-6">
      <BlueprintCard figNo="原理 5.1" tag="检测任务与评价" title="检测框的三个基本操作：IoU 评价、NMS 去重、Anchor 匹配">
        <div className="space-y-5">
          <PrincipleNote title="定位、去重与先验框">目标检测同时回答“是什么”和“在哪里”：输出类别、置信度与边界框。交并比 IoU 衡量预测框与真值框的重叠程度，是 TP/FP 判定和 mAP 计算的基础；NMS 在同类候选框中按分数保留局部最优、抑制重复框；Anchor 为回归提供不同尺度与宽高比的先验框。</PrincipleNote>
          <DetectionPrimer />
          <ColorMath latex="\mathrm{IoU}(A,B)=\frac{|A\cap B|}{|A\cup B|},\qquad \mathrm{AP}=\int_0^1 p(r)\,\mathrm{d}r,\qquad \text{NMS: } \mathrm{IoU}(b_i, b_{\max}) > N_t \Rightarrow s_i \leftarrow 0"
            caption="IoU 交并比、AP（P–R 曲线下面积）与 NMS 抑制规则"
            tokens={[
              { symbol: 'IoU ≥ 0.5', label: 'AP50 匹配', meaning: 'COCO 另取 0.50:0.95 十个阈值求平均得 AP', color: 'signal' },
              { symbol: 'N_t', label: 'NMS 阈值', meaning: '通常 0.45–0.5，越小抑制越强', color: 'cobalt' },
              { symbol: 'p(r)', label: 'P–R 曲线', meaning: '按置信度排序逐点计算精确率与召回率', color: 'positive' },
            ]} />
        </div>
      </BlueprintCard>
      <BlueprintCard figNo="原理 5.2" tag="检测范式演进" title="从手工特征到两阶段和单阶段检测器">
        <div className="space-y-5">
          <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
            <ParadigmCard tone="ink" title="① 传统手工特征 + 滑窗" subtitle="HOG + SVM / Haar + AdaBoost 级联"
              points={['多尺度滑窗穷举候选位置', 'HOG 统计局部梯度方向直方图，线性 SVM 分类', 'Viola–Jones 用积分图 O(1) 计算 Haar 特征，级联早拒背景', '依赖人工设计特征，对姿态和遮挡敏感']}
              footer="上机 6-1 车辆检测 · 上机 6-2 人脸检测" />
            <ParadigmCard tone="cobalt" title="② 两阶段：区域提议 + 分类回归" subtitle="R-CNN → Fast R-CNN → Faster R-CNN → Mask R-CNN"
              points={['RPN 在共享特征图上生成候选框（替代选择性搜索）', 'RoI Pooling / RoI Align 把候选区域对齐成固定尺寸', '第二阶段精分类并回归框偏移', 'Mask R-CNN 增加并行的逐 RoI 掩码分支']}
              footer={faster ? `AP50 ${pct(faster.ap50)}，中位耗时（p50）${faster.p50_ms} ms` : '上机 5-1 / 5-2'} />
            <ParadigmCard tone="signal" title="③ 单阶段：密集网格直接回归" subtitle="YOLOv1 → YOLOv3 → YOLOv8"
              points={['YOLOv1：S×S 网格每格预测 B 个框 + 一组类别概率', 'YOLOv3：Darknet-53 + 13/26/52 三尺度预测，每尺度 3 个 anchor', 'YOLOv8：无 anchor 解耦头，分类与回归分支分离', '一次前向直接预测类别和边界框']}
              footer={yolo ? `AP50 ${pct(yolo.ap50)}，中位耗时（p50）${yolo.p50_ms} ms` : '上机 5-3 / 5-4'} />
          </div>
          {benchmark && yolo && faster && <AnalysisNote title="范式对比结论">
            <li>用 {benchmark.device} 在同一批 {benchmarkScope}上评测时，YOLOv8n 单图中位耗时（p50）为 <strong>{yolo.p50_ms} ms</strong>。Faster R-CNN 的中位耗时（p50）为 {faster.p50_ms} ms，框 AP50:95 从 YOLOv8n 的 {pct(yolo.ap)} 提高到 {pct(faster.ap)}。</li>
            {yoloLarge && <li>换成参数量与 Faster R-CNN 接近的 YOLOv8l，框 AP50:95 达到 <strong>{pct(yoloLarge.ap)}</strong>，小目标 AP 也从 {pct(faster.ap_small)} 提高到 {pct(yoloLarge.ap_small)}。比较检测范式时，应把模型规模和延迟一起考虑。</li>}
            {rtdetr && <li>端到端的 RT-DETR-L 无需 NMS，在本组模型中框 AP50:95 最高（<strong>{pct(rtdetr.ap)}</strong>）。{mask && '遇到需要像素级实例轮廓的任务，可以选用带掩码分支的 Mask R-CNN。'}</li>}
          </AnalysisNote>}
        </div>
      </BlueprintCard>
      <ChapterKnowledgeDeck chapter="ch5" />
    </div>}

    {tab === 'lab' && v && <div className="space-y-6">
      <BlueprintCard figNo="上机 5.1" tag="上机 6-1 · 6-2 · 传统检测" title="HOG + SVM 车辆滑窗检测与 Viola–Jones 级联人脸检测">
        <div className="space-y-5">
          <PrincipleNote title="上机 6-1 原理要点">HOG 把 64×64 窗口划分为 8×8 像素的 cell，统计 9 个无符号方向的梯度幅值直方图，并在 2×2 cell 的 block 内做归一化以抵抗光照变化；线性 SVM 在车辆 / 非车辆图块上训练。检测时在下半幅画面上用 64、96、128 三种窗口、半窗步长滑动，正分窗口在热力图上累计投票，阈值化后取连通域外接框合并结果。</PrincipleNote>
          <Figure chapter="ch5" file={v.hog_pipeline.image} alt="HOG 车辆检测四联图：原图、HOG 特征、滑窗热力图、合框结果" title="1. 课程道路视频 test_video.mp4：原图 / HOG 梯度方向 / 滑窗响应热力图 / 连通域合框" />
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            <MetricTile label="留出来源平衡准确率" value={pct(v.hog_pipeline.balanced_accuracy, 1)} sub={`训练 ${v.hog_pipeline.training_patches} 块 · 留出 ${v.hog_pipeline.held_out_patches} 块`} accent="cobalt" />
            <MetricTile label="整帧滑窗数" value={v.hog_pipeline.windows} sub="64 / 96 / 128 三尺度" />
            <MetricTile label="合并候选区域" value={v.hog_pipeline.merged_regions} sub="票数 ≥ 2 的连通域" accent="signal" />
            <MetricTile label="真实车辆命中" value="2 / 2" sub="区域 3、5 覆盖两辆车" accent="positive" />
          </div>
          <AnalysisNote>
            <li>线性 SVM 在按来源留出的 500 个图块上平衡准确率为 <strong>{pct(v.hog_pipeline.balanced_accuracy, 1)}</strong>，但整帧 {v.hog_pipeline.windows} 个窗口逐一判别后，6 个候选区域中只有区域 3、5 对应真实车辆，其余落在护栏和路面阴影上。</li>
            <li>块级约 19% 的错误率在数百个窗口上累积，正是滑窗范式误检多的根源；提高票数阈值、加入难例挖掘或改用 CNN 特征可以缓解。</li>
          </AnalysisNote>

          <div className="space-y-4 border-t border-[#161615]/15 pt-5">
            <PrincipleNote title="上机 6-2 原理要点">Viola–Jones 用积分图在常数时间内计算矩形 Haar 特征，AdaBoost 从海量特征中挑选弱分类器，再串成级联：前几级用很少的特征快速拒绝大部分背景窗口。<code>scaleFactor</code> 决定图像金字塔相邻层的缩放比，<code>minNeighbors</code> 要求一个位置至少被多少个相邻窗口同时判为人脸。</PrincipleNote>
            <Figure chapter="ch5" file={v.viola_jones_ablation.image} alt="Viola-Jones 三组参数消融：合照与密集人群" title="2. OpenCV Haar 级联三组参数消融（上：PASCAL VOC 合照 3 人；下：密集人群）" />
            <DataTable label="Viola–Jones 参数消融" columns={['参数 (scaleFactor, minNeighbors)', '合照检出', '合照耗时', '人群检出', '人群耗时']}
              rows={[...new Set(runs.map(r => `${r.scale_factor},${r.min_neighbors}`))].map(key => {
                const [group, dense] = runs.filter(r => `${r.scale_factor},${r.min_neighbors}` === key)
                return [`(${key.replace(',', ', ')})`, `${group.boxes} 个`, `${group.elapsed_ms} ms`, `${dense.boxes} 个`, `${dense.elapsed_ms} ms`]
              })} highlight={1} />
            <AnalysisNote>
              <li>合照中真实人脸为 3 张：(1.05, 3) 检出 {runs[0]?.boxes} 个，多出的一个落在衬衫纹理上；(1.1, 5) 恰好检出 3 张且无误检；(1.3, 8) 只剩 1 张。</li>
              <li>密集人群中检出数随参数收紧从 {runs[1]?.boxes} 降到 {runs[5]?.boxes}，耗时从 {runs[1]?.elapsed_ms} ms 降到 {runs[5]?.elapsed_ms} ms。</li>
              <li>scaleFactor 越小金字塔层数越多、越慢也越容易召回小脸；minNeighbors 越大误检越少但漏检增加。</li>
              <li>同一张人群图上 YuNet 在 0.6 阈值下检出 27 张（见第 6 章），说明级联 Haar 对侧脸、墨镜和帽檐遮挡的鲁棒性有限。</li>
            </AnalysisNote>
          </div>
        </div>
      </BlueprintCard>

      <BlueprintCard figNo="上机 5.2" tag="上机 5-1 · 5-2 · 两阶段" title="Faster R-CNN 检测框 vs Mask R-CNN 实例掩码（同图实测）">
        <div className="space-y-5">
          <PrincipleNote title="上机 5-1 / 5-2 原理要点">Faster R-CNN 由骨干网络 + FPN 提取多尺度特征，RPN 生成候选框，RoI Align 按候选框双线性采样固定尺寸特征，再由检测头输出类别和框偏移。Mask R-CNN 在检测头旁并行增加一个小型 FCN 掩码分支，为每个 RoI 预测 28×28 的前景概率图，从“框出目标”细化到“逐像素分出每个实例”。</PrincipleNote>
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12 lg:items-stretch">
            <div className="lg:col-span-7">
              <SplitComparator beforeLabel="Faster R-CNN · 检测框" afterLabel="Mask R-CNN · 实例掩码" heightClass="h-[26rem] sm:h-[32rem]" initialPercent={50}
                beforeContent={<img src={expImgUrl('ch5', v.two_stage_compare.faster_rcnn.image)} alt="Faster R-CNN 检测框" className="size-full object-contain" />}
                afterContent={<img src={expImgUrl('ch5', v.two_stage_compare.mask_rcnn.image)} alt="Mask R-CNN 实例掩码" className="size-full object-contain" />} />
              <p className="mt-2 text-[11px] text-[#52514E]">输入：{v.two_stage_compare.source}；{v.two_stage_compare.weights}，置信度 ≥ {v.two_stage_compare.score_threshold}，本机 CPU 单图约 {(v.two_stage_compare.faster_rcnn.cpu_latency_ms / 1000).toFixed(1)} s / {(v.two_stage_compare.mask_rcnn.cpu_latency_ms / 1000).toFixed(1)} s。</p>
            </div>
            <div className="flex flex-col gap-3 lg:col-span-5">
              {faster && mask && <div className="grid grid-cols-2 gap-3">
                <MetricTile label="Faster R-CNN AP50" value={pct(faster.ap50)} sub={`AP ${pct(faster.ap)} · 小目标 ${pct(faster.ap_small)}`} accent="cobalt" />
                <MetricTile label="Mask R-CNN 掩码 AP" value={pct(mask.mask_ap ?? 0)} sub={`框 AP ${pct(mask.ap)} · AP50 ${pct(mask.ap50)}`} accent="signal" />
                <MetricTile label="4090 单图中位耗时（p50）" value={`${faster.p50_ms} / ${mask.p50_ms} ms`} sub="Faster / Mask" />
                <MetricTile label="参数量" value={`${((faster.parameters ?? 0) / 1e6).toFixed(1)} / ${((mask.parameters ?? 0) / 1e6).toFixed(1)} M`} sub="掩码分支约 +2.6 M" />
              </div>}
              <div className="flex-1 border border-[#161615] bg-[#F6F4EE] p-3">
                <div className="mb-2 font-mono-tech text-[11px] font-bold">本图检出（置信度 ≥ 0.5）</div>
                <div className="grid grid-cols-2 gap-3 text-xs">
                  {(['faster_rcnn', 'mask_rcnn'] as const).map(key => <div key={key}>
                    <div className="mb-1 font-semibold">{key === 'faster_rcnn' ? 'Faster R-CNN' : 'Mask R-CNN'}</div>
                    <ul className="space-y-0.5 font-mono-tech text-[11px]">{v.two_stage_compare[key].detections.map((d, index) => <li key={index}>{d.label} {d.score.toFixed(3)}</li>)}</ul>
                  </div>)}
                </div>
              </div>
            </div>
          </div>
          {faster && mask && <AnalysisNote>
            <li>COCO 固定 300 张子集上两者的框 AP 几乎相同（{pct(faster.ap)} vs {pct(mask.ap)}），说明掩码分支不损害检测；Mask AP 为 <strong>{pct(mask.mask_ap ?? 0)}</strong>，低于框 AP，因为像素级 IoU 对边界误差更敏感。</li>
            <li>掩码分支让 RTX 4090 中位耗时（p50）从 {faster.p50_ms} ms 增至 {mask.p50_ms} ms。</li>
            <li>拖动对比可见：检测框把车手与自行车的背景一并框入，而实例掩码沿车轮、车架和人体轮廓分割，车轮辐条之间的赛道背景被排除在外。</li>
          </AnalysisNote>}
        </div>
      </BlueprintCard>

      {data.classroom?.yolov1 && data.classroom.yolov3 && <BlueprintCard figNo="上机 5.3" tag="上机 5-3 · 5-4 · 单阶段" title="YOLOv1 网格预测与 YOLOv3 三尺度检测">
        <div className="space-y-5">
          <div className="grid grid-cols-1 gap-6 md:grid-cols-2 md:items-stretch">
            <div className="flex flex-col gap-3">
              <PrincipleNote title="上机 5-4 · YOLOv1">输入 448×448 划分为 7×7 网格，每格预测 2 个框（x, y, w, h, 置信度）与一组共享的类别概率，输出张量 {data.classroom.yolov1.output_shape.slice(1).join(' × ')}。目标中心落在哪一格就由哪一格负责。</PrincipleNote>
              <Figure chapter="ch5" file={data.classroom.yolov1.image} alt="YOLOv1 课程几何样例与参考框" className="flex-1" imgClass="h-72 w-full object-contain [image-rendering:pixelated]"
                caption={`课程几何生成器样例与参考框；模型初始化后的前向损失 ${data.classroom.yolov1.initialized_loss.toFixed(2)}。`} />
            </div>
            <div className="flex flex-col gap-3">
              <PrincipleNote title="上机 5-3 · YOLOv3">Darknet-53 骨干 + 类 FPN 的上采样融合，在 {data.classroom.yolov3.scales.map(s => `${s}×${s}`).join(' / ')} 三个尺度上各用 3 个 anchor 预测，分别负责大、中、小目标；类别改用独立的 sigmoid 二分类。</PrincipleNote>
              <Figure chapter="ch5" file={data.classroom.yolov3.image} alt="Darknet YOLOv3 检测结果" className="flex-1" imgClass="h-72 w-full object-contain"
                caption={`原版 Darknet 权重推理，NMS 后保留 ${data.classroom.yolov3.detections.map(d => `${d.label} ${d.score.toFixed(2)}`).join('、')}。`} />
            </div>
          </div>
          <AnalysisNote>
            <li>YOLOv1 每格只有一组类别概率、最多输出 2 个框，因此多个小目标中心落进同一格时只能保留一个，这就是“同格限制”，也是 YOLOv1 小目标与密集目标召回差的直接原因。</li>
            <li>YOLOv3 用三尺度 + 每尺度 3 个 anchor 共 9 个先验框，52×52 的细网格专门负责小目标，在本样例中两只猫都以 0.93 以上的置信度检出。</li>
          </AnalysisNote>
        </div>
      </BlueprintCard>}
    </div>}

    {tab === 'upgrade' && <div className="space-y-6">
      {coco && full && tiles && sahiResult && <BlueprintCard figNo="改进 5.1" tag="SAHI 切片推理" title={fused ? 'SAHI 切片推理与尺度门控融合' : '全图推理与 SAHI 切片对比'}>
        <div className="space-y-5">
          <PrincipleNote title="全图与切片的尺度分工">
            全图缩放会压缩小目标的细节，增加漏检。SAHI 将原图切成 {coco.tile_size}×{coco.tile_size} 的重叠窗口，步长为 {coco.tile_stride} px，使小目标在网络输入中占据更多像素。纯切片又会截断大中目标，产生与完整目标框 IoU 偏低的碎片，常规 NMS 难以将其去除，实测总 AP50:95 降至 {pct(tiles.ap)}。
            {fused && <>尺度门控由全图检测保留大中目标，切片分支仅补充{tileArea === undefined ? '小尺度候选框' : `映射回原图后面积不超过 ${tileArea.toLocaleString()} px² 的候选框`}，合并后再按类别执行 NMS，使总 AP50:95 回升至 {pct(fused.ap)}。</>}
          </PrincipleNote>
          {sahi && <div className="mx-auto max-w-3xl space-y-3">
            <div className="flex flex-wrap gap-1.5" aria-label="SAHI 实景样图">
              {(Object.keys(SAHI_SCENES) as SahiScene[]).map(id => <button key={id} type="button" className={chipButton} aria-pressed={scene === id} onClick={() => setScene(id)}>{SAHI_SCENES[id]}</button>)}
            </div>
              <SplitComparator beforeLabel={`原生全图（${sahi.full_count} 框）`} afterLabel={`纯切片（${sahi.tile_count} 框）`} heightClass="h-auto" aspectRatio={sahi.width / sahi.height} initialPercent={50}
                beforeContent={<img src={expImgUrl('ch5', sahi.full)} alt={`${SAHI_SCENES[scene]}全图推理结果`} className="size-full object-contain" />}
                afterContent={<img src={expImgUrl('ch5', sahi.tiles)} alt={`${SAHI_SCENES[scene]}切片推理结果`} className="size-full object-contain" />} />
            <p className="text-xs text-[#52514E]"><strong className="text-[#047857]">{sahi.new_count} 个亮绿框</strong>标出纯切片中与全图同类框 IoU 均低于 0.5 的预测。样图使用置信度阈值 {samples?.confidence}、NMS 阈值 {samples?.nms_iou}。</p>
            {sahi.rtx4090_small_matches && <p className="text-xs text-[#52514E]">{coco.device} 的预测与 COCO 标注匹配后，这张图的小目标真阳性从全图的 <strong>{sahi.rtx4090_small_matches.full}</strong> 个增至纯切片的 <strong>{sahi.rtx4090_small_matches.tiles}</strong> 个（置信度 ≥ {samples?.confidence}，同类 IoU ≥ 0.5）。</p>}
          </div>}
          <p className="text-xs text-[#52514E]">{coco.dataset} 全量 {coco.image_count.toLocaleString()} 张图像，使用相同的 {coco.model ?? 'YOLOv8n'} 权重和 {coco.device}。指标卡对比原生全图与{fused ? '尺度门控融合' : '纯切片'}。</p>
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            <MetricTile label="总 AP50:95" value={`${pct(full.ap)} → ${pct(sahiResult.ap)}`} sub={pp(sahiResult.ap, full.ap)} accent={fused ? 'positive' : 'ink'} />
            <MetricTile label="总 AP50" value={`${pct(full.ap50)} → ${pct(sahiResult.ap50)}`} sub={pp(sahiResult.ap50, full.ap50)} accent={fused ? 'positive' : 'ink'} />
            <MetricTile label="小目标 AP_small" value={`${pct(full.ap_small)} → ${pct(sahiResult.ap_small)}`} sub={`AR_small ${pct(full.ar_small)} → ${pct(sahiResult.ar_small)}`} accent="positive" />
            {netRecovered !== undefined
              ? <MetricTile label="净找回小目标（IoU 0.5）" value={netRecovered.toLocaleString(undefined, { signDisplay: 'exceptZero' })} sub={`单图中位耗时（p50） ${full.p50_ms} → ${sahiResult.p50_ms} ms`} accent="signal" />
              : <MetricTile label="单图中位耗时（p50）" value={`${full.p50_ms} → ${sahiResult.p50_ms} ms`} accent="cobalt" />}
          </div>
          <DataTable label="SAHI 全量评测" columns={['推理方案', 'AP50:95', 'AP50', 'AP_small', 'AR_small', `${coco.device.replace(/^NVIDIA GeForce /, '')} 中位耗时（p50）`]}
            rows={([
              ['原生全图', full],
              ['纯切片', tiles],
              ...(fused ? [[`尺度门控融合（全图 + ${tileSide === undefined ? '小尺度' : `≤${tileSide}×${tileSide} px`} 切片框）`, fused] as const] : []),
            ] as const).map(([name, score]) => [name, pct(score.ap), pct(score.ap50), pct(score.ap_small), pct(score.ar_small), `${score.p50_ms} ms`])}
            highlight={fused ? 2 : undefined} />
          <AnalysisNote>
            <li>纯切片让小目标 AP 提高 {gain(tiles.ap_small, full.ap_small)}，召回率提高 {gain(tiles.ar_small, full.ar_small)}。但切片边界可能把同一个大目标截成多个局部框，整体 AP50:95 从 <strong>{pct(full.ap)}</strong> 降到 <strong>{pct(tiles.ap)}</strong>。</li>
            {fused && <>
              <li>尺度门控融合保留全图候选框来覆盖大目标，只加入{tileArea === undefined ? '小尺度的' : `映射回原图后面积不超过 ${tileArea.toLocaleString()} px² 的`}切片框，再按类别做 NMS。总 AP50:95 提高到 <strong>{pct(fused.ap)}</strong>，AP50 提高到 {pct(fused.ap50)}，小目标 AP 提高到 {pct(fused.ap_small)}。</li>
              <li>{recovered !== undefined && lost !== undefined && <>相对全图，融合找回 {recovered.toLocaleString()} 个小目标，同时丢失 {lost.toLocaleString()} 个。</>}融合需要额外推理，单图中位耗时（p50）约为 <strong>{fused.p50_ms.toFixed(1)} ms</strong>。</li>
            </>}
          </AnalysisNote>
        </div>
      </BlueprintCard>}

      {benchmark && detectors.length > 0 && <BlueprintCard figNo="改进 5.2" tag="检测器横评" title={rtdetr ? '单阶段、两阶段与端到端免 NMS 检测器对比' : '单阶段与两阶段检测器对比'}>
        <div className="space-y-5">
          <p className="text-xs leading-relaxed text-[#52514E]">尺度门控改善了同一检测器对不同尺寸目标的覆盖。为比较模型结构本身的影响，本节在固定 COCO 子集上对照单阶段、两阶段与端到端检测器的精度、参数量和推理耗时。</p>
          <p className="text-xs text-[#52514E]">{benchmarkScope}{benchmark.seed !== undefined && `（seed = ${benchmark.seed}）`}，统一在 {benchmark.device} 上评测。</p>
          {street && <div className="mx-auto max-w-3xl space-y-3">
            {street.rtdetr && <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="林荫街景右侧对比模型">
              <span className="mr-1 text-xs text-[#52514E]">右侧模型</span>
              <button type="button" className={chipButton} aria-pressed={streetModel === 'rtdetr'} onClick={() => setStreetModel('rtdetr')}>RT-DETR-L</button>
              <button type="button" className={chipButton} aria-pressed={streetModel === 'faster'} onClick={() => setStreetModel('faster')}>Faster R-CNN</button>
            </div>}
            <SplitComparator beforeLabel={`YOLOv8n（${street.yolo_count} 框）`} afterLabel={streetRightCount === undefined ? streetRightName : `${streetRightName}（${streetRightCount} 框）`} heightClass="h-auto" aspectRatio={street.width / street.height} initialPercent={50}
              beforeContent={<img src={expImgUrl('ch5', street.yolo)} alt="林荫街景的 YOLOv8n 检测框" className="size-full object-contain" />}
              afterContent={<img src={expImgUrl('ch5', streetRtdetr ?? street.faster)} alt={`同一林荫街景的 ${streetRightName} 检测框`} className="size-full object-contain" />} />
            <p className="text-xs text-[#52514E]">同一张林荫街景中，左侧为 YOLOv8n 的橙框，右侧为 {streetRightName} 的{streetRtdetr ? '绿框' : '蓝框'}。拖动滑块观察路边车辆和相互遮挡的骑手。</p>
          </div>}
          <SpeedAccuracyPlot models={detectors} device={benchmark.device} />
          <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
            {([['AP50:95（越高越好）', (model: DetectorResult) => Number((100 * model.ap).toFixed(2)), '%'],
              ['小目标 AP_small（越高越好）', (model: DetectorResult) => Number((100 * model.ap_small).toFixed(2)), '%'],
              ['单图中位耗时（p50，越低越好）', (model: DetectorResult) => model.p50_ms, ' ms']] as const).map(([title, pick, unit]) =>
              <div key={title} className="border border-[#161615] bg-[#F6F4EE] p-3">
                <div className="mb-2 font-mono-tech text-[11px] font-bold">{title}</div>
                <HorizontalBarList unit={unit} items={detectors.map(model => ({ label: model.name, value: pick(model), color: model.color }))} />
              </div>)}
          </div>
          <DataTable label="COCO 检测器对照" columns={['模型', '范式', 'AP50:95', 'AP50', 'AP_small', 'AR_small', '中位耗时（p50）', '95 分位耗时（p95）', '参数量', '掩码 AP']}
            rows={detectors.map(model => [model.model, model.paradigm, pct(model.ap), pct(model.ap50), pct(model.ap_small), pct(model.ar_small),
              `${model.p50_ms} ms`, `${model.p95_ms} ms`, parameterLabel(model.parameters), model.mask_ap === undefined ? '—' : pct(model.mask_ap)])}
            highlight={detectors.findIndex(model => model.model === 'RT-DETR-L')} />
          <AnalysisNote>
            <li>COCO 评测覆盖 80 个类别。AP50:95 在从 0.50 到 0.95 的 10 个 IoU 阈值上取平均，AP_small 只统计标注面积小于 32×32 px 的目标。相比单类评测或采用 IoU 0.50 的传统 VOC 口径，COCO 对类别覆盖和定位精度的要求更高。</li>
            {yolo && <li>YOLOv8n（{parameterLabel(yolo.parameters)}）的优势是速度，单图中位耗时（p50）为 <strong>{yolo.p50_ms} ms</strong>。{yoloLarge && faster && <>同量级比较时，YOLOv8l（{parameterLabel(yoloLarge.parameters)}）比 Faster R-CNN（{parameterLabel(faster.parameters)}）的总 AP50:95 高 {gain(yoloLarge.ap, faster.ap)}，小目标 AP 高 {gain(yoloLarge.ap_small, faster.ap_small)}，中位耗时（p50）从 {faster.p50_ms} ms 增至 {yoloLarge.p50_ms} ms。</>}</li>}
            {rtdetr && <li>RT-DETR-L（CVPR 2024）的参数量为 {parameterLabel(rtdetr.parameters)}，低于 YOLOv8l 和 Faster R-CNN。它无需调 NMS，在本组取得最高的 AP50:95（<strong>{pct(rtdetr.ap)}</strong>）、AP50（{pct(rtdetr.ap50)}）和 AR_small（{pct(rtdetr.ar_small)}）。端侧实时可优先考虑 YOLOv8n，兼顾精度与延迟可在 YOLOv8l 和 RT-DETR-L 之间选择，需要实例掩码时可选 Mask R-CNN。</li>}
            <li>COCO 横评为模型选型提供参照。转向透明包装质检时，还需要针对反光与微小异物重新设计特征融合，后续以 WBID-DETR 及自建 WBID-3K 数据集检验这一思路。</li>
          </AnalysisNote>
        </div>
      </BlueprintCard>}
      <Ch5SceneComparison />
      <BlueprintCard figNo="改进 5.4" tag="工业微缺落地 · 灵眸智检"
        title="透明柔性包装微小异物检测：基于 RT-DETR 的 WBID-DETR 与双视角闭环"
        className="[&>header>div]:flex-wrap [&>header_h3]:whitespace-normal">
        <div className="space-y-4">
          <PrincipleNote title="《智检微缺》的模型设计与评测">
            透明包装的反光与印刷纹理容易掩盖微小异物。WBID-DETR 在 RT-DETR-r18 的混合编码器中，先在顶层 S5 用细粒度频域优化（FGFFO）抑制反光干扰，再在底层 S2、S3 用多尺度全域融合（MSGFF）保留微缺的细节与上下文，最后在编码器出口用互补特征融合（CFFM）减轻信息衰减。模型在面向透明包装微缺自建的工业数据集 WBID-3K 上评测，实机通过正反面交叉成像和决策层融合完成联合判定。
          </PrincipleNote>
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
            <MetricTile label="WBID-3K mAP@0.5" value="91.8%" sub="较 RT-DETR-r18 提升 3.5 个百分点" accent="positive" />
            <MetricTile label="精确率 / 召回率" value="92.9% / 93.1%" sub="基线 88.7% / 87.5%" accent="signal" />
            <MetricTile label="参数量 / 推理速度" value="23.38 M / 51.6 FPS" sub="68.2 GFLOPs" accent="cobalt" />
            <MetricTile label="双视角融合判定率" value="98.0%" sub="较单视角提升 4.3 个百分点（300 个样品）" accent="positive" />
          </div>
          <Figure chapter="ch5" file="lingmou/wbid_compare.jpg" title="典型微小缺陷检测对比"
            className="mx-auto max-w-lg" imgClass="mx-auto max-h-[44rem] w-auto object-contain bg-white"
            alt="四组微小缺陷对比图。左侧两列为 RT-DETR-r18，右侧两列为本文方法 WBID-DETR，下方为对应局部放大图"
            caption="左侧两列为基线 RT-DETR-r18，右侧两列为本文方法 WBID-DETR，下方为四组红框区域的局部放大。RT-DETR-r18 在文字与反光背景下出现漏检，WBID-DETR 检出了微小黑点与丝状异物。" />
          <div className="space-y-2">
            <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1 text-xs">
              <h4 className="font-mono-tech font-bold">WBID-3K 精选模型对比</h4>
              <span className="text-[#52514E]">模型与实机数据分别来自竞赛文档《智检微缺》表 4-1 与表 4-3</span>
            </div>
            <DataTable label="WBID-3K 精选模型对比" columns={['模型', '来源', '精确率', '召回率', 'mAP@0.5', 'GFLOPs', '参数量', 'FPS']}
              rows={[
                ['YOLOv8L', '2023', '82.5%', '85.2%', '85.3%', '164.8', '43.61 M', '40.95'],
                ['YOLOv12L', '2025', '84.4%', '82.5%', '87.4%', '88.5', '26.34 M', '45.32'],
                ['DETR-DC5', 'ECCV 2020', '82.2%', '81.5%', '83.7%', '187.0', '41.00 M', '12.16'],
                ['RT-DETR-r18（基线）', 'CVPR 2024', '88.7%', '87.5%', '88.3%', '56.9', '19.87 M', '81.50'],
                ['RT-DETR-r34', 'CVPR 2024', '88.8%', '87.8%', '91.1%', '88.8', '31.11 M', '56.98'],
                ['UAV-DETR', '2025', '89.2%', '88.5%', '90.2%', '72.5', '21.24 M', '122.68'],
                ['DEIM-D-Fine-L', 'CVPR 2025', '91.4%', '90.2%', '91.0%', '91.0', '31.00 M', '124.35'],
                ['WBID-DETR（本项目）', '自研改进', '92.9%', '93.1%', '91.8%', '68.2', '23.38 M', '51.56'],
              ]} highlight={7} />
          </div>
          <div className="grid items-start gap-4 lg:grid-cols-12">
            <figure className="min-w-0 space-y-2 lg:col-span-6">
              <img src={expImgUrl('ch5', 'lingmou/wbid_arch.jpg')} alt="WBID-DETR 网络结构图：ResNet-18 骨干接高效混合编码器，集成 FGFFO、MSGFF 与 CFFM 三个自研模块"
                width={1280} height={670} loading="lazy" className="block aspect-video h-auto w-full border border-[#161615]/40 bg-white object-contain" />
              <figcaption className="text-xs leading-relaxed text-[#52514E]">WBID-DETR 总体网络架构：在 RT-DETR-r18 的高效混合编码器中引入细粒度频域优化（FGFFO）、多尺度全域融合（MSGFF）与互补特征融合（CFFM）三个模块，强化微小异物特征。</figcaption>
            </figure>
            <figure className="min-w-0 space-y-2 lg:col-span-6">
              <video src={expImgUrl('ch5', 'lingmou/demo_sorting.mp4')} controls playsInline muted loop preload="metadata"
                aria-label="双视角检测与自动分拣实机演示" className="aspect-video w-full border border-[#161615]/40 bg-[#161615]" />
              <figcaption className="text-xs leading-relaxed text-[#52514E]">实机片段展示正反面图像与缺陷判定，以及分拣机构的运行过程。</figcaption>
            </figure>
          </div>
          <AnalysisNote>
            <li>在前文的 COCO 多范式横评中，端到端免 NMS 的 RT-DETR-L 在检测精度上表现领先。针对透明包装的反光和文字干扰，在 RT-DETR-r18 上加入频域细节优化与互补特征融合后，精确率从 88.7% 升至 92.9%（+4.2 个百分点），mAP@0.5 从 88.3% 升至 91.8%（+3.5 个百分点）。</li>
            <li>300 个样品的实机测试中，单视角缺陷识别成功率为 93.7%（281/300）。正反面结果在决策层融合后，联合判定率升至 98.0%（294/300），缓解了单面反光和文字遮挡造成的盲区。</li>
            <li>相比 31.00 M 参数的 DEIM-D-Fine-L，WBID-DETR 以 23.38 M 参数和 68.2 GFLOPs 获得更高的精确率（+1.5 个百分点）与 mAP@0.5（+0.8 个百分点）。模型推理速度为 51.56 FPS，为产线实时检测提供了基础。</li>
          </AnalysisNote>
        </div>
      </BlueprintCard>
    </div>}

    {tab === 'live' && <Ch5LiveLab {...backend} />}
    {(tab === 'lab' || tab === 'upgrade') && !v && <p className="text-sm">该实验的预计算图表暂未载入。</p>}
  </div>
}
