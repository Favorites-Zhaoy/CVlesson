import { useMemo, useState } from 'react'
import { expImgUrl } from '../../lib/api'
import { iou } from '../../lib/detection'
import type { Box, CocoScores, DetectionMetrics, SahiScene } from '../../types/advancedExperiments'
import { BlueprintCard } from '../blueprint/BlueprintCard'
import { ColorMath } from '../blueprint/ColorMath'
import { SplitComparator } from '../blueprint/SplitComparator'
import { HorizontalBarList, MetricTile } from '../experiments/VisualWidgets'
import { Ch5LiveLab } from '../live/Ch5LiveLab'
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

function SpeedAccuracyPlot({ models, yoloParameters }: { models: CocoScores[]; yoloParameters?: number }) {
  const names = ['YOLOv8n', 'Faster R-CNN', 'Mask R-CNN']
  const colors = ['#FF4D00', '#1D4ED8', '#7340A9']
  const maxMs = Math.ceil(Math.max(...models.map(model => model.p50_ms)) / 15) * 15
  const x = (ms: number) => 52 + (ms / maxMs) * 484
  const y = (ap: number) => 234 - (ap - 50) / 30 * 194
  return <figure className="border border-[#161615] bg-white p-3 sm:p-4">
    <figcaption className="flex flex-wrap items-baseline justify-between gap-1 text-xs">
      <strong>精度与速度权衡</strong><span className="text-[#52514E]">气泡面积表示参数量</span>
    </figcaption>
    <svg viewBox="0 0 560 278" className="mx-auto block w-full max-w-3xl font-mono-tech" role="img" aria-label="三种检测器的 COCO AP50 与 RTX 4090 p50 延迟散点图">
      <text x="13" y="22" fontSize="12" fill="#161615">AP50 (%)</text>
      {[50, 60, 70, 80].map(value => <g key={value}>
        <line x1={52} x2={536} y1={y(value)} y2={y(value)} stroke="#CFC9B8" strokeDasharray="4 3" />
        <text x="43" y={y(value) + 4} textAnchor="end" fill="#52514E" fontSize="12">{value}</text>
      </g>)}
      {[0, .25, .5, .75, 1].map(fraction => <g key={fraction}>
        <line x1={x(fraction * maxMs)} x2={x(fraction * maxMs)} y1={40} y2={234} stroke="#CFC9B8" strokeDasharray="4 3" />
        <text x={x(fraction * maxMs)} y="251" textAnchor="middle" fontSize="12" fill="#52514E">{fraction * maxMs}</text>
      </g>)}
      <path d="M52 40V234H536" fill="none" stroke="#161615" strokeWidth="1.4" />
      <text x="294" y="273" textAnchor="middle" fontSize="12" fill="#161615">RTX 4090 · p50 延迟 (ms)</text>
      {models.map((model, index) => {
        const params = model.parameters ?? yoloParameters
        const radius = params ? 3 * Math.sqrt(params / 1e6) : 6
        const right = index !== 2
        const labelX = right ? radius + 8 : -radius - 8
        return <g key={names[index]} transform={`translate(${x(model.p50_ms)} ${y(model.ap50 * 100)})`}>
          <circle r={radius} fill={colors[index]} fillOpacity=".2" stroke={colors[index]} strokeWidth="1.7" />
          <circle r="2.5" fill={colors[index]} />
          <text x={labelX} y="-3" textAnchor={right ? 'start' : 'end'} fill="#161615" fontSize="13" fontWeight="700">{names[index]}</text>
          <text x={labelX} y="13" textAnchor={right ? 'start' : 'end'} fill="#52514E" fontSize="11">{pct(model.ap50)} · {model.p50_ms} ms{params && ` · ${(params / 1e6).toFixed(2)} M`}</text>
        </g>
      })}
    </svg>
  </figure>
}

export function Chapter5View({ data, ...backend }: { data: DetectionMetrics } & BackendProps) {
  const [tab, setTab] = useState<ChapterTab>('basic')
  const [scene, setScene] = useState<SahiScene>('dense_traffic')
  const v = data.visuals
  const coco = data.coco
  const samples = v?.coco_samples
  const sahi = samples?.sahi[scene]
  const street = samples?.street
  const twostage = data.twostage?.results ?? []
  const [yolo, faster, mask] = [twostage.find(r => r.model.startsWith('YOLO')), twostage.find(r => r.model.startsWith('Faster')), twostage.find(r => r.model.startsWith('Mask'))]
  const runs = v?.viola_jones_ablation.runs ?? []
  return <div className="space-y-6">
    <ChapterTabs tab={tab} onChange={setTab} items={[
      { id: 'basic', label: '01 / 基础原理（PPT 5.1–5.4）', desc: 'IoU · NMS · Anchor 交互图解与三代检测范式' },
      { id: 'lab', label: '02 / 上机实验（上机 5 全套 + 6-1/6-2）', desc: 'HOG+SVM、Viola–Jones、Faster/Mask R-CNN、YOLOv1/v3' },
      { id: 'upgrade', label: '03 / 改进与对比（SAHI 切片 · 精度-速度）', desc: 'COCO val2017 5000 张全量评测与两阶段对照' },
      { id: 'live', label: '04 / 实时实验台', desc: '内置样图与上传检测、实时摄像头' },
    ]} />

    {tab === 'basic' && <div className="space-y-6">
      <BlueprintCard figNo="EXP. 5-A" tag="PPT 5.1 目标检测基本概念" title="检测框的三个基本操作：IoU 评价、NMS 去重、Anchor 匹配">
        <div className="space-y-5">
          <PrincipleNote title="PPT 5.1 要点">目标检测同时回答“是什么”和“在哪里”：输出类别、置信度与边界框。交并比 IoU 衡量预测框与真值框的重叠程度，是 TP/FP 判定和 mAP 计算的基础；NMS 在同类候选框中按分数保留局部最优、抑制重复框；Anchor 为回归提供不同尺度与宽高比的先验框。</PrincipleNote>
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
      <BlueprintCard figNo="EXP. 5-B" tag="PPT 5.2 / 5.3 范式演进" title="手工特征 → 两阶段 → 单阶段：三代检测器结构对照">
        <div className="space-y-5">
          <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
            <ParadigmCard tone="ink" title="① 传统手工特征 + 滑窗" subtitle="HOG + SVM / Haar + AdaBoost 级联"
              points={['多尺度滑窗穷举候选位置', 'HOG 统计局部梯度方向直方图，线性 SVM 分类', 'Viola–Jones 用积分图 O(1) 计算 Haar 特征，级联早拒背景', '依赖人工设计特征，对姿态和遮挡敏感']}
              footer="上机 6-1 车辆检测 · 上机 6-2 人脸检测" />
            <ParadigmCard tone="cobalt" title="② 两阶段：区域提议 + 分类回归" subtitle="R-CNN → Fast R-CNN → Faster R-CNN → Mask R-CNN"
              points={['RPN 在共享特征图上生成候选框（替代选择性搜索）', 'RoI Pooling / RoI Align 把候选区域对齐成固定尺寸', '第二阶段精分类并回归框偏移', 'Mask R-CNN 增加并行的逐 RoI 掩码分支']}
              footer={faster ? `COCO 300 张：AP50 ${pct(faster.ap50)} · p50 ${faster.p50_ms} ms` : '上机 5-1 / 5-2'} />
            <ParadigmCard tone="signal" title="③ 单阶段：密集网格直接回归" subtitle="YOLOv1 → YOLOv3 → YOLOv8"
              points={['YOLOv1：S×S 网格每格预测 B 个框 + 一组类别概率', 'YOLOv3：Darknet-53 + 13/26/52 三尺度预测，每尺度 3 个 anchor', 'YOLOv8：无 anchor 解耦头，分类与回归分支分离', '一次前向完成检测，速度快、小目标较弱']}
              footer={yolo ? `COCO 300 张：AP50 ${pct(yolo.ap50)} · p50 ${yolo.p50_ms} ms` : '上机 5-3 / 5-4'} />
          </div>
          {yolo && faster && <AnalysisNote title="范式对比结论">
            <li>同一 RTX 4090、同一批 300 张 COCO val2017 图像上，两阶段 Faster R-CNN 的 AP50 为 <strong>{pct(faster.ap50)}</strong>，比 YOLOv8n 高 {gain(faster.ap50, yolo.ap50)}，小目标 AP 高 {gain(faster.ap_small, yolo.ap_small)}。</li>
            <li>代价是单图 p50 延迟从 <strong>{yolo.p50_ms} ms</strong> 增至 <strong>{faster.p50_ms} ms</strong>（约 {(faster.p50_ms / yolo.p50_ms).toFixed(1)} 倍）。</li>
            <li>两阶段的候选区域重采样带来更精细的定位，单阶段则以密集预测换取吞吐。</li>
          </AnalysisNote>}
        </div>
      </BlueprintCard>
    </div>}

    {tab === 'lab' && v && <div className="space-y-6">
      <BlueprintCard figNo="LAB 06.1–2" tag="上机 6-1 · 6-2 · 传统检测" title="HOG + SVM 车辆滑窗检测与 Viola–Jones 级联人脸检测">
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

      <BlueprintCard figNo="LAB 05.1–2" tag="上机 5-1 · 5-2 · 两阶段" title="Faster R-CNN 检测框 vs Mask R-CNN 实例掩码（同图实测）">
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
                <MetricTile label="4090 单图 p50" value={`${faster.p50_ms} / ${mask.p50_ms} ms`} sub="Faster / Mask" />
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
            <li>掩码分支让 4090 p50 延迟从 {faster.p50_ms} ms 增至 {mask.p50_ms} ms。</li>
            <li>拖动对比可见：检测框把车手与自行车的背景一并框入，而实例掩码沿车轮、车架和人体轮廓分割，车轮辐条之间的赛道背景被排除在外。</li>
          </AnalysisNote>}
        </div>
      </BlueprintCard>

      {data.classroom?.yolov1 && data.classroom.yolov3 && <BlueprintCard figNo="LAB 05.3–4" tag="上机 5-3 · 5-4 · 单阶段" title="YOLOv1 网格预测与 YOLOv3 三尺度检测">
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

    {tab === 'upgrade' && coco && <div className="space-y-6">
      <BlueprintCard figNo="UPG. 5-A" tag="改进：SAHI 切片推理" title="全图直接推理 vs 切片推理：找回小目标的视觉对照与 COCO 全量评测">
        <div className="space-y-5">
          <PrincipleNote title="切片推理">SAHI 将原图切成 {coco.tile_size}×{coco.tile_size} 的重叠窗口，步长 {coco.tile_stride} px。每片单独缩放后推理，小目标在网络输入中占比增大。检测框映射回原图后，按类别做 NMS。</PrincipleNote>
          {sahi && <div className="mx-auto max-w-3xl space-y-3">
            <div className="flex flex-wrap gap-1.5" aria-label="SAHI 实景样图">
              {(Object.keys(SAHI_SCENES) as SahiScene[]).map(id => <button key={id} type="button" className={chipButton} aria-pressed={scene === id} onClick={() => setScene(id)}>{SAHI_SCENES[id]}</button>)}
            </div>
              <SplitComparator beforeLabel={`YOLOv8n 全图 · ${sahi.full_count} 框`} afterLabel={`SAHI 切片 · ${sahi.tile_count} 框`} heightClass="h-auto" aspectRatio={sahi.width / sahi.height} initialPercent={50}
                beforeContent={<img src={expImgUrl('ch5', sahi.full)} alt={`${SAHI_SCENES[scene]}全图推理结果`} className="size-full object-contain" />}
                afterContent={<img src={expImgUrl('ch5', sahi.tiles)} alt={`${SAHI_SCENES[scene]}切片推理结果`} className="size-full object-contain" />} />
            <p className="text-xs text-[#52514E]"><strong className="text-[#047857]">+{sahi.new_count} 个亮绿框</strong> · 切片中与全图同类框 IoU 均低于 0.5 的预测。本机可视化工作点 Conf {samples?.confidence} / NMS {samples?.nms_iou}。</p>
            {sahi.rtx4090_small_matches && <p className="text-xs text-[#52514E]">原 RTX 4090 预测在 Conf 0.25 下与 COCO 标注匹配，小目标真阳性为 <strong>{sahi.rtx4090_small_matches.full} → {sahi.rtx4090_small_matches.tiles}</strong>（同类 IoU ≥ 0.5）。</p>}
          </div>}
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            <MetricTile label="小目标 AP_small" value={`${pct(coco.results.full.ap_small)} → ${pct(coco.results.tiles.ap_small)}`} sub={pp(coco.results.tiles.ap_small, coco.results.full.ap_small)} accent="positive" />
            <MetricTile label="小目标召回 AR_small" value={`${pct(coco.results.full.ar_small)} → ${pct(coco.results.tiles.ar_small)}`} sub={pp(coco.results.tiles.ar_small, coco.results.full.ar_small)} accent="positive" />
            <MetricTile label="找回小目标（IoU 0.5）" value={`+${coco.small_recovered.toLocaleString()}`} sub={`同时丢失 ${coco.small_lost} 个`} accent="signal" />
            <MetricTile label="单图 p50 延迟" value={`${coco.results.full.p50_ms} → ${coco.results.tiles.p50_ms} ms`} sub={`约 ${(coco.results.tiles.p50_ms / coco.results.full.p50_ms).toFixed(1)} 倍 · ${coco.device}`} accent="cobalt" />
          </div>
          <AnalysisNote>
            <li>在 COCO val2017 全部 {coco.image_count} 张图上（同一权重、score 阈值 0.001、NMS 0.45），切片使 AP_small 提升 {gain(coco.results.tiles.ap_small, coco.results.full.ap_small)}、AR_small 提升 {gain(coco.results.tiles.ar_small, coco.results.full.ar_small)}，净找回 {coco.small_recovered - coco.small_lost} 个小目标。</li>
            <li>整体 AP 从 {pct(coco.results.full.ap)} 降到 {pct(coco.results.tiles.ap)}：切片边界会把大目标截断成多个局部框，小目标误检也从 {coco.results.full.small_fp_iou50?.toLocaleString()} 增至 {coco.results.tiles.small_fp_iou50?.toLocaleString()}。</li>
            <li>切片适合遥感、监控远景等小目标占主导的场景，实际部署常与全图结果融合，或只在全图漏检区域补切片。</li>
          </AnalysisNote>
        </div>
      </BlueprintCard>

      {yolo && faster && mask && <BlueprintCard figNo="UPG. 5-B" tag="前沿对比：单阶段 vs 两阶段" title={`精度-速度权衡（COCO val2017 固定子集 ${data.twostage?.image_count} 张，${data.twostage?.device}）`}>
        <div className="space-y-5">
          {street && <div className="mx-auto max-w-3xl space-y-2">
            <SplitComparator beforeLabel={`YOLOv8n · ${street.yolo_count} 框`} afterLabel={`Faster R-CNN · ${street.faster_count} 框`} heightClass="h-auto" aspectRatio={street.width / street.height} initialPercent={50}
              beforeContent={<img src={expImgUrl('ch5', street.yolo)} alt="林荫街景的 YOLOv8n 检测框" className="size-full object-contain" />}
              afterContent={<img src={expImgUrl('ch5', street.faster)} alt="同一林荫街景的 Faster R-CNN 检测框" className="size-full object-contain" />} />
            <p className="text-xs text-[#52514E]">同一张林荫街景（COCO val2017），左侧为橙框，右侧为蓝框。拖动滑块可对照重叠骑手和车辆的框位置与覆盖范围。</p>
          </div>}
          <SpeedAccuracyPlot models={[yolo, faster, mask]} yoloParameters={samples?.yolo_parameters} />
          <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
            {([['AP50（越高越好）', (r: typeof yolo) => Number((100 * r.ap50).toFixed(2)), '%', 100],
              ['小目标 AP_small（越高越好）', (r: typeof yolo) => Number((100 * r.ap_small).toFixed(2)), '%', 50],
              ['单图 p50 延迟（越低越好）', (r: typeof yolo) => r.p50_ms, ' ms', 60]] as const).map(([title, pick, unit, max]) =>
              <div key={title} className="border border-[#161615] bg-[#F6F4EE] p-3">
                <div className="mb-2 font-mono-tech text-[11px] font-bold">{title}</div>
                <HorizontalBarList unit={unit} maxVal={max} items={[
                  { label: 'YOLOv8n', value: pick(yolo), color: '#FF4D00' },
                  { label: 'Faster R-CNN', value: pick(faster), color: '#1D4ED8' },
                  { label: 'Mask R-CNN', value: pick(mask), color: '#7340A9' },
                ]} />
              </div>)}
          </div>
          <DataTable label="单阶段与两阶段检测器对照" columns={['模型', 'AP50:95', 'AP50', 'AP_small', 'AR_small', 'p50', 'p95', '参数量', '掩码 AP']}
            rows={twostage.map(r => [r.model, pct(r.ap), pct(r.ap50), pct(r.ap_small), pct(r.ar_small), `${r.p50_ms} ms`, `${r.p95_ms} ms`,
              r.parameters ? `${(r.parameters / 1e6).toFixed(2)} M` : samples ? `${(samples.yolo_parameters / 1e6).toFixed(2)} M` : '3.2 M', r.mask_ap !== undefined ? pct(r.mask_ap) : '—'])} />
          <AnalysisNote>
            <li>两阶段模型的 AP50 比 YOLOv8n 高 13–14 个百分点，小目标 AP 高 13 个百分点以上，主要得益于 FPN 多尺度特征 + RoI Align 的二次精细定位。</li>
            <li>YOLOv8n 只有约 3.2 M 参数，p50 延迟 {yolo.p50_ms} ms，比 Faster R-CNN 快约 {(faster.p50_ms / yolo.p50_ms).toFixed(0)} 倍。YOLOv8n 的 p95（{yolo.p95_ms} ms）明显高于 p50，来自少数大图的预处理与 NMS 开销。</li>
            <li>实时视频、边缘设备优先单阶段；离线分析或对小目标、实例轮廓要求高时选两阶段。</li>
          </AnalysisNote>
        </div>
      </BlueprintCard>}
    </div>}

    {tab === 'live' && <Ch5LiveLab {...backend} />}
    {(tab === 'lab' || tab === 'upgrade') && !v && <p className="text-sm">缺少可视化资产，请先运行 python experiments/ch5_8/build_visual_assets.py。</p>}
  </div>
}
