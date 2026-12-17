import { ChapterKnowledgeDeck } from './ChapterKnowledgeDeck'
import { useState } from 'react'
import type { LazyReidAblation, LazyReidMethod, MotMetric, TrackingMetrics } from '../../types/advancedExperiments'
import { BlueprintCard } from '../blueprint/BlueprintCard'
import { ColorMath } from '../blueprint/ColorMath'
import { HorizontalBarList, LineChartSVG, MetricTile } from '../experiments/VisualWidgets'
import { Ch7LiveLab } from '../live/Ch7LiveLab'
import type { BackendProps } from '../live/LiveStatusBanner'
import { AnalysisNote, ChapterTabs, DataTable, Figure, ParadigmCard, pct, pp, PrincipleNote, type ChapterTab } from './ChapterKit'

import { MotReplay } from '../live/MotReplay'
import { ModeTabs } from '../live/shared'

const KALMAN_STEPS = [
  ['① 预测状态', 'x̂⁻ₖ = F x̂ₖ₋₁', '恒速模型外推位置'],
  ['② 预测协方差', 'P⁻ₖ = F Pₖ₋₁ Fᵀ + Q', '不确定度随时间增大'],
  ['③ 卡尔曼增益', 'Kₖ = P⁻ₖHᵀ(HP⁻ₖHᵀ + R)⁻¹', '权衡模型与观测'],
  ['④ 观测更新', 'x̂ₖ = x̂⁻ₖ + Kₖ(zₖ − Hx̂⁻ₖ)', '有观测时修正'],
  ['⑤ 协方差更新', 'Pₖ = (I − KₖH) P⁻ₖ', '遮挡时跳过 ③–⑤'],
]

export function Chapter7View({ data, ...backend }: { data: TrackingMetrics } & BackendProps) {
  const [tab, setTab] = useState<ChapterTab>('basic')
  const v = data.visuals
  const { kalman, flow } = data
  const gap = kalman.gap_frames
  const series = (axis: 0 | 1) => [
    { name: '真值', color: '#7C7A74', dashed: true, dots: false, values: kalman.truth.map((p, x) => ({ x, y: Number(p[axis].toFixed(2)) })) },
    { name: '带噪观测（遮挡段缺失）', color: '#FF4D00', line: false, values: kalman.observed.map((p, x) => ({ x, y: p ? Number(p[axis].toFixed(2)) : null })) },
    { name: '卡尔曼估计', color: '#1D4ED8', dots: false, values: kalman.filtered.map((p, x) => ({ x, y: Number(p[axis].toFixed(2)) })) },
  ]
  const p95 = flow.farneback_p95_px_per_frame
  return <div className="space-y-6">
    <ChapterTabs tab={tab} onChange={setTab} items={[
      { id: 'basic', label: '01 / 基础原理', desc: 'SOT 与 MOT、HOTA/IDF1/MOTA/IDSW、光流与卡尔曼闭环' },
      { id: 'lab', label: '02 / 上机实验（上机 7-4 · 7-5 · 7-7）', desc: 'LK vs Farneback、卡尔曼遮挡预测、车流越线计数' },
      { id: 'upgrade', label: '03 / 改进与对比', desc: 'MOT17 多协议评测、干净帧 EMA 按需重联与围栏回放' },
      { id: 'live', label: '04 / 实时实验台', desc: '摄像头点选锁定、离线回放与短视频追踪' },
    ]} />

    {tab === 'basic' && <div className="space-y-6">
      <BlueprintCard figNo="原理 7.1" tag="任务与评价" title="单目标 vs 多目标跟踪，以及四个核心评价指标">
        <div className="space-y-5">
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            <ParadigmCard tone="cobalt" title="单目标跟踪 SOT" subtitle="首帧给定目标框，后续帧持续定位" points={['与类别无关，只跟首帧指定的那一个目标', '典型方法：相关滤波、孪生网络（SiamFC / SiamRPN）', '难点：形变、遮挡、相似干扰物、出视野']} footer="评价：成功率（IoU 曲线 AUC）与精度" />
            <ParadigmCard tone="signal" title="多目标跟踪 MOT" subtitle="检测每帧所有目标 + 跨帧维持身份 ID" points={['主流范式：Tracking-by-Detection', '运动模型（卡尔曼）预测 + 数据关联（匈牙利算法）', '难点：遮挡导致的 ID 切换与轨迹断裂']} footer="评价：HOTA、IDF1、MOTA、IDSW" />
          </div>
          <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
            {[['HOTA', '高阶跟踪精度', '√(DetA × AssA)：检测精度与关联精度的几何平均，两者兼顾', 'cobalt'],
              ['IDF1', '身份 F1 分数', '2·IDTP / (2·IDTP + IDFP + IDFN)：轨迹身份与真值身份匹配得多好', 'signal'],
              ['MOTA', '多目标跟踪准确度', '1 − (FN + FP + IDSW) / GT：漏检、误检和 ID 切换的综合，偏重检测', 'positive'],
              ['IDSW', 'ID 切换次数', '同一真值目标的跟踪 ID 发生改变的次数，越少越好', 'ink']].map(([name, cn, text, tone]) =>
              <div key={name} className="border border-[#161615] bg-white p-3" style={{ borderTop: `4px solid ${{ cobalt: '#1D4ED8', signal: '#FF4D00', positive: '#059669', ink: '#161615' }[tone]}` }}>
                <div className="font-mono-tech text-sm font-bold">{name}</div>
                <div className="text-xs font-semibold text-[#161615]">{cn}</div>
                <p className="mt-1 text-[11px] leading-relaxed text-[#52514E]">{text}</p>
              </div>)}
          </div>
        </div>
      </BlueprintCard>
      <BlueprintCard figNo="原理 7.2" tag="运动观测与状态预测" title="光流亮度恒定假设 + 卡尔曼“预测–更新”闭环">
        <div className="space-y-5">
          <PrincipleNote title="光流">假设同一点在相邻帧亮度不变 I(x, y, t) = I(x + dx, y + dy, t + dt)，一阶泰勒展开得到光流约束方程。一个方程两个未知数（孔径问题），Lucas–Kanade 假设小窗口内运动一致，用最小二乘求解稀疏角点的 (u, v)；Farneback 用多项式展开逼近每个像素邻域，得到全图稠密位移场。</PrincipleNote>
          <ColorMath latex="I_x u + I_y v + I_t = 0,\qquad \begin{bmatrix}u\\v\end{bmatrix}=\left(A^\top A\right)^{-1}A^\top b,\quad A=\begin{bmatrix}I_x(p_i) & I_y(p_i)\end{bmatrix},\ b=-I_t(p_i)"
            caption="光流约束方程与 Lucas–Kanade 窗口最小二乘解"
            tokens={[{ symbol: 'I_x, I_y', label: '空间梯度', meaning: '角点处两个方向梯度都大，AᵀA 可逆', color: 'cobalt' }, { symbol: 'I_t', label: '时间梯度', meaning: '相邻帧差分', color: 'signal' }]} />
          <div>
            <div className="mb-2 font-mono-tech text-xs font-bold">卡尔曼滤波闭环（状态 x = [x, y, vₓ, v_y]ᵀ，恒速模型）</div>
            <div className="grid grid-cols-1 gap-2 sm:grid-cols-5">
              {KALMAN_STEPS.map(([title, formula, note], index) => <div key={title} className={`relative border border-[#161615] p-3 ${index < 2 ? 'bg-[#1D4ED8]/8' : 'bg-[#FF4D00]/8'}`}>
                <div className="font-mono-tech text-[11px] font-bold">{title}</div>
                <div className="mt-1 font-mono-tech text-[11.5px] text-[#161615]">{formula}</div>
                <div className="mt-1 text-[10.5px] text-[#52514E]">{note}</div>
              </div>)}
            </div>
            <p className="mt-2 text-[11px] text-[#52514E]">蓝色两步为“预测”，橙色三步为“更新”。目标被遮挡时没有观测 z，只执行预测，状态沿恒速外推、协方差 P 持续增大；重新出现后增益 K 变大，迅速拉回观测。</p>
          </div>
        </div>
      </BlueprintCard>
      <ChapterKnowledgeDeck chapter="ch7" />
    </div>}

    {tab === 'lab' && v && <div className="space-y-6">
      <BlueprintCard figNo="上机 7.1" tag="上机 7-4 · 光流" title="Lucas–Kanade 稀疏角点轨迹 vs Farneback 稠密光流场（vtest.mp4）">
        <div className="space-y-5">
          <PrincipleNote title="上机 7-4 原理要点">LK 先用 Shi–Tomasi 选出最多 140 个角点，再在图像金字塔上逐帧迭代求解小窗口位移，得到稀疏但可连续追踪的点轨迹；Farneback 以金字塔比例 0.5、3 层、15×15 窗口对每个像素求位移，输出转成 HSV：色相表示运动方向，亮度表示位移大小。</PrincipleNote>
          <Figure chapter="ch7" file={v.lk_vs_farneback.image} alt="第 25/50/75 帧的原图、LK 轨迹与 Farneback 光流" title="1. 第 25 / 50 / 75 帧：原始画面 / LK 10 帧角点轨迹 / Farneback 稠密场" />
          <div className="grid grid-cols-3 gap-3">
            {flow.images.map((name, index) => <Figure key={name} chapter="ch7" file={name} alt={`Farneback 稠密光流，第 ${(index + 1) * 25} 帧`} caption={`Farneback 稠密光流可视化（第 ${(index + 1) * 25} 帧）`} />)}
          </div>
          <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
            <LineChartSVG title="Farneback 每帧位移 95 分位数（px / 帧）" xLabel="帧对序号" yLabel="位移 95 分位数（px）" height={200}
              series={[{ name: 'p95 位移', color: '#1D4ED8', values: p95.map((y, x) => ({ x: x + 1, y: Number(y.toFixed(3)) })) }]} />
            <LineChartSVG title="LK 每帧成功跟踪的角点数（上限 140）" xLabel="帧对序号" yLabel="有效点对" height={200} yMin={0} yMax={150}
              series={[{ name: 'LK 有效点对', color: '#FF4D00', values: flow.lk_valid_pairs_by_frame.map((y, x) => ({ x: x + 1, y })) }]} />
          </div>
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            <MetricTile label="分析帧对" value={flow.frame_pairs} sub={`${flow.fps} FPS`} />
            <MetricTile label="LK 有效点对中位数" value={flow.median_lk_valid} sub="每帧重新检测，上限 140" accent="signal" />
            <MetricTile label="Farneback p95 均值" value={`${(p95.reduce((a, b) => a + b, 0) / p95.length).toFixed(2)} px`} sub={`峰值 ${Math.max(...p95).toFixed(2)} px`} accent="cobalt" />
            <MetricTile label="10 帧运动轨迹" value={v.lk_vs_farneback.rows.map(r => r.moving_trails).join(' / ')} sub="第 25 / 50 / 75 帧" accent="positive" />
          </div>
          <AnalysisNote>
            <li>LK 在全部 {flow.frame_pairs} 个帧对上都返回 140 个成功状态（status = 1），但第 25 / 50 / 75 帧前 10 帧内真正移动的轨迹只有 {v.lk_vs_farneback.rows.map(r => r.moving_trails).join(' / ')} 条，其余角点落在建筑、路灯等静止纹理上；运动轨迹集中在行人的头肩和腿部。status = 1 只说明迭代收敛，不保证对应关系正确，因此实际系统常加前后向一致性检查。</li>
            <li>Farneback 给出每个像素的位移，行人呈现成块的彩色区域，静止背景接近黑色；位移 95 分位数的均值 {(p95.reduce((a, b) => a + b, 0) / p95.length).toFixed(2)} px/帧，九成帧对在 0.3–1.0 px 之间，第 {p95.indexOf(Math.max(...p95)) + 1} 个帧对出现 {Math.max(...p95).toFixed(2)} px 的单帧尖峰。</li>
            <li>稀疏法适合特征点跟踪与运动估计，稠密法适合运动分割和异常行为分析，但计算量大得多。</li>
          </AnalysisNote>
        </div>
      </BlueprintCard>

      <BlueprintCard figNo="上机 7.2" tag="上机 7-5 · 卡尔曼滤波" title={`恒速运动仿真：带噪观测、${gap.length} 帧遮挡与滤波估计`}>
        <div className="space-y-5">
          <PrincipleNote title="上机 7-5 原理要点">目标以恒定速度运动，观测叠加高斯噪声，并在第 {gap[0]}–{gap[gap.length - 1]} 帧人为遮挡（无观测）。滤波器状态为位置与速度，观测矩阵只取位置。遮挡期间只执行预测步，恢复观测后继续更新。</PrincipleNote>
          <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
            <LineChartSVG title="X 坐标随时间变化" xLabel="帧号" yLabel="x (px)" height={240} series={series(0)} bands={[{ from: gap[0] - 0.5, to: gap[gap.length - 1] + 0.5, label: `遮挡区间（${gap.length} 帧）` }]} />
            <LineChartSVG title="Y 坐标随时间变化" xLabel="帧号" yLabel="y (px)" height={240} series={series(1)} bands={[{ from: gap[0] - 0.5, to: gap[gap.length - 1] + 0.5, label: `遮挡区间（${gap.length} 帧）` }]} />
          </div>
          <div className="grid grid-cols-3 gap-3">
            <MetricTile label="观测 RMSE（可见帧）" value={`${kalman.observation_rmse.toFixed(2)} px`} sub="观测噪声水平" />
            <MetricTile label="滤波 RMSE（可见帧）" value={`${kalman.filter_rmse.toFixed(2)} px`} sub={`误差降低 ${(100 * (1 - kalman.filter_rmse / kalman.observation_rmse)).toFixed(1)}%`} accent="positive" />
            <MetricTile label="遮挡段纯预测 RMSE" value={`${kalman.gap_rmse.toFixed(2)} px`} sub={`${gap.length} 帧无观测`} accent="cobalt" />
          </div>
          <AnalysisNote>
            <li>可见帧上滤波把 RMSE 从 {kalman.observation_rmse.toFixed(2)} px 降到 {kalman.filter_rmse.toFixed(2)} px，橙色散点的抖动被蓝线平滑。</li>
            <li>灰色阴影的 {gap.length} 帧内没有观测，蓝线完全靠恒速模型外推，RMSE 仅 {kalman.gap_rmse.toFixed(2)} px，甚至低于可见帧——因为仿真目标严格恒速、遮挡前速度已收敛，模型预测本身就很准。</li>
            <li>真实行人会变速和转向，遮挡越久，单靠恒速外推越难接回原轨迹。后续在 MOT17 上比较低分框再次关联和外观匹配，再用干净帧外观记忆验证能否减少长时遮挡后的身份切换。</li>
          </AnalysisNote>
        </div>
      </BlueprintCard>

      <BlueprintCard figNo="上机 7.3" tag="上机 7-7 · YOLO + Deep SORT" title="多目标跟踪复现与道路车流越线计数">
        <div className="space-y-5">
          <PrincipleNote title="上机 7-7 原理要点">Tracking-by-Detection：检测器逐帧给出目标框，卡尔曼滤波预测每条轨迹在当前帧的位置，用 IoU（或外观距离）构造代价矩阵并用匈牙利算法一一匹配；未匹配的检测新建轨迹，长时间未匹配的轨迹删除。计数线判定则检查轨迹脚点在相邻两帧是否落在直线两侧。</PrincipleNote>
          <Figure chapter="ch7" file={v.traffic_counting.image} alt="YOLOv8n 车辆检测与 SORT 轨迹越线计数" title={`1. ${v.traffic_counting.video} 前 ${v.traffic_counting.seconds} s：检测 + 轨迹 ID / 多帧轨迹叠加与越线计数`} />
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            {data.classroom && <MetricTile label="课程 YOLOv5s + Deep SORT" value={`${data.classroom.unique_ids} 个 ID`} sub={`vtest 前 ${data.classroom.frames} 帧 · ${data.classroom.fps} FPS`} accent="cobalt" />}
            <MetricTile label="车辆轨迹数" value={v.traffic_counting.tracks} sub={Object.entries(v.traffic_counting.class_counts).map(([k, n]) => `${k} ${n}`).join(' · ')} />
            <MetricTile label="越过计数线" value={`${v.traffic_counting.line_crossings} 辆`} sub="对向车道竖直计数线" accent="signal" />
            <MetricTile label="CPU 单帧中位耗时（p50）" value={`${v.traffic_counting.cpu_p50_ms} ms`} sub={`处理 ${v.traffic_counting.processed_frames} 帧`} accent="positive" />
          </div>
          <AnalysisNote>
            <li>课程原版 YOLOv5s + Deep SORT 在 vtest 前 {data.classroom?.frames} 帧输出 {data.classroom?.unique_ids} 个独立 ID。</li>
            <li>道路演示中，车载视角下同向车辆相对静止，而对向来车以很高的相对速度从右向左掠过画面，在左侧计数线处 20 s 内统计到 {v.traffic_counting.line_crossings} 次越线。对向车辆在 12.5 FPS 下每帧移动数十像素，IoU 关联依赖较宽松的匹配阈值（0.2）。</li>
            <li>{v.traffic_counting.test_video_check.note}（{v.traffic_counting.test_video_check.frames} 帧内 {v.traffic_counting.test_video_check.tracks} 条轨迹、{v.traffic_counting.test_video_check.line_crossings} 次越线）。</li>
          </AnalysisNote>
        </div>
      </BlueprintCard>
    </div>}

    {tab === 'upgrade' && <div className="space-y-6">
      {data.mot_benchmark && <MotBenchmark benchmark={data.mot_benchmark} />}
      {data.lazy_reid_ablation && <LazyReidBenchmark benchmark={data.lazy_reid_ablation} />}
      <BlueprintCard figNo="改进 7.3" title="监控回放：越线计数与电子围栏">
        <div className="space-y-5">
          <p className="text-xs text-[#52514E]">MOT17 用标注轨迹衡量身份关联，本节进一步观察轨迹如何用于统计越线与进出事件。用 vtest.mp4 的同一组 100 个采样帧对照两种跟踪器，可重画计数线或围栏，并从事件列表定位相应画面。</p>
          <MotReplay backend={backend.backend} />
          {v && <Figure chapter="ch7" file={v.mot_keyframes.image} alt="vtest 关键帧的多目标跟踪对比"
            title="行人交叉最密集的片段"
            caption={`上排为 Deep SORT，下排为 ByteTrack。这段分别新增 ${v.mot_keyframes.summary.deep_sort.new_ids} 和 ${v.mot_keyframes.summary.byte_track.new_ids} 个 ID，其中包括新进入画面的行人。vtest 没有身份标注，身份切换以 MOT17 评测为准。`} />}
        </div>
      </BlueprintCard>
    </div>}

    {tab === 'live' && <Ch7LiveLab {...backend} />}
    {tab === 'lab' && !v && <p className="text-sm">该实验的预计算图表暂未载入。</p>}
  </div>
}

const RELINK_METHODS: Array<[LazyReidMethod, string]> = [
  ['deep_sort', 'Deep SORT（逐帧 ReID）'],
  ['byte_track', 'ByteTrack'],
  ['ungated_reid', 'ByteTrack + 无门控重联'],
  ['clean_reid', 'ByteTrack + 干净帧按需重联'],
]

function LazyReidBenchmark({ benchmark }: { benchmark: LazyReidAblation }) {
  const [name, setName] = useState(benchmark.sequences[0]?.name ?? '')
  const sequence = benchmark.sequences.find(item => item.name === name) ?? benchmark.sequences[0]
  if (!sequence) return null
  const { byte_track: base, deep_sort: deep, clean_reid: full } = sequence.results
  const { case: example, config } = benchmark
  const audit = sequence.relinks
  return <BlueprintCard figNo="改进 7.2" tag="自创改进 · 按需外观重联" title="干净帧 EMA 按需重联">
    <div className="space-y-4">
      <p className="text-xs leading-relaxed text-[#52514E]">Deep SORT 逐帧提取外观，推理开销较高，人框中混入遮挡物或邻近行人也会干扰特征。ByteTrack 用低分框补接短时遮挡，但长时间完全遮挡使旧轨迹失效时，再现行人会被分配新的 ID。干净帧按需重联每 {config.clean_stride} 帧从高置信、低重叠的检测框中提取特征，用指数滑动平均（EMA）稀疏更新外观记忆。关联流程仅在即将新建 ID 时查询失联库，并结合检测框干净度、时空距离与尺度、余弦相似度以及双向匹配分数间隔四重门控恢复身份。</p>
      <ColorMath latex={'e_i\\leftarrow\\frac{0.85e_i+0.15f_t}{\\lVert 0.85e_i+0.15f_t\\rVert_2},\\qquad s_{ij}=e_i^\\top f_j'}
        caption="只在干净帧更新已归一化的外观记忆。新 ID 候选经过空间门控，再与失联库做余弦匹配。" />
      <p className="text-xs leading-relaxed text-[#52514E]">
        保留 ByteTrack 的高、低分框关联。每 {config.clean_stride} 帧检查一次活跃轨迹，观测置信度至少 {config.clean_score.toFixed(2)}，与其他框最大 IoU 小于 {config.max_overlap.toFixed(2)} 才更新记忆。对即将分配新 ID 的候选，查询失联 2–{config.max_gap} 帧且积累至少两次观测的轨迹。
      </p>
      <ModeTabs label="切换 MOT17 序列" value={sequence.name} onChange={setName}
        modes={benchmark.sequences.map(item => ({ id: item.name, label: item.name }))} />
      <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
        <MetricTile label="IDSW 身份切换" value={base.idsw + ' → ' + full.idsw} sub={'降低 ' + pct(1 - full.idsw / base.idsw, 1)} accent="positive" />
        <MetricTile label="IDF1" value={pct(full.idf1)} sub={pp(full.idf1, base.idf1)} accent="cobalt" />
        <MetricTile label="HOTA" value={pct(full.hota)} sub={pp(full.hota, base.hota)} accent="cobalt" />
        <MetricTile label="ReID 前向批次" value={full.reid_batches.toLocaleString()} sub={'较 Deep SORT 降低 ' + pct(1 - full.reid_batches / deep.reid_batches, 1)} accent="signal" />
      </div>
      <DataTable label={sequence.name + ' 的四档重联消融'}
        columns={['方法', 'HOTA', 'DetA', 'AssA', 'IDF1', 'MOTA', 'IDSW', 'ReID 调用', '前向批次', '裁剪框数']} highlight={3}
        rows={RELINK_METHODS.map(([key, label]) => {
          const score = sequence.results[key]
          return [label, pct(score.hota), pct(score.deta), pct(score.assa), pct(score.idf1), pct(score.mota),
            score.idsw, score.reid_calls.toLocaleString(), score.reid_batches.toLocaleString(), score.reid_crops.toLocaleString()]
        })} />
      {example && <Figure chapter="ch7" file={benchmark.image} alt="MOT17-09 同一行人遮挡前、遮挡中和再现后三帧"
        caption={'MOT17-09-SDP 第 ' + example.frames.join('、') + ' 帧。官方行人 ' + example.gt_id +
          ' 再现后，ByteTrack 的 ID 从 ' + example.baseline_ids[0] + ' 变为 ' + example.baseline_ids[1] +
          '，干净帧按需重联保留 ID ' + example.clean_id + '。'} />}
      <AnalysisNote>
        <li>{sequence.name} 的 {sequence.frames} 帧使用官方 SDP 检测和 TrackEval。两条序列共享检测阈值、记忆更新和重联门限。</li>
        <li>按重联前后两端的行人标注交叉核查，无门控与完整方法分别出现 {audit.ungated_reid.wrong} 和 {audit.clean_reid.wrong} 次可确认误联。另有 {audit.ungated_reid.unknown} 和 {audit.clean_reid.unknown} 次重联因端点匹配不足而未分类。</li>
        <li>ReID 调用统计有特征提取的帧数，前向批次统计实际模型执行次数。同一帧的多个人框可合在一个批次处理。</li>
      </AnalysisNote>
    </div>
  </BlueprintCard>
}

const PROTOCOL_NAMES: Record<string, string> = {
  mot09_sdp: 'MOT17-09（官方 SDP）', mot09_v8l: 'MOT17-09（YOLOv8l 1280）', mot09_v8n: 'MOT17-09（YOLOv8n 640）',
  mot02_sdp: 'MOT17-02（官方 SDP）', mot02_v8l: 'MOT17-02（YOLOv8l 1280）',
}
const MOT_COLUMNS = [
  ['hota', 'HOTA'], ['idf1', 'IDF1'], ['mota', 'MOTA'], ['idsw', 'IDSW'],
  ['assa', 'AssA'], ['deta', 'DetA'], ['fp', '误检'], ['fn', '漏检'],
] as const

function motValue(key: typeof MOT_COLUMNS[number][0], row: MotMetric) {
  const value = row[key]
  if (value === undefined) return '—'
  if (key === 'idsw' || key === 'fp' || key === 'fn') return value.toLocaleString()
  return pct(value)
}

function MotBenchmark({ benchmark }: { benchmark: NonNullable<TrackingMetrics['mot_benchmark']> }) {
  const [selected, setSelected] = useState(benchmark.default_id)
  const protocol = benchmark.protocols.find(item => item.id === selected) ?? benchmark.protocols[0]
  if (!protocol) return null
  const { deep_sort: ds, byte_track: bt } = protocol
  const primary = benchmark.protocols.find(item => item.id === 'mot09_sdp')
  const distant = benchmark.protocols.find(item => item.id === 'mot02_sdp')
  const distantMiss = distant?.byte_track.fn === undefined ? null : distant.byte_track.fn / distant.gt_dets
  const ceiling = distantMiss === null ? null : 1 - distantMiss
  const ceilingsValid = distant && distantMiss !== null && ceiling !== null && ceiling > 0
  const metrics = [
    { key: 'hota', label: 'HOTA', sub: `Deep SORT ${pct(ds.hota)}，${pp(bt.hota, ds.hota)}`, accent: 'cobalt' },
    { key: 'idf1', label: 'IDF1', sub: `Deep SORT ${pct(ds.idf1)}，${pp(bt.idf1, ds.idf1)}`, accent: 'positive' },
    { key: 'mota', label: 'MOTA', sub: `Deep SORT ${pct(ds.mota)}，${pp(bt.mota, ds.mota)}`, accent: 'signal' },
    { key: 'idsw', label: 'IDSW', sub: ds.idsw ? `${bt.idsw < ds.idsw ? '降低' : bt.idsw > ds.idsw ? '增加' : '变化'} ${Math.abs(100 * (bt.idsw / ds.idsw - 1)).toFixed(1)}%` : '身份切换次数', accent: 'ink' },
  ] as const
  return <BlueprintCard figNo="改进 7.1" title="Deep SORT 与 ByteTrack 的 MOT17 多协议对比">
    <div className="space-y-5">
      <p className="text-xs leading-relaxed text-[#52514E]">恒速仿真说明了短时遮挡下的位置预测作用，真实场景还会受到漏检与遮挡交叉的影响。本节固定每组检测输入，对比 Deep SORT 的外观关联与 ByteTrack 的低分框二次关联，区分检测覆盖和身份一致性对结果的影响。</p>
      <ModeTabs label="MOT17 评测协议" value={protocol.id} onChange={setSelected} modes={benchmark.protocols.map(item => ({
        id: item.id, label: PROTOCOL_NAMES[item.id] ?? item.label,
      }))} />
      <p className="text-xs text-[#52514E]">{PROTOCOL_NAMES[protocol.id] ?? protocol.label}，共 {protocol.frames} 帧。同组跟踪器使用相同的检测结果，由 TrackEval 评估。</p>
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        {metrics.map(({ key, label, sub, accent }) => <MetricTile key={key} label={label} accent={accent}
          value={key === 'idsw' ? `${ds.idsw} → ${bt.idsw}` : pct(bt[key])} sub={sub} />)}
      </div>
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        {metrics.map(({ key, label }) => {
          const multiplier = key === 'idsw' ? 1 : 100
          return <div key={key} className="border border-[#161615]/30 bg-white p-3">
            <div className="mb-2 text-xs font-bold">{label}（{key === 'idsw' ? '越少越好' : '越高越好'}）</div>
            <HorizontalBarList unit={key === 'idsw' ? ' 次' : '%'}
              maxVal={key === 'idsw' ? Math.max(1, ...benchmark.protocols.flatMap(item => [item.deep_sort.idsw, item.byte_track.idsw])) : 100}
              items={[
                { label: 'Deep SORT', value: Number((ds[key] * multiplier).toFixed(2)), color: '#7C7A74' },
                { label: 'ByteTrack', value: Number((bt[key] * multiplier).toFixed(2)), color: '#1D4ED8' },
              ]} />
          </div>
        })}
      </div>
      <DataTable label="五组 MOT17 协议汇总"
        columns={['协议', '帧数', '跟踪器', ...MOT_COLUMNS.map(([, label]) => label), '真值框']}
        rows={benchmark.protocols.flatMap(item => (['deep_sort', 'byte_track'] as const).map(tracker => [
          PROTOCOL_NAMES[item.id] ?? item.label, item.frames, tracker === 'deep_sort' ? 'Deep SORT' : 'ByteTrack',
          ...MOT_COLUMNS.map(([key]) => motValue(key, item[tracker])), (item[tracker].gt_dets ?? item.gt_dets).toLocaleString(),
        ]))} />
      <AnalysisNote>
        <li>换场景或检测器后，ByteTrack 在五组协议的 HOTA、AssA 和 IDF1 都领先。低分框的第二次匹配能帮助接回短时受遮挡的轨迹。MOTA 和身份切换次数随检测输入而变化。</li>
        {primary && ceilingsValid && <li>使用官方 SDP 检测时，ByteTrack 在 MOT17-09 中近景的 MOTA 为 {pct(primary.byte_track.mota, 1)}。MOT17-02 远景漏检占 {pct(distantMiss, 1)}，按零误检、零身份切换估算，MOTA 上限为 {pct(ceiling, 1)}。ByteTrack 实测 {pct(distant.byte_track.mota)}，达到这个上限的 {pct(distant.byte_track.mota / ceiling, 1)}。</li>}
      </AnalysisNote>
    </div>
  </BlueprintCard>
}
