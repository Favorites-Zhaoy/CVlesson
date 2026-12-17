import { ChapterKnowledgeDeck } from './ChapterKnowledgeDeck'
import { useState } from 'react'
import type { ActionMetrics, CiAkfAblation, CiAkfMethod, JointReplay, PoseComparisonReplay } from '../../types/advancedExperiments'
import { BlueprintCard } from '../blueprint/BlueprintCard'
import { ColorMath } from '../blueprint/ColorMath'
import { HorizontalBarList, LineChartSVG, MetricTile } from '../experiments/VisualWidgets'
import { Ch8LiveLab } from '../live/Ch8LiveLab'
import type { BackendProps } from '../live/LiveStatusBanner'
import { chipButton, ExperimentResource } from '../live/shared'
import { AnalysisNote, ChapterTabs, DataTable, Figure, ParadigmCard, pct, PrincipleNote, type ChapterTab } from './ChapterKit'
import { PoseSmoothingReplay } from '../live/PoseSmoothingReplay'
import { PoseComparison } from './PoseComparison'

const WAVE_JOINTS = [[15, '左踝'], [9, '左腕'], [14, '右膝'], [8, '右肘']] as const

function JointWaveforms({ replay }: { replay: JointReplay }) {
  const [joint, setJoint] = useState<number>(15)
  const name = WAVE_JOINTS.find(([index]) => index === joint)?.[1] ?? ''
  const series = (axis: 0 | 1) => [
    { name: '原始观测', color: '#FF4D00', dashed: true, dots: false, values: replay.frames.map(f => ({ x: f.frame, y: f.raw[joint] ? Number(f.raw[joint]![axis].toFixed(1)) : null })) },
    { name: '卡尔曼平滑', color: '#1D4ED8', dots: false, values: replay.frames.map(f => ({ x: f.frame, y: f.filtered[joint] ? Number(f.filtered[joint]![axis].toFixed(1)) : null })) },
  ]
  const coverage = replay.frames.filter(f => f.raw[joint]).length
  return <div className="space-y-3">
    <div className="flex flex-wrap items-center gap-2">
      <span className="font-mono-tech text-[11px] font-bold">选择关节：</span>
      {WAVE_JOINTS.map(([index, label]) => <button key={index} type="button" className={chipButton} aria-pressed={joint === index} onClick={() => setJoint(index)}>{label}</button>)}
      <span className="text-[11px] text-[#52514E]">有效观测 {coverage} / {replay.frames.length} 帧（{replay.fps} FPS）</span>
    </div>
    <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
      <LineChartSVG title={`${name} X(t)：原始 vs 卡尔曼`} xLabel="帧号" yLabel="x (px)" height={230} series={series(0)} />
      <LineChartSVG title={`${name} Y(t)：原始 vs 卡尔曼`} xLabel="帧号" yLabel="y (px)" height={230} series={series(1)} />
    </div>
  </div>
}

export function Chapter8View({ data, ...backend }: { data: ActionMetrics } & BackendProps) {
  const [tab, setTab] = useState<ChapterTab>('basic')
  const v = data.visuals
  const { joints, openpose, yolov8_pose: yolo, yolov8m_pose: yoloM, alphapose } = data
  const reduction = 1 - joints.filtered_accel_rms_px_frame2 / joints.raw_accel_rms_px_frame2
  return <div className="space-y-6">
    <ChapterTabs tab={tab} onChange={setTab} items={[
      { id: 'basic', label: '01 / 基础原理', desc: '输入模态与任务区分、姿态估计三范式、2D vs 3D 卷积' },
      { id: 'lab', label: '02 / 上机实验（上机 7-1 · 7-2 · 7-3）', desc: 'AlphaPose / OpenPose / YOLOv8-Pose 同帧回放、I3D 行为识别' },
      { id: 'upgrade', label: '03 / 改进与对比', desc: '定参去抖、CI-AKF 双自适应滤波、姿态效率与精度评测' },
      { id: 'live', label: '04 / 实时实验台', desc: '舞蹈分段慢放、关节角波形、镜面跟练' },
    ]} />

    {tab === 'basic' && <div className="space-y-6">
      <BlueprintCard figNo="原理 8.1" tag="输入模态与任务" title="行为识别的三种输入模态与三类任务">
        <div className="space-y-5">
          <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
            <ParadigmCard tone="cobalt" title="RGB 帧序列" subtitle="外观 + 场景上下文" points={['信息最完整，可识别手持物体与场景', '受光照、背景和衣着干扰', '代表：TSN、I3D、SlowFast']} />
            <ParadigmCard tone="signal" title="光流" subtitle="显式的像素级运动" points={['去除静态外观，只保留运动模式', '计算代价高，常作为双流网络的第二路', '代表：Two-Stream、I3D 光流分支']} />
            <ParadigmCard tone="positive" title="骨架关节点" subtitle="紧凑的人体几何结构" points={['每帧 17 / 25 个关节坐标，数据量极小', '对背景与衣着不敏感，依赖姿态估计质量', '代表：ST-GCN、关节角分析']} />
          </div>
          <DataTable label="动作理解任务区分" columns={['任务', '输入', '输出', '典型方法', '对应上机']} rows={[
            ['逐帧姿态估计', '单帧图像', '每人 K 个关节坐标 + 置信度', 'AlphaPose / OpenPose / YOLOv8-Pose', '上机 7-1 · 7-2'],
            ['片段级动作分类', '裁剪好的短视频片段', '整段的动作类别概率', 'I3D、TSN、SlowFast', '上机 7-3'],
            ['时序动作定位', '未裁剪长视频', '动作类别 + 起止时间', 'BMN、ActionFormer', '实时台舞蹈分段示范'],
          ]} />
          <PrincipleNote title="要点">单帧几何只描述“姿态”，跨帧变化才构成“动作”。片段分类假设输入已裁剪到动作附近；时序定位还要回答动作何时开始、何时结束，是更难的任务。</PrincipleNote>
        </div>
      </BlueprintCard>
      <BlueprintCard figNo="原理 8.2" tag="姿态估计与视频识别" title="姿态估计三范式 + 2D CNN vs 3D CNN（I3D）">
        <div className="space-y-5">
          <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
            <ParadigmCard tone="cobalt" title="自顶向下 Top-down" subtitle="AlphaPose：先检人，再逐人估计" points={['人体检测器给出每个人的框', '对每个框裁剪后做单人关键点热图回归', '精度高；耗时随人数线性增长，依赖检测框质量']} footer="上机 7-1 · YOLOv5s + FastPose" />
            <ParadigmCard tone="signal" title="自底向上 Bottom-up" subtitle="OpenPose：先找关节，再组装成人" points={['全图一次输出关节置信图与部位关联场 PAF', '沿肢体方向对 PAF 积分，二分图匹配组装人体', '耗时与人数基本无关，拥挤时可能错连']} footer="上机 7-2 · BODY_25 + PAF" />
            <ParadigmCard tone="positive" title="单阶段 One-stage" subtitle="YOLOv8-Pose：检测与关键点同时回归" points={['在检测头上为每个目标直接回归 17 个关键点', '无需裁剪与后组装，一次前向完成', '速度快，小尺度人体关键点精度略低']} footer="本页补充对照 · yolov8n-pose.pt" />
          </div>
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            <ParadigmCard tone="ink" title="2D CNN（逐帧）" subtitle="每帧独立提取空间特征后在时间上聚合" points={['可直接使用 ImageNet 预训练权重', '时间建模靠后期平均、RNN 或双流光流', '难以捕捉细粒度的短时运动']} />
            <ParadigmCard tone="signal" title="3D CNN（I3D）" subtitle="卷积核扩展到时间维，同时建模时空" points={['把 Inception-v1 的 N×N 卷积“膨胀”为 N×N×N', '用 2D 权重沿时间复制并除以 N 初始化', '在 Kinetics-400 上预训练，输入 64 帧 224×224']} />
          </div>
          <ColorMath latex="y(t,h,w)=\sum_{\tau,i,j} x(t+\tau,\,h+i,\,w+j)\,k(\tau,i,j),\qquad k_{3D}(\tau,i,j)=\frac{1}{N}\,k_{2D}(i,j),\ \tau=1,\dots,N"
            caption="3D 卷积与 I3D 的权重膨胀初始化：静态视频输入时与 2D 网络输出一致"
            tokens={[{ symbol: 'τ', label: '时间偏移', meaning: '卷积核覆盖相邻 N 帧', color: 'signal' }, { symbol: '1/N', label: '膨胀归一化', meaning: '保证静止重复帧视频的激活输出与 2D 网络一致', color: 'cobalt' }]} />
        </div>
      </BlueprintCard>
      <ChapterKnowledgeDeck chapter="ch8" />
    </div>}

    {tab === 'lab' && v && <div className="space-y-6">
      <BlueprintCard figNo="上机 8.1" tag="上机 7-1 · 7-2 · 姿态估计" title="AlphaPose vs OpenPose vs YOLOv8n-Pose：真实视频同帧对比">
        <div className="space-y-5">
          <PrincipleNote title="上机 7-1 / 7-2 原理要点">课程 pose.mp4 为 1280×720、50 FPS 的街头多人短片，前 150 帧每 3 帧取 1 帧共 50 帧。AlphaPose 先用 YOLOv5s 检人（课程封装每帧最多保留 5 个人体框），再用 FastPose ResNet50 回归每人 17 点热图；OpenPose 用 BODY_25 网络一次输出全图置信图和 PAF，再按肢体积分组装；YOLOv8n-Pose 在检测头上直接回归关键点。三者统一转换为 COCO-17 关节点绘制。</PrincipleNote>
          <Figure chapter="ch8" file={v.pose_3paradigms.image} alt="同一帧上三种姿态估计范式的骨架对比" title={`1. 静态对照：第 ${v.pose_3paradigms.video_frame} 帧（OpenPose 检出人数最多的采样帧）`} />
          <div className="space-y-2">
            <div className="font-mono-tech text-xs font-bold">2. 交互回放：三栏同步播放 50 个采样帧（底图为 pose.mp4 原始画面）</div>
            <PoseComparison />
          </div>
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            {alphapose && <MetricTile label="AlphaPose" value={`${alphapose.frames_with_detections} / ${alphapose.frame_count} 帧`} sub="每帧 5 人（检测框上限）· GPU" accent="cobalt" />}
            {openpose && <MetricTile label="OpenPose 多人帧" value={`${openpose.multiperson_frames} / ${openpose.frames}`} sub={`CPU 中位耗时（p50） ${openpose.latency_ms.p50.toFixed(0)} ms`} accent="signal" />}
            {yolo && <MetricTile label="YOLOv8n-Pose" value={`${yolo.latency_ms.p50} ms`} sub={`CPU 中位耗时（p50） · 平均 ${yolo.mean_people} 人 / 帧`} accent="positive" />}
            <MetricTile label="同帧检出人数" value={`${v.pose_3paradigms.people.alphapose} / ${v.pose_3paradigms.people.openpose} / ${v.pose_3paradigms.people.yolov8_pose}`} sub="Alpha / OpenPose / YOLOv8" />
          </div>
          <AnalysisNote>
            <li>同一帧上 AlphaPose 只给出 5 人，这是课程封装限定的人体框数量，被选中者的骨架完整、肢体比例准确。</li>
            <li>OpenPose 检出 {v.pose_3paradigms.people.openpose} 人，连远处背景中只有几十像素高的行人也被组装出局部骨架，但存在关节缺失和少量错连。</li>
            <li>YOLOv8n-Pose 检出 {v.pose_3paradigms.people.yolov8_pose} 人，介于两者之间，远处小人体容易漏检。</li>
            <li>自顶向下的精度上限取决于检测器，自底向上的召回更高但组装更易出错，单阶段方法在速度和精度间折中。</li>
          </AnalysisNote>
        </div>
      </BlueprintCard>

      <BlueprintCard figNo="上机 8.2" tag="上机 7-3 · Inception-I3D" title="视频行为识别：抽帧关键帧条带 + Kinetics-400 Top-5 概率">
        <div className="space-y-5">
          <PrincipleNote title="上机 7-3 原理要点">读取每段视频前 {data.i3d.cases[0]?.frames} 帧，短边缩放到 256 后中心裁剪 224×224，以 64 帧为一个时间窗滑动送入 RGB 分支 I3D，多个时间窗的 softmax 取平均得到 Kinetics-400 的 400 类概率。</PrincipleNote>
          <div className="grid grid-cols-1 gap-5 lg:grid-cols-2 lg:items-stretch">
            {data.i3d.cases.map(sample => {
              const key = sample.sample.replace('.mp4', '')
              const strip = v.i3d_strips[key]
              return <div key={sample.sample} className="flex flex-col gap-3 border border-[#161615] bg-white p-3">
                <div className="font-mono-tech text-xs font-bold">{sample.sample} · {sample.frames} 帧 · {sample.windows} 个时间窗</div>
                {strip && <Figure chapter="ch8" file={strip.image} alt={`${sample.sample} 五帧关键帧条带`} />}
                <div className="flex-1 border border-[#161615]/30 bg-[#F6F4EE] p-3">
                  <div className="mb-2 font-mono-tech text-[11px] font-bold">Kinetics-400 Top-5（%）</div>
                  <HorizontalBarList maxVal={100} items={sample.top5.map((row, index) => ({ label: row.label, value: Number((row.probability * 100).toFixed(2)), highlight: index === 0 }))} />
                </div>
              </div>
            })}
          </div>
          <AnalysisNote>
            <li>射箭片段 Top-1 为 archery，概率 {(100 * (data.i3d.cases[0]?.top5[0].probability ?? 0)).toFixed(2)}%：拉弓、瞄准的姿态与靶场背景在 5 帧条带中都清晰可见，外观与运动线索一致。</li>
            <li>篮球片段 Top-1 为 {data.i3d.cases[1]?.top5[0].label}（{(100 * (data.i3d.cases[1]?.top5[0].probability ?? 0)).toFixed(2)}%），其余 4 个候选为 {data.i3d.cases[1]?.top5.slice(1).map(row => row.label).join('、')}，都是持球类动作，说明模型抓住了球场场景与持球姿态，而“投篮 / 运球 / 传球”这类细粒度区分依赖起跳、出手等短时运动。</li>
            <li>I3D 的 64 帧时间窗约 2.1 s，足以覆盖一次完整动作。</li>
          </AnalysisNote>
        </div>
      </BlueprintCard>
    </div>}

    {tab === 'upgrade' && <div className="space-y-6">
      <BlueprintCard figNo="改进 8.1" tag="基线 · 上机 7-6" title="定参卡尔曼滤波与骨架去抖">
        <div className="space-y-5">
          <PrincipleNote title="定参滤波基线">上机比较了三种逐帧姿态估计方法。各帧独立推理时，关键点在相邻帧间会出现 1–数十像素的随机跳动。对每个 COCO-17 关节建立独立的恒速卡尔曼滤波器（状态 [x, y, vₓ, v_y]，观测噪声方差 100），置信度 ≥ {joints.confidence_threshold} 的观测才参与更新，缺测时只做预测。用二阶差分 ‖p(t+1) − 2p(t) + p(t−1)‖ 的均方根衡量抖动（px/帧²）。</PrincipleNote>
          <ExperimentResource<JointReplay> chapter="ch8" filename="joints.json">{replay => <div className="space-y-5"><PoseSmoothingReplay replay={replay} /><JointWaveforms replay={replay} /></div>}</ExperimentResource>
          <div className="grid grid-cols-3 gap-3">
            <MetricTile label="原始二阶抖动 RMS" value={`${joints.raw_accel_rms_px_frame2.toFixed(2)} px/帧²`} sub={`${joints.frame_count} 帧 · 课程 OpenPose 关键点`} accent="signal" />
            <MetricTile label="卡尔曼滤波后" value={`${joints.filtered_accel_rms_px_frame2.toFixed(2)} px/帧²`} sub={`抖动降低 ${(100 * reduction).toFixed(1)}%`} accent="positive" />
            <MetricTile label="参与统计的三元组" value={joints.matched_joint_triplets.toLocaleString()} sub="连续 3 帧均有原始观测" accent="cobalt" />
          </div>
          <AnalysisNote>
            <li>波形中橙色虚线的原始观测呈锯齿状跳动，蓝色卡尔曼曲线沿运动趋势平滑穿过；左踝、左腕等末端关节离躯干最远、遮挡最多，原始抖动最明显，滤波效果也最直观。</li>
            <li>在 {joints.matched_joint_triplets.toLocaleString()} 组连续三帧上，二阶抖动 RMS 从 {joints.raw_accel_rms_px_frame2.toFixed(2)} 降到 {joints.filtered_accel_rms_px_frame2.toFixed(2)} px/帧²，降低 {(100 * reduction).toFixed(1)}%。</li>
            <li>定参滤波需要在抑抖与跟手之间取舍。提高观测噪声方差能减弱抖动，也会压低快速动作的峰值并引入延迟。二阶差分衡量平滑程度，定位误差与滞后还需依据参考轨迹评估。下一节用置信度和新息分别调节观测噪声与过程噪声。</li>
          </AnalysisNote>
        </div>
      </BlueprintCard>

      {data.ci_akf_ablation && <AdaptiveKalman benchmark={data.ci_akf_ablation} />}
      <BlueprintCard figNo="改进 8.3" title="三范式姿态推理效率对比">
        <ExperimentResource<PoseComparisonReplay> chapter="ch8" filename="pose-comparison.json">{replay => {
          const mean = (key: 'alpha' | 'openpose') => (replay.frames.reduce((sum, frame) => sum + frame[key].length, 0) / replay.frames.length).toFixed(2)
          const gpu = [
            { label: 'AlphaPose', latency: alphapose?.latency_ms, color: '#1D4ED8' },
            { label: 'YOLOv8n-Pose', latency: yolo?.gpu_latency_ms, color: '#059669' },
            { label: 'YOLOv8m-Pose', latency: yoloM?.gpu_latency_ms, color: '#7340A9' },
          ].flatMap(row => row.latency ? [{ ...row, latency: row.latency }] : [])
          return <div className="space-y-4">
            <p className="text-xs text-[#52514E]">时序滤波处理的是关键点的跨帧稳定性。回到逐帧推理，本节用 pose.mp4 的同一组 50 个采样帧比较三种姿态估计范式的耗时与多人覆盖。中位耗时（p50）反映典型单帧开销，约 95% 的帧在 95 分位耗时（p95）以内完成。</p>
            {!!gpu.length && <ColumnChart label="RTX 4090 单帧中位耗时（p50）" scale={10}
              bars={gpu.map(({ label, latency, color }) => ({ label, value: latency.p50, text: `${latency.p50.toFixed(2)} ms`, color,
                detail: `95 分位耗时（p95） ${latency.p95.toFixed(2)} ms` }))} />}
            <DataTable label="姿态估计效率与多人覆盖" columns={['方法', '范式', '设备', '中位耗时（p50）', '95 分位耗时（p95）', '有检出帧', '多人帧', '平均人数']} rows={[
              ...(alphapose ? [['AlphaPose', '自顶向下', 'RTX 4090', latencyLabel(alphapose.latency_ms?.p50),
                latencyLabel(alphapose.latency_ms?.p95), `${alphapose.frames_with_detections}/${alphapose.frame_count}`, `${alphapose.frame_count}/${alphapose.frame_count}`, mean('alpha')]] : []),
              ...(openpose ? [['OpenPose BODY_25', '自底向上', 'CPU', latencyLabel(openpose.latency_ms.p50, 1),
                latencyLabel(openpose.latency_ms.p95, 1), `${openpose.frames_with_detections}/${openpose.frames}`, `${openpose.multiperson_frames}/${openpose.frames}`, mean('openpose')]] : []),
              ...(yolo ? [['YOLOv8n-Pose', '单阶段', 'CPU', latencyLabel(yolo.latency_ms.p50, 1), latencyLabel(yolo.latency_ms.p95, 1),
                `${yolo.frames_with_detections}/${yolo.frames}`, `${yolo.multiperson_frames}/${yolo.frames}`, yolo.mean_people.toFixed(2)],
              ['YOLOv8n-Pose', '单阶段', 'RTX 4090', latencyLabel(yolo.gpu_latency_ms?.p50), latencyLabel(yolo.gpu_latency_ms?.p95),
                '—', '—', '—']] : []),
              ...(yoloM ? [['YOLOv8m-Pose', '单阶段', 'RTX 4090', latencyLabel(yoloM.gpu_latency_ms?.p50),
                latencyLabel(yoloM.gpu_latency_ms?.p95), `${yoloM.frames_with_detections}/${yoloM.frames}`,
                `${yoloM.multiperson_frames}/${yoloM.frames}`, yoloM.mean_people.toFixed(2)]] : []),
            ]} />
            <AnalysisNote>
              {yolo && openpose && <li>在 CPU 上，OpenPose BODY_25 的中位耗时（p50）为 {latencyLabel(openpose.latency_ms.p50, 1)}，YOLOv8n-Pose 为 {latencyLabel(yolo.latency_ms.p50, 1)}。</li>}
              {alphapose?.latency_ms && yolo?.gpu_latency_ms && yoloM?.gpu_latency_ms && <li>在同一张 RTX 4090 上，YOLOv8n-Pose 的中位耗时（p50）最低。YOLOv8m-Pose 多用 {latencyLabel(yoloM.gpu_latency_ms.p50 - yolo.gpu_latency_ms.p50)}，仍低于先检人再逐人估计的 AlphaPose。</li>}
              <li>OpenPose 在这段视频里找出更多远处行人，其中部分只有局部骨架。AlphaPose 的课程代码每帧最多处理 5 人。</li>
            </AnalysisNote>
          </div>
        }}</ExperimentResource>
      </BlueprintCard>

      {data.coco_keypoints && <CocoKeypoints data={data.coco_keypoints} />}
    </div>}

    {tab === 'live' && <Ch8LiveLab {...backend} />}
    {tab === 'lab' && !v && <p className="text-sm">该实验的预计算图表暂未载入。</p>}
  </div>
}

const AKF_METHODS: Array<[CiAkfMethod, string]> = [
  ['raw', '原始含噪观测'],
  ['fixed_15', '定参 KF（R=15）'],
  ['fixed_100', '定参 KF（R=100）'],
  ['confidence_r', '仅置信度自适应 R'],
  ['innovation_q', '仅新息自适应 Q'],
  ['ci_akf', 'CI-AKF 双自适应'],
]

function AdaptiveKalman({ benchmark }: { benchmark: CiAkfAblation }) {
  const { results, videos, noise, filter, figure_case: peak } = benchmark
  const fixed = results.fixed_100
  const full = results.ci_akf
  const dance = videos['dance_demo.mp4'].results
  const number = (n: number) => n.toFixed(2)
  const decrease = (value: number, baseline: number) => '降低 ' + pct(1 - value / baseline, 1)
  return <BlueprintCard figNo="改进 8.2" tag="自创改进 · 双自适应卡尔曼" title="CI-AKF 双自适应卡尔曼滤波（置信度抑野点 + 新息消滞后）">
    <div className="space-y-4">
      <p className="text-xs leading-relaxed text-[#52514E]">定参卡尔曼使用同一组噪声参数处理低置信飞点和真实运动突变，容易在抑抖与跟手之间失衡。CI-AKF 分别调节两个通道。关节置信度低时，放大观测噪声 Rₜ，减弱异常观测对状态更新的影响。观测置信度高且马氏新息超过阈值时，临时放大过程噪声 Qₜ，使滤波器更快跟随真实的高速动作。</p>
      <ColorMath latex={'R_t=\\frac{R_0}{\\max(c_t,0.25)^2},\\quad d_t^2=\\nu_t^\\top S_t^{-1}\\nu_t,\\quad Q_t=Q_0\\begin{cases}\\min(s_{\\max},1+\\alpha(d_t^2-\\tau)), & c_t\\ge c_{\\rm high},\\ d_t^2>\\tau\\\\1, & \\text{otherwise}\\end{cases}'}
        caption={'新息协方差先用基础 Q 计算，再更新当前帧的预测协方差。两个自适应消融使用 R₀=' + filter.r0 + '，高置信门限 ' + filter.confidence_high + '。'} />
      <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
        <MetricTile label="关节定位 RMSE" value={number(full.rmse_px) + ' px'} sub={decrease(full.rmse_px, fixed.rmse_px)} accent="positive" />
        <MetricTile label="高速段 RMSE" value={number(full.fast_rmse_px) + ' px'} sub={decrease(full.fast_rmse_px, fixed.fast_rmse_px)} accent="cobalt" />
        <MetricTile label="二阶抖动 RMS" value={number(full.jitter_px_frame2) + ' px/帧²'} sub={decrease(full.jitter_px_frame2, fixed.jitter_px_frame2)} />
        <MetricTile label="相位滞后" value={number(full.lag_frames) + ' 帧'} sub={'定参 R=100 为 ' + number(fixed.lag_frames) + ' 帧'} accent="signal" />
      </div>
      <p className="text-xs text-[#52514E]">模拟基准用 {benchmark.frames} 帧舞蹈视频的 {benchmark.joints} 个关节构造平滑参考。固定种子 {benchmark.seed}，注入高斯扰动和 {noise.injected_outliers} 个低置信野点，共 {noise.scored_joints.toLocaleString()} 个关节时刻进入计分。</p>
      <DataTable label="CI-AKF 六档消融" highlight={5}
        columns={['方法', '定位 RMSE（px）', '二阶抖动（px/帧²）', '高速段 RMSE（px）', '角度 MAE（°）', '滞后（帧）']}
        rows={AKF_METHODS.map(([key, label]) => {
          const score = results[key]
          return [label, number(score.rmse_px), number(score.jitter_px_frame2), number(score.fast_rmse_px), number(score.angle_mae_deg), number(score.lag_frames)]
        })} />
      <Figure chapter="ch8" file={benchmark.image} alt="六档定参卡尔曼误差与抖动扫描，两段快速肩部动作曲线"
        caption="左图扫描固定 R 取值。右上为含模拟噪声的挥臂片段，右下为真实视频肩角片段。蓝线为零相位平滑后的参考轨迹。" />
      <DataTable label="真实视频补充验证"
        columns={['视频', '原始 / 定参 / 双自适应抖动（px/帧²）', '定参 / 双自适应高速段 RMSE（px）', '定参 / 双自适应滞后（帧）']}
        rows={Object.entries(videos).map(([name, video]) => {
          const { raw, fixed_100: baseline, ci_akf: adaptive } = video.results
          return [name + '（' + video.frames + ' 帧）', [raw, baseline, adaptive].map(r => number(r.jitter_px_frame2)).join(' / '),
            [baseline, adaptive].map(r => number(r.fast_rmse_px)).join(' / '), [baseline, adaptive].map(r => number(r.lag_frames)).join(' / ')]
        })} />
      <p className="text-xs leading-relaxed text-[#52514E]">在模拟退化基准上，CI-AKF 将定参 R=100 的高速段 RMSE 从 {number(fixed.fast_rmse_px)} px 降至 {number(full.fast_rmse_px)} px，相位滞后由 {number(fixed.lag_frames)} 帧降至 {number(full.lag_frames)} 帧。另以两段真实视频复验，分别报告抖动、高速段误差和滞后。</p>
      <AnalysisNote>
        <li>只调 R 最平滑，高速段误差仍为 {number(results.confidence_r.fast_rmse_px)} px。只调 Q 缩短滞后，二阶抖动仍有 {number(results.innovation_q.jitter_px_frame2)} px/帧²。</li>
        <li>真实舞蹈视频的二阶抖动较原始观测{decrease(dance.ci_akf.jitter_px_frame2, dance.raw.jitter_px_frame2)}，定参 R=100 更平滑。图中肩角参考峰在第 {peak.frame} 帧，定参结果在第 {peak.fixed_100.frame} 帧，CI-AKF 在第 {peak.ci_akf.frame} 帧。</li>
        <li>参考坐标来自 YOLOv8m-Pose 和零相位平滑，误差与滞后均相对于该参考测量。高速段取各关节速度最高的 20%。</li>
      </AnalysisNote>
    </div>
  </BlueprintCard>
}

function latencyLabel(value: number | undefined, digits = 2) {
  return value === undefined ? '—' : `${value.toFixed(digits)} ms`
}

function ColumnChart({ label, bars, scale }: { label: string; scale: number; bars: Array<{
  label: string; value: number; text: string; color: string; detail?: string
}> }) {
  return <figure className="space-y-2 border border-[#161615]/30 bg-white p-3">
    <figcaption className="text-xs font-bold">{label}</figcaption>
    <div className="flex items-end gap-2 border-b border-[#161615]/40 px-1">
      {bars.map(bar => <div key={bar.label} className="flex h-28 min-w-0 flex-1 flex-col items-center justify-end gap-1">
        <span className="whitespace-nowrap text-[11px] font-semibold tabular-nums">{bar.text}</span>
        <div className="w-full max-w-20" style={{ height: `${(bar.value / scale) * 77}%`, background: bar.color }} />
      </div>)}
    </div>
    <div className="flex gap-2 px-1 text-center text-[11px]">
      {bars.map(bar => <div key={bar.label} className="min-w-0 flex-1 break-words font-semibold">{bar.label}
        {bar.detail && <span className="block font-normal text-[#52514E]">{bar.detail}</span>}
      </div>)}
    </div>
  </figure>
}

const COCO_AP = [
  ['ap', 'AP50:95'], ['ap50', 'AP50'], ['ap75', 'AP75'], ['ap_m', 'AP_medium'], ['ap_l', 'AP_large'],
] as const
const modelColors = ['#1D4ED8', '#059669', '#7340A9']

function CocoKeypoints({ data }: { data: NonNullable<ActionMetrics['coco_keypoints']> }) {
  const { models } = data
  const [small, medium, large] = models
  return <BlueprintCard figNo="改进 8.4" title="COCO val2017 人体关键点评测">
    <div className="space-y-4">
      <p className="text-xs leading-relaxed text-[#52514E]">同帧回放和耗时对比展示多人覆盖与推理效率。本节在 {data.dataset} 的 {data.images.toLocaleString()} 张含人体关键点标注的验证图上补充精度评测。关键点相似度（OKS）根据人体尺度和各关键点的定位误差衡量预测质量。</p>
      <div className="grid gap-3 sm:grid-cols-3">
        {models.map((model, index) => <div key={model.model} className="space-y-2 border border-[#161615]/30 bg-white p-3"
          style={{ borderTop: `3px solid ${modelColors[index % modelColors.length]}` }}>
          <MetricTile label={model.model} value={pct(model.ap)} sub="OKS AP50:95" />
          <dl className="grid grid-cols-2 gap-x-3 gap-y-1.5 text-xs">
            {COCO_AP.slice(1).map(([key, label]) => <div key={key}><dt className="text-[#52514E]">{label}</dt><dd className="font-semibold tabular-nums">{pct(model[key])}</dd></div>)}
            <div><dt className="text-[#52514E]">参数量</dt><dd className="font-semibold">{model.params_m} M</dd></div>
            <div><dt className="text-[#52514E]">{data.device} FPS</dt><dd className="font-semibold">{model.fps.toFixed(1)}</dd></div>
          </dl>
        </div>)}
      </div>
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-3">
        {COCO_AP.map(([key, label]) => <ColumnChart key={key} label={label} scale={1}
          bars={models.map((model, index) => ({ label: model.model, value: model[key], text: pct(model[key]), color: modelColors[index % modelColors.length] }))} />)}
        <ColumnChart label={`${data.device} 推理帧率`} scale={Math.max(...models.map(model => model.fps), 1)}
          bars={models.map((model, index) => ({ label: model.model, value: model.fps, text: `${model.fps.toFixed(1)} FPS`, color: modelColors[index % modelColors.length] }))} />
      </div>
      <DataTable label="COCO 人体关键点模型对比" columns={['模型', ...COCO_AP.map(([, label]) => label), 'AR', '参数量', '中位耗时（p50）', `${data.device} FPS`]}
        rows={models.map(model => [model.model, ...COCO_AP.map(([key]) => pct(model[key])),
          pct(model.ar), `${model.params_m} M`, latencyLabel(model.p50_ms), model.fps.toFixed(1)])} />
      <AnalysisNote>
        {small && medium && <li>从 YOLOv8n-Pose 换用 YOLOv8m-Pose 后，AP50:95 从 {pct(small.ap)} 提高到 {pct(medium.ap)}，中等尺度人体的 AP 从 {pct(small.ap_m)} 提高到 {pct(medium.ap_m)}。</li>}
        {medium && large && <li>YOLOv8l-Pose 的 AP50:95 比 YOLOv8m-Pose 高 {((large.ap - medium.ap) * 100).toFixed(2)} 个百分点，参数量为 {large.params_m} M，帧率为 {large.fps.toFixed(1)} FPS。</li>}
        {small && large && <li>YOLOv8n-Pose 的推理速度最快。在更严格的 AP75 指标下，YOLOv8l-Pose 达到 {pct(large.ap75)}，YOLOv8n-Pose 为 {pct(small.ap75)}。高精度定位的差距比 AP50 更明显。</li>}
      </AnalysisNote>
    </div>
  </BlueprintCard>
}
