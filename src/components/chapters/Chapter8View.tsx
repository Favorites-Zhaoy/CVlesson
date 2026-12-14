import { useState } from 'react'
import type { ActionMetrics, JointReplay, PoseComparisonReplay } from '../../types/advancedExperiments'
import { BlueprintCard } from '../blueprint/BlueprintCard'
import { ColorMath } from '../blueprint/ColorMath'
import { HorizontalBarList, LineChartSVG, MetricTile } from '../experiments/VisualWidgets'
import { Ch8LiveLab } from '../live/Ch8LiveLab'
import type { BackendProps } from '../live/LiveStatusBanner'
import { chipButton, ExperimentResource } from '../live/shared'
import { AnalysisNote, ChapterTabs, DataTable, Figure, ParadigmCard, PrincipleNote, type ChapterTab } from './ChapterKit'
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
  const { joints, openpose, yolov8_pose: yolo, alphapose } = data
  const reduction = 1 - joints.filtered_accel_rms_px_frame2 / joints.raw_accel_rms_px_frame2
  return <div className="space-y-6">
    <ChapterTabs tab={tab} onChange={setTab} items={[
      { id: 'basic', label: '01 / 基础原理（PPT 第 8 章 I–VI）', desc: '输入模态与任务区分、姿态估计三范式、2D vs 3D 卷积' },
      { id: 'lab', label: '02 / 上机实验（上机 7-1 · 7-2 · 7-3）', desc: 'AlphaPose / OpenPose / YOLOv8-Pose 同帧回放、I3D 行为识别' },
      { id: 'upgrade', label: '03 / 改进与对比（关节点卡尔曼 · 三范式效率）', desc: '原始 vs 滤波 X(t)/Y(t) 波形、抖动 RMS 与延迟对比' },
      { id: 'live', label: '04 / 实时实验台', desc: '真实视频上的骨架回放、角度波形与动作计数' },
    ]} />

    {tab === 'basic' && <div className="space-y-6">
      <BlueprintCard figNo="EXP. 8-A" tag="PPT I–V 输入与任务" title="行为识别的三种输入模态与三类任务">
        <div className="space-y-5">
          <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
            <ParadigmCard tone="cobalt" title="RGB 帧序列" subtitle="外观 + 场景上下文" points={['信息最完整，可识别手持物体与场景', '受光照、背景和衣着干扰', '代表：TSN、I3D、SlowFast']} />
            <ParadigmCard tone="signal" title="光流" subtitle="显式的像素级运动" points={['去除静态外观，只保留运动模式', '计算代价高，常作为双流网络的第二路', '代表：Two-Stream、I3D 光流分支']} />
            <ParadigmCard tone="positive" title="骨架关节点" subtitle="紧凑的人体几何结构" points={['每帧 17 / 25 个关节坐标，数据量极小', '对背景与衣着不敏感，依赖姿态估计质量', '代表：ST-GCN、关节角规则计数']} />
          </div>
          <DataTable label="动作理解任务区分" columns={['任务', '输入', '输出', '典型方法', '对应上机']} rows={[
            ['逐帧姿态估计', '单帧图像', '每人 K 个关节坐标 + 置信度', 'AlphaPose / OpenPose / YOLOv8-Pose', '上机 7-1 · 7-2'],
            ['片段级动作分类', '裁剪好的短视频片段', '整段的动作类别概率', 'I3D、TSN、SlowFast', '上机 7-3'],
            ['时序动作定位', '未裁剪长视频', '动作类别 + 起止时间', 'BMN、ActionFormer', '实时台屈伸计数（规则版）'],
          ]} />
          <PrincipleNote title="要点">单帧几何只描述“姿态”，跨帧变化才构成“动作”。片段分类假设输入已裁剪到动作附近；时序定位还要回答动作何时开始、何时结束，是更难的任务。</PrincipleNote>
        </div>
      </BlueprintCard>
      <BlueprintCard figNo="EXP. 8-B" tag="PPT VI 姿态估计 · IV 视频识别" title="姿态估计三范式 + 2D CNN vs 3D CNN（I3D）">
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
            tokens={[{ symbol: 'τ', label: '时间偏移', meaning: '卷积核覆盖相邻 N 帧', color: 'signal' }, { symbol: '1/N', label: '膨胀归一化', meaning: '保证“无聊视频”激活与 2D 相同', color: 'cobalt' }]} />
        </div>
      </BlueprintCard>
    </div>}

    {tab === 'lab' && v && <div className="space-y-6">
      <BlueprintCard figNo="LAB 07.1–2" tag="上机 7-1 · 7-2 · 姿态估计" title="AlphaPose vs OpenPose vs YOLOv8n-Pose：真实视频同帧对比">
        <div className="space-y-5">
          <PrincipleNote title="上机 7-1 / 7-2 原理要点">课程 pose.mp4 为 1280×720、50 FPS 的街头多人短片，前 150 帧每 3 帧取 1 帧共 50 帧。AlphaPose 先用 YOLOv5s 检人（课程封装每帧最多保留 5 个人体框），再用 FastPose ResNet50 回归每人 17 点热图；OpenPose 用 BODY_25 网络一次输出全图置信图和 PAF，再按肢体积分组装；YOLOv8n-Pose 在检测头上直接回归关键点。三者统一转换为 COCO-17 关节点绘制。</PrincipleNote>
          <Figure chapter="ch8" file={v.pose_3paradigms.image} alt="同一帧上三种姿态估计范式的骨架对比" title={`1. 静态对照：第 ${v.pose_3paradigms.video_frame} 帧（OpenPose 检出人数最多的采样帧）`} />
          <div className="space-y-2">
            <div className="font-mono-tech text-xs font-bold">2. 交互回放：三栏同步播放 50 个采样帧（底图为 pose.mp4 原始画面）</div>
            <PoseComparison />
          </div>
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            {alphapose && <MetricTile label="AlphaPose" value={`${alphapose.frames_with_detections} / ${alphapose.frame_count} 帧`} sub="每帧 5 人（检测框上限）· GPU" accent="cobalt" />}
            {openpose && <MetricTile label="OpenPose 多人帧" value={`${openpose.multiperson_frames} / ${openpose.frames}`} sub={`CPU p50 ${openpose.latency_ms.p50.toFixed(0)} ms`} accent="signal" />}
            {yolo && <MetricTile label="YOLOv8n-Pose" value={`${yolo.latency_ms.p50} ms`} sub={`CPU p50 · 平均 ${yolo.mean_people} 人 / 帧`} accent="positive" />}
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

      <BlueprintCard figNo="LAB 07.3" tag="上机 7-3 · Inception-I3D" title="视频行为识别：抽帧关键帧条带 + Kinetics-400 Top-5 概率">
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
      <BlueprintCard figNo="UPG. 8-A" tag="改进：逐关节卡尔曼去抖（上机 7-6）" title="原始 vs 卡尔曼平滑：关节点 X(t) / Y(t) 时序波形与抖动 RMS">
        <div className="space-y-5">
          <PrincipleNote title="改进原理">姿态估计逐帧独立输出，关键点在相邻帧间会出现 1–数十像素的随机跳动。对每个 COCO-17 关节建立独立的恒速卡尔曼滤波器（状态 [x, y, vₓ, v_y]，观测噪声方差 100），置信度 ≥ {joints.confidence_threshold} 的观测才参与更新，缺测时只做预测。用二阶差分 ‖p(t+1) − 2p(t) + p(t−1)‖ 的均方根衡量抖动（px/帧²）。</PrincipleNote>
          <ExperimentResource<JointReplay> chapter="ch8" filename="joints.json">{replay => <JointWaveforms replay={replay} />}</ExperimentResource>
          <div className="grid grid-cols-3 gap-3">
            <MetricTile label="原始二阶抖动 RMS" value={`${joints.raw_accel_rms_px_frame2.toFixed(2)} px/帧²`} sub={`${joints.frame_count} 帧 · 课程 OpenPose 关键点`} accent="signal" />
            <MetricTile label="卡尔曼滤波后" value={`${joints.filtered_accel_rms_px_frame2.toFixed(2)} px/帧²`} sub={`抖动降低 ${(100 * reduction).toFixed(1)}%`} accent="positive" />
            <MetricTile label="参与统计的三元组" value={joints.matched_joint_triplets.toLocaleString()} sub="连续 3 帧均有原始观测" accent="cobalt" />
          </div>
          <AnalysisNote>
            <li>波形中橙色虚线的原始观测呈锯齿状跳动，蓝色卡尔曼曲线沿运动趋势平滑穿过；左踝、左腕等末端关节离躯干最远、遮挡最多，原始抖动最明显，滤波效果也最直观。</li>
            <li>在 {joints.matched_joint_triplets.toLocaleString()} 组连续三帧上，二阶抖动 RMS 从 {joints.raw_accel_rms_px_frame2.toFixed(2)} 降到 {joints.filtered_accel_rms_px_frame2.toFixed(2)} px/帧²，降低 {(100 * reduction).toFixed(1)}%。</li>
            <li>代价是滞后：观测噪声方差设得越大，曲线越平滑，但快速动作的峰值会被削平并延迟数帧。二阶差分只衡量平滑程度，定位精度和延迟需要逐帧标注才能评估。</li>
          </AnalysisNote>
        </div>
      </BlueprintCard>

      <BlueprintCard figNo="UPG. 8-B" tag="前沿对比：姿态估计三范式效率" title="延迟、多人覆盖与检出人数对照（pose.mp4 同一组 50 帧）">
        <ExperimentResource<PoseComparisonReplay> chapter="ch8" filename="pose-comparison.json">{replay => {
          const mean = (key: 'alpha' | 'openpose') => (replay.frames.reduce((sum, f) => sum + f[key].length, 0) / replay.frames.length).toFixed(2)
          return <div className="space-y-5">
            <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
              <div className="border border-[#161615] bg-[#F6F4EE] p-3">
                <div className="mb-2 font-mono-tech text-[11px] font-bold">单帧 p50 延迟（CPU，越低越好）</div>
                <HorizontalBarList unit=" ms" maxVal={360} items={[
                  ...(openpose ? [{ label: 'OpenPose BODY_25（自底向上）', value: Number(openpose.latency_ms.p50.toFixed(1)), color: '#FF4D00' }] : []),
                  ...(yolo ? [{ label: 'YOLOv8n-Pose（单阶段）', value: yolo.latency_ms.p50, color: '#059669' }] : []),
                ]} />
                <p className="mt-2 text-[11px] text-[#52514E]">AlphaPose 在 RTX 4090 上运行，未记录逐帧延迟，不与 CPU 结果混比。</p>
              </div>
              <div className="border border-[#161615] bg-[#F6F4EE] p-3">
                <div className="mb-2 font-mono-tech text-[11px] font-bold">平均每帧检出人数</div>
                <HorizontalBarList unit=" 人" maxVal={15} items={[
                  { label: 'AlphaPose（上限 5）', value: Number(mean('alpha')), color: '#1D4ED8' },
                  { label: 'OpenPose', value: Number(mean('openpose')), color: '#FF4D00' },
                  ...(yolo ? [{ label: 'YOLOv8n-Pose', value: yolo.mean_people, color: '#059669' }] : []),
                ]} />
              </div>
            </div>
            <DataTable label="姿态估计三范式效率对照" columns={['方法', '范式', '设备', 'p50', 'p95', '有检出帧', '多人帧', '平均人数']} rows={[
              ...(alphapose ? [['AlphaPose', '自顶向下', alphapose.device, '—', '—', `${alphapose.frames_with_detections}/${alphapose.frame_count}`, `${alphapose.frame_count}/${alphapose.frame_count}`, mean('alpha')]] : []),
              ...(openpose ? [['OpenPose BODY_25', '自底向上 PAF', openpose.device, `${openpose.latency_ms.p50.toFixed(1)} ms`, `${openpose.latency_ms.p95.toFixed(1)} ms`, `${openpose.frames_with_detections}/${openpose.frames}`, `${openpose.multiperson_frames}/${openpose.frames}`, mean('openpose')]] : []),
              ...(yolo ? [['YOLOv8n-Pose', '单阶段', yolo.device, `${yolo.latency_ms.p50} ms`, `${yolo.latency_ms.p95} ms`, `${yolo.frames_with_detections}/${yolo.frames}`, `${yolo.multiperson_frames}/${yolo.frames}`, yolo.mean_people.toFixed(2)]] : []),
            ]} />
            <AnalysisNote>
              <li>同为 CPU 推理，YOLOv8n-Pose 单帧 p50 约 {yolo?.latency_ms.p50} ms，比 OpenPose BODY_25 的 {openpose?.latency_ms.p50.toFixed(0)} ms 快约 {yolo && openpose ? (openpose.latency_ms.p50 / yolo.latency_ms.p50).toFixed(1) : '—'} 倍。</li>
              <li>OpenPose 平均每帧组装出 {mean('openpose')} 人，覆盖远处小人体最多，但其中不少只有局部骨架。</li>
              <li>AlphaPose 受课程封装的 5 框上限约束，人数固定为 5，单人质量最高。</li>
              <li>实时多人应用通常选单阶段模型，需要精细单人姿态（如动作计数、康复评估）时选自顶向下，拥挤场景的全体姿态统计则更适合自底向上。</li>
            </AnalysisNote>
          </div>
        }}</ExperimentResource>
      </BlueprintCard>
    </div>}

    {tab === 'live' && <Ch8LiveLab {...backend} />}
    {tab === 'lab' && !v && <p className="text-sm">缺少可视化资产，请先运行 python experiments/ch5_8/build_visual_assets.py。</p>}
  </div>
}
