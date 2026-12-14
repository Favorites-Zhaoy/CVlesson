import { useState } from 'react'
import { Link } from 'react-router-dom'
import { ADVANCED_CHAPTERS } from '../../data/advancedChapters'
import { expImgUrl, type AdvancedChapter, type BackendHealth } from '../../lib/api'
import type { ActionMetrics, CocoScores, DetectionMetrics, FaceMetrics, JointReplay, PoseComparisonReplay, TrackingMetrics, TrackingReplay } from '../../types/advancedExperiments'
import { BlueprintCard } from '../blueprint/BlueprintCard'
import { HorizontalBarList, LineChartSVG, MetricTile } from '../experiments/VisualWidgets'
import { DetectionLab, FaceLab, labButton } from './AdvancedImageLabs'
import { ActionLab, ExperimentResource, PoseComparison, SequenceUpload, TrackingLab } from './SequenceLabs'

const tabs = ['基础原理', '上机实验', '改进与对比', '实时实验台'] as const
type BackendProps = { backend: BackendHealth; onRecheckBackend: () => void }

function ScoreTable({ label, columns, rows }: { label: string; columns: string[]; rows: Array<Array<string | number>> }) {
  return <div className="overflow-x-auto">
    <table aria-label={label} className="w-full border-collapse text-left text-xs tabular-nums">
      <thead className="bg-[#ECE8DD]"><tr>{columns.map(column => <th key={column} scope="col" className="whitespace-nowrap p-2">{column}</th>)}</tr></thead>
      <tbody>{rows.map(([name, ...metrics]) => <tr key={name} className="border-b border-[#161615]/20">
        <th scope="row" className="whitespace-nowrap p-2">{name}</th>
        {metrics.map((metric, index) => <td key={index} className="whitespace-nowrap p-2">{metric}</td>)}
      </tr>)}</tbody>
    </table>
  </div>
}

const percent = (value: number) => `${(100 * value).toFixed(2)}%`
const cocoColumns = ['方法', 'AP50:95', 'AP50', 'AP small', 'AR small', 'p50', 'p95']
const cocoCells = (row: CocoScores) => [percent(row.ap), percent(row.ap50), percent(row.ap_small), percent(row.ar_small), `${row.p50_ms} ms`, `${row.p95_ms} ms`]

function DetectionCourseExamples({ classroom }: { classroom: NonNullable<DetectionMetrics['classroom']> }) {
  const { yolov1, yolov3, classical } = classroom
  return <div className="space-y-4 border-t border-[#161615]/20 pt-4">
    <div className="grid gap-4 md:grid-cols-2">
      {yolov1 && <figure className="space-y-2">
        <div className="flex aspect-[4/3] items-center justify-center bg-[#F6F4EE]"><img src={expImgUrl('ch5', yolov1.image)} alt="YOLOv1 课程生成几何图形及参考框" loading="lazy" className="size-full object-contain" /></div>
        <figcaption className="text-sm"><strong>上机 5-4 · YOLOv1</strong><p>课程几何样例输出 {yolov1.output_shape.slice(1).join(' × ')} 张量。初始化前向损失 {yolov1.initialized_loss.toFixed(2)}。图中叠加生成标签的参考框。</p></figcaption>
      </figure>}
      {yolov3 && <figure className="space-y-2">
        <div className="flex aspect-[4/3] items-center justify-center bg-[#F6F4EE]"><img src={expImgUrl('ch5', yolov3.image)} alt="Darknet YOLOv3 三尺度推理结果" loading="lazy" className="size-full object-contain" /></div>
        <figcaption className="text-sm"><strong>上机 5-3 · Darknet YOLOv3</strong><p>{yolov3.scales.map(size => `${size}×${size}`).join('、')} 三个输出尺度。这个样例经置信度过滤和 NMS 后保留 {yolov3.detections.length} 个框。</p></figcaption>
      </figure>}
    </div>
    {classical && <div className="space-y-2 text-sm">
      <h3 className="font-bold">上机 6-1 / 6-2 · 车辆滑窗与 Viola–Jones</h3>
      <p>HOG + 线性 SVM 用 {classical.hog.training_patches} 个图块训练，在按来源留出的 {classical.hog.held_out_patches} 个图块上得到 {percent(classical.hog.balanced_accuracy)} 平衡准确率。整图样例的 {classical.hog.slide_windows} 个滑窗经热力图合并产生 {classical.hog.merged_regions} 处候选区域。</p>
      <p>OpenCV Haar 级联在 Grace Hopper 单人样例上扫过 {classical.viola_jones.parameters.length} 组尺度及邻居阈值。</p>
    </div>}
  </div>
}

function DetectionEvidence({ data, compare }: { data: DetectionMetrics; compare: boolean }) {
  if (compare && data.coco) {
    const result = data.coco
    return <div className="space-y-4">
      <h3 className="text-sm font-bold">{result.dataset} · {result.image_count} 张</h3>
      <ScoreTable label="COCO 全量评测" columns={cocoColumns} rows={[
        ['YOLOv8n 全图', ...cocoCells(result.results.full)], ['YOLOv8n 切片', ...cocoCells(result.results.tiles)],
      ]} />
      <p className="text-sm text-[#52514E]">同一权重、同一批图像。IoU 0.50 时，切片新增匹配 {result.small_recovered} 个小目标，同时少匹配 {result.small_lost} 个全图已命中的小目标。延迟含推理和后处理。</p>
      {data.twostage && <>
        <h3 className="text-sm font-bold">检测器对照 · 固定抽样 {data.twostage.image_count} 张</h3>
        <ScoreTable label="COCO 固定子集对照" columns={[...cocoColumns, '掩码 AP']} rows={data.twostage.results.map(row => [
          row.model, ...cocoCells(row), row.mask_ap === undefined ? '—' : percent(row.mask_ap),
        ])} />
        <p className="text-xs text-[#52514E]">各模型沿用自身输入预处理。掩码 AP 按实例分割协议单独计算。</p>
      </>}
    </div>
  }
  return <div className="space-y-3">
    <div className="overflow-x-auto">
      <table className="w-full table-auto border-collapse text-left text-xs tabular-nums">
        <thead className="bg-[#ECE8DD]"><tr>{['方法', '真阳性', '误检', '漏检', '输入数', 'p50', 'p95'].map(text => <th scope="col" className="whitespace-nowrap p-2" key={text}>{text}</th>)}</tr></thead>
        <tbody>{(['full', 'tiles'] as const).map(key => {
          const result = data.results[key]
          return <tr key={key} className="border-b border-[#161615]/20">
            {[key === 'full' ? '全图' : '切片', result.tp, result.fp, result.fn, result.tiles, `${result.p50_ms} ms`, `${result.p95_ms} ms`].map((text, index) => <td key={index} className="whitespace-nowrap p-2">{text}</td>)}
          </tr>
        })}</tbody>
      </table>
    </div>
    <p className="text-sm text-[#52514E]">单张合成尺度样例，含 {data.truth.length} 个同类参考目标。相同 YOLOv8n 权重和阈值，4090 预热后各 5 次计时。切片比全图多匹配 {data.results.tiles.tp - data.results.full.tp} 个参考框，同时增加推理耗时。</p>
    {!compare && data.classroom && <DetectionCourseExamples classroom={data.classroom} />}
  </div>
}

function RecognitionEvidence({ data, compare }: { data: FaceMetrics; compare: boolean }) {
  if (compare && data.lfw) {
    const lfw = data.lfw
    return <div className="space-y-3">
      <h3 className="text-sm font-bold">LFW View 2 · {lfw.pairs} 对</h3>
      <ScoreTable label="LFW 十折核验" columns={['SFace 输入', '十折准确率', 'ROC-AUC', 'TAR', '实测 FAR', '误接受 / 负对']}
        rows={([['直接裁框', lfw.results.box_crop], ['五点对齐', lfw.results.aligned]] as const).map(([name, row]) => [
          name, percent(row.accuracy), row.auc.toFixed(4), percent(row.tar), percent(row.far), `${row.false_accepts} / ${row.negative_count}`,
        ])} />
      <p className="text-sm text-[#52514E]">每折用其余九折校准阈值，低 FAR 工作点以训练折 0.1% 为目标。{lfw.images} 张图中有 {lfw.images - lfw.detected_images} 张检出失败，涉及 {lfw.failed_pairs} 对，计为拒绝。</p>
    </div>
  }
  return <div className="space-y-3">
    <HorizontalBarList maxVal={1} unit="" items={data.samples.map(sample => ({ label: sample.pair.join(' / '), value: Number(sample.score.toFixed(3)), sub: sample.truth === 'same' ? '同人变换' : '异人', highlight: sample.truth === 'same' }))} />
    <p className="text-sm text-[#52514E]">{data.model} 用五点对齐后计算余弦相似度。两组同人变换分数高于两组异人配对。样例用于演示阈值行为。</p>
    {data.classroom && <p className="text-sm">课程 RetinaFace 在合照中检出 {data.classroom.detected_faces} 张脸。原版 FaceNet 对 {data.classroom.embedded_faces} 张对齐人脸生成 {data.classroom.embedding_length} 维描述子。</p>}
  </div>
}

function TrackingEvidence({ data, compare }: { data: TrackingMetrics; compare: boolean }) {
  if (compare) return <div className="space-y-3">
    {data.mot && <>
      <h3 className="text-sm font-bold">{data.mot.dataset} · 训练集 {data.mot.frames} 帧</h3>
      <ScoreTable label="MOT17 单序列评测" columns={['跟踪器', 'HOTA', 'IDF1', 'MOTA', 'IDSW']}
        rows={([['Deep SORT', data.mot.results.deep_sort], ['ByteTrack', data.mot.results.byte_track]] as const).map(([name, row]) => [
          name, percent(row.hota), percent(row.idf1), percent(row.mota), row.idsw,
        ])} />
      <p className="text-sm text-[#52514E]">TrackEval 按公开行人标注计算。两种跟踪器使用同一批 YOLOv8n 检测框。这里报告 MOT17 训练集一个序列的结果。</p>
    </>}
    <div className="grid gap-3 sm:grid-cols-3">
      <MetricTile label="Deep SORT 轨迹 ID" value={data.tracking.unique_ids.deep_sort} />
      <MetricTile label="ByteTrack 轨迹 ID" value={data.tracking.unique_ids.byte_track} accent="signal" />
      <MetricTile label="共享检测帧数" value={data.tracking.frame_count} sub={`${data.tracking.fps} FPS 采样`} />
    </div>
    <p className="text-sm text-[#52514E]">课程 vtest 样例的独立轨迹 ID 数用于描述输出规模。</p>
  </div>
  const { kalman, flow } = data
  const values = (points: typeof kalman.observed) => points.flatMap((p, x) => p && x % 5 === 0 ? [{ x, y: p[0] }] : [])
  return <div className="space-y-5">
    <div className="grid gap-3 sm:grid-cols-3">
      <MetricTile label="观测 RMSE" value={`${kalman.observation_rmse.toFixed(2)} px`} />
      <MetricTile label="滤波 RMSE" value={`${kalman.filter_rmse.toFixed(2)} px`} accent="positive" />
      <MetricTile label="遮挡区间预测 RMSE" value={`${kalman.gap_rmse.toFixed(2)} px`} sub={`${kalman.gap_frames.length} 帧缺失`} />
    </div>
    <LineChartSVG title="恒速运动的真值与滤波轨迹" xLabel="帧号" yLabel="横坐标 (px)" series={[
      { name: '真值', color: '#7C7A74', dashed: true, values: values(kalman.truth) },
      { name: '卡尔曼估计', color: '#1D4ED8', values: values(kalman.filtered) },
    ]} />
    <div className="grid gap-3 sm:grid-cols-3">
      {flow.images.map((name, index) => <figure key={name}><img src={expImgUrl('ch7', name)} loading="lazy" alt={`Farneback 光流 ${name.slice(5, -4)} 帧`} className="w-full border border-[#161615]/25" /><figcaption className="mt-1 text-xs text-[#52514E]">第 {(index + 1) * 25} 帧</figcaption></figure>)}
    </div>
    <p className="text-sm text-[#52514E]">恒速仿真中，卡尔曼滤波将观测区间 RMSE 从 {kalman.observation_rmse.toFixed(2)} px 降至 {kalman.filter_rmse.toFixed(2)} px。课程 vtest 短片另计算了 {flow.frame_pairs} 个相邻帧对的光流，色相对应运动方向，亮度对应位移幅度。</p>
    {data.classroom && <p className="text-sm">原课堂权重 YOLOv5s + Deep SORT 在 vtest 前 {data.classroom.frames} 帧（{data.classroom.fps} FPS）输出 {data.classroom.unique_ids} 个独立轨迹 ID。</p>}
  </div>
}

function ActionEvidence({ data, compare }: { data: ActionMetrics; compare: boolean }) {
  if (compare) return <div className="space-y-3">
    <div className="grid gap-3 sm:grid-cols-3">
      <MetricTile label="原始二阶位移 RMS" value={data.joints.raw_accel_rms_px_frame2.toFixed(2)} sub="px/帧²" />
      <MetricTile label="滤波二阶位移 RMS" value={data.joints.filtered_accel_rms_px_frame2.toFixed(2)} sub="px/帧²" accent="signal" />
      <MetricTile label="配对点位三元组" value={data.joints.matched_joint_triplets} sub={`${data.joints.frame_count} 帧`} />
    </div>
    <p className="text-sm text-[#52514E]">在原始轨迹和滤波轨迹都可比较的连续三帧上计算。降低二阶位移 RMS 可观察平滑效果，定位误差与动作延迟需要独立标注。</p>
  </div>
  return <div className="space-y-4">
    <div className="grid gap-4 md:grid-cols-2">
      {data.i3d.cases.map(sample => <div key={sample.sample} className="border border-[#161615]/25 bg-[#F6F4EE] p-4">
        <h3 className="mb-3 text-sm font-bold">{sample.sample} · {sample.frames} 帧</h3>
        <HorizontalBarList maxVal={100} items={sample.top5.map((row, index) => ({ label: row.label, value: Number((row.probability * 100).toFixed(2)), highlight: index === 0 }))} />
      </div>)}
    </div>
    <p className="text-sm text-[#52514E]">I3D RGB 读取两段课程短片的前 96 帧。射箭片段首选 archery，篮球片段首选 shooting basketball。显示值是在 Kinetics-400 类别上的输出。</p>
    {data.alphapose && <p className="text-sm text-[#52514E]">AlphaPose 在 {data.alphapose.frame_count} 个采样帧中有 {data.alphapose.frames_with_detections} 帧输出骨架。</p>}
    {data.openpose && <>
      <p className="text-sm text-[#52514E]">OpenPose 在 {data.openpose.frames} 帧中有 {data.openpose.frames_with_detections} 帧组装出人体，其中 {data.openpose.multiperson_frames} 帧输出多人骨架。CPU 单帧处理 p50 {data.openpose.latency_ms.p50.toFixed(1)} ms。</p>
      <ExperimentResource<PoseComparisonReplay> chapter="ch8" filename="pose-comparison.json">{replay => <PoseComparison replay={replay} />}</ExperimentResource>
    </>}
  </div>
}

function Evidence({ chapter, compare }: { chapter: AdvancedChapter; compare: boolean }) {
  switch (chapter) {
    case 'ch5': return <ExperimentResource<DetectionMetrics> chapter={chapter}>{data => <DetectionEvidence data={data} compare={compare} />}</ExperimentResource>
    case 'ch6': return <ExperimentResource<FaceMetrics> chapter={chapter}>{data => <RecognitionEvidence data={data} compare={compare} />}</ExperimentResource>
    case 'ch7': return <ExperimentResource<TrackingMetrics> chapter={chapter}>{data => <TrackingEvidence data={data} compare={compare} />}</ExperimentResource>
    case 'ch8': return <ExperimentResource<ActionMetrics> chapter={chapter}>{data => <ActionEvidence data={data} compare={compare} />}</ExperimentResource>
  }
}

export function AdvancedLabPanel({ chapter, backend, onRecheckBackend }: { chapter: AdvancedChapter } & BackendProps) {
  const meta = ADVANCED_CHAPTERS[chapter]
  return <BlueprintCard figNo={meta.no} tag="实时实验台" title={meta.lab} headerRight={<button type="button" className={labButton} onClick={onRecheckBackend}>检测本机后端</button>}>
    {chapter === 'ch5' && <ExperimentResource<DetectionMetrics> chapter={chapter}>{data => <DetectionLab data={data} backend={backend} />}</ExperimentResource>}
    {chapter === 'ch6' && <ExperimentResource<FaceMetrics> chapter={chapter}>{data => <FaceLab data={data} backend={backend} />}</ExperimentResource>}
    {chapter === 'ch7' && <ExperimentResource<TrackingReplay> chapter={chapter} filename="tracks.json">{replay =>
      <SequenceUpload baseline={replay} endpoint="/api/ch7/track_frames" ready={!!backend.capabilities?.ch7_track}>
        {(result, background) => <TrackingLab replay={result} background={background} />}
      </SequenceUpload>}</ExperimentResource>}
    {chapter === 'ch8' && <ExperimentResource<JointReplay> chapter={chapter} filename="joints.json">{replay =>
      <SequenceUpload baseline={replay} endpoint="/api/ch8/pose_frames" ready={!!backend.capabilities?.ch8_pose}>
        {(result, background) => <ActionLab replay={result} background={background} />}
      </SequenceUpload>}</ExperimentResource>}
  </BlueprintCard>
}

export function AdvancedChapterView({ chapter, ...backend }: { chapter: AdvancedChapter } & BackendProps) {
  const [tab, setTab] = useState<(typeof tabs)[number]>('上机实验')
  const meta = ADVANCED_CHAPTERS[chapter]
  return <div className="space-y-5">
    <div className="flex flex-wrap gap-2" aria-label="章节栏目">
      {tabs.map(value => <button key={value} type="button" className={labButton} aria-pressed={tab === value} onClick={() => setTab(value)}>{value}</button>)}
    </div>
    {tab === '基础原理' && <div className="grid gap-4 md:grid-cols-2">{meta.sections.map(([title, description]) => <section key={title} className="bp-card space-y-2 bg-white p-5"><h2 className="text-base font-bold">{title}</h2><p className="text-sm leading-relaxed text-[#52514E]">{description}</p></section>)}</div>}
    {tab === '上机实验' && <>
      <section className="bp-card bg-white p-5"><h2 className="mb-3 text-base font-bold">上机任务</h2><ul className="space-y-3">{meta.tasks.map(([code, title, description]) => <li key={code} className="border-b border-[#161615]/15 pb-2 text-sm"><span className="mr-2 font-mono-tech text-xs text-[#1D4ED8]">{code}</span><strong>{title}</strong><p className="mt-1 text-[#52514E]">{description}</p></li>)}</ul></section>
      <BlueprintCard figNo={meta.no} tag="首批运行" title="上机样例与复现实验"><Evidence chapter={chapter} compare={false} /></BlueprintCard>
    </>}
    {tab === '改进与对比' && <BlueprintCard figNo={meta.no} tag="实测对比" title={meta.lab}><Evidence chapter={chapter} compare /></BlueprintCard>}
    {tab === '实时实验台' && <AdvancedLabPanel chapter={chapter} {...backend} />}
  </div>
}

export function AdvancedBenchmark({ chapter }: { chapter: AdvancedChapter }) {
  const meta = ADVANCED_CHAPTERS[chapter]
  return <BlueprintCard figNo={meta.no} tag="实验数据" title={`${meta.title} · ${meta.lab}`} headerRight={<Link className="text-sm font-semibold text-[#1D4ED8] hover:underline" to={`/chapter/${chapter}`}>查看章节</Link>}>
    <Evidence chapter={chapter} compare />
  </BlueprintCard>
}
