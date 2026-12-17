import { ChapterKnowledgeDeck } from './ChapterKnowledgeDeck'
import { useState } from 'react'
import { expImgUrl } from '../../lib/api'
import type { FaceMetrics } from '../../types/advancedExperiments'
import { BlueprintCard } from '../blueprint/BlueprintCard'
import { ColorMath } from '../blueprint/ColorMath'
import { HorizontalBarList, LineChartSVG, MetricTile } from '../experiments/VisualWidgets'
import { Ch6LiveLab } from '../live/Ch6LiveLab'
import type { BackendProps } from '../live/LiveStatusBanner'
import { AnalysisNote, ChapterTabs, DataTable, Figure, gain, ParadigmCard, pct, pp, PrincipleNote, type ChapterTab } from './ChapterKit'

// Qualitative levels from the classic comparison in Jain, Ross & Prabhakar (2004), IEEE TCSVT 14(1).
const BIOMETRICS: Array<[string, ...Array<'高' | '中' | '低'>]> = [
  ['人脸', '高', '低', '中', '高', '低', '高'],
  ['指纹', '中', '高', '高', '中', '高', '中'],
  ['虹膜', '高', '高', '高', '中', '高', '低'],
  ['声纹', '中', '低', '低', '中', '低', '高'],
  ['步态', '中', '低', '低', '高', '低', '高'],
]
const LEVEL_STYLE = { '高': 'bg-[#059669] text-white', '中': 'bg-[#D97706]/80 text-white', '低': 'bg-[#E11D48]/80 text-white' }

export function Chapter6View({ data, ...backend }: { data: FaceMetrics } & BackendProps) {
  const [tab, setTab] = useState<ChapterTab>('basic')
  const v = data.visuals
  const lfw = data.lfw
  const box = lfw?.results.box_crop
  const aligned = lfw?.results.aligned
  const perFoldPositives = lfw ? lfw.pairs / 20 : 300
  return <div className="space-y-6">
    <ChapterTabs tab={tab} onChange={setTab} items={[
      { id: 'basic', label: '01 / 基础原理', desc: '识别工作模式、生物特征对比与 LBP 局部纹理' },
      { id: 'lab', label: '02 / 上机实验（上机 6-3 · 6-4）', desc: '人脸框 + 5 关键点、特征嵌入与 5×5 距离矩阵' },
      { id: 'upgrade', label: '03 / 改进与对比（五点对齐 · LFW 6000 对）', desc: '直接裁框 vs 相似变换对齐的十折全量消融' },
      { id: 'live', label: '04 / 实时实验台', desc: '班级合照点名与名册管理' },
    ]} />

    {tab === 'basic' && <div className="space-y-6">
      <BlueprintCard figNo="原理 6.1" tag="身份识别" title="识别系统的四种工作模式与判决规则">
        <div className="space-y-5">
          <PrincipleNote title="特征、相似度与判决阈值">生物特征识别系统由“采集 → 特征提取 → 模板库 → 比对决策”组成。三要素是特征表示、相似度度量和决策阈值。注册把样本转成模板存库；验证回答“是不是他”，辨识回答“他是谁”，开集场景还要能回答“他不在库里”。</PrincipleNote>
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <ParadigmCard tone="ink" title="注册 Enrollment" subtitle="采集 → 对齐 → 特征 → 存模板" points={['每人 1 张或多张清晰样本', '模板为 L2 归一化特征向量', '质量控制决定后续上限']} footer="底库 G = {(ID, f)}" />
            <ParadigmCard tone="cobalt" title="1:1 验证 Verification" subtitle="声称身份 + 探针 → 接受 / 拒绝" points={['只与声称者模板比对一次', 's ≥ T 则接受', '指标：FAR、FRR、TAR@FAR']} footer="门禁、手机解锁" />
            <ParadigmCard tone="signal" title="1:N 辨识 Identification" subtitle="探针与全库比对 → 取最近邻" points={['闭集假设：探针一定在库内', '返回最相似的身份（Rank-1）', '库越大，误识概率越高']} footer="考勤、相册聚类" />
            <ParadigmCard tone="positive" title="开集拒识 Open-set" subtitle="最近邻 + 阈值 → 身份或 Unknown" points={['先找最相似者，再判 s ≥ T', '低于阈值输出“陌生人”', '同时控制误识与误拒']} footer="安防布控、访客管理" />
          </div>
          <ColorMath latex="\cos(\mathbf f_1,\mathbf f_2)=\frac{\mathbf f_1\cdot\mathbf f_2}{\lVert\mathbf f_1\rVert\,\lVert\mathbf f_2\rVert},\quad \mathrm{FAR}(T)=\frac{\#\{s_{\mathrm{imp}}\ge T\}}{N_{\mathrm{imp}}},\quad \mathrm{FRR}(T)=\frac{\#\{s_{\mathrm{gen}}<T\}}{N_{\mathrm{gen}}}"
            caption="余弦相似度与误接受率 / 误拒率：阈值 T 上移，FAR 下降而 FRR 上升"
            tokens={[
              { symbol: 's_gen', label: '同人对分数', meaning: '真实配对的相似度分布', color: 'positive' },
              { symbol: 's_imp', label: '异人对分数', meaning: '冒认配对的相似度分布', color: 'negative' },
              { symbol: 'TAR@FAR', label: '低误识工作点', meaning: '固定 FAR（如 0.1%）下的通过率', color: 'signal' },
            ]} />
        </div>
      </BlueprintCard>

      <BlueprintCard figNo="原理 6.2" tag="生物特征对比" title="五类生物特征六维性能对照 + 人脸局部纹理（LBP）机理">
        <div className="space-y-5">
          <div className="overflow-x-auto border border-[#161615]">
            <table className="w-full border-collapse text-center text-xs" aria-label="生物特征六维性能对比">
              <thead className="bg-[#ECE8DD]"><tr>{['特征', '普遍性', '唯一性', '持久性', '可采集性', '识别性能', '可接受性'].map(h => <th key={h} scope="col" className="border-b border-[#161615] px-2 py-2 font-mono-tech text-[11px]">{h}</th>)}</tr></thead>
              <tbody>{BIOMETRICS.map(([name, ...levels]) => <tr key={name} className="border-b border-[#161615]/15 bg-white last:border-0">
                <th scope="row" className="px-2 py-1.5 font-semibold">{name}</th>
                {levels.map((level, index) => <td key={index} className="px-2 py-1.5"><span className={`inline-block w-8 py-0.5 font-bold ${LEVEL_STYLE[level]}`}>{level}</span></td>)}
              </tr>)}</tbody>
            </table>
          </div>
          <p className="text-[11px] text-[#52514E]">定性等级引自 Jain、Ross、Prabhakar（2004）的经典对照。人脸普遍性、可采集性和可接受性高，但唯一性与识别性能偏低，因此需要更强的特征与对齐来弥补。</p>
          {v && <>
            <PrincipleNote title="LBP 局部二值模式">以每个像素为中心，与 8 邻域逐一比较：邻域 ≥ 中心记 1，否则记 0，按固定顺序拼成 8 位二进制码（0–255）。统计时常只保留 0/1 跳变不超过 2 次的 58 种“均匀模式”，其余合并为 1 个 bin；再把人脸分成 4×4 块分别做直方图并拼接，得到既有局部纹理、又保留空间布局的描述子。</PrincipleNote>
            <Figure chapter="ch6" file={v.lbp_demo.image} alt="LBP 三联原理图：灰度人脸、LBP 编码图、4×4 分块直方图" title={`LBP 纹理编码三联图（${v.lbp_demo.source}）`} />
            <AnalysisNote>
              <li>LBP 编码图中眼睛、鼻翼、嘴角和皱纹处的码值变化最剧烈，额头与脸颊平滑区域则集中在少数均匀模式上。</li>
              <li>眼部所在的第 2 行分块直方图峰更多、更分散，而第 4 行两侧（手部与衣领）分块中橙色的非均匀 bin 明显更高。</li>
              <li>LBP 只依赖局部明暗大小关系，对单调光照变化不敏感，但对姿态和尺度变化敏感，因此深度特征时代仍需先做人脸对齐。</li>
            </AnalysisNote>
          </>}
        </div>
      </BlueprintCard>
      <ChapterKnowledgeDeck chapter="ch6" />
    </div>}

    {tab === 'lab' && v && <div className="space-y-6">
      <BlueprintCard figNo="上机 6.1" tag="关联上机 6-4 · RetinaFace / YuNet" title="人脸检测框 + 5 个面部关键点（合照与密集人群实测）">
        <div className="space-y-5">
          <PrincipleNote title="上机 6-4 原理要点">RetinaFace 与 YuNet 都是单阶段多任务人脸检测器：在多尺度特征图的每个位置同时输出人脸 / 背景分类、边界框回归，以及右眼、左眼、鼻尖、右嘴角、左嘴角 5 个关键点坐标。关键点是后续对齐的依据：用相似变换把 5 点映射到 112×112 标准模板上。课程 RetinaFace（MobileNet0.25）在原合照上检出 {data.classroom?.detected_faces ?? 3} 张脸；公开页面使用同样输出 5 点的 OpenCV YuNet 在公开图像上复现。</PrincipleNote>
          <div className="grid grid-cols-1 gap-5 lg:grid-cols-12 lg:items-stretch">
            <Figure chapter="ch6" file={v.landmarks.group.image} alt="YuNet 合照人脸框与 5 关键点" className="lg:col-span-5" imgClass="max-h-[26rem] w-full object-contain"
              title={`1. PASCAL VOC 合照 · 检出 ${v.landmarks.group.faces} 张 · 平均置信度 ${v.landmarks.group.mean_score}`} />
            <Figure chapter="ch6" file={v.landmarks.dense.image} alt="YuNet 密集人群人脸框与 5 关键点" className="lg:col-span-7" imgClass="max-h-[26rem] w-full object-contain"
              title={`2. 密集人群 · 检出 ${v.landmarks.dense.faces} 张（阈值 ${v.landmarks.dense.threshold}）· CPU ${v.landmarks.dense.cpu_ms} ms`} />
          </div>
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            <MetricTile label="合照检出" value={`${v.landmarks.group.faces} / 3`} sub={`CPU ${v.landmarks.group.cpu_ms} ms`} accent="positive" />
            <MetricTile label="人群检出" value={v.landmarks.dense.faces} sub={`平均置信度 ${v.landmarks.dense.mean_score}`} accent="cobalt" />
            <MetricTile label="关键点" value="5 点 / 脸" sub={v.landmarks.order.join(' · ')} />
            <MetricTile label="对齐模板" value="112×112" sub="相似变换（旋转 + 缩放 + 平移）" accent="signal" />
          </div>
          <AnalysisNote>
            <li>合照中 3 张脸的置信度都在 0.9 以上，5 个关键点准确落在眼角、鼻尖和嘴角，即使中间人物做出夸张表情也未偏移。</li>
            <li>密集人群图在 0.6 阈值下检出 {v.landmarks.dense.faces} 张，对比第 5 章同图 Viola–Jones 最多 25 个框（含误检），YuNet 对墨镜、帽檐和侧脸更稳健；漏检集中在被手臂遮挡和背对镜头的人。</li>
            <li>关键点在小脸上偶有 1–2 像素偏移，这会直接传导到对齐后的特征质量。</li>
          </AnalysisNote>
        </div>
      </BlueprintCard>

      <BlueprintCard figNo="上机 6.2" tag="关联上机 6-3 · FaceNet 特征嵌入" title="多人合照比对：5×5 对称距离矩阵与开集陌生人拒识">
        <div className="space-y-5">
          <PrincipleNote title="上机 6-3 原理要点">FaceNet 用三元组损失训练：让锚点与同人正样本的距离比与异人负样本的距离至少小一个间隔 α，最终把人脸映射到单位超球面上，同人聚拢、异人分散。课程原版 FaceNet 输出 {data.classroom?.embedding_length ?? 512} 维特征；本页用 OpenCV SFace（{v.face_gallery.embedding_length} 维，ArcFace 类角度间隔损失）在 LFW 与 PASCAL VOC 公开图像上计算距离矩阵。L2 归一化后欧氏距离与余弦满足 d² = 2 − 2cos。</PrincipleNote>
          <Figure chapter="ch6" file={v.face_gallery.image} alt="5 张人脸 SFace 余弦相似度与欧氏距离矩阵" title="1. 五张对齐人脸与 5×5 余弦相似度 / 欧氏距离矩阵" />
          <Figure chapter="ch6" file={v.demo_pairs.image} alt="四组验证对及判决" title={`2. 验证对判决（阈值 T = ${v.demo_pairs.threshold}）`} />
          <div className="grid grid-cols-1 gap-5 md:grid-cols-2">
            <div className="border border-[#161615] bg-[#F6F4EE] p-3">
              <div className="mb-2 font-mono-tech text-[11px] font-bold">典型人像配对余弦相似度验证</div>
              <HorizontalBarList maxVal={1} unit="" items={data.samples.map(sample => ({
                label: sample.pair.map(name => name.replace('A', '宇航员').replace('B', 'Grace Hopper').replace('-adjusted', '（变换）')).join(' / '),
                value: Number(sample.score.toFixed(3)), sub: sample.truth === 'same' ? '同人' : '异人', highlight: sample.truth === 'same' }))} />
            </div>
            <AnalysisNote>
              <li>矩阵主对角线恒为 cos = 1、d = 0，且严格对称（cos(i, j) = cos(j, i)），因为相似度只取决于两向量夹角。</li>
              <li>Hopkins 两张不同年份、不同光照的照片 cos = <strong>{v.face_gallery.cosine[0][1].toFixed(3)}</strong>（d = {v.face_gallery.euclidean[0][1].toFixed(3)}），而所有跨身份配对 cos ≤ {Math.max(...[0, 1, 2, 3, 4].flatMap(i => [0, 1, 2, 3, 4].filter(j => j > i && !(i === 0 && j === 1)).map(j => v.face_gallery.cosine[i][j]))).toFixed(3)}。</li>
              <li>以 0.363 为阈值，同人对全部接受、异人对全部拒绝；开集场景下合照人物 3 与底库其余人的最高相似度不到 0.19，会被判为陌生人而不是被强行指认。</li>
            </AnalysisNote>
          </div>
        </div>
      </BlueprintCard>
    </div>}

    {tab === 'upgrade' && v && lfw && box && aligned && <div className="space-y-6">
      <BlueprintCard figNo="改进 6.1" tag="改进：5 关键点相似变换对齐" title={`直接裁框 vs 五点对齐：LFW View 2 全部 ${lfw.pairs} 对十折消融`}>
        <div className="space-y-5">
          <PrincipleNote title="低误接受率下的几何对齐">上机比对表明，转动和尺度变化会让同一人的特征相似度下降。五点对齐拟合四自由度相似变换，通过旋转、等比缩放和平移将双眼、鼻尖和嘴角映射到 SFace 的 112×112 标准模板。在训练折按 FAR 0.1% 设定门禁阈值后，测试折同人通过率由直接裁框的 {pct(box.tar)} 升至五点对齐的 {pct(aligned.tar)}，说明严格限制误接受时，对齐能显著减少同人误拒。</PrincipleNote>
          <AlignmentComparison {...v.align_ablation} />
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            <MetricTile label="十折准确率" value={`${pct(box.accuracy)} → ${pct(aligned.accuracy)}`} sub={pp(aligned.accuracy, box.accuracy)} accent="positive" />
            <MetricTile label="ROC-AUC" value={`${box.auc.toFixed(4)} → ${aligned.auc.toFixed(4)}`} sub="全部 6000 对" accent="cobalt" />
            <MetricTile label="TAR @ FAR 0.1%" value={`${pct(box.tar)} → ${pct(aligned.tar)}`} sub={pp(aligned.tar, box.tar)} accent="signal" />
            <MetricTile label="检出覆盖率" value={`${lfw.detected_images}/${lfw.images}`} sub={`${pct(lfw.detected_images / lfw.images, 0)} · 失败对 ${lfw.failed_pairs}`} />
          </div>
          <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
            <LineChartSVG title="十折逐折准确率（%）" xLabel="折号" yLabel="准确率 (%)" height={220} yMin={75} yMax={100}
              series={[
                { name: '直接裁框', color: '#7C7A74', dashed: true, values: box.folds.map(f => ({ x: f.fold, y: Number((100 * f.accuracy).toFixed(2)) })) },
                { name: '五点对齐', color: '#FF4D00', values: aligned.folds.map(f => ({ x: f.fold, y: Number((100 * f.accuracy).toFixed(2)) })) },
              ]} />
            <LineChartSVG title={`十折逐折 TAR @ 训练折 FAR 0.1%（每折 ${perFoldPositives} 个同人对）`} xLabel="折号" yLabel="TAR (%)" height={220} yMin={0} yMax={100}
              series={[
                { name: '直接裁框', color: '#7C7A74', dashed: true, values: box.folds.map(f => ({ x: f.fold, y: Number((100 * f.true_accepts_at_target / perFoldPositives).toFixed(1)) })) },
                { name: '五点对齐', color: '#1D4ED8', values: aligned.folds.map(f => ({ x: f.fold, y: Number((100 * f.true_accepts_at_target / perFoldPositives).toFixed(1)) })) },
              ]} />
          </div>
          <DataTable label="LFW 十折核验对照" columns={['SFace 输入', '十折准确率', '最差折 / 最好折', 'ROC-AUC', 'TAR', '实测 FAR', '误接受 / 负对']}
            rows={([['直接裁框', box], ['五点对齐', aligned]] as const).map(([name, row]) => [name, pct(row.accuracy),
              `${pct(Math.min(...row.folds.map(f => f.accuracy)))} / ${pct(Math.max(...row.folds.map(f => f.accuracy)))}`,
              row.auc.toFixed(4), pct(row.tar), pct(row.false_accepts / row.negative_count, 2), `${row.false_accepts} / ${row.negative_count}`])} highlight={1} />
          <AnalysisNote>
            <li>对齐使十折准确率提升 {gain(aligned.accuracy, box.accuracy)}，十折全部高于 98.8%，而直接裁框各折在 80.5%–87.7% 之间波动。差距在低误识工作点上最显著：FAR 0.1% 工作点的同人通过率从 <strong>{pct(box.tar)}</strong> 跃升到 <strong>{pct(aligned.tar)}</strong>。</li>
            <li>原因是 SFace 在对齐模板上训练，特征在超球面上的方向编码了“标准姿态下的身份”；未对齐输入引入的旋转、平移和尺度变化会让同人特征的夹角变大（上图{v.align_ablation.pairs[2]?.pair}，直接裁框 cos 仅 {v.align_ablation.pairs[2]?.cos_box_crop.toFixed(3)}，对齐后为 {v.align_ablation.pairs[2]?.cos_aligned.toFixed(3)}），同人分布整体左移并与异人分布重叠。</li>
            <li>FAR 0.1% 只允许 3000 个负对中误接受约 3 个，阈值被异人分布的最右尾决定，同人分布稍一左移，大量真实配对就落到阈值以下。</li>
            <li>检测阶段 {lfw.images} 张图全部检出，失败对为 0，保证两组对比只差在对齐一步。</li>
            <li>更稳定的对齐特征可用于跨照片归并同一身份。下一栏将这一步接入班级合照建库，再用同图互斥约束和相似度阈值完成点名与陌生人拒识。</li>
          </AnalysisNote>
        </div>
      </BlueprintCard>
    </div>}

    {tab === 'live' && <Ch6LiveLab {...backend} />}
    {(tab === 'lab' || tab === 'upgrade') && !v && <p className="text-sm">该实验的预计算图表暂未载入。</p>}
  </div>
}

function AlignmentComparison({ image, threshold, pairs }: NonNullable<FaceMetrics['visuals']>['align_ablation']) {
  const hasPairImages = pairs.length > 0 && pairs.every(pair => pair.box_images && pair.aligned_images)

  return <div className="space-y-2">
    <h4 className="font-mono-tech text-xs font-bold text-[#161615]">1. 视觉对照：同一人“直接裁框”与“五点对齐”后的余弦相似度（参考阈值 {threshold.toFixed(3)}）</h4>
    {hasPairImages ? <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
      {pairs.map(pair => {
        const rows = [
          { label: '直接裁框（未对齐）', score: pair.cos_box_crop, images: pair.box_images, text: 'text-[#52514E]', border: 'border-[#161615]/25', bar: 'bg-[#7C7A74]' },
          { label: '五点对齐后', score: pair.cos_aligned, images: pair.aligned_images, text: 'text-[#047857]', border: 'border-[#059669]/60', bar: 'bg-[#059669]' },
        ]

        return <div key={pair.pair} className="space-y-3 border border-[#161615] bg-white p-3">
          <div>
            <div className="flex items-start justify-between gap-2">
              <h5 className="text-xs font-bold text-[#161615]">{pair.pair}</h5>
              <span className="shrink-0 bg-[#059669]/10 px-1.5 py-0.5 font-mono-tech text-[11px] font-bold text-[#047857]">+{(pair.cos_aligned - pair.cos_box_crop).toFixed(3)}</span>
            </div>
            <p className="mt-0.5 text-[11px] text-[#52514E]">{pair.source}</p>
          </div>
          {rows.map(row => <div key={row.label} className="space-y-1">
            <div className={`flex flex-wrap justify-between gap-x-2 font-mono-tech text-[11px] font-semibold ${row.text}`}>
              <span>{row.label}</span>
              <span>cos = {row.score.toFixed(3)}</span>
            </div>
            <div className="grid grid-cols-2 gap-2">
              {row.images?.map((file, index) => <img key={file} src={expImgUrl('ch6', file)} alt={`${pair.pair}，${row.label}，样图 ${index + 1}`}
                loading="lazy" width={150} height={150} className={`aspect-square w-full border object-cover ${row.border}`} />)}
            </div>
          </div>)}
          <div className="space-y-0.5" aria-hidden="true">
            {rows.map(row => <div key={row.label} className="h-1 bg-[#ECE8DD]">
              <div className={`h-full ${row.bar}`} style={{ width: `${Math.min(1, Math.max(0, row.score)) * 100}%` }} />
            </div>)}
          </div>
        </div>
      })}
    </div> : <img src={expImgUrl('ch6', image)} alt="直接裁框与五点对齐前后对照及余弦相似度" loading="lazy" className="w-full" />}
  </div>
}
