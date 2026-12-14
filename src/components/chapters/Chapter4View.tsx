import { useState } from 'react'
import { BlueprintCard } from '../blueprint/BlueprintCard'
import { ColorMath } from '../blueprint/ColorMath'
import { SplitComparator } from '../blueprint/SplitComparator'
import { LineChartSVG, MetricTile } from '../experiments/VisualWidgets'
import { expImgUrl } from '../../lib/api'
import { Ch4LiveLab } from '../live/Ch4LiveLab'
import type { BackendProps } from '../live/LiveStatusBanner'

/* eslint-disable @typescript-eslint/no-explicit-any */
export interface Ch4Metrics {
  exp_4a: any
  exp_4b: any
  exp_4c: any
  exp_4d: any
  exp_4e: any
  exp_4fgh: any
}

type SectionTab = 'basic' | 'lab' | 'upgrade' | 'live'

function PrincipleNote({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div className="bg-[#ECE8DD]/65 border border-[#161615]/30 px-4 py-2.5 text-xs text-[#52514E] leading-relaxed">
      <strong className="text-[#161615]">{title}：</strong>
      {children}
    </div>
  )
}

function AnalysisNote({ title = '实验结果分析', children }: { title?: string; children: React.ReactNode }) {
  return (
    <div className="bg-[#F6F4EE] border-l-4 border-l-[#1D4ED8] border-y border-r border-[#161615]/40 px-4 py-3 text-xs text-[#161615] leading-relaxed">
      <span className="font-mono-tech text-[11px] font-bold text-[#1D4ED8] mr-2">[{title}]</span>
      <span className="text-[#52514E]">{children}</span>
    </div>
  )
}

export function Chapter4View({ data, backend, onRecheckBackend }: { data: Ch4Metrics } & BackendProps) {
  const [tab, setTab] = useState<SectionTab>('lab')
  const [slicIterIdx, setSlicIterIdx] = useState(4)
  const [slicGridIdx, setSlicGridIdx] = useState(3)
  const [cannyStep, setCannyStep] = useState<string>('hysteresis')
  const [cannySweepIdx, setCannySweepIdx] = useState(1)
  const [deconvIdx, setDeconvIdx] = useState(0)
  const [vocIdx, setVocIdx] = useState(0)
  const [compareModel, setCompareModel] = useState<'fcn32' | 'fcn16' | 'fcn8' | 'deeplab'>('fcn8')
  const [samIdx, setSamIdx] = useState(0)
  const [samMode, setSamMode] = useState<'point_vis' | 'box_vis'>('point_vis')

  const { exp_4a: m4a, exp_4b: m4b, exp_4c: m4c, exp_4d: m4d, exp_4e: m4e, exp_4fgh: m4f } = data
  const activeSlicGrid = m4c.param_grid[slicGridIdx] ?? m4c.param_grid[0]
  const activeSlicIter = m4c.iterations[slicIterIdx] ?? m4c.iterations[0]
  const activeCannySweep = m4d.param_sweep[cannySweepIdx] ?? m4d.param_sweep[0]
  const activeDeconv = m4e.cases[deconvIdx] ?? m4e.cases[0]
  const activeVoc = m4f.gallery[vocIdx] ?? m4f.gallery[0]
  const activeSam = m4f.sam.cases[samIdx] ?? m4f.sam.cases[0]

  const CANNY_STEPS = [
    { id: 'gray', label: '1. 灰度输入', desc: '将输入彩色图转为单通道灰度强度矩阵。' },
    { id: 'smooth', label: '2. 高斯平滑', desc: '使用高斯核滤除高频随机噪声，防止求导产生大量伪边缘。' },
    { id: 'mag', label: '3. 梯度幅值', desc: '计算水平与垂直梯度并合成幅值 |G|=√(Gx²+Gy²)，此时边缘较粗。' },
    { id: 'nms', label: '4. 非极大值抑制', desc: '沿量化梯度方向比较相邻像素，仅保留局部极大值，将粗边缘细化为单像素宽度。' },
    { id: 'double_thresh', label: '5. 双阈值标记', desc: '按高低阈值区分强边缘（橙色）、候选弱边缘（蓝色）与非边缘。' },
    { id: 'hysteresis', label: '6. 滞后连接输出', desc: '从强边缘出发沿 8 邻域追踪并保留相连弱边缘，剔除孤立噪声点。' },
  ]
  const activeCannyMeta = CANNY_STEPS.find((s) => s.id === cannyStep) ?? CANNY_STEPS[5]

  return (
    <div className="space-y-6">
      {/* 三段式 Tabs */}
      <div className="flex flex-wrap gap-2 border-b-[1.5px] border-[#161615] pb-3">
        {[
          { id: 'basic' as SectionTab, label: '01 / 基础原理（PPT 4.1–4.4 补充对照）', desc: 'K-Means 坐标特征、光照不均局部阈值、标记分水岭' },
          { id: 'lab' as SectionTab, label: '02 / 上机实验（上机 4 全套 6 练习）', desc: 'Mean Shift、SLIC、Canny 从零、反卷积、FCN 32/16/8' },
          { id: 'upgrade' as SectionTab, label: '03 / 改进与对比（DeepLabv3 & MobileSAM）', desc: 'ASPP 架构同集对比、误差边界图与提示式通用分割' },
          { id: 'live' as SectionTab, label: '04 / 实时实验台', desc: '离线分割引擎 + DeepLabv3' },
        ].map((item) => (
          <button
            key={item.id}
            type="button"
            onClick={() => setTab(item.id)}
            className={`px-4 py-2 text-left border-[1.5px] transition-all cursor-pointer ${
              tab === item.id
                ? 'bg-[#161615] text-[#F6F4EE] border-[#161615] shadow-[3px_3px_0_0_#FF4D00]'
                : 'bg-[#FFFFFF] text-[#161615] border-[#161615]/40 hover:border-[#161615]'
            }`}
          >
            <div className="text-xs sm:text-sm font-bold">{item.label}</div>
            <div className={`font-mono-tech text-[10px] mt-0.5 ${tab === item.id ? 'text-[#CFC9B8]' : 'text-[#52514E]'}`}>
              {item.desc}
            </div>
          </button>
        ))}
      </div>

      {/* ==================== TAB 1: 基础原理 (补齐 PPT 重点三组对照) ==================== */}
      {tab === 'basic' && (
        <div className="space-y-6">
          <BlueprintCard figNo="EXP. 4-A" tag="PPT 4.2.1 & 4.4" title="传统聚类与区域分割关键问题实证（三组经典对照）">
            <div className="space-y-5">
              <PrincipleNote title="PPT 4.1–4.4 传统分割要点">
                图像分割依据灰度、颜色、纹理或边界特征将图像划分为互不交叠的区域。传统方法依赖像素底层统计特性，工程应用中常面临三类典型问题：聚类忽略空间连续性导致噪点碎片、全局单一阈值在光照不均时失效、普通分水岭对局部极小值敏感导致严重过分割。
              </PrincipleNote>

              <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
                {/* 1. K-Means RGB vs RGB+XY */}
                <div className="border border-[#161615] bg-[#FFFFFF] p-4 flex flex-col justify-between gap-3">
                  <div className="font-mono-tech text-xs font-bold text-[#1D4ED8]">
                    1. K-Means 仅 RGB vs 纳入 (x, y) 空间坐标
                  </div>
                  <SplitComparator
                    beforeLabel={`仅 RGB (${m4a.kmeans.fragments_rgb_only} 碎片)`}
                    afterLabel={`RGB+XY (${m4a.kmeans.fragments_rgb_xy} 碎片)`}
                    heightClass="h-56"
                    beforeContent={<img src={expImgUrl('ch4', m4a.kmeans.rgb_only)} alt="RGB聚类" className="w-full h-full object-cover" />}
                    afterContent={<img src={expImgUrl('ch4', m4a.kmeans.rgb_xy)} alt="RGB+XY聚类" className="w-full h-full object-cover" />}
                  />
                  <p className="text-xs text-[#52514E] leading-relaxed">
                    仅用 3 维 RGB 聚类会产生大量空间孤立像素点；纳入归一化像素坐标 (x,y) 后，连通碎片数由 <strong>{m4a.kmeans.fragments_rgb_only}</strong> 降至 <strong>{m4a.kmeans.fragments_rgb_xy}</strong>，区域连续性大幅改善。
                  </p>
                </div>

                {/* 2. 光照不均全局阈值 vs 自适应阈值 */}
                <div className="border border-[#161615] bg-[#FFFFFF] p-4 flex flex-col justify-between gap-3">
                  <div className="font-mono-tech text-xs font-bold text-[#1D4ED8]">
                    2. 光照不均：全局 Otsu vs 局部自适应阈值
                  </div>
                  <SplitComparator
                    beforeLabel={`全局 Otsu (T=${m4a.threshold.otsu_threshold})`}
                    afterLabel="局部自适应高斯阈值"
                    heightClass="h-56"
                    beforeContent={<img src={expImgUrl('ch4', m4a.threshold.otsu)} alt="全局阈值" className="w-full h-full object-cover" />}
                    afterContent={<img src={expImgUrl('ch4', m4a.threshold.adaptive)} alt="自适应阈值" className="w-full h-full object-cover" />}
                  />
                  <p className="text-xs text-[#52514E] leading-relaxed">
                    呼应 PPT 4.4.1：<code>rice.png</code> 底部背景明显偏暗，全局单一阈值会将暗区前景漏检为背景；局部自适应阈值按 31×31 邻域均值动态计算阈值，完整提取全图米粒。
                  </p>
                </div>

                {/* 3. 普通分水岭 vs 标记控制分水岭 */}
                <div className="border border-[#161615] bg-[#FFFFFF] p-4 flex flex-col justify-between gap-3">
                  <div className="font-mono-tech text-xs font-bold text-[#FF4D00]">
                    3. 普通分水岭过分割 vs 标记控制分水岭
                  </div>
                  <SplitComparator
                    beforeLabel={`普通梯度分水岭 (${m4a.watershed.naive_regions} 区)`}
                    afterLabel={`距离变换标记分水岭 (${m4a.watershed.marker_regions} 区)`}
                    heightClass="h-56"
                    beforeContent={<img src={expImgUrl('ch4', m4a.watershed.naive_img)} alt="普通分水岭" className="w-full h-full object-cover" />}
                    afterContent={<img src={expImgUrl('ch4', m4a.watershed.marker_img)} alt="标记分水岭" className="w-full h-full object-cover" />}
                  />
                  <p className="text-xs text-[#52514E] leading-relaxed">
                    呼应 PPT 4.4.4：直接按梯度局部极小值注水会产生 <strong>{m4a.watershed.naive_regions}</strong> 个破碎区域；先经形态学开运算与距离变换提取前景种子再注水，准确分离出 <strong>{m4a.watershed.marker_regions}</strong> 个独立目标。
                  </p>
                </div>
              </div>

              <ColorMath
                latex="D = \sqrt{\left(\frac{D_c}{M}\right)^2 + \left(\frac{D_s}{S}\right)^2}, \qquad H_{\text{out}} = (H_{\text{in}} - 1)\times \text{stride} + k - 2p"
                caption="第 4 章核心公式：左为 SLIC 超像素颜色/空间距离度量；右为 FCN 转置卷积上采样输出尺寸公式"
                tokens={[
                  { symbol: 'M', label: '紧致度权重', meaning: 'M 越大超像素越规则紧凑', color: 'cobalt' },
                  { symbol: 'S', label: '初始网格步长', meaning: 'S = √(N/K)，局部搜索窗口 2S×2S', color: 'cobalt' },
                  { symbol: 'stride', label: '转置卷积步长', meaning: '决定上采样放大倍数', color: 'signal' },
                ]}
              />

              <AnalysisNote title="传统分割局限与范式过渡">
                上述三组对照及后续 Mean Shift / SLIC / Canny 表明：通过引入空间坐标、局部自适应统计或前景标记可以显著改善传统分割的边界质量；但传统方法仅利用低层颜色与梯度信息，无法识别“不同颜色的衣服和皮肤同属一个人”，因此必须引入端到端深度语义分割网络（如 FCN 与 DeepLabv3）。
              </AnalysisNote>
            </div>
          </BlueprintCard>
        </div>
      )}

      {/* ==================== TAB 2: 上机实验 (拆分为 5 张舒展实验卡) ==================== */}
      {tab === 'lab' && (
        <div className="space-y-6">
          {/* 上机 4-1 & 4-2: Mean Shift */}
          <BlueprintCard figNo="LAB 04.1–2" tag="上机 4 · 练习 1 & 2 + 选做" title="Mean Shift 核密度聚类（2D 手写 → 3D sklearn → 真实图像分割）">
            <div className="space-y-5">
              <PrincipleNote title="上机 4-1 & 4-2 原理要点">
                Mean Shift 是基于核密度估计的爬山算法：对当前中心寻找带宽半径（<code>radius / bandwidth</code>）内的邻域样本并以其均值更新中心，迭代收敛至局部概率密度峰值（模点），因此<strong>无需预先指定聚类数量 K</strong>。选做任务将算法扩展到彩色图像，在空间半径 <code>sp</code> 与色彩带宽 <code>sr</code> 联合特征空间中实现区域平滑分割。
              </PrincipleNote>

              {/* 2D 与 3D 均为 1×3 宽图，改为上下通栏舒展展示，不再挤扁！ */}
              <div className="space-y-4">
                <div className="space-y-1.5">
                  <div className="font-mono-tech text-xs font-bold text-[#161615]">
                    1. 练习 1：从零实现 2D Mean Shift（9 个样本点，radius = 2 / 4 / 6 对比）
                  </div>
                  <div className="bg-[#FFFFFF] border border-[#161615] p-3">
                    <img src={expImgUrl('ch4', m4b.ms_2d_image)} alt="MeanShift 2D" className="w-full max-h-64 object-contain mx-auto" />
                  </div>
                </div>

                <div className="space-y-1.5">
                  <div className="font-mono-tech text-xs font-bold text-[#161615]">
                    2. 练习 2：sklearn 3D Mean Shift（150 个三维样本，cluster_std = 0.3 / 0.6 / 1.0）
                  </div>
                  <div className="bg-[#FFFFFF] border border-[#161615] p-3">
                    <img src={expImgUrl('ch4', m4b.ms_3d_image)} alt="MeanShift 3D" className="w-full max-h-64 object-contain mx-auto" />
                  </div>
                </div>
              </div>

              {/* 选做：真实图像分割 3 列等高大图 */}
              <div className="pt-4 border-t border-[#161615]/15 space-y-2.5">
                <div className="font-mono-tech text-xs font-bold text-[#161615]">
                  3. 选做任务：Mean Shift 真实彩色图像分割（不同空间半径 sp 与色彩带宽 sr 对照）
                </div>
                <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
                  {m4b.ms_image_seg.map((item: any) => (
                    <div key={item.image} className="border border-[#161615] bg-[#FFFFFF] p-2.5">
                      <img src={expImgUrl('ch4', item.image)} alt={`sp=${item.sp}`} className="w-full h-56 object-cover border border-[#161615]/30" />
                      <div className="font-mono-tech text-[11px] text-center mt-2 font-semibold text-[#161615]">
                        空间半径 sp = {item.sp} · 色彩带宽 sr = {item.sr}
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              <AnalysisNote>
                ① <strong>带宽半径对簇数的影响（回应练习 1 思考题）</strong>：2D 实验中，当 <code>radius</code> 从 2 增大到 4 和 6 时，邻域覆盖范围扩大、相邻样本群逐渐合并，聚类中心数依次减少（{m4b.ms_2d.map((x: any) => `r=${x.radius}→${x.num_clusters}簇`).join('，')}）；若某点邻域为空会导致求均值除零或退化，代码需回退保留当前中心。
                ② <strong>3D 离散度与图像分割</strong>：<code>cluster_std</code> 越大，三个数据簇越发散易重叠；在真实图像分割中，随 <code>(sp, sr)</code> 增大，皮肤与背景细碎纹理被大幅平滑合并为均匀色块，主轮廓保留清晰但细节逐渐丢失。
              </AnalysisNote>
            </div>
          </BlueprintCard>

          {/* 上机 4-3: SLIC 超像素 */}
          <BlueprintCard figNo="LAB 04.3" tag="上机 4 · 练习 3" title="SLIC 超像素参数扫描（K, M）与 10 轮迭代收敛演化">
            <div className="space-y-5">
              <PrincipleNote title="上机 4-3 原理要点">
                SLIC 将图像转至感知均匀的 CIE Lab 颜色空间构造 5 维向量 <code>[L, a, b, x, y]</code>，按步长 <code>S = √(N/K)</code> 均匀初始化 K 个种子并微调至 3×3 梯度最低点避开边界，随后仅在 <code>2S×2S</code> 局部窗口内按加权距离迭代聚类，显著降低 K-Means 全图搜索的计算开销。
              </PrincipleNote>

              {/* 左右 6/6 严格等高 */}
              <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
                <div className="lg:col-span-6 flex flex-col justify-between gap-3">
                  <div className="space-y-2">
                    <div className="font-mono-tech text-xs font-bold">
                      1. 超像素数 K 与紧致度 M 对比
                    </div>
                    <div className="flex flex-wrap gap-1.5">
                      {m4c.param_grid.map((item: any, idx: number) => (
                        <button
                          key={`${item.K}-${item.M}`}
                          type="button"
                          onClick={() => setSlicGridIdx(idx)}
                          className={`px-2.5 py-1 font-mono-tech text-xs border cursor-pointer ${
                            idx === slicGridIdx ? 'bg-[#FF4D00] text-white border-[#161615]' : 'bg-[#F6F4EE] text-[#161615] border-[#161615]/35'
                          }`}
                        >
                          K={item.K}, M={item.M}
                        </button>
                      ))}
                    </div>
                  </div>
                  <SplitComparator
                    beforeLabel="原图 Lenna.png"
                    afterLabel={`K=${activeSlicGrid.K}, M=${activeSlicGrid.M} (${activeSlicGrid.actual_segments} 块)`}
                    heightClass="h-64"
                    beforeContent={<img src={expImgUrl('ch4', m4c.orig)} alt="Lenna原图" className="w-full h-full object-cover" />}
                    afterContent={<img src={expImgUrl('ch4', activeSlicGrid.image)} alt="SLIC结果" className="w-full h-full object-cover" />}
                  />
                </div>

                <div className="lg:col-span-6 flex flex-col justify-between gap-3">
                  <div className="space-y-2">
                    <div className="flex items-center justify-between">
                      <span className="font-mono-tech text-xs font-bold">2. 局部聚类迭代边界收敛（loop1 → loop10）</span>
                      <span className="font-mono-tech text-xs font-bold text-[#1D4ED8]">
                        第 {activeSlicIter.iter} 轮迭代
                      </span>
                    </div>
                    <input
                      type="range"
                      min={0}
                      max={m4c.iterations.length - 1}
                      value={slicIterIdx}
                      onChange={(e) => setSlicIterIdx(Number(e.target.value))}
                      className="bp-slider bp-slider-cobalt"
                    />
                  </div>
                  <div className="bg-[#ECE8DD] border-[1.5px] border-[#161615] h-64 flex items-center justify-center overflow-hidden">
                    <img
                      src={expImgUrl('ch4', activeSlicIter.image)}
                      alt={`SLIC iter ${activeSlicIter.iter}`}
                      className="w-full h-full object-contain"
                    />
                  </div>
                  <div className="font-mono-tech text-[11px] text-[#52514E] flex justify-between">
                    <span>拖动滑块观察初始方格逐步贴合物体轮廓</span>
                    <span>ITERATION: {activeSlicIter.iter} / 10</span>
                  </div>
                </div>
              </div>

              <AnalysisNote>
                回应练习 3 思考题：① <strong>K 增大（200→1000）</strong>时超像素总数增多、单个超像素面积变小，对眼睛与帽檐等细微轮廓的刻画更精细；② 固定 K=500 对比 <strong>M=5 与 M=40</strong>，M 增大提升了空间距离权重，超像素形状更接近规则六边形网格但对细碎颜色边界的贴合度下降，M=5 则紧贴颜色突变但轮廓较曲折；③ 仅靠颜色会产生空间离散点，仅靠坐标则退化为均匀方格，联合 <code>Dc</code> 与 <code>Ds</code> 才能兼顾紧凑性与边界贴合。从 loop1 到 loop10 可见前 4 轮边界变形最剧烈，7 轮后已基本收敛。
              </AnalysisNote>
            </div>
          </BlueprintCard>

          {/* 上机 4-4: 独立舒展卡片 — 从零实现 Canny 边缘检测 */}
          <BlueprintCard figNo="LAB 04.4" tag="上机 4 · 练习 4" title="从零实现 Canny 边缘检测（6 步流程与 σ / 双阈值消融）">
            <div className="space-y-5">
              <PrincipleNote title="上机 4-4 原理要点">
                Canny 边缘检测通过“高斯平滑去噪 → 梯度幅值与方向 → 沿梯度方向非极大值抑制（NMS）→ 高低双阈值分类 → 8 邻域滞后连接”五步协同，克服了普通 Sobel 边缘偏粗、孤立噪点多与弱边缘易断裂的缺陷。
              </PrincipleNote>

              {/* 左右 6/6 严格等高 */}
              <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
                <div className="lg:col-span-6 flex flex-col justify-between gap-3">
                  <div className="space-y-2">
                    <div className="font-mono-tech text-xs font-bold">1. 分步中间特征图查看（1 → 6 步）</div>
                    <div className="flex flex-wrap gap-1.5">
                      {CANNY_STEPS.map((st) => (
                        <button
                          key={st.id}
                          type="button"
                          onClick={() => setCannyStep(st.id)}
                          className={`px-2 py-1 font-mono-tech text-[11px] border cursor-pointer ${
                            cannyStep === st.id ? 'bg-[#161615] text-[#F6F4EE] border-[#161615]' : 'bg-[#F6F4EE] text-[#161615] border-[#161615]/30'
                          }`}
                        >
                          {st.label}
                        </button>
                      ))}
                    </div>
                  </div>
                  <div className="bg-[#161615] border border-[#161615] h-64 flex items-center justify-center overflow-hidden">
                    <img src={expImgUrl('ch4', m4d.steps[cannyStep])} alt={cannyStep} className="h-full w-full object-contain" />
                  </div>
                  <div className="text-xs text-[#52514E] bg-[#F6F4EE] border border-[#161615]/25 px-3 py-2">
                    <strong className="text-[#161615]">{activeCannyMeta.label}：</strong>
                    {activeCannyMeta.desc}
                  </div>
                </div>

                <div className="lg:col-span-6 flex flex-col justify-between gap-3">
                  <div className="space-y-2">
                    <div className="flex items-center justify-between">
                      <span className="font-mono-tech text-xs font-bold">2. σ 与双阈值 (Tl, Th) 参数敏感度消融</span>
                      <span className="font-mono-tech text-xs font-bold text-[#FF4D00]">
                        边缘像素占比 {activeCannySweep.edge_ratio_pct}%
                      </span>
                    </div>
                    <div className="flex flex-wrap gap-1.5">
                      {m4d.param_sweep.map((sw: any, idx: number) => (
                        <button
                          key={sw.label}
                          type="button"
                          onClick={() => setCannySweepIdx(idx)}
                          className={`px-2 py-1 font-mono-tech text-[11px] border cursor-pointer ${
                            idx === cannySweepIdx ? 'bg-[#FF4D00] text-white border-[#161615]' : 'bg-[#FFFFFF] text-[#161615] border-[#161615]/30'
                          }`}
                        >
                          {sw.label}
                        </button>
                      ))}
                    </div>
                  </div>
                  <div className="bg-[#161615] border border-[#161615] h-64 flex items-center justify-center overflow-hidden">
                    <img src={expImgUrl('ch4', activeCannySweep.image)} alt={activeCannySweep.label} className="h-full w-full object-contain" />
                  </div>
                  <div className="text-xs text-[#52514E] bg-[#F6F4EE] border border-[#161615]/25 px-3 py-2">
                    当前配置：<strong className="text-[#161615]">σ = {activeCannySweep.sigma}</strong>，低阈值 <strong>{activeCannySweep.low}</strong>，高阈值 <strong>{activeCannySweep.high}</strong>。
                  </div>
                </div>
              </div>

              <AnalysisNote>
                回应练习 4 思考题：① <strong>高斯平滑</strong>通过低通加权抑制了随机像素抖动，避免微分阶段将噪声误判为边缘（σ 增大到 1.0 时背景噪点更少，但细微纹理也随之平滑）；② <strong>NMS</strong> 沿梯度方向剔除非局部极大点，把粗亮带精准压缩为单像素轮廓；③ <strong>双阈值同步增大</strong>（从 (20,50) 到 (50,100)）会提高强/弱边缘门槛，使边缘占比持续下降、仅保留对比度最强的主轮廓，但过高阈值会导致真实弱边界发生断裂。
              </AnalysisNote>
            </div>
          </BlueprintCard>

          {/* 上机 4-5: 独立舒展卡片 — 转置卷积（反卷积） */}
          <BlueprintCard figNo="LAB 04.5" tag="上机 4 · 练习 5" title="转置卷积（反卷积 Conv2DTranspose）尺寸规律与参数实验">
            <div className="space-y-5">
              <PrincipleNote title="上机 4-5 原理要点">
                在语义分割网络中，连续下采样会缩小特征图空间尺寸，需通过<strong>转置卷积（反卷积）</strong>将低分辨率特征图恢复至原图尺寸。本实验以 2×2 矩阵 <code>[[1,2],[3,4]]</code> 为输入，系统改变步长 <code>stride</code>、核尺寸 <code>kernel_size</code> 与核权重 <code>weight</code>，直观验证上采样尺寸公式与数值排布规律。
              </PrincipleNote>

              <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
                <div className="lg:col-span-5 flex flex-col justify-between gap-4 bg-[#F6F4EE] border border-[#161615] p-4">
                  <div className="space-y-2.5">
                    <div className="font-mono-tech text-xs font-bold text-[#161615]">
                      1. 固定 2×2 输入矩阵 X &amp; 参数组合切换
                    </div>
                    <div className="grid grid-cols-2 gap-1.5 w-28 font-mono-tech text-sm">
                      {[1, 2, 3, 4].map((v) => (
                        <div key={v} className="bg-[#1D4ED8] text-white font-bold py-2 text-center border border-[#161615]">
                          {v}
                        </div>
                      ))}
                    </div>
                  </div>

                  <div className="space-y-1.5">
                    <div className="font-mono-tech text-[11px] font-bold text-[#52514E]">切换 5 组实验配置：</div>
                    <div className="flex flex-col gap-1.5">
                      {m4e.cases.map((c: any, idx: number) => (
                        <button
                          key={c.id}
                          type="button"
                          onClick={() => setDeconvIdx(idx)}
                          className={`text-left px-3 py-1.5 font-mono-tech text-xs border cursor-pointer flex items-center justify-between ${
                            idx === deconvIdx ? 'bg-[#161615] text-[#F6F4EE] border-[#161615]' : 'bg-[#FFFFFF] text-[#161615] border-[#161615]/30 hover:bg-[#ECE8DD]'
                          }`}
                        >
                          <span>k={c.kernel}×{c.kernel}, stride={c.stride}, w={c.weight}</span>
                          <span className="text-[10px] opacity-80">输出 {c.out_shape.join('×')}</span>
                        </button>
                      ))}
                    </div>
                  </div>
                </div>

                <div className="lg:col-span-7 bg-[#FFFFFF] border border-[#161615] p-4 flex flex-col justify-between gap-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-mono-tech text-xs font-bold text-[#1D4ED8]">
                      2. 转置卷积输出特征图矩阵（{activeDeconv.out_shape.join(' × ')}）
                    </span>
                    <span className="text-xs text-[#52514E]">{activeDeconv.desc}</span>
                  </div>
                  <div className="flex-1 flex items-center justify-center py-2">
                    <div
                      className="grid gap-1.5 font-mono-tech text-sm w-full max-w-[300px]"
                      style={{ gridTemplateColumns: `repeat(${activeDeconv.out_shape[1]}, minmax(0, 1fr))` }}
                    >
                      {activeDeconv.matrix.flat().map((val: number, i: number) => (
                        <div
                          key={i}
                          className={`aspect-square flex items-center justify-center border border-[#161615]/30 font-bold ${
                            val > 0 ? 'bg-[#FF4D00] text-white' : 'bg-[#F6F4EE] text-[#7C7A74]'
                          }`}
                        >
                          {val}
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              </div>

              <AnalysisNote>
                回应练习 5 思考题：① <strong>尺寸放大</strong>：与普通卷积缩小特征图相反，转置卷积按步长将输入元素播撒到更大网格中（如 2×2 在 stride=3 下扩至 6×6，非零元素分别落在行列索引 0 和 3 处）；② <strong>stride 增大</strong>使输入元素之间的零值间隔按比例拉宽；③ <strong>核尺寸与棋盘效应</strong>：当 <code>k=2, s=2</code> 时恰好无重叠满铺，权重改为 2 时所有非零输出同步翻倍；而当 <code>k=3, s=2</code>（核大于步长且不能整除）时，相邻核覆盖区域发生不均匀叠加（中心交叉处数值累加变大），即工程中著名的“转置卷积棋盘伪影”。
              </AnalysisNote>
            </div>
          </BlueprintCard>

          {/* 上机 4-6: FCN-32s / FCN-16s / FCN-8s 语义分割 */}
          <BlueprintCard figNo="LAB 04.6" tag="上机 4 · 练习 6" title="全卷积神经网络 FCN-32s / FCN-16s / FCN-8s 跳跃连接消融（PASCAL VOC 2012）">
            <div className="space-y-5">
              <PrincipleNote title="上机 4-6 原理要点">
                FCN 将 VGG16 的全连接层替换为 1×1 卷积实现端到端逐像素分类（PASCAL VOC 21 类，损失为像素级交叉熵，指标为 Pixel Accuracy 与 Mean IoU）。<strong>FCN-32s</strong> 直接将深层 <code>pool5</code> 上采样 32 倍；<strong>FCN-16s</strong> 融合 <code>pool4</code> 特征后上采样 16 倍；<strong>FCN-8s</strong> 进一步融合 <code>pool3</code> 浅层高分辨率特征后上采样 8 倍。
              </PrincipleNote>

              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                {(['fcn32', 'fcn16', 'fcn8'] as const).map((vn) => (
                  <MetricTile
                    key={vn}
                    label={`${vn.toUpperCase()} 验证集 mIoU`}
                    value={`${m4f.fcn[vn].miou_pct}%`}
                    sub={`PixelAcc ${m4f.fcn[vn].pixel_acc_pct}% · 延迟 ${m4f.fcn[vn].latency_ms} ms`}
                    accent={vn === 'fcn8' ? 'signal' : 'cobalt'}
                  />
                ))}
              </div>

              <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
                <LineChartSVG
                  title="FCN-32s / 16s / 8s 验证集 Mean IoU 训练曲线"
                  yLabel="mIoU (%)"
                  height={220}
                  series={[
                    { name: 'FCN-32s (直接32×上采样)', color: '#7C7A74', dashed: true, values: m4f.fcn.fcn32.history.map((h: any) => ({ x: h.epoch, y: h.miou_pct })) },
                    { name: 'FCN-16s (+pool4 跳跃)', color: '#1D4ED8', values: m4f.fcn.fcn16.history.map((h: any) => ({ x: h.epoch, y: h.miou_pct })) },
                    { name: 'FCN-8s (+pool4 & pool3)', color: '#FF4D00', values: m4f.fcn.fcn8.history.map((h: any) => ({ x: h.epoch, y: h.miou_pct })) },
                  ]}
                />
                <LineChartSVG
                  title="FCN-32s / 16s / 8s 验证集交叉熵损失下降曲线"
                  yLabel="Val Loss"
                  height={220}
                  series={[
                    { name: 'FCN-32s', color: '#7C7A74', dashed: true, values: m4f.fcn.fcn32.history.map((h: any) => ({ x: h.epoch, y: h.val_loss })) },
                    { name: 'FCN-16s', color: '#1D4ED8', values: m4f.fcn.fcn16.history.map((h: any) => ({ x: h.epoch, y: h.val_loss })) },
                    { name: 'FCN-8s', color: '#FF4D00', values: m4f.fcn.fcn8.history.map((h: any) => ({ x: h.epoch, y: h.val_loss })) },
                  ]}
                />
              </div>

              {/* 5 列并排掩码对比 */}
              <div className="pt-4 border-t border-[#161615]/15 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="font-mono-tech text-xs font-bold">
                    PASCAL VOC 2012 验证样本分割对比（包含类别：{activeVoc.classes.join(', ')}）
                  </span>
                  <div className="flex gap-1.5">
                    {m4f.gallery.map((g: any, idx: number) => (
                      <button
                        key={g.id}
                        type="button"
                        onClick={() => setVocIdx(idx)}
                        className={`px-2.5 py-1 font-mono-tech text-xs border cursor-pointer ${
                          idx === vocIdx ? 'bg-[#161615] text-[#F6F4EE] border-[#161615]' : 'bg-[#F6F4EE] text-[#161615] border-[#161615]/30'
                        }`}
                      >
                        样本 #{idx + 1}
                      </button>
                    ))}
                  </div>
                </div>
                <div className="grid grid-cols-2 sm:grid-cols-5 gap-3">
                  {[
                    ['orig', '原始图像'],
                    ['gt', '真实标签 GT'],
                    ['fcn32', 'FCN-32s'],
                    ['fcn16', 'FCN-16s'],
                    ['fcn8', 'FCN-8s (最精细)'],
                  ].map(([k, lbl]) => (
                    <div key={k} className="border border-[#161615] bg-[#FFFFFF] p-2">
                      <img src={expImgUrl('ch4', activeVoc[k])} alt={lbl} className="w-full h-44 object-cover" />
                      <div className="font-mono-tech text-[10px] text-center font-bold mt-1.5">{lbl}</div>
                    </div>
                  ))}
                </div>
              </div>

              <AnalysisNote>
                回应练习 6 思考题：① 语义分割需在像素级同时回答“类别与空间位置”，因此输出 H×W 密集标签图而非单一类别；② 验证集 mIoU 呈严格递进趋势：<strong>FCN-32s ({m4f.fcn.fcn32.miou_pct}%) → FCN-16s ({m4f.fcn.fcn16.miou_pct}%) → FCN-8s ({m4f.fcn.fcn8.miou_pct}%)</strong>，从样本图可见 FCN-32s 边缘呈块状模糊，而融合浅层特征的 FCN-8s 对人物肢体与物体轮廓刻画更精细；③ 若后期训练损失继续下降而验证损失（如第 9→12 轮）轻微回升，表明模型开始过拟合训练样本，需配合早停或数据增强控制泛化。
              </AnalysisNote>
            </div>
          </BlueprintCard>
        </div>
      )}

      {/* ==================== TAB 3: 拓展与提升 (DeepLabv3 & MobileSAM) ==================== */}
      {tab === 'upgrade' && (
        <div className="space-y-6">
          {/* 4-G: FCN-8s vs DeepLabv3 (ASPP) */}
          <BlueprintCard figNo="UPG. 4-G" tag="PPT 4.6.2 进阶架构" title="FCN-8s 与 DeepLabv3（空洞卷积 ASPP）同集对比与误差边界图">
            <div className="space-y-5">
              <PrincipleNote title="PPT 4.6.2 进阶原理">
                FCN 依赖多次池化下采样会永久丢失空间细节；<strong>DeepLabv3</strong> 用不同扩张率的<strong>空洞卷积（Atrous Convolution）</strong>在不降低特征图分辨率的前提下扩大感受野，并通过 <strong>ASPP（空洞空间金字塔池化）</strong>并行捕捉多尺度上下文信息，大幅改善复杂场景的边界分割精度。
              </PrincipleNote>

              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                <MetricTile label="FCN-8s mIoU" value={`${m4f.fcn.fcn8.miou_pct}%`} sub={`PixelAcc ${m4f.fcn.fcn8.pixel_acc_pct}%`} accent="cobalt" />
                <MetricTile label="DeepLabv3 mIoU" value={`${m4f.deeplab.miou_pct}%`} sub={`PixelAcc ${m4f.deeplab.pixel_acc_pct}%`} accent="signal" />
                <MetricTile label="mIoU 差值" value={`+${(m4f.deeplab.miou_pct - m4f.fcn.fcn8.miou_pct).toFixed(2)} 个百分点`} sub="同一验证子集" accent="positive" />
                <MetricTile label="DeepLabv3 单图延迟" value={`${m4f.deeplab.latency_ms} ms`} sub={`参数 ${m4f.deeplab.params_m} M`} />
              </div>

              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex gap-1.5">
                  {m4f.gallery.map((g: any, idx: number) => (
                    <button
                      key={g.id}
                      type="button"
                      onClick={() => setVocIdx(idx)}
                      className={`px-2.5 py-1 font-mono-tech text-xs border cursor-pointer ${
                        idx === vocIdx ? 'bg-[#161615] text-[#F6F4EE] border-[#161615]' : 'bg-[#F6F4EE] text-[#161615] border-[#161615]/30'
                      }`}
                    >
                      VOC 样本 #{idx + 1} ({g.classes.join('/')})
                    </button>
                  ))}
                </div>
                <div className="flex gap-1.5">
                  {(['fcn32', 'fcn16', 'fcn8', 'deeplab'] as const).map((mk) => (
                    <button
                      key={mk}
                      type="button"
                      onClick={() => setCompareModel(mk)}
                      className={`px-2.5 py-1 font-mono-tech text-[11px] border cursor-pointer ${
                        compareModel === mk ? 'bg-[#FF4D00] text-white border-[#161615]' : 'bg-[#FFFFFF] text-[#161615] border-[#161615]/30'
                      }`}
                    >
                      {mk.toUpperCase()}
                    </button>
                  ))}
                </div>
              </div>

              <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                <SplitComparator
                  beforeLabel="真实标注 Ground Truth"
                  afterLabel={`${compareModel.toUpperCase()} 预测掩码`}
                  heightClass="h-64"
                  beforeContent={<img src={expImgUrl('ch4', activeVoc.gt)} alt="GT" className="w-full h-full object-cover" />}
                  afterContent={<img src={expImgUrl('ch4', activeVoc[compareModel])} alt="Pred" className="w-full h-full object-cover" />}
                />
                <SplitComparator
                  beforeLabel="FCN-8s 误差图（绿=正确，红=误分）"
                  afterLabel="DeepLabv3 误差图（红边明显收缩）"
                  heightClass="h-64"
                  beforeContent={<img src={expImgUrl('ch4', activeVoc.err_fcn8)} alt="FCN误差" className="w-full h-full object-cover" />}
                  afterContent={<img src={expImgUrl('ch4', activeVoc.err_deeplab)} alt="DeepLab误差" className="w-full h-full object-cover" />}
                />
              </div>

              <AnalysisNote>
                在同一 PASCAL VOC 2012 验证子集（500 张）上，预训练 DeepLabv3 的 mIoU 为 <strong>{m4f.deeplab.miou_pct}%</strong>，较本项目训练的 FCN-8s 高 <strong>{(m4f.deeplab.miou_pct - m4f.fcn.fcn8.miou_pct).toFixed(2)} 个百分点</strong>。两组训练条件不同。拖动误差图可以查看各样例在物体轮廓和细小部件处的误分区域。
              </AnalysisNote>
            </div>
          </BlueprintCard>

          {/* 4-H: MobileSAM 提示式通用分割 */}
          <BlueprintCard figNo="UPG. 4-H" tag="前沿基础大模型 · PPT 1.3" title="通用提示式分割模型：MobileSAM 点提示与框提示分割验证">
            <div className="space-y-5">
              <PrincipleNote title="前沿拓展：从固定类别分割到提示式通用分割">
                本章的 FCN 和 DeepLabv3 权重输出 PASCAL VOC 的 21 类标签。<strong>MobileSAM</strong>根据前景点或边界框预测掩码，输出取决于提示的位置和范围。
              </PrincipleNote>

              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex gap-1.5">
                  {m4f.sam.cases.map((c: any, idx: number) => (
                    <button
                      key={c.id}
                      type="button"
                      onClick={() => setSamIdx(idx)}
                      className={`px-3 py-1 text-xs font-semibold border cursor-pointer ${
                        idx === samIdx ? 'bg-[#161615] text-[#F6F4EE] border-[#161615]' : 'bg-[#F6F4EE] text-[#161615] border-[#161615]/30'
                      }`}
                    >
                      目标样例 #{idx + 1} ({c.target_class})
                    </button>
                  ))}
                </div>
                <div className="flex gap-1.5">
                  <button
                    type="button"
                    onClick={() => setSamMode('point_vis')}
                    className={`px-3 py-1 text-xs font-semibold border cursor-pointer ${
                      samMode === 'point_vis' ? 'bg-[#10B981] text-white border-[#161615]' : 'bg-[#FFFFFF] text-[#161615] border-[#161615]/30'
                    }`}
                  >
                    单点提示
                  </button>
                  <button
                    type="button"
                    onClick={() => setSamMode('box_vis')}
                    className={`px-3 py-1 text-xs font-semibold border cursor-pointer ${
                      samMode === 'box_vis' ? 'bg-[#1D4ED8] text-white border-[#161615]' : 'bg-[#FFFFFF] text-[#161615] border-[#161615]/30'
                    }`}
                  >
                    边界框提示
                  </button>
                </div>
              </div>

              <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
                <div className="lg:col-span-7">
                  <SplitComparator
                    beforeLabel="原始输入图像"
                    afterLabel={samMode === 'point_vis' ? 'MobileSAM 单前景点提示输出' : 'MobileSAM 边界框提示输出'}
                    heightClass="h-72"
                    beforeContent={<img src={expImgUrl('ch4', activeSam.orig)} alt="SAM原图" className="w-full h-full object-cover" />}
                    afterContent={<img src={expImgUrl('ch4', activeSam[samMode])} alt="SAM掩码" className="w-full h-full object-cover" />}
                  />
                </div>
                <div className="lg:col-span-5 flex flex-col justify-between gap-3">
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                    <MetricTile label="单点提示掩码 IoU" value={activeSam.point_mask_iou ?? '待复测'} sub={`坐标 (${activeSam.point_coord.join(', ')})`} accent="positive" />
                    <MetricTile label="框提示掩码 IoU" value={activeSam.box_mask_iou ?? '待复测'} sub="以 VOC 目标类别掩码为真值" accent="cobalt" />
                  </div>
                  <AnalysisNote>
                    两种提示都由 VOC 标注生成。点提示给出一个前景位置，框提示给出目标的空间范围。样例的点、框两次处理合计耗时 {activeSam.prompt_comparison_ms} ms。
                  </AnalysisNote>
                </div>
              </div>
            </div>
          </BlueprintCard>
        </div>
      )}
      {tab === 'live' && <Ch4LiveLab backend={backend} onRecheckBackend={onRecheckBackend} />}
    </div>
  )
}
