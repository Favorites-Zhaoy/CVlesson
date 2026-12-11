import { useState } from 'react'
import { BlueprintCard } from '../blueprint/BlueprintCard'
import { ColorMath } from '../blueprint/ColorMath'
import { SplitComparator } from '../blueprint/SplitComparator'
import { LineChartSVG, MetricTile } from '../experiments/VisualWidgets'
import { expImgUrl } from '../../lib/api'

/* eslint-disable @typescript-eslint/no-explicit-any */
export interface Ch4Metrics {
  exp_4a: any
  exp_4b: any
  exp_4c: any
  exp_4d: any
  exp_4e: any
  exp_4fgh: any
}

type SectionTab = 'basic' | 'lab' | 'upgrade'

export function Chapter4View({ data }: { data: Ch4Metrics }) {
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

  const FLOW_STEPS = [
    { no: '01', title: '聚类与区域分割', sub: 'K-Means / 阈值 / 分水岭', tab: 'basic' as SectionTab },
    { no: '02', title: 'Mean Shift & SLIC', sub: '上机 4-1 ~ 4-3 聚类与超像素', tab: 'lab' as SectionTab },
    { no: '03', title: 'Canny 从零实现', sub: '上机 4-4 6步边缘流水线', tab: 'lab' as SectionTab },
    { no: '04', title: '反卷积与 FCN', sub: '上机 4-5 ~ 4-6 32s/16s/8s', tab: 'lab' as SectionTab },
    { no: '05', title: 'DeepLabv3+ & SAM', sub: 'ASPP 空洞卷积 · 提示分割', tab: 'upgrade' as SectionTab },
  ]

  const CANNY_STEPS = [
    { id: 'gray', label: '1. 灰度输入' },
    { id: 'smooth', label: '2. 高斯平滑' },
    { id: 'mag', label: '3. 梯度幅值' },
    { id: 'nms', label: '4. 非极大值抑制' },
    { id: 'double_thresh', label: '5. 双阈值强/弱边缘' },
    { id: 'hysteresis', label: '6. 滞后连接输出' },
  ]

  return (
    <div className="space-y-6">
      {/* 主线导览 */}
      <div className="bp-card p-4 bg-[#FFFFFF]">
        <div className="font-mono-tech text-[10px] uppercase tracking-wider text-[#52514E] mb-3">
          CHAPTER 04 TECHNICAL FLOW // 从低层像素聚类与边缘提取到高层像素级语义预测与提示分割
        </div>
        <div className="grid grid-cols-2 sm:grid-cols-5 gap-2">
          {FLOW_STEPS.map((st) => (
            <button
              key={st.no}
              type="button"
              onClick={() => setTab(st.tab)}
              className={`text-left p-2.5 border transition-colors cursor-pointer ${
                tab === st.tab
                  ? 'bg-[#161615] text-[#F6F4EE] border-[#161615]'
                  : 'bg-[#F6F4EE] text-[#161615] border-[#161615]/30 hover:border-[#161615]'
              }`}
            >
              <div className="font-mono-tech text-[10px] font-bold text-[#FF4D00]">{st.no}</div>
              <div className="text-xs font-bold mt-0.5">{st.title}</div>
              <div className={`font-mono-tech text-[9.5px] mt-0.5 ${tab === st.tab ? 'text-[#CFC9B8]' : 'text-[#52514E]'}`}>
                {st.sub}
              </div>
            </button>
          ))}
        </div>
      </div>

      {/* 三段式 Tabs */}
      <div className="flex flex-wrap gap-2 border-b-[1.5px] border-[#161615] pb-3">
        {[
          { id: 'basic' as SectionTab, label: '一、基础原理（PPT 4.1–4.4 补充对照）', desc: 'K-Means 坐标特征、光照不均局部阈值、标记分水岭' },
          { id: 'lab' as SectionTab, label: '二、上机实验（上机 4 全套 6 练习）', desc: 'Mean Shift、SLIC、Canny 从零、反卷积、FCN 32/16/8' },
          { id: 'upgrade' as SectionTab, label: '三、拓展与提升（DeepLabv3+ & MobileSAM）', desc: 'ASPP 架构同集对比、误差边界图与提示式通用分割' },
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
            <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
              {/* 1. K-Means RGB vs RGB+XY */}
              <div className="border border-[#161615] bg-[#FFFFFF] p-3.5 space-y-3">
                <div className="font-mono-tech text-xs font-bold text-[#1D4ED8]">
                  1. K-Means 仅 RGB vs 纳入 (x, y) 空间坐标
                </div>
                <SplitComparator
                  beforeLabel={`仅 RGB (${m4a.kmeans.fragments_rgb_only} 连通碎片)`}
                  afterLabel={`RGB+XY (${m4a.kmeans.fragments_rgb_xy} 连通碎片)`}
                  heightClass="h-48"
                  beforeContent={<img src={expImgUrl('ch4', m4a.kmeans.rgb_only)} alt="RGB聚类" className="w-full h-full object-cover" />}
                  afterContent={<img src={expImgUrl('ch4', m4a.kmeans.rgb_xy)} alt="RGB+XY聚类" className="w-full h-full object-cover" />}
                />
                <p className="text-xs text-[#52514E] leading-relaxed">
                  对应 PPT 4.2.1：仅用 RGB 像素值聚类会产生大量空间离散噪点；将像素坐标 (x,y) 纳入特征向量后，连通碎片数由 <strong>{m4a.kmeans.fragments_rgb_only}</strong> 降至 <strong>{m4a.kmeans.fragments_rgb_xy}</strong>，分割区域更加连续紧凑。
                </p>
              </div>

              {/* 2. 光照不均全局阈值 vs 自适应阈值 */}
              <div className="border border-[#161615] bg-[#FFFFFF] p-3.5 space-y-3">
                <div className="font-mono-tech text-xs font-bold text-[#1D4ED8]">
                  2. 光照不均场景：全局 Otsu vs 局部自适应阈值
                </div>
                <SplitComparator
                  beforeLabel={`全局 Otsu (T=${m4a.threshold.otsu_threshold})`}
                  afterLabel="局部自适应高斯阈值"
                  heightClass="h-48"
                  beforeContent={<img src={expImgUrl('ch4', m4a.threshold.otsu)} alt="全局阈值" className="w-full h-full object-cover" />}
                  afterContent={<img src={expImgUrl('ch4', m4a.threshold.adaptive)} alt="自适应阈值" className="w-full h-full object-cover" />}
                />
                <p className="text-xs text-[#52514E] leading-relaxed">
                  对应 PPT 4.4.1（理解为何全局阈值效果不好）：在底部偏暗的 <code>rice.png</code> 中，全局单一阈值会漏掉暗区米粒；局部自适应阈值按邻域统计动态确定阈值，完整保留暗区前景。
                </p>
              </div>

              {/* 3. 普通分水岭 vs 标记控制分水岭 */}
              <div className="border border-[#161615] bg-[#FFFFFF] p-3.5 space-y-3">
                <div className="font-mono-tech text-xs font-bold text-[#FF4D00]">
                  3. 普通分水岭过分割 vs 标记控制分水岭
                </div>
                <SplitComparator
                  beforeLabel={`普通梯度分水岭 (${m4a.watershed.naive_regions} 区)`}
                  afterLabel={`距离变换标记分水岭 (${m4a.watershed.marker_regions} 区)`}
                  heightClass="h-48"
                  beforeContent={<img src={expImgUrl('ch4', m4a.watershed.naive_img)} alt="普通分水岭" className="w-full h-full object-cover" />}
                  afterContent={<img src={expImgUrl('ch4', m4a.watershed.marker_img)} alt="标记分水岭" className="w-full h-full object-cover" />}
                />
                <p className="text-xs text-[#52514E] leading-relaxed">
                  对应 PPT 4.4.4：直接基于梯度极小值注水极易因噪声产生严重过分割（红线密布）；先经开运算与距离变换提取确定前景种子标记后再运行分水岭，即可准确分离粘连目标。
                </p>
              </div>
            </div>

            <ColorMath
              latex="D = \sqrt{\left(\frac{D_c}{M}\right)^2 + \left(\frac{D_s}{S}\right)^2}, \qquad H_{\text{out}} = (H_{\text{in}} - 1)\times \text{stride} + k - 2p"
              caption="第 4 章两大核心公式：左侧为 SLIC 超像素颜色/空间综合距离度量；右侧为 FCN 转置卷积上采样输出尺寸公式"
              tokens={[
                { symbol: 'M', label: '紧致度权重', meaning: 'M 越大超像素越规则紧凑', color: 'cobalt' },
                { symbol: 'S', label: '初始网格步长', meaning: 'S = √(N/K)，局部搜索窗口 2S×2S', color: 'cobalt' },
                { symbol: 'stride', label: '转置卷积步长', meaning: '控制特征图放大倍数', color: 'signal' },
              ]}
            />
          </BlueprintCard>
        </div>
      )}

      {/* ==================== TAB 2: 上机实验 (上机4 全套 6 练习) ==================== */}
      {tab === 'lab' && (
        <div className="space-y-6">
          {/* 上机 4-1 & 4-2: Mean Shift */}
          <BlueprintCard figNo="LAB 04.1–2" tag="上机 4 · 练习 1 & 2 + 选做" title="Mean Shift 核密度聚类（2D 手写 → 3D sklearn → 真实图像分割）">
            <div className="space-y-4">
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                <div>
                  <div className="font-mono-tech text-[11px] font-bold mb-1.5">
                    练习 1：从零实现 2D Mean Shift（radius = 2 / 4 / 6 对比）
                  </div>
                  <img src={expImgUrl('ch4', m4b.ms_2d_image)} alt="MeanShift 2D" className="w-full border border-[#161615]" />
                </div>
                <div>
                  <div className="font-mono-tech text-[11px] font-bold mb-1.5">
                    练习 2：sklearn 3D Mean Shift（cluster_std = 0.3 / 0.6 / 1.0）
                  </div>
                  <img src={expImgUrl('ch4', m4b.ms_3d_image)} alt="MeanShift 3D" className="w-full border border-[#161615]" />
                </div>
              </div>

              <div>
                <div className="font-mono-tech text-[11px] font-bold mb-2">
                  选做任务：Mean Shift 真实彩色图像分割（不同空间半径 sp 与色彩带宽 sr 对照）
                </div>
                <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
                  {m4b.ms_image_seg.map((item: any) => (
                    <div key={item.image} className="border border-[#161615] bg-[#FFFFFF] p-2">
                      <img src={expImgUrl('ch4', item.image)} alt={`sp=${item.sp}`} className="w-full h-44 object-cover border border-[#161615]/30" />
                      <div className="font-mono-tech text-[11px] text-center mt-1.5 font-semibold">
                        空间半径 sp={item.sp} · 色彩带宽 sr={item.sr}
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </BlueprintCard>

          {/* 上机 4-3: SLIC 超像素 */}
          <BlueprintCard figNo="LAB 04.3" tag="上机 4 · 练习 3" title="SLIC 超像素参数扫描（K, M）与 10 轮迭代收敛演化">
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
              <div className="lg:col-span-6 space-y-3">
                <div className="font-mono-tech text-xs font-bold">
                  1. 超像素数量 K 与紧致度 M 对比（M 越小越贴合颜色边界，越大越接近规则网格）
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
                <SplitComparator
                  beforeLabel="原图 Lenna.png"
                  afterLabel={`SLIC K=${activeSlicGrid.K}, M=${activeSlicGrid.M} (实际 ${activeSlicGrid.actual_segments} 块)`}
                  heightClass="h-64"
                  beforeContent={<img src={expImgUrl('ch4', m4c.orig)} alt="Lenna原图" className="w-full h-full object-cover" />}
                  afterContent={<img src={expImgUrl('ch4', activeSlicGrid.image)} alt="SLIC结果" className="w-full h-full object-cover" />}
                />
              </div>

              <div className="lg:col-span-6 space-y-3">
                <div className="flex items-center justify-between">
                  <span className="font-mono-tech text-xs font-bold">2. 局部聚类迭代演化过程（loop1 → loop10）</span>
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
                <img
                  src={expImgUrl('ch4', activeSlicIter.image)}
                  alt={`SLIC iter ${activeSlicIter.iter}`}
                  className="w-full h-64 object-contain bg-[#ECE8DD] border border-[#161615]"
                />
              </div>
            </div>
          </BlueprintCard>

          {/* 上机 4-4 & 4-5: Canny 从零实现 + 反卷积矩阵 */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
            <div className="lg:col-span-7">
              <BlueprintCard figNo="LAB 04.4" tag="上机 4 · 练习 4" title="从零实现 Canny 边缘检测（6 步流程与 σ / 双阈值消融）">
                <div className="space-y-4">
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
                  <div className="grid grid-cols-2 gap-3">
                    <div>
                      <div className="font-mono-tech text-[10px] text-[#52514E] mb-1">当前步骤中间结果</div>
                      <img src={expImgUrl('ch4', m4d.steps[cannyStep])} alt={cannyStep} className="w-full h-48 object-contain bg-[#161615] border border-[#161615]" />
                    </div>
                    <div>
                      <div className="font-mono-tech text-[10px] text-[#52514E] mb-1">
                        参数扫描：{activeCannySweep.label}（边缘占比 {activeCannySweep.edge_ratio_pct}%）
                      </div>
                      <img src={expImgUrl('ch4', activeCannySweep.image)} alt={activeCannySweep.label} className="w-full h-48 object-contain bg-[#161615] border border-[#161615]" />
                    </div>
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    {m4d.param_sweep.map((sw: any, idx: number) => (
                      <button
                        key={sw.label}
                        type="button"
                        onClick={() => setCannySweepIdx(idx)}
                        className={`px-2 py-1 font-mono-tech text-[10px] border cursor-pointer ${
                          idx === cannySweepIdx ? 'bg-[#FF4D00] text-white border-[#161615]' : 'bg-[#FFFFFF] text-[#161615] border-[#161615]/30'
                        }`}
                      >
                        {sw.label}
                      </button>
                    ))}
                  </div>
                </div>
              </BlueprintCard>
            </div>

            <div className="lg:col-span-5">
              <BlueprintCard figNo="LAB 04.5" tag="上机 4 · 练习 5" title="转置卷积（反卷积）参数与输出矩阵实验">
                <div className="space-y-3">
                  <div className="flex flex-wrap gap-1.5">
                    {m4e.cases.map((c: any, idx: number) => (
                      <button
                        key={c.id}
                        type="button"
                        onClick={() => setDeconvIdx(idx)}
                        className={`px-2 py-1 font-mono-tech text-[10px] border cursor-pointer ${
                          idx === deconvIdx ? 'bg-[#1D4ED8] text-white border-[#161615]' : 'bg-[#F6F4EE] text-[#161615] border-[#161615]/30'
                        }`}
                      >
                        k={c.kernel}, s={c.stride}, w={c.weight}
                      </button>
                    ))}
                  </div>

                  <div className="text-xs text-[#52514E] bg-[#F6F4EE] border border-[#161615]/25 px-2.5 py-1.5">
                    {activeDeconv.desc}（输出形状 <strong>{activeDeconv.out_shape.join('×')}</strong>）
                  </div>

                  <div className="bg-[#FFFFFF] border border-[#161615] p-3">
                    <div
                      className="grid gap-1 font-mono-tech text-xs mx-auto max-w-[260px]"
                      style={{ gridTemplateColumns: `repeat(${activeDeconv.out_shape[1]}, minmax(0, 1fr))` }}
                    >
                      {activeDeconv.matrix.flat().map((val: number, i: number) => (
                        <div
                          key={i}
                          className={`aspect-square flex items-center justify-center border border-[#161615]/20 font-bold ${
                            val > 0 ? 'bg-[#FF4D00] text-white' : 'bg-[#F6F4EE] text-[#7C7A74]'
                          }`}
                        >
                          {val}
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              </BlueprintCard>
            </div>
          </div>

          {/* 上机 4-6: FCN-32s / FCN-16s / FCN-8s 语义分割 */}
          <BlueprintCard figNo="LAB 04.6" tag="上机 4 · 练习 6" title="全卷积神经网络 FCN-32s / FCN-16s / FCN-8s 跳跃连接消融（PASCAL VOC 2012）">
            <div className="space-y-5">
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

              <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                <LineChartSVG
                  title="FCN-32s / 16s / 8s 验证集 Mean IoU 训练曲线"
                  yLabel="mIoU (%)"
                  series={[
                    { name: 'FCN-32s (直接32×上采样)', color: '#7C7A74', dashed: true, values: m4f.fcn.fcn32.history.map((h: any) => ({ x: h.epoch, y: h.miou_pct })) },
                    { name: 'FCN-16s (+pool4 跳跃)', color: '#1D4ED8', values: m4f.fcn.fcn16.history.map((h: any) => ({ x: h.epoch, y: h.miou_pct })) },
                    { name: 'FCN-8s (+pool4 & pool3)', color: '#FF4D00', values: m4f.fcn.fcn8.history.map((h: any) => ({ x: h.epoch, y: h.miou_pct })) },
                  ]}
                />
                <LineChartSVG
                  title="FCN-32s / 16s / 8s 验证集交叉熵损失下降曲线"
                  yLabel="Val Loss"
                  series={[
                    { name: 'FCN-32s', color: '#7C7A74', dashed: true, values: m4f.fcn.fcn32.history.map((h: any) => ({ x: h.epoch, y: h.val_loss })) },
                    { name: 'FCN-16s', color: '#1D4ED8', values: m4f.fcn.fcn16.history.map((h: any) => ({ x: h.epoch, y: h.val_loss })) },
                    { name: 'FCN-8s', color: '#FF4D00', values: m4f.fcn.fcn8.history.map((h: any) => ({ x: h.epoch, y: h.val_loss })) },
                  ]}
                />
              </div>

              {/* 同图并排掩码对比 */}
              <div className="space-y-2.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="font-mono-tech text-xs font-bold">
                    PASCAL VOC 2012 验证样本分割效果对比（包含类别：{activeVoc.classes.join(', ')}）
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
                    <div key={k} className="border border-[#161615] bg-[#FFFFFF] p-1.5">
                      <img src={expImgUrl('ch4', activeVoc[k])} alt={lbl} className="w-full h-36 object-cover" />
                      <div className="font-mono-tech text-[10px] text-center font-bold mt-1">{lbl}</div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </BlueprintCard>
        </div>
      )}

      {/* ==================== TAB 3: 拓展与提升 (DeepLabv3+ & MobileSAM) ==================== */}
      {tab === 'upgrade' && (
        <div className="space-y-6">
          {/* 4-G: FCN-8s vs DeepLabv3+ (ASPP) */}
          <BlueprintCard figNo="UPG. 4-G" tag="PPT 4.6.2 进阶架构" title="FCN-8s 与 DeepLabv3（空洞卷积 ASPP）同集对比与误差边界图">
            <div className="space-y-4">
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                <MetricTile label="FCN-8s mIoU" value={`${m4f.fcn.fcn8.miou_pct}%`} sub={`PixelAcc ${m4f.fcn.fcn8.pixel_acc_pct}%`} accent="cobalt" />
                <MetricTile label="DeepLabv3 mIoU" value={`${m4f.deeplab.miou_pct}%`} sub={`PixelAcc ${m4f.deeplab.pixel_acc_pct}%`} accent="signal" />
                <MetricTile label="mIoU 绝对提升" value={`+${(m4f.deeplab.miou_pct - m4f.fcn.fcn8.miou_pct).toFixed(2)}%`} sub="空洞卷积保留空间分辨率" accent="positive" />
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
                      className={`px-2 py-1 font-mono-tech text-[11px] border cursor-pointer ${
                        compareModel === mk ? 'bg-[#FF4D00] text-white border-[#161615]' : 'bg-[#FFFFFF] text-[#161615] border-[#161615]/30'
                      }`}
                    >
                      {mk.toUpperCase()}
                    </button>
                  ))}
                </div>
              </div>

              <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
                <SplitComparator
                  beforeLabel="真实标注 Ground Truth"
                  afterLabel={`${compareModel.toUpperCase()} 预测掩码`}
                  heightClass="h-64"
                  beforeContent={<img src={expImgUrl('ch4', activeVoc.gt)} alt="GT" className="w-full h-full object-cover" />}
                  afterContent={<img src={expImgUrl('ch4', activeVoc[compareModel])} alt="Pred" className="w-full h-full object-cover" />}
                />
                <SplitComparator
                  beforeLabel="FCN-8s 误差图（绿=正确，红=误分）"
                  afterLabel="DeepLabv3 误差图（边界红边明显收缩）"
                  heightClass="h-64"
                  beforeContent={<img src={expImgUrl('ch4', activeVoc.err_fcn8)} alt="FCN误差" className="w-full h-full object-cover" />}
                  afterContent={<img src={expImgUrl('ch4', activeVoc.err_deeplab)} alt="DeepLab误差" className="w-full h-full object-cover" />}
                />
              </div>
            </div>
          </BlueprintCard>

          {/* 4-H: MobileSAM 提示式通用分割 */}
          <BlueprintCard figNo="UPG. 4-H" tag="前沿基础大模型 · PPT 1.3" title="通用提示式分割模型：MobileSAM 点提示与框提示分割验证">
            <div className="space-y-4">
              <p className="text-xs sm:text-sm text-[#52514E] leading-relaxed">
                与固定预测 21 个类别的语义分割模型不同，<strong>SAM / MobileSAM（9.66M 参数）</strong>支持通过前景点（绿点）或边界框（蓝框）提示对任意目标进行零样本实例级掩码提取。
              </p>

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
                    单点提示（IoU {activeSam.point_iou_score}）
                  </button>
                  <button
                    type="button"
                    onClick={() => setSamMode('box_vis')}
                    className={`px-3 py-1 text-xs font-semibold border cursor-pointer ${
                      samMode === 'box_vis' ? 'bg-[#1D4ED8] text-white border-[#161615]' : 'bg-[#FFFFFF] text-[#161615] border-[#161615]/30'
                    }`}
                  >
                    边界框提示（IoU {activeSam.box_iou_score}）
                  </button>
                </div>
              </div>

              <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-center">
                <div className="lg:col-span-8">
                  <SplitComparator
                    beforeLabel="原始输入图像"
                    afterLabel={samMode === 'point_vis' ? 'MobileSAM 单前景点提示输出' : 'MobileSAM 边界框提示输出'}
                    heightClass="h-72"
                    beforeContent={<img src={expImgUrl('ch4', activeSam.orig)} alt="SAM原图" className="w-full h-full object-cover" />}
                    afterContent={<img src={expImgUrl('ch4', activeSam[samMode])} alt="SAM掩码" className="w-full h-full object-cover" />}
                  />
                </div>
                <div className="lg:col-span-4 space-y-3">
                  <MetricTile label="模型规格" value="MobileSAM" sub={m4f.sam.model} accent="signal" />
                  <MetricTile label="点提示预测置信 IoU" value={activeSam.point_iou_score} sub={`提示点坐标 (${activeSam.point_coord.join(', ')})`} accent="positive" />
                  <MetricTile label="框提示预测置信 IoU" value={activeSam.box_iou_score} sub={`掩码解码延迟 ${activeSam.latency_ms} ms`} accent="cobalt" />
                </div>
              </div>
            </div>
          </BlueprintCard>
        </div>
      )}
    </div>
  )
}
