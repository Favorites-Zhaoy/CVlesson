import { useState } from 'react'
import { BlueprintCard } from '../blueprint/BlueprintCard'
import { ColorMath } from '../blueprint/ColorMath'
import { SplitComparator } from '../blueprint/SplitComparator'
import { HorizontalBarList, LineChartSVG, MetricTile } from '../experiments/VisualWidgets'
import { expImgUrl } from '../../lib/api'

/* eslint-disable @typescript-eslint/no-explicit-any */
export interface Ch2Metrics {
  exp_2a: any
  exp_2b: any
  exp_2c: any
  exp_2d: any
  exp_2ef: any
  exp_2g: any
}

type SectionTab = 'basic' | 'lab' | 'upgrade'

export function Chapter2View({ data }: { data: Ch2Metrics }) {
  const [tab, setTab] = useState<SectionTab>('basic')
  // Interactive states
  const [focalF, setFocalF] = useState(50) // mm
  const [distZ, setDistZ] = useState(500)  // mm
  const [gammaIdx, setGammaIdx] = useState(2)
  const [fusionIdx, setFusionIdx] = useState(2)
  const [noiseType, setNoiseType] = useState<'gaussian_noise' | 'salt_pepper_noise'>('salt_pepper_noise')
  const [selectedFilterId, setSelectedFilterId] = useState<string>('median_3x3')
  const [gradKey, setGradKey] = useState<string>('sobel')
  const [blendScene, setBlendScene] = useState<'course' | 'exposure'>('exposure')
  const [pairIdx, setPairIdx] = useState(2)

  const imgZ = ((focalF * distZ) / Math.max(distZ - focalF, 1)).toFixed(1)
  const gammaItem = data.exp_2c.gamma_results[gammaIdx] ?? data.exp_2c.gamma_results[2]
  const fusionItem = data.exp_2c.fusion_results[fusionIdx] ?? data.exp_2c.fusion_results[2]
  const noiseRows: any[] = data.exp_2d.ablation[noiseType]
  const activeFilterRow = noiseRows.find((r) => r.id === selectedFilterId) ?? noiseRows[noiseRows.length - 1]
  const blendData = blendScene === 'course' ? data.exp_2ef.course_stitch : data.exp_2ef.exposure_blending_ablation
  const activePair = data.exp_2g.pairs[pairIdx] ?? data.exp_2g.pairs[0]

  const FLOW_STEPS = [
    { no: '01', title: '图像表示与预处理', sub: 'PPT 2.1–2.2 · 上机 1', tab: 'basic' as SectionTab },
    { no: '02', title: '空域滤波与梯度', sub: 'PPT 2.4 · 上机 2-1', tab: 'lab' as SectionTab },
    { no: '03', title: '经典局部特征', sub: 'PPT 2.3 · LBP/HOG/SIFT', tab: 'basic' as SectionTab },
    { no: '04', title: '特征匹配与拼接', sub: '拼接实例 · 上机 2-2', tab: 'lab' as SectionTab },
    { no: '05', title: '融合改进与 XFeat', sub: '金字塔融合 · CVPR 2024', tab: 'upgrade' as SectionTab },
  ]

  return (
    <div className="space-y-6">
      {/* 本章技术演进主线导览条 */}
      <div className="bp-card p-4 bg-[#FFFFFF]">
        <div className="font-mono-tech text-[10px] uppercase tracking-wider text-[#52514E] mb-3">
          CHAPTER 02 TECHNICAL FLOW // 从数字图像表示到特征匹配与图像拼接的完整处理流程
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

      {/* 三段式核心标签页：基础 + 上机 + 提升 */}
      <div className="flex flex-wrap gap-2 border-b-[1.5px] border-[#161615] pb-3">
        {[
          { id: 'basic' as SectionTab, label: '一、基础原理（PPT 2.1–2.4）', desc: '数字图像表示、成像模型与手工特征' },
          { id: 'lab' as SectionTab, label: '二、上机实验（上机 1 + 上机 2 全套）', desc: '读写/变换/融合、滤波消融、SIFT 拼接' },
          { id: 'upgrade' as SectionTab, label: '三、拓展与提升（融合改进 + XFeat）', desc: '多频段金字塔无缝拼接 & CVPR 2024 新特征对比' },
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

      {/* ==================== TAB 1: 基础原理 ==================== */}
      {tab === 'basic' && (
        <div className="space-y-6">
          <BlueprintCard figNo="EXP. 2-A" tag="PPT 2.1 – 2.2" title="数字图像表示（RGB / 灰度 / HSV）与薄透镜成像模型">
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
              <div className="lg:col-span-7 space-y-4">
                <p className="text-xs sm:text-sm text-[#52514E] leading-relaxed">
                  数字图像可分为灰度图像、彩色图像（RGB / HSV）、深度图像（RGB-D）与三维点云。根据课程 PPT 2.1 节，RGB 彩色图像转换为灰度图像可按人眼对绿光最敏感的加权公式计算；OpenCV 默认按 BGR 通道顺序读取，直接交给 Matplotlib（RGB）显示会出现红蓝通道互换。
                </p>
                <ColorMath
                  latex="\text{Gray} = 0.30\,R + 0.59\,G + 0.11\,B"
                  caption={`实测手写加权公式与 cv2.cvtColor 平均绝对误差 MAE = ${data.exp_2a.gray_manual_vs_cv_mae} (0–255)`}
                  tokens={[
                    { symbol: 'R/G/B', label: '三原色通道', meaning: '绿色权重 0.59 最高', color: 'cobalt' },
                    { symbol: 'Gray', label: '单通道灰度', meaning: '0(黑) – 255(白)', color: 'signal' },
                  ]}
                />
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                  <div>
                    <div className="font-mono-tech text-[11px] font-semibold mb-1.5">RGB 三通道分解</div>
                    <img
                      src={expImgUrl('ch2', data.exp_2a.images.rgb_channels)}
                      alt="RGB三通道"
                      className="w-full border border-[#161615]"
                    />
                  </div>
                  <div>
                    <div className="font-mono-tech text-[11px] font-semibold mb-1.5">HSV 颜色空间分解</div>
                    <img
                      src={expImgUrl('ch2', data.exp_2a.images.hsv_channels)}
                      alt="HSV三通道"
                      className="w-full border border-[#161615]"
                    />
                  </div>
                </div>
              </div>

              <div className="lg:col-span-5 space-y-4">
                <SplitComparator
                  beforeLabel="BGR 错位显示（直接 plt.imshow）"
                  afterLabel="正确 RGB 通道校准"
                  heightClass="h-56"
                  beforeContent={
                    <img
                      src={expImgUrl('ch2', data.exp_2a.images.bgr_mismatch)}
                      alt="BGR错位"
                      className="w-full h-full object-cover"
                    />
                  }
                  afterContent={
                    <img
                      src={expImgUrl('ch2', data.exp_2a.images.orig)}
                      alt="RGB正确"
                      className="w-full h-full object-cover"
                    />
                  }
                />

                {/* 薄透镜成像公式交互计算器 (PPT 2.2) */}
                <div className="bg-[#F6F4EE] border border-[#161615] p-3.5 space-y-2.5">
                  <div className="font-mono-tech text-[11px] font-bold text-[#1D4ED8]">
                    PPT 2.2 薄透镜成像几何：1/z + 1/Z = 1/f
                  </div>
                  <div className="grid grid-cols-2 gap-3 text-xs">
                    <label>
                      <span className="block font-mono-tech text-[10px] text-[#52514E]">焦距 f = {focalF} mm</span>
                      <input
                        type="range"
                        min={20}
                        max={120}
                        value={focalF}
                        onChange={(e) => setFocalF(Number(e.target.value))}
                        className="bp-slider bp-slider-cobalt mt-1"
                      />
                    </label>
                    <label>
                      <span className="block font-mono-tech text-[10px] text-[#52514E]">物距 Z = {distZ} mm</span>
                      <input
                        type="range"
                        min={150}
                        max={2000}
                        step={10}
                        value={distZ}
                        onChange={(e) => setDistZ(Number(e.target.value))}
                        className="bp-slider mt-1"
                      />
                    </label>
                  </div>
                  <div className="flex items-center justify-between bg-[#FFFFFF] border border-[#161615]/30 px-3 py-1.5 font-mono-tech text-xs">
                    <span>计算像距 z = fZ / (Z − f)</span>
                    <span className="font-bold text-[#FF4D00]">{imgZ} mm</span>
                  </div>
                </div>
              </div>
            </div>
          </BlueprintCard>

          {/* 2-B 手工特征对比：LBP / HOG / SIFT */}
          <BlueprintCard figNo="EXP. 2-B" tag="PPT 2.3" title="传统计算机视觉三类经典手工特征对比（LBP / HOG / SIFT）">
            <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
              <div className="border border-[#161615] bg-[#FFFFFF] p-3.5 space-y-2.5">
                <div className="flex items-center justify-between">
                  <span className="font-mono-tech text-xs font-bold text-[#1D4ED8]">1. LBP 局部二值模式</span>
                  <span className="font-mono-tech text-[10px] px-1.5 py-0.5 bg-[#ECE8DD]">纹理明暗关系</span>
                </div>
                <img src={expImgUrl('ch2', data.exp_2b.lbp.image)} alt="LBP特征" className="w-full h-52 object-cover border border-[#161615]" />
                <p className="text-xs text-[#52514E] leading-relaxed">
                  只比较中心像素与邻域的明暗大小关系，将 256 种模式按 0/1 跳变次数归约为 58 种均衡模式 + 1 类非均衡模式，对单调光照变化具有良好鲁棒性。
                </p>
              </div>

              <div className="border border-[#161615] bg-[#FFFFFF] p-3.5 space-y-2.5">
                <div className="flex items-center justify-between">
                  <span className="font-mono-tech text-xs font-bold text-[#1D4ED8]">2. HOG 方向梯度直方图</span>
                  <span className="font-mono-tech text-[10px] px-1.5 py-0.5 bg-[#ECE8DD]">
                    {data.exp_2b.hog.standard_64x128_dim} 维
                  </span>
                </div>
                <img src={expImgUrl('ch2', data.exp_2b.hog.image)} alt="HOG特征" className="w-full h-52 object-cover border border-[#161615]" />
                <p className="text-xs text-[#52514E] leading-relaxed">
                  将 180° 梯度方向划分为 9 个区间，64×128 窗口划分 8×16 子块、每 2×2 子块（36 维）滑动归一化得到 7×15×36 = <strong>3780 维</strong>轮廓描述子。
                </p>
              </div>

              <div className="border border-[#161615] bg-[#FFFFFF] p-3.5 space-y-2.5">
                <div className="flex items-center justify-between">
                  <span className="font-mono-tech text-xs font-bold text-[#FF4D00]">3. SIFT 尺度不变特征</span>
                  <span className="font-mono-tech text-[10px] px-1.5 py-0.5 bg-[#ECE8DD]">
                    {data.exp_2b.sift.num_keypoints} 点 · 128D
                  </span>
                </div>
                <img src={expImgUrl('ch2', data.exp_2b.sift.image)} alt="SIFT特征" className="w-full h-52 object-cover border border-[#161615]" />
                <p className="text-xs text-[#52514E] leading-relaxed">
                  经 DoG 多尺度极值检测、36-bin 主方向分配与 4×4×8 = <strong>128 维</strong>旋转归一化描述子构建，具备尺度与旋转不变性，是图像配准与拼接的核心特征。
                </p>
              </div>
            </div>
          </BlueprintCard>
        </div>
      )}

      {/* ==================== TAB 2: 上机实验 (上机1 + 上机2) ==================== */}
      {tab === 'lab' && (
        <div className="space-y-6">
          {/* 上机 1：压缩、插值、Gamma/LUT、几何、融合 */}
          <BlueprintCard figNo="LAB 01" tag="上机 1 全套" title="图像压缩、插值缩放、灰度/伽马变换、仿射变换与跨分辨率融合">
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
              {/* 左侧：JPEG 压缩曲线 & q=5 vs q=95 对比 */}
              <div className="lg:col-span-6 space-y-4">
                <LineChartSVG
                  title="JPEG 压缩质量参数与图像保真度 (PSNR dB)"
                  yLabel="PSNR (dB)"
                  xLabel="JPEG Quality (5–95)"
                  series={[
                    {
                      name: 'PSNR (dB)',
                      color: '#1D4ED8',
                      values: data.exp_2c.jpeg_stats.map((s: any) => ({ x: s.quality, y: s.psnr })),
                    },
                  ]}
                />
                <SplitComparator
                  beforeLabel={`JPEG Q=5 (${data.exp_2c.jpeg_stats[0].size_kb} KB, 24.18 dB)`}
                  afterLabel={`JPEG Q=95 (${data.exp_2c.jpeg_stats[4].size_kb} KB, 39.55 dB)`}
                  heightClass="h-52"
                  beforeContent={<img src={expImgUrl('ch2', data.exp_2c.images.jpeg_q5)} alt="JPEG Q5" className="w-full h-full object-cover" />}
                  afterContent={<img src={expImgUrl('ch2', data.exp_2c.images.jpeg_q95)} alt="JPEG Q95" className="w-full h-full object-cover" />}
                />
                <div>
                  <div className="font-mono-tech text-[11px] font-semibold mb-1.5">
                    4 种缩放插值方式局部细节对比（rice.png）
                  </div>
                  <img src={expImgUrl('ch2', data.exp_2c.images.interp_compare)} alt="插值对比" className="w-full border border-[#161615]" />
                </div>
              </div>

              {/* 右侧：Gamma 交互 + 跨分辨率融合滑块 + 几何仿射 */}
              <div className="lg:col-span-6 space-y-4">
                <div className="bg-[#F6F4EE] border border-[#161615] p-3.5 space-y-3">
                  <div className="flex items-center justify-between">
                    <span className="font-mono-tech text-xs font-bold text-[#161615]">
                      灰度伽马变换对比（pout.tif，s = r^γ）
                    </span>
                    <span className="font-mono-tech text-xs font-bold text-[#FF4D00]">
                      γ = {gammaItem.gamma}（均值 {gammaItem.mean}）
                    </span>
                  </div>
                  <div className="flex gap-1.5">
                    {data.exp_2c.gamma_results.map((g: any, idx: number) => (
                      <button
                        key={g.gamma}
                        type="button"
                        onClick={() => setGammaIdx(idx)}
                        className={`flex-1 py-1 font-mono-tech text-xs border cursor-pointer ${
                          idx === gammaIdx ? 'bg-[#161615] text-[#F6F4EE] border-[#161615]' : 'bg-[#FFFFFF] text-[#161615] border-[#161615]/30'
                        }`}
                      >
                        γ={g.gamma}
                      </button>
                    ))}
                  </div>
                  <div className="grid grid-cols-2 gap-3 items-center">
                    <img src={expImgUrl('ch2', gammaItem.image)} alt="Gamma" className="w-full h-40 object-contain bg-[#FFFFFF] border border-[#161615]" />
                    <div className="bg-[#FFFFFF] border border-[#161615] p-2 h-40 flex flex-col justify-between">
                      <span className="font-mono-tech text-[10px] text-[#52514E]">16-bin 灰度直方图分布</span>
                      <div className="flex items-end gap-0.5 h-28">
                        {gammaItem.hist16.map((v: number, i: number) => {
                          const maxH = Math.max(...gammaItem.hist16, 1)
                          return (
                            <div
                              key={i}
                              className="flex-1 bg-[#1D4ED8]"
                              style={{ height: `${Math.max(3, (v / maxH) * 100)}%` }}
                            />
                          )
                        })}
                      </div>
                    </div>
                  </div>
                </div>

                {/* 不同分辨率图像自适应融合 */}
                <div className="bg-[#F6F4EE] border border-[#161615] p-3.5 space-y-2.5">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-mono-tech font-bold">
                      不同分辨率图像融合（{data.exp_2c.fusion_orig_shapes.fusion1.slice(0, 2).join('×')} 与 {data.exp_2c.fusion_orig_shapes.fusion2.slice(0, 2).join('×')} → 对齐 {data.exp_2c.fusion_orig_shapes.aligned.slice(0, 2).join('×')}）
                    </span>
                    <span className="font-mono-tech font-bold text-[#FF4D00]">α = {fusionItem.alpha}</span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={data.exp_2c.fusion_results.length - 1}
                    value={fusionIdx}
                    onChange={(e) => setFusionIdx(Number(e.target.value))}
                    className="bp-slider"
                  />
                  <img src={expImgUrl('ch2', fusionItem.image)} alt="图像融合" className="w-full h-40 object-contain bg-[#FFFFFF] border border-[#161615]" />
                </div>

                <div>
                  <div className="font-mono-tech text-[11px] font-semibold mb-1.5">
                    几何变换与 3 点仿射变换结果
                  </div>
                  <img src={expImgUrl('ch2', data.exp_2c.images.geometric_grid)} alt="几何变换" className="w-full border border-[#161615]" />
                </div>
              </div>
            </div>
          </BlueprintCard>

          {/* 上机 2-1：空域滤波去噪消融 + 微分梯度算子 */}
          <BlueprintCard figNo="LAB 02.1" tag="上机 2 · 练习 1" title="空域去噪滤波消融（PSNR / SSIM）与五类微分梯度算子对比">
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
              <div className="lg:col-span-7 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex gap-2">
                    <button
                      type="button"
                      onClick={() => {
                        setNoiseType('gaussian_noise')
                        setSelectedFilterId('gaussian_5x5')
                      }}
                      className={`px-3 py-1 text-xs font-semibold border cursor-pointer ${
                        noiseType === 'gaussian_noise' ? 'bg-[#1D4ED8] text-white border-[#161615]' : 'bg-[#F6F4EE] text-[#161615] border-[#161615]/40'
                      }`}
                    >
                      高斯噪声 (σ=20)
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setNoiseType('salt_pepper_noise')
                        setSelectedFilterId('median_3x3')
                      }}
                      className={`px-3 py-1 text-xs font-semibold border cursor-pointer ${
                        noiseType === 'salt_pepper_noise' ? 'bg-[#FF4D00] text-white border-[#161615]' : 'bg-[#F6F4EE] text-[#161615] border-[#161615]/40'
                      }`}
                    >
                      椒盐噪声 (5%)
                    </button>
                  </div>
                  <span className="font-mono-tech text-[10px] text-[#52514E]">
                    手动 getGaussianKernel 误差 MAE = {data.exp_2d.gauss_kernel_manual_vs_cv_mae}
                  </span>
                </div>

                <SplitComparator
                  beforeLabel={`含噪输入 (${noiseRows[0].psnr} dB)`}
                  afterLabel={`${activeFilterRow.name} (${activeFilterRow.psnr} dB / SSIM ${activeFilterRow.ssim})`}
                  heightClass="h-60"
                  beforeContent={<img src={expImgUrl('ch2', noiseRows[0].image)} alt="含噪图" className="w-full h-full object-cover" />}
                  afterContent={<img src={expImgUrl('ch2', activeFilterRow.image)} alt="去噪图" className="w-full h-full object-cover" />}
                />

                <div className="flex flex-wrap gap-1.5">
                  {noiseRows.slice(1).map((r) => (
                    <button
                      key={r.id}
                      type="button"
                      onClick={() => setSelectedFilterId(r.id)}
                      className={`px-2.5 py-1 text-xs border cursor-pointer ${
                        r.id === activeFilterRow.id
                          ? 'bg-[#161615] text-[#F6F4EE] border-[#161615]'
                          : 'bg-[#FFFFFF] text-[#161615] border-[#161615]/30 hover:bg-[#F6F4EE]'
                      }`}
                    >
                      {r.name} ({r.psnr} dB)
                    </button>
                  ))}
                </div>
              </div>

              <div className="lg:col-span-5 space-y-4">
                <div className="bg-[#FFFFFF] border border-[#161615] p-3.5">
                  <div className="font-mono-tech text-xs font-bold mb-3">
                    定量去噪性能对比（PSNR dB，越高越好）
                  </div>
                  <HorizontalBarList
                    unit=" dB"
                    maxVal={36}
                    items={noiseRows.map((r) => ({
                      label: r.name,
                      value: r.psnr,
                      sub: `SSIM ${r.ssim}`,
                      highlight: r.psnr === Math.max(...noiseRows.map((x) => x.psnr)),
                    }))}
                  />
                </div>

                <div className="bg-[#F6F4EE] border border-[#161615] p-3.5 space-y-2.5">
                  <div className="font-mono-tech text-xs font-bold">一阶与二阶微分梯度算子对比</div>
                  <div className="flex flex-wrap gap-1">
                    {[
                      ['roberts', 'Roberts'],
                      ['prewitt', 'Prewitt'],
                      ['sobel', 'Sobel'],
                      ['scharr', 'Scharr'],
                      ['laplacian', 'Laplacian (k=3)'],
                    ].map(([k, label]) => (
                      <button
                        key={k}
                        type="button"
                        onClick={() => setGradKey(k)}
                        className={`px-2 py-1 font-mono-tech text-[11px] border cursor-pointer ${
                          gradKey === k ? 'bg-[#1D4ED8] text-white border-[#161615]' : 'bg-[#FFFFFF] text-[#161615] border-[#161615]/30'
                        }`}
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                  <img
                    src={expImgUrl('ch2', data.exp_2d.grad_images[gradKey])}
                    alt={gradKey}
                    className="w-full h-44 object-contain bg-[#161615] border border-[#161615]"
                  />
                </div>
              </div>
            </div>
          </BlueprintCard>

          {/* 上机 2-2：SIFT DoG 金字塔、Eiffel 匹配与课程图像拼接 */}
          <BlueprintCard figNo="LAB 02.2" tag="上机 2 · 练习 2" title="SIFT 尺度空间、RANSAC 特征点匹配与课程图像拼接流程">
            <div className="space-y-5">
              <div>
                <div className="font-mono-tech text-xs font-bold mb-2">
                  1. DoG（高斯差分）多尺度空间极值响应（Eiffel_1.jpg）
                </div>
                <img src={expImgUrl('ch2', data.exp_2ef.course_stitch.dog_image)} alt="DoG金字塔" className="w-full border border-[#161615]" />
              </div>

              <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
                <div className="lg:col-span-7 space-y-2">
                  <div className="font-mono-tech text-xs font-bold">
                    2. 课程拼接图像对（in1.png + in2.png）RANSAC 内点（绿）与外点（红）筛选
                  </div>
                  <img src={expImgUrl('ch2', data.exp_2ef.course_stitch.match_image)} alt="拼接特征匹配" className="w-full border border-[#161615]" />
                </div>

                <div className="lg:col-span-5 space-y-3">
                  <div className="grid grid-cols-2 gap-2.5">
                    <MetricTile label="Ratio 过滤匹配对" value={data.exp_2ef.course_stitch.ratio_matches} />
                    <MetricTile
                      label="RANSAC 内点数"
                      value={`${data.exp_2ef.course_stitch.ransac_inliers} (${data.exp_2ef.course_stitch.inlier_ratio_pct}%)`}
                      accent="positive"
                    />
                  </div>

                  <div className="bg-[#F6F4EE] border border-[#161615] p-3">
                    <div className="font-mono-tech text-[10px] font-bold text-[#1D4ED8] mb-1.5">
                      RANSAC 估计的单应性矩阵 H (3×3)
                    </div>
                    <div className="grid grid-cols-3 gap-1 font-mono-tech text-[11px]">
                      {data.exp_2ef.course_stitch.homography.flat().map((v: number, i: number) => (
                        <div key={i} className="bg-[#FFFFFF] border border-[#161615]/25 px-1.5 py-1 text-right">
                          {v}
                        </div>
                      ))}
                    </div>
                  </div>

                  <div>
                    <div className="font-mono-tech text-[11px] font-semibold mb-1">
                      3. 透视变换 + 重叠区均值融合结果（教材基线）
                    </div>
                    <img
                      src={expImgUrl('ch2', data.exp_2ef.course_stitch.average_img)}
                      alt="课程拼接均值结果"
                      className="w-full border border-[#161615]"
                    />
                  </div>
                </div>
              </div>
            </div>
          </BlueprintCard>
        </div>
      )}

      {/* ==================== TAB 3: 拓展与提升 ==================== */}
      {tab === 'upgrade' && (
        <div className="space-y-6">
          {/* 2-F: 融合算法改进 */}
          <BlueprintCard figNo="UPG. 2-F" tag="算法改进" title="图像拼接融合改进：重叠区均值融合 → 距离羽化 → 多频段拉普拉斯金字塔融合">
            <div className="space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <p className="text-xs sm:text-sm text-[#52514E] max-w-3xl">
                  课件基线在重叠区域采用像素均值融合，当两幅图像存在曝光差异或轻微配准误差时，边界处会出现明显亮度阶跃线。通过引入<strong>距离变换羽化（Feathering）</strong>与<strong>5 层拉普拉斯金字塔多频段融合（Multi-Band Blending）</strong>，低频平滑过渡亮度、高频保留细节纹理，接缝梯度突变显著降低。
                </p>
                <div className="flex gap-1.5 shrink-0">
                  <button
                    type="button"
                    onClick={() => setBlendScene('exposure')}
                    className={`px-3 py-1.5 text-xs font-semibold border cursor-pointer ${
                      blendScene === 'exposure' ? 'bg-[#FF4D00] text-white border-[#161615]' : 'bg-[#F6F4EE] text-[#161615] border-[#161615]/40'
                    }`}
                  >
                    曝光差异场景（痛点对比）
                  </button>
                  <button
                    type="button"
                    onClick={() => setBlendScene('course')}
                    className={`px-3 py-1.5 text-xs font-semibold border cursor-pointer ${
                      blendScene === 'course' ? 'bg-[#1D4ED8] text-white border-[#161615]' : 'bg-[#F6F4EE] text-[#161615] border-[#161615]/40'
                    }`}
                  >
                    课程原图 (in1 + in2)
                  </button>
                </div>
              </div>

              <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-center">
                <div className="lg:col-span-8">
                  <SplitComparator
                    beforeLabel={`均值融合基线（接缝梯度 ${blendData.seam_gradient.average}）`}
                    afterLabel={`多频段金字塔融合（接缝梯度 ${blendData.seam_gradient.multiband}）`}
                    heightClass="h-72"
                    beforeContent={<img src={expImgUrl('ch2', blendData.average_img)} alt="均值融合" className="w-full h-full object-contain bg-[#161615]" />}
                    afterContent={<img src={expImgUrl('ch2', blendData.multiband_img)} alt="多频段融合" className="w-full h-full object-contain bg-[#161615]" />}
                  />
                </div>
                <div className="lg:col-span-4 space-y-3">
                  <div className="bg-[#F6F4EE] border border-[#161615] p-4">
                    <div className="font-mono-tech text-xs font-bold mb-3">
                      接缝区域水平梯度突变（越低越平滑）
                    </div>
                    <HorizontalBarList
                      unit=""
                      items={[
                        { label: '教材基线：重叠区均值融合', value: blendData.seam_gradient.average, color: '#F43F5E' },
                        { label: '改进一：距离变换羽化融合', value: blendData.seam_gradient.feather, color: '#1D4ED8' },
                        { label: '改进二：多频段拉普拉斯金字塔', value: blendData.seam_gradient.multiband, highlight: true, color: '#10B981' },
                      ]}
                    />
                  </div>
                  <div className="text-xs text-[#52514E] bg-[#FFFFFF] border border-[#161615]/30 p-3 leading-relaxed">
                    结论：多频段金字塔融合使接缝突变强度降低{' '}
                    <strong className="text-[#059669]">
                      {(((blendData.seam_gradient.average - blendData.seam_gradient.multiband) / blendData.seam_gradient.average) * 100).toFixed(1)}%
                    </strong>
                    ，有效消除曝光跳变痕迹。
                  </div>
                </div>
              </div>
            </div>
          </BlueprintCard>

          {/* 2-G: 传统 SIFT vs 前沿 XFeat (CVPR 2024) */}
          <BlueprintCard figNo="UPG. 2-G" tag="前沿特征对比 · CVPR 2024" title="传统手工特征（SIFT）与轻量深度学习特征（XFeat）实测对照">
            <div className="space-y-4">
              <div className="flex flex-wrap gap-2">
                {data.exp_2g.pairs.map((p: any, idx: number) => (
                  <button
                    key={p.id}
                    type="button"
                    onClick={() => setPairIdx(idx)}
                    className={`px-3 py-1.5 text-xs font-semibold border cursor-pointer ${
                      idx === pairIdx
                        ? 'bg-[#161615] text-[#F6F4EE] border-[#161615] shadow-[2px_2px_0_0_#FF4D00]'
                        : 'bg-[#F6F4EE] text-[#161615] border-[#161615]/35 hover:border-[#161615]'
                    }`}
                  >
                    {p.title}
                  </button>
                ))}
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
                <div className="border-[1.5px] border-[#1D4ED8] bg-[#FFFFFF] p-3.5 space-y-3">
                  <div className="flex items-center justify-between">
                    <span className="font-mono-tech text-xs font-bold text-[#1D4ED8]">
                      传统基线：SIFT (OpenCV)
                    </span>
                    <span className="font-mono-tech text-xs font-bold">
                      {activePair.sift.inliers} 内点 · {activePair.sift.time_ms} ms
                    </span>
                  </div>
                  <img src={expImgUrl('ch2', activePair.sift.image)} alt="SIFT匹配" className="w-full border border-[#161615]" />
                  <div className="grid grid-cols-3 gap-2">
                    <MetricTile label="RANSAC 内点" value={activePair.sift.inliers} accent="cobalt" />
                    <MetricTile label="内点率" value={`${activePair.sift.inlier_ratio_pct}%`} />
                    <MetricTile
                      label="重投影误差"
                      value={activePair.sift.reproj_err_px !== null ? `${activePair.sift.reproj_err_px} px` : '无真值'}
                    />
                  </div>
                </div>

                <div className="border-[1.5px] border-[#FF4D00] bg-[#FFFFFF] p-3.5 space-y-3">
                  <div className="flex items-center justify-between">
                    <span className="font-mono-tech text-xs font-bold text-[#FF4D00]">
                      前沿方法：XFeat (CVPR 2024 · GPU)
                    </span>
                    <span className="font-mono-tech text-xs font-bold">
                      {activePair.xfeat.inliers} 内点 · {activePair.xfeat.time_ms} ms
                    </span>
                  </div>
                  <img src={expImgUrl('ch2', activePair.xfeat.image)} alt="XFeat匹配" className="w-full border border-[#161615]" />
                  <div className="grid grid-cols-3 gap-2">
                    <MetricTile label="RANSAC 内点" value={activePair.xfeat.inliers} accent="signal" />
                    <MetricTile label="内点率" value={`${activePair.xfeat.inlier_ratio_pct}%`} />
                    <MetricTile
                      label="重投影误差"
                      value={activePair.xfeat.reproj_err_px !== null ? `${activePair.xfeat.reproj_err_px} px` : '无真值'}
                    />
                  </div>
                </div>
              </div>

              <div className="bg-[#F6F4EE] border-l-4 border-l-[#FF4D00] border-y border-r border-[#161615] p-3.5 text-xs text-[#161615] leading-relaxed">
                <strong>实验分析：</strong>
                在大视角透视畸变和暗光非线性光照剧变场景下，XFeat 依靠卷积网络学习到的高层局部特征，内点数量达到 SIFT 的{' '}
                <strong>1.6× 至 4.8×</strong>，且推理延迟更低（5.5–11.7 ms）；而 SIFT 在光照充足区域的亚像素极值定位精度仍具优势（重投影误差 0.24–0.54 px），二者体现了传统几何精度与深度鲁棒性的互补。
              </div>
            </div>
          </BlueprintCard>
        </div>
      )}
    </div>
  )
}
