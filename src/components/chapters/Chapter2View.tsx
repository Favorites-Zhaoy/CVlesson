import { ChapterKnowledgeDeck } from './ChapterKnowledgeDeck'
import { useState } from 'react'
import { BlueprintCard } from '../blueprint/BlueprintCard'
import { ColorMath } from '../blueprint/ColorMath'
import { SplitComparator } from '../blueprint/SplitComparator'
import { HorizontalBarList, LineChartSVG, MetricTile } from '../experiments/VisualWidgets'
import { expImgUrl } from '../../lib/api'
import type { SubpixelAblation, SubpixelMethod } from '../../types/advancedExperiments'
import { Ch2LiveLab } from '../live/Ch2LiveLab'
import type { BackendProps } from '../live/LiveStatusBanner'
import { AnalysisNote, DataTable, Figure, pct, pp } from './ChapterKit'

/* eslint-disable @typescript-eslint/no-explicit-any */
interface MatchBenchmarkStats {
  matches: number
  inliers: number
  inlier_ratio_pct: number
  time_ms: number
  image: string
  reproj_err_px: number | null
}

interface MatchBenchmark {
  device: string
  pairs: Array<{ id: string; title: string; sift: MatchBenchmarkStats; xfeat: MatchBenchmarkStats }>
}

export interface Ch2Metrics {
  exp_2a: any
  exp_2b: any
  exp_2c: any
  exp_2d: any
  exp_2ef: any
  exp_2g: MatchBenchmark
  exp_2h_subpixel?: SubpixelAblation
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

export function Chapter2View({ data, backend, onRecheckBackend }: { data: Ch2Metrics } & BackendProps) {
  const [tab, setTab] = useState<SectionTab>('basic')
  const [gammaIdx, setGammaIdx] = useState(2)
  const [fusionIdx, setFusionIdx] = useState(2)
  const [noiseType, setNoiseType] = useState<'gaussian_noise' | 'salt_pepper_noise'>('salt_pepper_noise')
  const [selectedFilterId, setSelectedFilterId] = useState<string>('median_3x3')
  const [gradKey, setGradKey] = useState<string>('sobel')
  const [blendScene, setBlendScene] = useState<'course' | 'exposure'>('exposure')
  const [pairIdx, setPairIdx] = useState(2)

  const gammaItem = data.exp_2c.gamma_results[gammaIdx] ?? data.exp_2c.gamma_results[2]
  const fusionItem = data.exp_2c.fusion_results[fusionIdx] ?? data.exp_2c.fusion_results[2]
  const noiseRows: any[] = data.exp_2d.ablation[noiseType]
  const activeFilterRow = noiseRows.find((r) => r.id === selectedFilterId) ?? noiseRows[noiseRows.length - 1]
  const blendData = blendScene === 'course' ? data.exp_2ef.course_stitch : data.exp_2ef.exposure_blending_ablation
  const activePair = data.exp_2g.pairs[pairIdx] ?? data.exp_2g.pairs[0]

  const GRAD_META: Record<string, { label: string; kernel: string; note: string }> = {
    roberts: {
      label: 'Roberts 算子',
      kernel: '2×2 交叉差分 [[-1, 0], [0, 1]]',
      note: '对陡峭低噪声图像及 ±45° 边缘响应较快，但模板较小、抗噪性弱，提取的边缘线条偏粗且定位精度相对较差。',
    },
    prewitt: {
      label: 'Prewitt 算子',
      kernel: '3×3 均匀差分（水平/垂直等权 ±1）',
      note: '3×3 模板使水平与垂直方向边缘比 Roberts 更连续，适合灰度渐变图像，但未区分近邻与角点像素的距离权重。',
    },
    sobel: {
      label: 'Sobel 算子',
      kernel: '3×3 中心加权差分（权重 1-2-1）',
      note: '结合了高斯平滑权重与一阶微分求导，距离中心越近权重越大，在噪声较多时抗噪性与边缘定位综合表现稳健。',
    },
    scharr: {
      label: 'Scharr 算子',
      kernel: '3×3 优化加权（权重 3-10-3）',
      note: 'OpenCV 对 3×3 Sobel 的近似旋转不变优化版本，在斜向边缘和弱对比度纹理处能提供更细腻的梯度响应。',
    },
    laplacian: {
      label: 'Laplacian 算子 (k=3)',
      kernel: '二阶微分模板（四邻域 / 八邻域）',
      note: '对噪声较敏感且易在边缘两侧产生双像素响应，较少单独用于边缘提取，工程上常用于图像高频细节锐化增强。',
    },
  }

  return (
    <div className="space-y-6">
      {/* 三段式核心标签页：基础 + 上机 + 提升 */}
      <div className="flex flex-wrap gap-2 border-b-[1.5px] border-[#161615] pb-3">
        {[
          { id: 'basic' as SectionTab, label: '01 / 基础原理', desc: '数字图像表示与三类经典手工特征' },
          { id: 'lab' as SectionTab, label: '02 / 上机实验（上机 1 · 上机 2）', desc: '读写/变换/融合、滤波梯度、SIFT 拼接' },
          { id: 'upgrade' as SectionTab, label: '03 / 改进与对比（多频段融合 · XFeat · 亚像素精修）', desc: '比较接缝梯度、匹配鲁棒性与亚像素定位精度' },
          { id: 'live' as SectionTab, label: '04 / 实时实验台', desc: '智能文档扫描矫正与交互式全景拼接' },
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
          <BlueprintCard figNo="原理 2.1" tag="颜色空间" title="数字图像表示：灰度、RGB 与 HSV 颜色空间">
            <div className="space-y-6">
              {/* 上行：左理论与公式 + 右 BGR/RGB 分屏对比（高度严格对齐） */}
              <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
                <div className="lg:col-span-7 flex flex-col justify-between gap-4">
                  <p className="text-xs sm:text-sm text-[#52514E] leading-relaxed">
                    数字图像在计算机中以像素矩阵形式存储：灰度图为单通道强度矩阵（0–255），彩色图常用 RGB 三原色通道或更贴近人眼感知的 HSV（色调 H、饱和度 S、明度 V）表示。按课件公式对 RGB 加权平均可转换为灰度图，降低后续特征计算量。
                  </p>
                  <ColorMath
                    latex="\text{Gray} = 0.30\,R + 0.59\,G + 0.11\,B"
                    caption={`手写加权公式与 OpenCV cv2.cvtColor 平均绝对误差 MAE = ${data.exp_2a.gray_manual_vs_cv_mae}（0–255 级）`}
                    tokens={[
                      { symbol: '0.59 G', label: '绿色权重最高', meaning: '符合人眼视锥细胞对绿光最敏感的特性', color: 'cobalt' },
                      { symbol: 'Gray', label: '单通道灰度', meaning: '消除色度冗余，保留亮度与结构信息', color: 'signal' },
                    ]}
                  />
                  <AnalysisNote>
                    <li>RGB 三通道同时混杂了颜色与光照亮度（肤色在 R 通道最亮、B 通道偏暗），易受光照变化干扰；而 HSV 将色相（H）与明度（V）解耦，更适合颜色分割。</li>
                    <li>此外，OpenCV 读取图像默认为 BGR 顺序，用 Matplotlib 显示前须执行 BGR→RGB 转换，否则红蓝通道互换导致肤色偏蓝。</li>
                  </AnalysisNote>
                </div>

                <div className="lg:col-span-5 flex flex-col justify-center">
                  <SplitComparator
                    beforeLabel="BGR 错位（直接 plt.imshow）"
                    afterLabel="RGB 校准（cvtColor 转换后）"
                    heightClass="h-72"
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
                </div>
              </div>

              {/* 下行：RGB 与 HSV 通道分解均采用舒展宽幅容器，且统一子图视觉高度 */}
              <div className="pt-4 border-t border-[#161615]/15 space-y-5">
                <div className="space-y-2">
                  <div className="flex items-center justify-between">
                    <span className="font-mono-tech text-xs font-bold text-[#161615]">
                      1. RGB 三通道分解（原图 + R / G / B 分量）
                    </span>
                    <span className="font-mono-tech text-[10px] text-[#52514E]">
                      输入尺寸 {data.exp_2a.image_shape.join(' × ')}
                    </span>
                  </div>
                  <div className="bg-[#FFFFFF] border border-[#161615] p-3 flex justify-center">
                    <img
                      src={expImgUrl('ch2', data.exp_2a.images.rgb_channels)}
                      alt="RGB三通道"
                      className="w-full max-h-60 object-contain"
                    />
                  </div>
                </div>

                <div className="space-y-2">
                  <div className="flex items-center justify-between">
                    <span className="font-mono-tech text-xs font-bold text-[#161615]">
                      2. HSV 颜色空间分解（色调 Hue / 饱和度 Saturation / 明度 Value）
                    </span>
                    <span className="font-mono-tech text-[10px] text-[#52514E]">
                      将色调、饱和度与明度解耦，便于不同光照条件下的颜色分析
                    </span>
                  </div>
                  <div className="bg-[#FFFFFF] border border-[#161615] p-3 flex justify-center">
                    <img
                      src={expImgUrl('ch2', data.exp_2a.images.hsv_channels)}
                      alt="HSV三通道"
                      className="h-56 sm:h-60 w-auto max-w-full object-contain"
                    />
                  </div>
                </div>
              </div>
            </div>
          </BlueprintCard>

          {/* 2-B 手工特征对比：LBP / HOG / SIFT */}
          <BlueprintCard figNo="原理 2.2" tag="局部特征" title="传统计算机视觉三类经典手工特征对比（LBP / HOG / SIFT）">
            <div className="space-y-4">
              <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
                <div className="border border-[#161615] bg-[#FFFFFF] p-3.5 space-y-2.5 flex flex-col">
                  <div className="flex items-center justify-between">
                    <span className="font-mono-tech text-xs font-bold text-[#1D4ED8]">1. LBP 局部二值模式</span>
                    <span className="font-mono-tech text-[10px] px-1.5 py-0.5 bg-[#ECE8DD]">纹理明暗关系</span>
                  </div>
                  <img src={expImgUrl('ch2', data.exp_2b.lbp.image)} alt="LBP特征" className="w-full aspect-square object-cover border border-[#161615]" />
                  <p className="text-xs text-[#52514E] leading-relaxed">
                    比较中心像素与 8 邻域的明暗关系，将 256 种模式按 0/1 跳变次数归约为 58 种均衡模式 + 1 类非均衡模式，不统计梯度强度与方向。
                  </p>
                </div>

                <div className="border border-[#161615] bg-[#FFFFFF] p-3.5 space-y-2.5 flex flex-col">
                  <div className="flex items-center justify-between">
                    <span className="font-mono-tech text-xs font-bold text-[#1D4ED8]">2. HOG 方向梯度直方图</span>
                    <span className="font-mono-tech text-[10px] px-1.5 py-0.5 bg-[#ECE8DD]">
                      {data.exp_2b.hog.standard_64x128_dim} 维
                    </span>
                  </div>
                  <img src={expImgUrl('ch2', data.exp_2b.hog.image)} alt="HOG特征" className="w-full aspect-square object-cover border border-[#161615]" />
                  <p className="text-xs text-[#52514E] leading-relaxed">
                    将 180° 梯度方向划分为 9 个区间，64×128 窗口划为 8×16 子块，每 2×2 子块滑动归一化，拼出 7×15×36 = <strong>3780 维</strong>轮廓特征。
                  </p>
                </div>

                <div className="border border-[#161615] bg-[#FFFFFF] p-3.5 space-y-2.5 flex flex-col">
                  <div className="flex items-center justify-between">
                    <span className="font-mono-tech text-xs font-bold text-[#FF4D00]">3. SIFT 尺度不变特征</span>
                    <span className="font-mono-tech text-[10px] px-1.5 py-0.5 bg-[#ECE8DD]">
                      {data.exp_2b.sift.num_keypoints} 点 · 128D
                    </span>
                  </div>
                  <img src={expImgUrl('ch2', data.exp_2b.sift.image)} alt="SIFT特征" className="w-full aspect-square object-cover border border-[#161615]" />
                  <p className="text-xs text-[#52514E] leading-relaxed">
                    通过 DoG 多尺度极值检测、36 区间主方向分配与 4×4×8 = <strong>128 维</strong>描述子构建，使局部关键点兼具尺度与旋转不变性。
                  </p>
                </div>
              </div>

              <AnalysisNote>
                <li>三类手工特征针对的视觉线索各不相同：<strong>LBP</strong> 保留了帽檐羽毛与皮肤的局部纹理，对单调光照变化不敏感。</li>
                <li><strong>HOG</strong> 突出人物外轮廓与边缘走向，适合行人等目标检测。</li>
                <li><strong>SIFT</strong> 自动定位在眼角、帽饰等 {data.exp_2b.sift.num_keypoints} 处稳定角点上（圆半径表尺度、射线表主方向），最适合跨视角图像匹配与拼接。</li>
              </AnalysisNote>
            </div>
          </BlueprintCard>
          <ChapterKnowledgeDeck chapter="ch2" />
        </div>
      )}

      {/* ==================== TAB 2: 上机实验 (拆分为舒展的四张独立实验卡) ==================== */}
      {tab === 'lab' && (
        <div className="space-y-6">
          {/* 上机 1 · 练习 1：图像读写、压缩编码与缩放插值 */}
          <BlueprintCard figNo="上机 2.1" tag="上机 1 · 练习 1" title="图像读写、压缩编码质量与缩放插值对比">
            <div className="space-y-5">
              <PrincipleNote title="上机 1-1 原理要点">
                使用 <code>cv2.imread(path, flag)</code> 按彩色（1）/ 灰度（0）/ 含透明通道（-1）读取图像；保存时 <code>cv2.imwrite</code> 通过 <code>IMWRITE_JPEG_QUALITY</code>（0–100，有损）与 <code>IMWRITE_PNG_COMPRESSION</code>（0–9，无损）调节压缩体积；缩放时 <code>cv2.resize</code> 依赖 <code>interpolation</code> 算法对目标网格重新计算像素值。
              </PrincipleNote>

              {/* 对称 6/6：JPEG 压缩曲线 vs Q=5/Q=95 对比 */}
              <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
                <div className="lg:col-span-6 flex flex-col justify-between gap-3">
                  <LineChartSVG
                    title="JPEG 压缩质量参数与图像保真度 (PSNR dB)"
                    yLabel="PSNR (dB)"
                    xLabel="JPEG Quality (5–95)"
                    height={220}
                    series={[
                      {
                        name: 'PSNR (dB)',
                        color: '#1D4ED8',
                        values: data.exp_2c.jpeg_stats.map((s: any) => ({ x: s.quality, y: s.psnr })),
                      },
                    ]}
                  />
                  <div className="flex flex-wrap items-center gap-2 font-mono-tech text-[11px] text-[#52514E] bg-[#F6F4EE] border border-[#161615]/30 px-3 py-2">
                    <span className="font-bold text-[#161615]">PNG 无损压缩体积：</span>
                    {data.exp_2c.png_stats.map((p: any) => (
                      <span key={p.level} className="px-2 py-0.5 bg-[#FFFFFF] border border-[#161615]/25 text-[#161615]">
                        级别 {p.level} · {p.size_kb} KB
                      </span>
                    ))}
                  </div>
                </div>

                <div className="lg:col-span-6 flex flex-col justify-center">
                  <SplitComparator
                    beforeLabel={`JPEG Q=5 (${data.exp_2c.jpeg_stats[0].size_kb} KB, 24.18 dB)`}
                    afterLabel={`JPEG Q=95 (${data.exp_2c.jpeg_stats[4].size_kb} KB, 39.55 dB)`}
                    heightClass="h-64"
                    beforeContent={<img src={expImgUrl('ch2', data.exp_2c.images.jpeg_q5)} alt="JPEG Q5" className="w-full h-full object-cover" />}
                    afterContent={<img src={expImgUrl('ch2', data.exp_2c.images.jpeg_q95)} alt="JPEG Q95" className="w-full h-full object-cover" />}
                  />
                </div>
              </div>

              {/* 全宽展示：4 种缩放插值对比（1×5 宽图独享整行，彻底告别挤压） */}
              <div className="pt-4 border-t border-[#161615]/15 space-y-2.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="font-mono-tech text-xs font-bold text-[#161615]">
                    四种图像缩放插值算法局部细节对比（rice.png 64×64 局部先缩小再放大）
                  </span>
                  <div className="flex flex-wrap gap-1.5 font-mono-tech text-[10px]">
                    {data.exp_2c.interp_stats.map((s: any) => (
                      <span key={s.method} className="px-2 py-0.5 bg-[#F6F4EE] border border-[#161615]/25">
                        {s.method.replace('INTER_', '')}: <strong>{s.psnr} dB</strong>
                      </span>
                    ))}
                  </div>
                </div>
                <div className="bg-[#FFFFFF] border border-[#161615] p-3">
                  <img src={expImgUrl('ch2', data.exp_2c.images.interp_compare)} alt="插值对比" className="w-full max-h-56 object-contain mx-auto" />
                </div>
              </div>

              <AnalysisNote>
                <li><strong>有损与无损编码</strong>：JPEG Q=5 时文件仅 {data.exp_2c.jpeg_stats[0].size_kb} KB，但出现明显 8×8 块状伪影与色彩断层（PSNR 24.18 dB）；Q=65 时体积增至 {data.exp_2c.jpeg_stats[3].size_kb} KB 而 PSNR 已达 33.81 dB，是压缩率与画质的较佳折中；PNG 属无损压缩，级别 0→9 仅降低存储体积（{data.exp_2c.png_stats[0].size_kb} → {data.exp_2c.png_stats[3].size_kb} KB）且不损失任何像素精度。</li>
                <li><strong>插值算法</strong>：最近邻插值（Nearest，24.76 dB）边缘锯齿明显；双线性（Linear，26.90 dB）平滑但偏模糊；双立方（Cubic，27.91 dB）与 Lanczos4（28.00 dB）借助 4×4 / 8×8 邻域重构，米粒边缘最清晰。</li>
              </AnalysisNote>
            </div>
          </BlueprintCard>

          {/* 上机 1 · 练习 2：灰度/伽马变换、跨分辨率融合、几何与仿射变换（合理舒展分块） */}
          <BlueprintCard figNo="上机 2.2" tag="上机 1 · 练习 2" title="灰度/伽马变换、跨分辨率图像融合与几何仿射变换">
            <div className="space-y-6">
              <PrincipleNote title="上机 1-2 原理要点">
                灰度变换是空间域逐像素点运算：线性反转/拉伸/压缩与非线性<strong>伽马变换</strong>（<code>s = r<sup>γ</sup></code>）均可通过 256 级查找表 <code>cv2.LUT</code> 快速实现；图像融合按 <code>G(x) = (1 − α)f₀(x) + αf₁(x)</code> 加权叠加，若两图尺寸不同须先对齐分辨率再调用 <code>cv2.addWeighted</code>；平移、旋转、镜像及 3 点<strong>仿射变换</strong>则通过 2×3 变换矩阵交由 <code>cv2.warpAffine</code> 完成坐标重映射。
              </PrincipleNote>

              {/* 第 1 块：灰度变换专场（左 7 列：伽马交互+直方图；右 5 列：LUT 线性变换 2×2 清晰大图） */}
              <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
                <div className="lg:col-span-7 bg-[#F6F4EE] border border-[#161615] p-4 flex flex-col justify-between gap-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-mono-tech text-xs font-bold text-[#161615]">
                      1. 灰度伽马变换与直方图分布（pout.tif）
                    </span>
                    <span className="font-mono-tech text-xs font-bold text-[#FF4D00]">
                      γ = {gammaItem.gamma} · 均值 {gammaItem.mean} · 标准差 {gammaItem.std}
                    </span>
                  </div>
                  <div className="flex gap-1.5">
                    {data.exp_2c.gamma_results.map((g: any, idx: number) => (
                      <button
                        key={g.gamma}
                        type="button"
                        onClick={() => setGammaIdx(idx)}
                        className={`flex-1 py-1.5 font-mono-tech text-xs font-semibold border cursor-pointer ${
                          idx === gammaIdx ? 'bg-[#161615] text-[#F6F4EE] border-[#161615]' : 'bg-[#FFFFFF] text-[#161615] border-[#161615]/30 hover:bg-[#ECE8DD]'
                        }`}
                      >
                        γ = {g.gamma}
                      </button>
                    ))}
                  </div>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 items-stretch">
                    <div className="bg-[#FFFFFF] border border-[#161615] p-2 flex items-center justify-center">
                      <img src={expImgUrl('ch2', gammaItem.image)} alt="Gamma" className="h-52 w-full object-contain" />
                    </div>
                    <div className="bg-[#FFFFFF] border border-[#161615] p-3 flex flex-col justify-between">
                      <span className="font-mono-tech text-[10px] font-bold text-[#52514E]">16 区间灰度直方图（0–255）</span>
                      <div className="flex items-end gap-1 h-40 pt-2">
                        {gammaItem.hist16.map((v: number, i: number) => {
                          const maxH = Math.max(...gammaItem.hist16, 1)
                          return (
                            <div
                              key={i}
                              className="flex-1 bg-[#1D4ED8] transition-all duration-200"
                              style={{ height: `${Math.max(4, (v / maxH) * 100)}%` }}
                            />
                          )
                        })}
                      </div>
                      <div className="flex justify-between font-mono-tech text-[9px] text-[#7C7A74] pt-1 border-t border-[#161615]/15">
                        <span>0 (暗)</span>
                        <span>128</span>
                        <span>255 (亮)</span>
                      </div>
                    </div>
                  </div>
                </div>

                <div className="lg:col-span-5 bg-[#FFFFFF] border border-[#161615] p-4 flex flex-col justify-between gap-3">
                  <div className="font-mono-tech text-xs font-bold text-[#161615]">
                    2. LUT 线性灰度变换对照（pout.tif）
                  </div>
                  <div className="grid grid-cols-2 gap-3">
                    {[
                      ['pout_orig', '原图 (k=1, b=0)'],
                      ['pout_invert', '反转 (k=-1, b=255)'],
                      ['pout_stretch', '灰度拉伸 (k=1.4)'],
                      ['pout_compress', '灰度压缩 (k=0.7)'],
                    ].map(([k, lbl]) => (
                      <div key={k} className="border border-[#161615]/40 bg-[#F6F4EE] p-1.5">
                        <img src={expImgUrl('ch2', data.exp_2c.images[k])} alt={lbl} className="w-full h-28 object-contain bg-[#FFFFFF]" />
                        <div className="font-mono-tech text-[10px] text-center font-semibold mt-1 text-[#161615]">{lbl}</div>
                      </div>
                    ))}
                  </div>
                </div>
              </div>

              {/* 第 2 块：跨分辨率融合（舒展双栏：左控制与原图说明，右大图实时融合结果） */}
              <div className="pt-4 border-t border-[#161615]/15 grid grid-cols-1 lg:grid-cols-12 gap-6 items-center">
                <div className="lg:col-span-5 space-y-3 bg-[#F6F4EE] border border-[#161615] p-4">
                  <div className="font-mono-tech text-xs font-bold text-[#161615]">
                    3. 不同分辨率两幅图像的自适应加权融合
                  </div>
                  <div className="grid grid-cols-3 gap-2 font-mono-tech text-[10px]">
                    <div className="bg-[#FFFFFF] border border-[#161615]/25 p-2 text-center">
                      <div className="text-[#52514E]">第一幅输入图原尺寸</div>
                      <div className="font-bold text-[#161615] mt-0.5">{data.exp_2c.fusion_orig_shapes.fusion1.slice(0, 2).join('×')}</div>
                    </div>
                    <div className="bg-[#FFFFFF] border border-[#161615]/25 p-2 text-center">
                      <div className="text-[#52514E]">第二幅输入图原尺寸</div>
                      <div className="font-bold text-[#161615] mt-0.5">{data.exp_2c.fusion_orig_shapes.fusion2.slice(0, 2).join('×')}</div>
                    </div>
                    <div className="bg-[#1D4ED8]/10 border border-[#1D4ED8] p-2 text-center">
                      <div className="text-[#1D4ED8]">对齐后尺寸</div>
                      <div className="font-bold text-[#1D4ED8] mt-0.5">{data.exp_2c.fusion_orig_shapes.aligned.slice(0, 2).join('×')}</div>
                    </div>
                  </div>
                  <div className="pt-1 space-y-1.5">
                    <div className="flex items-center justify-between font-mono-tech text-xs">
                      <span>权重过渡：G = (1 − α)I₁ + αI₂</span>
                      <span className="font-bold text-[#FF4D00]">α = {fusionItem.alpha}</span>
                    </div>
                    <input
                      type="range"
                      min={0}
                      max={data.exp_2c.fusion_results.length - 1}
                      value={fusionIdx}
                      onChange={(e) => setFusionIdx(Number(e.target.value))}
                      className="bp-slider"
                    />
                    <div className="flex justify-between font-mono-tech text-[10px] text-[#52514E]">
                      <span>α=0.0 (仅图1)</span>
                      <span>α=0.5 (等权叠加)</span>
                      <span>α=1.0 (仅图2)</span>
                    </div>
                  </div>
                </div>

                <div className="lg:col-span-7 bg-[#FFFFFF] border border-[#161615] p-3 flex items-center justify-center">
                  <img src={expImgUrl('ch2', fusionItem.image)} alt="图像融合" className="h-56 w-full object-contain" />
                </div>
              </div>

              {/* 第 3 块：几何与 3 点仿射变换（1×4 宽图独享整行全宽，舒展清晰！） */}
              <div className="pt-4 border-t border-[#161615]/15 space-y-2.5">
                <div className="font-mono-tech text-xs font-bold text-[#161615]">
                  4. 图像几何变换结果：平移 (+50,+80)、逆时针旋转 35°、水平镜像与 3 点仿射变换
                </div>
                <div className="bg-[#FFFFFF] border border-[#161615] p-3">
                  <img src={expImgUrl('ch2', data.exp_2c.images.geometric_grid)} alt="几何变换" className="w-full max-h-60 object-contain mx-auto" />
                </div>
              </div>

              <AnalysisNote>
                <li><strong>灰度与伽马变换</strong>：低对比度 <code>pout.tif</code> 原始灰度集中在中间带（均值 110.8）；线性拉伸（k=1.4）拉开了明暗层次；伽马变换在 <strong>γ&lt;1（如 0.4）</strong> 时重点拉伸低灰度区，均值升至 181.8、直方图明显右移、暗部衣纹清晰浮现；<strong>γ&gt;1（如 2.2）</strong> 则压缩暗部、均值降至 43.2，适用于抑制过曝画面。</li>
                <li><strong>融合与几何变换</strong>：不同分辨率图像直接相加会触发维度不匹配错误，统一缩放到最小公共尺寸（251×254）后随 α 线性平滑过渡；3 点仿射变换保持直线平行性，移出原画布视野的区域默认补零呈黑色。</li>
              </AnalysisNote>
            </div>
          </BlueprintCard>

          {/* 上机 2-1：解耦为“上半块空域去噪 + 下半块微分梯度”，左右严格等高、零留白！ */}
          <BlueprintCard figNo="上机 2.3" tag="上机 2 · 练习 1" title="空域滤波去噪消融（PSNR / SSIM）与五类微分梯度算子对比">
            <div className="space-y-6">
              <PrincipleNote title="上机 2-1 原理要点">
                空域滤波通过低通卷积核抑制高频噪声（均值/方框等权平均、高斯按正态分布加权、中值取邻域排序中位数）；图像梯度通过一阶或二阶差分模板检测灰度突变。求导会产生负值与超 255 响应，须使用 16 位有符号 <code>cv2.CV_16S</code> 保存后再由 <code>cv2.convertScaleAbs</code> 转回 <code>uint8</code> 显示。
              </PrincipleNote>

              {/* 上半块：空域去噪消融（左右 6/6 严格等高） */}
              <div className="space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <span className="font-mono-tech text-xs font-bold text-[#161615]">1. 空域去噪滤波消融：</span>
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
                    手动 getGaussianKernel 与库函数误差 MAE = {data.exp_2d.gauss_kernel_manual_vs_cv_mae}
                  </span>
                </div>

                <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
                  <div className="lg:col-span-6 flex flex-col justify-between gap-3">
                    <SplitComparator
                      beforeLabel={`含噪输入 (${noiseRows[0].psnr} dB)`}
                      afterLabel={`${activeFilterRow.name} (${activeFilterRow.psnr} dB)`}
                      heightClass="h-64"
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
                          {r.name}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="lg:col-span-6 bg-[#FFFFFF] border border-[#161615] p-4 flex flex-col justify-between gap-3">
                    <div className="font-mono-tech text-xs font-bold">
                      定量去噪性能对比（PSNR dB &amp; SSIM，越高越好）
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
                </div>

                <AnalysisNote title="去噪实验分析">
                  <li>对于连续随机扰动的<strong>高斯噪声</strong>（22.12 dB），高斯滤波 5×5 按中心加权平滑，取得最高 <strong>29.06 dB / SSIM 0.7718</strong>。</li>
                  <li>对于孤立 0/255 脉冲型的<strong>椒盐噪声</strong>（18.44 dB），线性均值/高斯滤波会把噪点向四周扩散（仅 26–27 dB），非线性<strong>中值滤波 3×3</strong> 直接滤除极端脉冲，PSNR 跃升至 <strong>33.44 dB / SSIM 0.9261</strong>（窗口扩大到 5×5 反而过度模糊纹理，回落至 30.50 dB）。</li>
                </AnalysisNote>
              </div>

              {/* 下半块：五类微分梯度算子对比（左右 6/6 严格等高，零留白！） */}
              <div className="pt-5 border-t border-[#161615]/15 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="font-mono-tech text-xs font-bold text-[#161615]">
                    2. 一阶与二阶微分梯度算子对比（高斯平滑后求导）
                  </span>
                  <div className="flex flex-wrap gap-1.5">
                    {Object.entries(GRAD_META).map(([k, m]) => (
                      <button
                        key={k}
                        type="button"
                        onClick={() => setGradKey(k)}
                        className={`px-2.5 py-1 font-mono-tech text-xs border cursor-pointer ${
                          gradKey === k ? 'bg-[#1D4ED8] text-white border-[#161615]' : 'bg-[#F6F4EE] text-[#161615] border-[#161615]/30 hover:border-[#161615]'
                        }`}
                      >
                        {m.label.replace(' 算子', '')}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
                  <div className="lg:col-span-6">
                    <SplitComparator
                      beforeLabel="平滑灰度原图"
                      afterLabel={GRAD_META[gradKey].label}
                      heightClass="h-64"
                      beforeContent={<img src={expImgUrl('ch2', '2d_clean.png')} alt="灰度原图" className="w-full h-full object-cover" />}
                      afterContent={<img src={expImgUrl('ch2', data.exp_2d.grad_images[gradKey])} alt={gradKey} className="w-full h-full object-cover bg-[#161615]" />}
                    />
                  </div>

                  <div className="lg:col-span-6 flex flex-col justify-between gap-3 bg-[#F6F4EE] border border-[#161615] p-4">
                    <div className="space-y-2">
                      <div className="flex items-center justify-between">
                        <span className="font-mono-tech text-sm font-bold text-[#1D4ED8]">
                          {GRAD_META[gradKey].label}
                        </span>
                        <span className="font-mono-tech text-[10px] px-2 py-0.5 bg-[#FFFFFF] border border-[#161615]/30">
                          {GRAD_META[gradKey].kernel}
                        </span>
                      </div>
                      <p className="text-xs text-[#161615] leading-relaxed bg-[#FFFFFF] border border-[#161615]/25 p-3">
                        {GRAD_META[gradKey].note}
                      </p>
                    </div>

                    <div className="bg-[#FFFFFF] border border-[#161615]/30 p-3 text-xs text-[#52514E] leading-relaxed">
                      <strong className="text-[#161615]">五类梯度算子的响应差异：</strong>
                      实际含噪图像中，一阶加权算子 <strong>Sobel / Scharr</strong> 在抗噪性与边缘连续性上综合表现最佳；Roberts 仅适合低噪声 ±45° 陡峭边缘；Prewitt 适合灰度渐变但未加权；二阶 <strong>Laplacian</strong> 易受噪声干扰并出现双边缘，更适用于图像锐化而非单独做边缘检测。
                    </div>
                  </div>
                </div>
              </div>
            </div>
          </BlueprintCard>

          {/* 上机 2-2：SIFT DoG 金字塔、RANSAC 匹配与图像拼接（三步层次分明、左右对齐） */}
          <BlueprintCard figNo="上机 2.4" tag="上机 2 · 练习 2" title="SIFT 尺度空间、RANSAC 特征点匹配与课程图像拼接流程">
            <div className="space-y-6">
              <PrincipleNote title="上机 2-2 原理要点（对应《特征点匹配实例-图像拼接》）">
                ① 构建多尺度高斯金字塔并作相邻层差分（DoG）检测极值关键点，生成 128 维旋转不变描述子；② 最近邻匹配 + Lowe 比值检验（ratio &lt; 0.75）初筛；③ 利用 <strong>RANSAC</strong> 随机抽样 4 对匹配点估计 8 自由度单应性矩阵 H，迭代保留最大内点一致集；④ 透视变换对齐后对重叠区像素求平均生成拼接全景图。
              </PrincipleNote>

              {/* Step 1: 全宽 DoG 金字塔 */}
              <div className="space-y-2">
                <div className="font-mono-tech text-xs font-bold text-[#161615]">
                  1. DoG（高斯差分）多尺度空间极值响应（Eiffel_1.jpg）
                </div>
                <div className="bg-[#FFFFFF] border border-[#161615] p-3">
                  <img src={expImgUrl('ch2', data.exp_2ef.course_stitch.dog_image)} alt="DoG金字塔" className="w-full max-h-56 object-contain mx-auto" />
                </div>
              </div>

              {/* Step 2: 左右对齐（左匹配连线图，右指标 + 单应性矩阵 H） */}
              <div className="pt-4 border-t border-[#161615]/15 grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
                <div className="lg:col-span-7 flex flex-col gap-2">
                  <div className="font-mono-tech text-xs font-bold text-[#161615]">
                    2. 课程拼接图像对（in1.png + in2.png）RANSAC 内点（绿）与外点（红）筛选
                  </div>
                  <div className="flex-1 bg-[#FFFFFF] border border-[#161615] p-2 flex items-center justify-center">
                    <img src={expImgUrl('ch2', data.exp_2ef.course_stitch.match_image)} alt="拼接特征匹配" className="w-full max-h-64 object-contain" />
                  </div>
                </div>

                <div className="lg:col-span-5 flex flex-col justify-between gap-3">
                  <div className="grid grid-cols-2 gap-3">
                    <MetricTile label="Ratio 过滤匹配对" value={data.exp_2ef.course_stitch.ratio_matches} />
                    <MetricTile
                      label="RANSAC 内点数"
                      value={`${data.exp_2ef.course_stitch.ransac_inliers} (${data.exp_2ef.course_stitch.inlier_ratio_pct}%)`}
                      accent="positive"
                    />
                  </div>

                  <div className="bg-[#F6F4EE] border border-[#161615] p-3.5 space-y-2 flex-1 flex flex-col justify-center">
                    <div className="font-mono-tech text-[11px] font-bold text-[#1D4ED8]">
                      RANSAC 估计的 3×3 单应性矩阵 H
                    </div>
                    <div className="grid grid-cols-3 gap-1.5 font-mono-tech text-xs">
                      {data.exp_2ef.course_stitch.homography.flat().map((v: number, i: number) => (
                        <div key={i} className="bg-[#FFFFFF] border border-[#161615]/25 px-2 py-1.5 text-right">
                          {v}
                        </div>
                      ))}
                    </div>
                    <div className="font-mono-tech text-[10px] text-[#52514E]">
                      水平平移分量 tx ≈ {data.exp_2ef.course_stitch.homography[0][2].toFixed(1)} px，垂直偏移 ty ≈ {data.exp_2ef.course_stitch.homography[1][2].toFixed(1)} px
                    </div>
                  </div>
                </div>
              </div>

              {/* Step 3: 左右对齐（左拼接成品大图，右完整实验结果分析） */}
              <div className="pt-4 border-t border-[#161615]/15 grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
                <div className="lg:col-span-7 flex flex-col gap-2">
                  <div className="font-mono-tech text-xs font-bold text-[#161615]">
                    3. 透视变换对齐 + 重叠区均值融合结果（教材基线）
                  </div>
                  <div className="bg-[#FFFFFF] border border-[#161615] p-2 flex items-center justify-center">
                    <img
                      src={expImgUrl('ch2', data.exp_2ef.course_stitch.average_img)}
                      alt="课程拼接均值结果"
                      className="w-full max-h-64 object-contain"
                    />
                  </div>
                </div>
                <div className="lg:col-span-5 flex flex-col justify-center">
                  <AnalysisNote>
                    <li>随着 DoG 尺度 σ 增大，细碎纹理被平滑、建筑主干结构突出，从而实现跨尺度关键点检测。</li>
                    <li>在 <code>in1/in2</code> 拼接中，经 Lowe Ratio Test 初筛后的 85 对匹配仍夹杂 <strong>36.5%（31 对）</strong> 红色几何误匹配；RANSAC 通过迭代寻找最大内点一致集，准确筛选出 <strong>54 对</strong>绿色内点并求得单应性矩阵，避免了误匹配造成的透视扭曲。</li>
                    <li>均值融合在曝光不一致时容易留下亮度接缝，而暗光和大视角变化会使 SIFT 内点减少，影响配准。后续分别用多频段融合缓和接缝，并用 XFeat 检验困难条件下的匹配鲁棒性。</li>
                  </AnalysisNote>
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
          <BlueprintCard figNo="改进 2.1" tag="算法改进" title="图像拼接融合改进：重叠区均值融合 → 距离羽化 → 多频段拉普拉斯金字塔融合">
            <div className="space-y-5">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <p className="text-xs sm:text-sm text-[#52514E] max-w-3xl">
                  课件基线在重叠区域采用像素均值融合，当两幅图像存在曝光差异或轻微配准误差时，边界处会出现明显亮度阶跃线。引入<strong>距离变换羽化（Feathering）</strong>与<strong>5 层拉普拉斯金字塔多频段融合（Multi-Band Blending）</strong>，低频平滑过渡亮度、高频保留细节纹理。
                </p>
                <div className="flex gap-1.5 shrink-0">
                  <button
                    type="button"
                    onClick={() => setBlendScene('exposure')}
                    className={`px-3 py-1.5 text-xs font-semibold border cursor-pointer ${
                      blendScene === 'exposure' ? 'bg-[#FF4D00] text-white border-[#161615]' : 'bg-[#F6F4EE] text-[#161615] border-[#161615]/40'
                    }`}
                  >
                    曝光差异场景（对比明显）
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

              <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
                <div className="lg:col-span-7">
                  <SplitComparator
                    beforeLabel={`均值融合基线（接缝梯度 ${blendData.seam_gradient.average}）`}
                    afterLabel={`多频段金字塔融合（接缝梯度 ${blendData.seam_gradient.multiband}）`}
                    heightClass="h-72"
                    beforeContent={<img src={expImgUrl('ch2', blendData.average_img)} alt="均值融合" className="w-full h-full object-contain bg-[#161615]" />}
                    afterContent={<img src={expImgUrl('ch2', blendData.multiband_img)} alt="多频段融合" className="w-full h-full object-contain bg-[#161615]" />}
                  />
                </div>
                <div className="lg:col-span-5 flex flex-col justify-between gap-4">
                  <div className="bg-[#FFFFFF] border border-[#161615] p-4">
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
                  <AnalysisNote>
                    <li>
                      多频段拉普拉斯金字塔融合使当前场景的接缝梯度突变降低{' '}
                      <strong>
                        {(((blendData.seam_gradient.average - blendData.seam_gradient.multiband) / blendData.seam_gradient.average) * 100).toFixed(1)}%
                      </strong>
                      。
                    </li>
                    <li>相较于距离羽化（容易在微小错位处产生重影），多频段融合对低频亮度采用宽过渡带、对高频边缘采用窄过渡带，兼顾亮度无缝与细节锐利。</li>
                  </AnalysisNote>
                </div>
              </div>
            </div>
          </BlueprintCard>

          {/* 2-G: 传统 SIFT vs 前沿 XFeat (CVPR 2024) */}
          <BlueprintCard figNo="改进 2.2" tag="前沿特征对比 · CVPR 2024" title="传统手工特征（SIFT）与轻量深度学习特征（XFeat）实测对照">
            <div className="space-y-4">
              <p className="text-xs leading-relaxed text-[#52514E]">多频段融合处理的是配准后的曝光接缝，困难场景中的几何对齐仍取决于能否找到足够的内点。这里以 SIFT 为基线，比较 XFeat 在大视角和暗光下的匹配表现。</p>
              <div className="flex flex-wrap gap-2">
                {data.exp_2g.pairs.map((p, idx) => (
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

              <AnalysisNote>
                <li>在大视角透视畸变和暗光非线性光照剧变场景下，SIFT 依赖手工梯度幅值导致有效匹配点大幅衰减（暗光仅 171 内点），而轻量深度学习特征 <strong>XFeat</strong> 通过端到端学习上下文与抗光照表征，内点数达到 SIFT 的 <strong>1.6× 至 4.8×</strong>（暗光 823 内点），同时单对耗时更低（5.5–11.7 ms）。</li>
                <li>在光照良好的已知单应性对上，SIFT 借助 DoG 尺度空间的亚像素插值，重投影误差为 0.24–0.54 px，XFeat 为 1.50–1.56 px。XFeat 的内点数明显更多，但低分辨率特征网格仍会带来像素级定位偏差。下一步先用初估单应性矫正局部视角，再用 ZNCC 对匹配点做亚像素拟合。</li>
              </AnalysisNote>
            </div>
          </BlueprintCard>
          {data.exp_2h_subpixel && <SubpixelRefinement benchmark={data.exp_2h_subpixel} />}
        </div>
      )}
      {tab === 'live' && <Ch2LiveLab backend={backend} onRecheckBackend={onRecheckBackend} />}
    </div>
  )
}

const SUBPIXEL_METHODS: Array<[SubpixelMethod, string]> = [
  ['sift', 'SIFT + RANSAC'],
  ['xfeat', 'XFeat + RANSAC'],
  ['direct_zncc', 'XFeat + 直接 ZNCC'],
  ['warped_zncc', 'XFeat + 视角矫正 ZNCC'],
]

function SubpixelRefinement({ benchmark }: { benchmark: SubpixelAblation }) {
  const { results, groups, course_pairs: course } = benchmark
  const base = results.xfeat
  const refined = results.warped_zncc
  const px = (value: number | null) => value === null ? '—' : value.toFixed(3)
  return <BlueprintCard figNo="改进 2.3" tag="自创改进 · 亚像素精修" title="视角矫正 ZNCC 亚像素精修（兼顾深度鲁棒性与亚像素精度）">
    <div className="space-y-4">
      <p className="text-xs leading-relaxed text-[#52514E]">
        XFeat 在大视角和暗光下能保留较多内点，但特征网格上的坐标偏差会传递到最终单应性。先用初估单应性将局部模板变换到目标视角，再用零均值归一化互相关（ZNCC）搜索同一纹理，并拟合相关峰获得亚像素偏移。在构造真值对的消融中，这一流程降低了平均四角误差，提升了 AUC@1 px。
      </p>
      <ColorMath latex={'\\tilde I_1=\\operatorname{warp}(I_1,H_0),\\qquad C(u,v)=\\frac{\\sum (T-\\bar T)(W_{u,v}-\\bar W_{u,v})}{\\lVert T-\\bar T\\rVert_2\\lVert W_{u,v}-\\bar W_{u,v}\\rVert_2},\\qquad \\delta=-\\mathcal H_C^{-1}\\nabla C'}
        caption="15×15 模板在 21×21 搜索窗内找峰。相关度至少 0.70、峰在内部且曲率为负时，用 3×3 邻域拟合亚像素偏移。" />
      <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
        <MetricTile label="平均四角误差" value={px(refined.mean_corner_px) + ' px'} sub={'XFeat ' + px(base.mean_corner_px) + ' px'} accent="positive" />
        <MetricTile label="AUC@1 px" value={pct(refined.auc_1px)} sub={pp(refined.auc_1px, base.auc_1px)} accent="cobalt" />
        <MetricTile label="平均内点数" value={refined.mean_inliers.toFixed(1)} sub={'XFeat ' + base.mean_inliers.toFixed(1)} />
        <MetricTile label="平均单对耗时" value={refined.mean_ms.toFixed(1) + ' ms'} sub={'XFeat ' + base.mean_ms.toFixed(1) + ' ms'} accent="signal" />
      </div>
      <p className="text-xs text-[#52514E]">COCO val2017 实景图像构造的 {benchmark.pairs} 组真值对，分别为大视角和暗光叠加视角各 30 组。随机种子 {benchmark.seed}，在 RTX 4090 工作站评测。</p>
      <DataTable label="亚像素精修四档消融" highlight={3}
        columns={['方法', '四角均值 / 中位数（px）', 'AUC@1 px', 'AUC@3 px', 'AUC@5 px', '平均内点', '平均耗时（ms）']}
        rows={SUBPIXEL_METHODS.map(([key, label]) => {
          const row = results[key]
          return [label, px(row.mean_corner_px) + ' / ' + px(row.median_corner_px), pct(row.auc_1px), pct(row.auc_3px),
            pct(row.auc_5px), row.mean_inliers.toFixed(1), row.mean_ms.toFixed(1)]
        })} />
      <div className="space-y-2">
        <p className="text-xs font-semibold text-[#161615]">平均四角误差（越低越好）</p>
        <HorizontalBarList unit=" px" items={SUBPIXEL_METHODS.map(([key, label]) => ({
          label, value: Number(px(results[key].mean_corner_px)), highlight: key === 'warped_zncc',
        }))} />
      </div>
      <Figure chapter="ch2" file={benchmark.image} alt="四种方法的四角误差累计分布和课程暗光对角点放大"
        caption="左图按四角误差累计图像对比例。右图用课程暗光对的一个角点，标记由真值和两个估计单应性投影得到的位置。" />
      <AnalysisNote>
        <li>直接 ZNCC 和矫正 ZNCC 使用相同的峰值筛选与置信加权拟合。大视角组的误差从直接 ZNCC 的 {px(groups.viewpoint.direct_zncc.mean_corner_px)} px 降到 {px(groups.viewpoint.warped_zncc.mean_corner_px)} px。</li>
        <li>课程大视角与暗光对的四角误差分别从 {px(course[0]?.results.xfeat.corner_px ?? null)}、{px(course[1]?.results.xfeat.corner_px ?? null)} px 降到 {px(course[0]?.results.warped_zncc.corner_px ?? null)}、{px(course[1]?.results.warped_zncc.corner_px ?? null)} px。</li>
        <li>暗光组仍有亮度非线性和噪声。局部纹理太弱或峰落在窗边时跳过精修，可靠点覆盖不足时沿用初始单应性。</li>
      </AnalysisNote>
    </div>
  </BlueprintCard>
}
