import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { ArrowRight } from 'lucide-react'
import { BlueprintCard } from '../components/blueprint/BlueprintCard'
import { AdvancedBenchmark } from '../components/chapters/AdvancedChapterView'
import { MetricTile } from '../components/experiments/VisualWidgets'
import { fetchExperimentJson } from '../lib/api'
import { ADVANCED_IDS } from '../data/advancedChapters'
import type { Ch2Metrics } from '../components/chapters/Chapter2View'
import type { Ch3Metrics } from '../components/chapters/Chapter3View'
import type { Ch4Metrics } from '../components/chapters/Chapter4View'

export function BenchmarksPage() {
  const [ch2, setCh2] = useState<Ch2Metrics | null>(null)
  const [ch3, setCh3] = useState<Ch3Metrics | null>(null)
  const [ch4, setCh4] = useState<Ch4Metrics | null>(null)

  useEffect(() => {
    fetchExperimentJson<Ch2Metrics>('ch2').then(setCh2).catch(() => {})
    fetchExperimentJson<Ch3Metrics>('ch3').then(setCh3).catch(() => {})
    fetchExperimentJson<Ch4Metrics>('ch4').then(setCh4).catch(() => {})
  }, [])

  return (
    <div className="space-y-6">
      <div className="pb-4 border-b-[1.5px] border-[#161615]">
        <div className="font-mono-tech text-[11px] text-[#52514E]">
          第 2–8 章实验数据
        </div>
        <h1 className="font-serif-title text-2xl sm:text-3xl font-bold text-[#161615] mt-0.5">
          实验定量结果总览（基础 + 上机 + 提升）
        </h1>
      </div>

      {/* 第 2 章汇总 */}
      <BlueprintCard
        figNo="SUM. 02"
        tag="CHAPTER 02"
        title="第 2 章：滤波去噪、拼接融合改进与 SIFT vs XFeat 定量指标"
        headerRight={
          <Link to="/chapter/ch2" className="font-mono-tech text-xs text-[#1D4ED8] hover:underline inline-flex items-center gap-1">
            查看详情 <ArrowRight className="w-3.5 h-3.5" />
          </Link>
        }
      >
        {ch2 ? (
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
            <MetricTile label="高斯噪声最优去噪" value="29.06 dB" sub="高斯滤波 5×5 (原 22.12 dB)" accent="cobalt" />
            <MetricTile label="椒盐噪声最优去噪" value="33.44 dB" sub="中值滤波 3×3 (SSIM 0.9261)" accent="cobalt" />
            <MetricTile
              label="曝光接缝梯度降低"
              value="-61.4%"
              sub={`均值 ${ch2.exp_2ef.exposure_blending_ablation.seam_gradient.average} → 金字塔 ${ch2.exp_2ef.exposure_blending_ablation.seam_gradient.multiband}`}
              accent="positive"
            />
            <MetricTile
              label="暗光场景内点对比"
              value={`${ch2.exp_2g.pairs[2].sift.inliers} → ${ch2.exp_2g.pairs[2].xfeat.inliers}`}
              sub={`SIFT (${ch2.exp_2g.pairs[2].sift.time_ms}ms) vs XFeat (${ch2.exp_2g.pairs[2].xfeat.time_ms}ms)`}
              accent="signal"
            />
          </div>
        ) : (
          <div className="font-mono-tech text-xs text-[#52514E]">加载第 2 章数据中...</div>
        )}
      </BlueprintCard>

      {/* 第 3 章汇总 */}
      <BlueprintCard
        figNo="SUM. 03"
        tag="CHAPTER 03"
        title="第 3 章：BoVW 多特征融合、LeNet 改良与 CIFAR-100 深度分类指标"
        headerRight={
          <Link to="/chapter/ch3" className="font-mono-tech text-xs text-[#1D4ED8] hover:underline inline-flex items-center gap-1">
            查看详情 <ArrowRight className="w-3.5 h-3.5" />
          </Link>
        }
      >
        {ch3 ? (
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
            <MetricTile
              label="BoVW 单特征 → 融合"
              value={`${ch3.exp_3b.feature_comparison[0].accuracy_pct}% → ${Math.max(...ch3.exp_3b.feature_comparison.map((x: any) => x.accuracy_pct))}%`}
              sub="SIFT 单特征 vs 多特征联合"
              accent="cobalt"
            />
            <MetricTile
              label="MNIST 独立测试集"
              value={`${ch3.exp_3c.lenet5.test_acc_pct}% → ${ch3.exp_3c.lenet_plus.test_acc_pct}%`}
              sub="LeNet-5 基线 vs LeNet-Plus"
              accent="positive"
            />
            <MetricTile
              label="CIFAR-100 ResNet18"
              value={`${ch3.exp_3def.resnet18.best_top1_pct}%`}
              sub={`Top-5: ${ch3.exp_3def.resnet18.best_top5_pct}% (${ch3.exp_3def.resnet18.params_m}M)`}
              accent="signal"
            />
            <MetricTile
              label="CIFAR-100 MobileNetV2"
              value={`${ch3.exp_3def.mobilenetv2.best_top1_pct}%`}
              sub={`轻量参数仅 ${ch3.exp_3def.mobilenetv2.params_m}M`}
              accent="cobalt"
            />
          </div>
        ) : (
          <div className="font-mono-tech text-xs text-[#52514E]">第 3 章实验训练完成后自动填充真实指标...</div>
        )}
      </BlueprintCard>

      {/* 第 4 章汇总 */}
      <BlueprintCard
        figNo="SUM. 04"
        tag="CHAPTER 04"
        title="第 4 章：PASCAL VOC 2012 FCN 消融、DeepLabv3 与 MobileSAM 指标"
        headerRight={
          <Link to="/chapter/ch4" className="font-mono-tech text-xs text-[#1D4ED8] hover:underline inline-flex items-center gap-1">
            查看详情 <ArrowRight className="w-3.5 h-3.5" />
          </Link>
        }
      >
        {ch4 ? (
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
            <MetricTile
              label="K-Means 加坐标减碎"
              value={`${ch4.exp_4a.kmeans.fragments_rgb_only} → ${ch4.exp_4a.kmeans.fragments_rgb_xy}`}
              sub="连通碎片数显著下降"
              accent="cobalt"
            />
            <MetricTile
              label="FCN 跳跃连接 mIoU"
              value={`${ch4.exp_4fgh.fcn.fcn32.miou_pct}% → ${ch4.exp_4fgh.fcn.fcn8.miou_pct}%`}
              sub="FCN-32s → FCN-8s"
              accent="signal"
            />
            <MetricTile
              label="DeepLabv3 (ASPP) mIoU"
              value={`${ch4.exp_4fgh.deeplab.miou_pct}%`}
              sub={`VOC 验证子集 500 张 · PixelAcc ${ch4.exp_4fgh.deeplab.pixel_acc_pct}%`}
              accent="positive"
            />
            <MetricTile
              label="MobileSAM 框提示掩码 IoU"
              value={ch4.exp_4fgh.sam.cases[0]?.box_mask_iou ?? '待复测'}
              sub="样例 1 · 对照 VOC 目标类别掩码"
              accent="cobalt"
            />
          </div>
        ) : (
          <div className="font-mono-tech text-xs text-[#52514E]">第 4 章实验训练完成后自动填充真实指标...</div>
        )}
      </BlueprintCard>
      {ADVANCED_IDS.map(chapter => <AdvancedBenchmark key={chapter} chapter={chapter} />)}
    </div>
  )
}
