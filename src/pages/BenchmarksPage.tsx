import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { ArrowRight } from 'lucide-react'
import { BlueprintCard } from '../components/blueprint/BlueprintCard'
import { MetricTile } from '../components/experiments/VisualWidgets'
import { fetchExperimentJson } from '../lib/api'
import type { ActionMetrics, DetectionMetrics, FaceMetrics, TrackingMetrics } from '../types/advancedExperiments'
import type { Ch2Metrics } from '../components/chapters/Chapter2View'
import type { Ch3Metrics } from '../components/chapters/Chapter3View'
import type { Ch4Metrics } from '../components/chapters/Chapter4View'

export function BenchmarksPage() {
  const [ch2, setCh2] = useState<Ch2Metrics | null>(null)
  const [ch3, setCh3] = useState<Ch3Metrics | null>(null)
  const [ch4, setCh4] = useState<Ch4Metrics | null>(null)
  const [ch5, setCh5] = useState<DetectionMetrics | null>(null)
  const [ch6, setCh6] = useState<FaceMetrics | null>(null)
  const [ch7, setCh7] = useState<TrackingMetrics | null>(null)
  const [ch8, setCh8] = useState<ActionMetrics | null>(null)

  useEffect(() => {
    fetchExperimentJson<Ch2Metrics>('ch2').then(setCh2).catch(() => {})
    fetchExperimentJson<Ch3Metrics>('ch3').then(setCh3).catch(() => {})
    fetchExperimentJson<Ch4Metrics>('ch4').then(setCh4).catch(() => {})
    fetchExperimentJson<DetectionMetrics>('ch5').then(setCh5).catch(() => {})
    fetchExperimentJson<FaceMetrics>('ch6').then(setCh6).catch(() => {})
    fetchExperimentJson<TrackingMetrics>('ch7').then(setCh7).catch(() => {})
    fetchExperimentJson<ActionMetrics>('ch8').then(setCh8).catch(() => {})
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
        title="第 4 章：PASCAL VOC 2012 语义分割消融与 MobileSAM 指标"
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
              label="VOC 最佳 mIoU"
              value={ch4.exp_4fgh.upgrade_ablation
                ? `SegFormer-B2 + TTA · ${ch4.exp_4fgh.upgrade_ablation.models.segformer_b2_tta.miou_pct.toFixed(2)}%`
                : `DeepLabv3 · ${ch4.exp_4fgh.deeplab.miou_pct}%`}
              sub={ch4.exp_4fgh.upgrade_ablation && `DeepLabv3-R101+TTA ${ch4.exp_4fgh.upgrade_ablation.models.deeplab_r101_tta.miou_pct}% · SegFormer 仅 ${ch4.exp_4fgh.upgrade_ablation.models.segformer_b2_tta.params_m} M 参数`}
              accent="positive"
            />
            <MetricTile
              label="MobileSAM 提示分割"
              value={`${ch4.exp_4fgh.sam.cases[1]?.prompt_comparison_ms ?? ch4.exp_4fgh.sam.cases[0]?.prompt_comparison_ms} ms`}
              sub={ch4.exp_4fgh.sam.model}
              accent="cobalt"
            />
          </div>
        ) : (
          <div className="font-mono-tech text-xs text-[#52514E]">第 4 章实验训练完成后自动填充真实指标...</div>
        )}
      </BlueprintCard>
      <SummaryCard no="05" title="第 5 章 目标检测的尺度门控融合与模型对比" to="/chapter/ch5"
        note={ch5?.coco && ch5.twostage ? `SAHI 在 ${ch5.coco.dataset} 全量 ${ch5.coco.image_count.toLocaleString()} 张图像上评测，检测器使用固定 ${ch5.twostage.image_count} 张子集。两项评测均使用 ${ch5.coco.device}。` : undefined}>
        {ch5?.coco && ch5.twostage && (() => {
          const { full, tiles, fused } = ch5.coco.results
          const sahi = fused ?? tiles
          const models = ch5.twostage.results
          const yoloLarge = models.find(model => model.model === 'YOLOv8l')
          const faster = models.find(model => model.model.startsWith('Faster R-CNN'))
          const rtdetr = models.find(model => model.model === 'RT-DETR-L')
          return <>
            <MetricTile label={fused ? '尺度门控 SAHI 总 AP50:95' : '纯切片总 AP50:95'} value={`${pct(full.ap)} → ${pct(sahi.ap)}`} sub={`AP50 ${pct(full.ap50)} → ${pct(sahi.ap50)}`} accent={fused ? 'positive' : 'ink'} />
            <MetricTile label="小目标 AP_small" value={`${pct(full.ap_small)} → ${pct(sahi.ap_small)}`} sub={`AR_small ${pct(full.ar_small)} → ${pct(sahi.ar_small)}`} accent="positive" />
            {yoloLarge && faster && <MetricTile label="同量级单阶段对比" value={`${pct(yoloLarge.ap)} vs ${pct(faster.ap)}`} sub={`AP50:95（${yoloLarge.model} vs Faster R-CNN）`} accent="cobalt" />}
            {rtdetr && <MetricTile label="RT-DETR-L（端到端免 NMS）" value={pct(rtdetr.ap)} sub={`AP50:95 最高，AP50 ${pct(rtdetr.ap50)}${rtdetr.parameters === undefined ? '' : `，${(rtdetr.parameters / 1e6).toFixed(2)} M`}`} accent="signal" />}
          </>
        })()}
      </SummaryCard>

      <SummaryCard no="06" title="第 6 章：LFW View 2 直接裁框 vs 五点对齐（SFace）十折核验" to="/chapter/ch6"
        note={ch6?.lfw ? `${ch6.lfw.pairs} 对官方配对，阈值在其余九折拟合，检测失败对 ${ch6.lfw.failed_pairs}。` : undefined}>
        {ch6?.lfw && (() => {
          const { box_crop: box, aligned } = ch6.lfw.results
          return <>
            <MetricTile label="十折准确率" value={`${pct(box.accuracy)} → ${pct(aligned.accuracy)}`} sub={`+${(100 * (aligned.accuracy - box.accuracy)).toFixed(2)} 个百分点`} accent="positive" />
            <MetricTile label="ROC-AUC" value={`${box.auc.toFixed(4)} → ${aligned.auc.toFixed(4)}`} sub="全部 6000 对" accent="cobalt" />
            <MetricTile label="TAR @ FAR 0.1%" value={`${pct(box.tar)} → ${pct(aligned.tar)}`} sub={`+${(100 * (aligned.tar - box.tar)).toFixed(2)} 个百分点`} accent="signal" />
            <MetricTile label="检出覆盖率" value={`${ch6.lfw.detected_images}/${ch6.lfw.images}`} sub="YuNet 全部检出" accent="cobalt" />
          </>
        })()}
      </SummaryCard>

      <SummaryCard no="07" title="第 7 章：MOT17-02 Deep SORT vs ByteTrack 与卡尔曼遮挡预测" to="/chapter/ch7"
        note={ch7?.mot ? `${ch7.mot.dataset} 训练序列 ${ch7.mot.frames} 帧，同一批 ${ch7.mot.detector} 检测框，TrackEval 计算。` : undefined}>
        {ch7?.mot && (() => {
          const { deep_sort: ds, byte_track: bt } = ch7.mot.results
          return <>
            <MetricTile label="HOTA" value={`${pct(ds.hota)} → ${pct(bt.hota)}`} sub="Deep SORT → ByteTrack" accent="cobalt" />
            <MetricTile label="MOTA" value={`${pct(ds.mota)} → ${pct(bt.mota)}`} sub={`IDF1 ${pct(ds.idf1)} → ${pct(bt.idf1)}`} accent="signal" />
            <MetricTile label="IDSW 身份切换" value={`${ds.idsw} → ${bt.idsw}`} sub={`减少 ${(100 * (1 - bt.idsw / ds.idsw)).toFixed(1)}%`} accent="positive" />
            <MetricTile label="卡尔曼 RMSE" value={`${ch7.kalman.observation_rmse.toFixed(2)} → ${ch7.kalman.filter_rmse.toFixed(2)} px`} sub={`遮挡 ${ch7.kalman.gap_frames.length} 帧纯预测 ${ch7.kalman.gap_rmse.toFixed(2)} px`} accent="cobalt" />
          </>
        })()}
      </SummaryCard>

      <SummaryCard no="08" title="第 8 章：关节点卡尔曼去抖、I3D 行为识别与姿态估计三范式" to="/chapter/ch8"
        note={ch8 ? `关节点抖动在 ${ch8.joints.matched_joint_triplets.toLocaleString()} 组连续三帧上计算；姿态延迟为本机 CPU 实测。` : undefined}>
        {ch8 && <>
          <MetricTile label="关节点二阶抖动 RMS" value={`${ch8.joints.raw_accel_rms_px_frame2.toFixed(2)} → ${ch8.joints.filtered_accel_rms_px_frame2.toFixed(2)}`} sub={`px/帧² · 降低 ${(100 * (1 - ch8.joints.filtered_accel_rms_px_frame2 / ch8.joints.raw_accel_rms_px_frame2)).toFixed(1)}%`} accent="positive" />
          <MetricTile label="I3D 射箭 Top-1" value={pct(ch8.i3d.cases[0]?.top5[0].probability ?? 0)} sub={ch8.i3d.cases[0]?.top5[0].label} accent="cobalt" />
          <MetricTile label="I3D 篮球 Top-1" value={pct(ch8.i3d.cases[1]?.top5[0].probability ?? 0)} sub={ch8.i3d.cases[1]?.top5[0].label} accent="cobalt" />
          <MetricTile label="姿态 CPU p50" value={`${ch8.openpose?.latency_ms.p50.toFixed(0) ?? '—'} vs ${ch8.yolov8_pose?.latency_ms.p50 ?? '—'} ms`} sub="OpenPose BODY_25 vs YOLOv8n-Pose" accent="signal" />
        </>}
      </SummaryCard>
    </div>
  )
}

const pct = (value: number) => `${(100 * value).toFixed(2)}%`

function SummaryCard({ no, title, to, note, children }: { no: string; title: string; to: string; note?: string; children: React.ReactNode }) {
  return (
    <BlueprintCard
      figNo={`SUM. ${no}`}
      tag={`CHAPTER ${no}`}
      title={title}
      headerRight={
        <Link to={to} className="font-mono-tech text-xs text-[#1D4ED8] hover:underline inline-flex items-center gap-1">
          查看详情 <ArrowRight className="w-3.5 h-3.5" />
        </Link>
      }
    >
      {children ? (
        <div className="space-y-2.5">
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">{children}</div>
          {note && <p className="text-[11px] text-[#52514E]">{note}</p>}
        </div>
      ) : (
        <div className="font-mono-tech text-xs text-[#52514E]">加载第 {Number(no)} 章数据中...</div>
      )}
    </BlueprintCard>
  )
}
