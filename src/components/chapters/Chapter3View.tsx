import { useState } from 'react'
import { Link } from 'react-router-dom'
import { ArrowRight } from 'lucide-react'
import { BlueprintCard } from '../blueprint/BlueprintCard'
import { ColorMath } from '../blueprint/ColorMath'
import { SplitComparator } from '../blueprint/SplitComparator'
import {
  ConfusionMatrixView,
  HorizontalBarList,
  LineChartSVG,
  MetricTile,
} from '../experiments/VisualWidgets'
import { expImgUrl } from '../../lib/api'

/* eslint-disable @typescript-eslint/no-explicit-any */
export interface Ch3Metrics {
  exp_3b: any
  exp_3c: any
  exp_3def: any
}

type SectionTab = 'basic' | 'lab' | 'upgrade'

const CNN_MILESTONES = [
  { year: '1998', name: 'LeNet-5', input: '28×28×1', highlight: '2 卷积池化 + 3 全连接，奠定局部感受野与权值共享范式' },
  { year: '2012', name: 'AlexNet', input: '224×224×3', highlight: '5 卷积 + 3 全连接，引入 ReLU、Dropout、数据增强与 GPU 并行' },
  { year: '2014', name: 'VGGNet', input: '224×224×3', highlight: '堆叠 3×3 小卷积核加深网络，在保持感受野下减少参数' },
  { year: '2014', name: 'GoogLeNet', input: '224×224×3', highlight: 'Inception 多尺度并行分支 + 1×1 卷积降维 + 全局平均池化' },
  { year: '2015', name: 'ResNet', input: '224×224×3', highlight: '残差跳跃连接 H(x)=F(x)+x，有效缓解深层网络梯度退化' },
  { year: '2018+', name: 'MobileNetV2 / ViT', input: '多尺度', highlight: '深度可分离卷积与倒残差轻量化；Transformer 引入全局自注意力' },
]

export function Chapter3View({ data }: { data: Ch3Metrics }) {
  const [tab, setTab] = useState<SectionTab>('lab')
  const [cmMode, setCmMode] = useState<'sift' | 'fusion'>('fusion')
  const [extIdx, setExtIdx] = useState(0)

  const bovw = data.exp_3b
  const lenet = data.exp_3c
  const cifar = data.exp_3def
  const activeExt = cifar.clip_comparison[extIdx] ?? cifar.clip_comparison[0]

  const FLOW_STEPS = [
    { no: '01', title: '分类粒度与定义', sub: 'PPT 3.1 类别/细粒度/实例', tab: 'basic' as SectionTab },
    { no: '02', title: '词袋模型与融合', sub: '上机 3-1 + 课后多特征作业', tab: 'lab' as SectionTab },
    { no: '03', title: 'LeNet-5 与改良', sub: '上机 3-2 MNIST + 选做', tab: 'lab' as SectionTab },
    { no: '04', title: 'ResNet18 CIFAR-100', sub: '上机 3-3 训练曲线与误判', tab: 'lab' as SectionTab },
    { no: '05', title: '轻量对比与 CLIP', sub: 'MobileNetV2 + Grad-CAM + CLIP', tab: 'upgrade' as SectionTab },
  ]

  return (
    <div className="space-y-6">
      {/* 主线导览 */}
      <div className="bp-card p-4 bg-[#FFFFFF]">
        <div className="font-mono-tech text-[10px] uppercase tracking-wider text-[#52514E] mb-3">
          CHAPTER 03 TECHNICAL FLOW // 从“手工特征 + 词袋模型”到“深度卷积网络”再到“开放词汇分类”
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
          { id: 'basic' as SectionTab, label: '一、基础原理（PPT 3.1–3.4）', desc: '分类粒度、词袋融合原理与经典 CNN 演进' },
          { id: 'lab' as SectionTab, label: '二、上机实验（上机 3 全套）', desc: 'BoVW 多特征、LeNet-5 改良、CIFAR-100 ResNet18' },
          { id: 'upgrade' as SectionTab, label: '三、拓展与提升（现代轻量 + Grad-CAM + CLIP）', desc: 'MobileNetV2 对比、可解释热力图与开放词汇分类' },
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
          <BlueprintCard figNo="PPT 3.1–3.2" tag="分类粒度与特征融合" title="图像分类三个粒度层次与视觉词袋模型核心思想">
            <div className="grid grid-cols-1 md:grid-cols-3 gap-4 mb-5">
              {[
                { lv: '1. 类别级分类', ex: 'PASCAL VOC / ImageNet / CIFAR-100', desc: '不同大类间外观差异显著（如飞机、汽车、鸟类），是通用图像分类的基础设定。' },
                { lv: '2. 子类别级（细粒度）', ex: '不同鸟类、花卉、车型、交通标志', desc: '全部从属于同一大类，类间差异微小、类内姿态差异大，对局部判别特征要求极高。' },
                { lv: '3. 实例级分类', ex: 'LFW 人脸身份、门禁打卡', desc: '区分物理世界中的具体个体（衔接第 6 章身份识别与特征嵌入度量）。' },
              ].map((g) => (
                <div key={g.lv} className="bg-[#F6F4EE] border border-[#161615] p-3.5 space-y-1.5">
                  <div className="font-mono-tech text-xs font-bold text-[#1D4ED8]">{g.lv}</div>
                  <div className="font-mono-tech text-[10px] text-[#FF4D00]">典型数据：{g.ex}</div>
                  <p className="text-xs text-[#52514E] leading-relaxed">{g.desc}</p>
                </div>
              ))}
            </div>

            <ColorMath
              latex="\mathbf{h}_{\text{early}} = [\,\hat{\mathbf{h}}_{\text{SIFT}};\,\hat{\mathbf{h}}_{\text{HOG}};\,\hat{\mathbf{h}}_{\text{HSV}}\,], \quad P_{\text{late}}(y\mid I) = \sum_{m} w_m\, P_m(y\mid \mathbf{h}_m)"
              caption="PPT 3.2 多特征融合的两种范式：早期融合（特征向量级拼接）与后期融合（分类器决策加权）"
              tokens={[
                { symbol: 'Early', label: '早期融合', meaning: '归一化后拼接特征联合训练 SVM', color: 'cobalt' },
                { symbol: 'Late', label: '后期融合', meaning: '各单特征分类器概率按权重融合', color: 'signal' },
              ]}
            />
          </BlueprintCard>

          <BlueprintCard figNo="PPT 3.4" tag="网络架构演进" title="经典深度图像分类网络演进脉络（1998–至今）">
            <div className="overflow-x-auto">
              <table className="w-full text-xs border-collapse">
                <thead>
                  <tr className="bg-[#ECE8DD] border-b-[1.5px] border-[#161615]">
                    <th className="p-2.5 text-left font-mono-tech">年份</th>
                    <th className="p-2.5 text-left font-mono-tech">模型名称</th>
                    <th className="p-2.5 text-left font-mono-tech">典型输入</th>
                    <th className="p-2.5 text-left font-mono-tech">核心结构创新（对应课件要点）</th>
                  </tr>
                </thead>
                <tbody>
                  {CNN_MILESTONES.map((m) => (
                    <tr key={m.name} className="border-b border-[#161615]/15">
                      <td className="p-2.5 font-mono-tech font-bold text-[#1D4ED8]">{m.year}</td>
                      <td className="p-2.5 font-bold text-[#161615]">{m.name}</td>
                      <td className="p-2.5 font-mono-tech text-[#52514E]">{m.input}</td>
                      <td className="p-2.5 text-[#52514E]">{m.highlight}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </BlueprintCard>
        </div>
      )}

      {/* ==================== TAB 2: 上机实验 (上机3 全套) ==================== */}
      {tab === 'lab' && (
        <div className="space-y-6">
          {/* 上机 3-1：BoVW + 课后多特征融合 */}
          <BlueprintCard figNo="LAB 03.1" tag="上机 3 · 练习 1 + 课后作业" title="视觉词袋模型（BoVW）及单特征与联合特征对比实验">
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
              <div className="lg:col-span-6 space-y-4">
                <div className="grid grid-cols-3 gap-2.5">
                  <MetricTile label="数据集类别数" value={`${bovw.classes.length} 类`} sub="课程原数据集" />
                  <MetricTile label="训练 / 测试样本" value={`${bovw.train_count} / ${bovw.test_count}`} />
                  <MetricTile
                    label="最佳联合特征"
                    value={`${Math.max(...bovw.feature_comparison.map((x: any) => x.accuracy_pct))}%`}
                    accent="signal"
                  />
                </div>

                <div className="bg-[#FFFFFF] border border-[#161615] p-3.5">
                  <div className="font-mono-tech text-xs font-bold mb-3">
                    课后作业：单特征 vs 早期融合 vs 后期融合测试集准确率
                  </div>
                  <HorizontalBarList
                    unit="%"
                    maxVal={100}
                    items={bovw.feature_comparison.map((f: any) => ({
                      label: f.name,
                      value: f.accuracy_pct,
                      sub: `${f.type} · ${f.dim}D`,
                      highlight: f.id.includes('fusion'),
                      color: f.id.includes('fusion') ? '#FF4D00' : '#1D4ED8',
                    }))}
                  />
                </div>

                <div className="bg-[#F6F4EE] border border-[#161615] p-3">
                  <div className="font-mono-tech text-[11px] font-bold mb-2">
                    SIFT BoVW 词典聚类数 K 与 SVM 核函数消融
                  </div>
                  <div className="grid grid-cols-3 sm:grid-cols-6 gap-1.5 font-mono-tech text-[11px]">
                    {bovw.k_ablation.map((row: any) => (
                      <div key={`${row.k}-${row.kernel}`} className="bg-[#FFFFFF] border border-[#161615]/30 p-1.5 text-center">
                        <div className="text-[10px] text-[#52514E]">K={row.k} {row.kernel}</div>
                        <div className="font-bold text-[#161615]">{row.accuracy_pct}%</div>
                      </div>
                    ))}
                  </div>
                </div>
              </div>

              <div className="lg:col-span-6 space-y-4">
                <div className="flex items-center justify-between">
                  <span className="font-mono-tech text-xs font-bold">测试集混淆矩阵对比（7 类）</span>
                  <div className="flex gap-1.5">
                    <button
                      type="button"
                      onClick={() => setCmMode('sift')}
                      className={`px-2.5 py-1 text-xs border cursor-pointer ${
                        cmMode === 'sift' ? 'bg-[#1D4ED8] text-white border-[#161615]' : 'bg-[#F6F4EE] text-[#161615] border-[#161615]/30'
                      }`}
                    >
                      仅 SIFT 单特征
                    </button>
                    <button
                      type="button"
                      onClick={() => setCmMode('fusion')}
                      className={`px-2.5 py-1 text-xs border cursor-pointer ${
                        cmMode === 'fusion' ? 'bg-[#FF4D00] text-white border-[#161615]' : 'bg-[#F6F4EE] text-[#161615] border-[#161615]/30'
                      }`}
                    >
                      多特征联合融合
                    </button>
                  </div>
                </div>

                <ConfusionMatrixView
                  labels={bovw.classes}
                  matrix={cmMode === 'sift' ? bovw.cm_sift : bovw.cm_best_fusion}
                  title={cmMode === 'sift' ? 'SIFT BoVW 单特征混淆矩阵' : 'SIFT + HOG + HSV 多特征联合融合混淆矩阵'}
                />

                <div>
                  <div className="font-mono-tech text-[11px] font-semibold mb-1.5">
                    不同类别图像的视觉词典直方图表示（K=100）
                  </div>
                  <img src={expImgUrl('ch3', bovw.hist_image)} alt="BoVW直方图" className="w-full border border-[#161615]" />
                </div>
              </div>
            </div>
          </BlueprintCard>

          {/* 上机 3-2：LeNet-5 与选做改良 LeNet-Plus */}
          <BlueprintCard
            figNo="LAB 03.2"
            tag="上机 3 · 练习 2 + 选做"
            title="LeNet-5 手写数字识别（MNIST）与卷积结构改良对比"
            headerRight={
              <Link
                to="/live"
                className="font-mono-tech text-[11px] px-2.5 py-1 bg-[#FF4D00] text-white border border-[#161615] inline-flex items-center gap-1 hover:bg-[#161615]"
              >
                去实时画板手写测试 <ArrowRight className="w-3 h-3" />
              </Link>
            }
          >
            <div className="space-y-4">
              <p className="text-xs sm:text-sm text-[#52514E] leading-relaxed">
                针对原始 Notebook 将训练集前 5,000 张同时用作验证集导致数据重叠的问题，本实验严格划分为 <strong>55,000 训练 / 5,000 独立验证 / 10,000 独立测试</strong>。并完成选做任务：在经典 LeNet-5（2 卷积 + Tanh + AvgPool）基础上构建改良版 <strong>LeNet-Plus（3 卷积 + BatchNorm + ReLU + MaxPool + Dropout）</strong>，显著加快收敛并进一步提升独立测试准确率。
              </p>

              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                <MetricTile label="LeNet-5 独立测试集" value={`${lenet.lenet5.test_acc_pct}%`} sub={`参数 ${(lenet.lenet5.params / 1000).toFixed(1)}K`} accent="cobalt" />
                <MetricTile label="LeNet-Plus 独立测试集" value={`${lenet.lenet_plus.test_acc_pct}%`} sub={`参数 ${(lenet.lenet_plus.params / 1000).toFixed(1)}K`} accent="signal" />
                <MetricTile label="首轮验证准确率对比" value={`${lenet.lenet5.history[0].val_acc}% → ${lenet.lenet_plus.history[0].val_acc}%`} sub="ReLU + BN 收敛大幅提速" accent="positive" />
                <MetricTile label="严格数据划分" value="55k / 5k / 10k" sub="消除原代码验证集泄漏" />
              </div>

              <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                <LineChartSVG
                  title="验证集准确率收敛曲线 (Epoch 1–8)"
                  yLabel="Val Acc (%)"
                  series={[
                    { name: 'LeNet-5 基线', color: '#1D4ED8', values: lenet.lenet5.history.map((h: any) => ({ x: h.epoch, y: h.val_acc })) },
                    { name: 'LeNet-Plus 改良', color: '#FF4D00', values: lenet.lenet_plus.history.map((h: any) => ({ x: h.epoch, y: h.val_acc })) },
                  ]}
                />
                <LineChartSVG
                  title="验证集损失下降曲线 (Epoch 1–8)"
                  yLabel="Val Loss"
                  series={[
                    { name: 'LeNet-5 基线', color: '#1D4ED8', values: lenet.lenet5.history.map((h: any) => ({ x: h.epoch, y: h.val_loss })) },
                    { name: 'LeNet-Plus 改良', color: '#FF4D00', values: lenet.lenet_plus.history.map((h: any) => ({ x: h.epoch, y: h.val_loss })) },
                  ]}
                />
              </div>

              <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                <div>
                  <div className="font-mono-tech text-[11px] font-semibold mb-1.5">
                    LeNet-5 第一层 5×5 卷积特征图可视化（输入数字 7 → 6 通道笔画响应）
                  </div>
                  <img src={expImgUrl('ch3', lenet.images.conv1_fmaps)} alt="Conv1特征图" className="w-full border border-[#161615]" />
                </div>
                <div>
                  <div className="font-mono-tech text-[11px] font-semibold mb-1.5">
                    MNIST 独立测试集典型误判样本分析（笔画粘连或书写畸变）
                  </div>
                  <img src={expImgUrl('ch3', lenet.images.misclassified)} alt="误判样本" className="w-full border border-[#161615]" />
                </div>
              </div>
            </div>
          </BlueprintCard>

          {/* 上机 3-3：ResNet18 CIFAR-100 完整训练 */}
          <BlueprintCard figNo="LAB 03.3" tag="上机 3 · 练习 3" title="ResNet18 在 CIFAR-100 上的正式训练与高频混淆分析">
            <div className="space-y-4">
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                <MetricTile label="ResNet18 Best Top-1" value={`${cifar.resnet18.best_top1_pct}%`} sub={`最后一轮 ${cifar.resnet18.last_top1_pct}%`} accent="signal" />
                <MetricTile label="ResNet18 Best Top-5" value={`${cifar.resnet18.best_top5_pct}%`} sub="100 类别独立测试集" accent="positive" />
                <MetricTile label="模型参数量" value={`${cifar.resnet18.params_m} M`} sub={`单图延迟 ${cifar.resnet18.latency_ms} ms`} />
                <MetricTile label="正式训练轮数" value={`${cifar.resnet18.epochs} Epochs`} sub={`4090 耗时 ${cifar.resnet18.train_time_s} s`} />
              </div>

              <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
                <div className="lg:col-span-7 grid grid-cols-1 gap-4">
                  <LineChartSVG
                    title="ResNet18 CIFAR-100 训练与测试准确率曲线"
                    yLabel="Accuracy (%)"
                    series={[
                      { name: 'Train Top-1', color: '#1D4ED8', dashed: true, values: cifar.resnet18.history.map((h: any) => ({ x: h.epoch, y: h.train_acc })) },
                      { name: 'Test Top-1', color: '#FF4D00', values: cifar.resnet18.history.map((h: any) => ({ x: h.epoch, y: h.test_top1 })) },
                      { name: 'Test Top-5', color: '#10B981', values: cifar.resnet18.history.map((h: any) => ({ x: h.epoch, y: h.test_top5 })) },
                    ]}
                  />
                </div>
                <div className="lg:col-span-5 bg-[#F6F4EE] border border-[#161615] p-3.5">
                  <div className="font-mono-tech text-xs font-bold mb-2.5">
                    100×100 混淆矩阵中最高频的 Top-8 易混淆类别对
                  </div>
                  <div className="space-y-1.5 text-xs">
                    {cifar.top_confused_pairs.slice(0, 8).map((p: any, idx: number) => (
                      <div key={idx} className="flex items-center justify-between bg-[#FFFFFF] border border-[#161615]/25 px-2.5 py-1.5 font-mono-tech">
                        <span>
                          <strong className="text-[#161615]">{p.true}</strong>
                          <span className="mx-1.5 text-[#FF4D00]">→</span>
                          <span className="text-[#F43F5E]">{p.pred}</span>
                        </span>
                        <span className="font-bold text-[#52514E]">{p.count} 次</span>
                      </div>
                    ))}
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
          {/* 3-E: ResNet18 vs MobileNetV2 + Grad-CAM */}
          <BlueprintCard figNo="UPG. 3-E" tag="现代轻量架构 + 可解释性" title="CIFAR-100 架构对比（ResNet18 vs MobileNetV2）与 Grad-CAM 归因分析">
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 mb-5">
              <div className="lg:col-span-6">
                <LineChartSVG
                  title="ResNet18 与 MobileNetV2 测试集 Top-1 准确率对比"
                  yLabel="Test Top-1 (%)"
                  series={[
                    { name: `ResNet18 (${cifar.resnet18.params_m}M)`, color: '#FF4D00', values: cifar.resnet18.history.map((h: any) => ({ x: h.epoch, y: h.test_top1 })) },
                    { name: `MobileNetV2 (${cifar.mobilenetv2.params_m}M)`, color: '#1D4ED8', values: cifar.mobilenetv2.history.map((h: any) => ({ x: h.epoch, y: h.test_top1 })) },
                  ]}
                />
              </div>
              <div className="lg:col-span-6 overflow-x-auto flex flex-col justify-between gap-3">
                <table className="w-full text-xs border-collapse bg-[#FFFFFF] border border-[#161615]">
                  <thead>
                    <tr className="bg-[#ECE8DD] border-b border-[#161615]">
                      <th className="p-2 text-left font-mono-tech">模型架构</th>
                      <th className="p-2 text-right font-mono-tech">参数量</th>
                      <th className="p-2 text-right font-mono-tech">Best Top-1</th>
                      <th className="p-2 text-right font-mono-tech">Best Top-5</th>
                      <th className="p-2 text-right font-mono-tech">推理延迟</th>
                    </tr>
                  </thead>
                  <tbody className="font-mono-tech">
                    <tr className="border-b border-[#161615]/20">
                      <td className="p-2.5 font-sans font-bold">ResNet18（残差基准）</td>
                      <td className="p-2.5 text-right">{cifar.resnet18.params_m} M</td>
                      <td className="p-2.5 text-right font-bold text-[#FF4D00]">{cifar.resnet18.best_top1_pct}%</td>
                      <td className="p-2.5 text-right">{cifar.resnet18.best_top5_pct}%</td>
                      <td className="p-2.5 text-right">{cifar.resnet18.latency_ms} ms</td>
                    </tr>
                    <tr>
                      <td className="p-2.5 font-sans font-bold">MobileNetV2（深度可分离轻量）</td>
                      <td className="p-2.5 text-right font-bold text-[#059669]">{cifar.mobilenetv2.params_m} M</td>
                      <td className="p-2.5 text-right font-bold text-[#1D4ED8]">{cifar.mobilenetv2.best_top1_pct}%</td>
                      <td className="p-2.5 text-right">{cifar.mobilenetv2.best_top5_pct}%</td>
                      <td className="p-2.5 text-right">{cifar.mobilenetv2.latency_ms} ms</td>
                    </tr>
                  </tbody>
                </table>
                <div className="bg-[#F6F4EE] border border-[#161615]/30 p-3 text-xs text-[#52514E] leading-relaxed">
                  <strong>架构对比小结：</strong>
                  MobileNetV2 借助深度可分离卷积与倒残差结构，参数量仅为 ResNet18 的约{' '}
                  <strong>{((cifar.mobilenetv2.params_m / cifar.resnet18.params_m) * 100).toFixed(0)}%</strong>，仍保持了接近的分类性能，体现了面向端侧与移动部署的精度-参数量权衡。
                </div>
              </div>
            </div>

            <div>
              <div className="font-mono-tech text-xs font-bold mb-2.5">
                Grad-CAM 类激活热力图（检查 ResNet18 做出正确/错误判断时聚焦的图像区域）
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
                {cifar.gradcam_cases.map((c: any, idx: number) => (
                  <div key={idx} className="border border-[#161615] bg-[#FFFFFF] p-2.5 space-y-2">
                    <div className="flex items-center justify-between font-mono-tech text-[10px]">
                      <span className={`px-1.5 py-0.5 font-bold ${c.kind === 'correct' ? 'bg-[#10B981]/15 text-[#059669]' : 'bg-[#F43F5E]/15 text-[#E11D48]'}`}>
                        {c.kind === 'correct' ? '预测正确' : '误判案例'}
                      </span>
                      <span>GT: {c.true_label}</span>
                    </div>
                    <SplitComparator
                      beforeLabel="原图"
                      afterLabel="Grad-CAM"
                      heightClass="h-36"
                      beforeContent={<img src={expImgUrl('ch3', c.orig_image)} alt="原图" className="w-full h-full object-cover" />}
                      afterContent={<img src={expImgUrl('ch3', c.cam_image)} alt="CAM" className="w-full h-full object-cover" />}
                    />
                    <div className="font-mono-tech text-[11px] flex justify-between">
                      <span>Pred: <strong>{c.pred_label}</strong></span>
                      <span className="text-[#FF4D00]">{c.top5[0].prob}%</span>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </BlueprintCard>

          {/* 3-F: 闭集 ResNet18 vs 开放词汇 CLIP */}
          <BlueprintCard figNo="UPG. 3-F" tag="前沿开放词汇分类" title="闭集监督分类（ResNet18）与开放词汇图文分类（CLIP ViT-B-32）对比">
            <div className="space-y-4">
              <p className="text-xs sm:text-sm text-[#52514E] leading-relaxed">
                呼应上机 3 练习 3 思考题：CIFAR-100 训练的 ResNet18 只能在固定的 100 个类别中输出 Softmax 概率，当输入不在 100 类内的外部照片（如埃菲尔铁塔、人物肖像）时，往往会以高置信度强行误判为某个无关类别。引入预训练多模态模型 <strong>CLIP（ViT-B-32）</strong> 后，无需重新训练即可通过自然语言提示词实现开放词汇零样本分类。
              </p>

              <div className="flex flex-wrap gap-2">
                {cifar.clip_comparison.map((item: any, idx: number) => (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => setExtIdx(idx)}
                    className={`px-3 py-1.5 text-xs font-semibold border cursor-pointer ${
                      idx === extIdx ? 'bg-[#161615] text-[#F6F4EE] border-[#161615]' : 'bg-[#F6F4EE] text-[#161615] border-[#161615]/35'
                    }`}
                  >
                    {item.title}
                  </button>
                ))}
              </div>

              {activeExt && (
                <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
                  <div className="lg:col-span-4">
                    <SplitComparator
                      beforeLabel="外部原图"
                      afterLabel="ResNet18 Grad-CAM"
                      heightClass="h-60"
                      beforeContent={<img src={expImgUrl('ch3', activeExt.image)} alt={activeExt.title} className="w-full h-full object-cover" />}
                      afterContent={<img src={expImgUrl('ch3', activeExt.cam_image)} alt="CAM" className="w-full h-full object-cover" />}
                    />
                  </div>
                  <div className="lg:col-span-4 bg-[#FFFFFF] border border-[#1D4ED8] p-3.5">
                    <div className="font-mono-tech text-xs font-bold text-[#1D4ED8] mb-3">
                      ResNet18（CIFAR-100 固定 100 类闭集）Top-5
                    </div>
                    <HorizontalBarList
                      unit="%"
                      maxVal={100}
                      items={activeExt.resnet18_top5.map((r: any, i: number) => ({
                        label: r.label,
                        value: r.prob,
                        color: i === 0 ? '#F43F5E' : '#1D4ED8',
                      }))}
                    />
                  </div>
                  <div className="lg:col-span-4 bg-[#FFFFFF] border border-[#FF4D00] p-3.5">
                    <div className="font-mono-tech text-xs font-bold text-[#FF4D00] mb-3">
                      CLIP ViT-B-32（零样本开放文本匹配）
                    </div>
                    <HorizontalBarList
                      unit="%"
                      maxVal={100}
                      items={activeExt.clip_results.slice(0, 5).map((r: any, i: number) => ({
                        label: r.prompt,
                        value: r.prob,
                        highlight: i === 0,
                        color: i === 0 ? '#10B981' : '#52514E',
                      }))}
                    />
                  </div>
                </div>
              )}
            </div>
          </BlueprintCard>
        </div>
      )}
    </div>
  )
}
