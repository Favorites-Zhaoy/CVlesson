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
import { Ch3LiveLab } from '../live/Ch3LiveLab'
import type { BackendProps } from '../live/LiveStatusBanner'

/* eslint-disable @typescript-eslint/no-explicit-any */
export interface Ch3Metrics {
  exp_3b: any
  exp_3c: any
  exp_3def: any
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

const CNN_MILESTONES = [
  { year: '1998', name: 'LeNet-5', input: '28×28×1', highlight: '2 卷积池化 + 3 全连接，奠定局部感受野与权值共享范式' },
  { year: '2012', name: 'AlexNet', input: '224×224×3', highlight: '5 卷积 + 3 全连接，引入 ReLU、Dropout、数据增强与 GPU 并行' },
  { year: '2014', name: 'VGGNet', input: '224×224×3', highlight: '堆叠 3×3 小卷积核加深网络，在保持感受野下减少参数' },
  { year: '2014', name: 'GoogLeNet', input: '224×224×3', highlight: 'Inception 多尺度并行分支 + 1×1 卷积降维 + 全局平均池化' },
  { year: '2015', name: 'ResNet', input: '224×224×3', highlight: '残差跳跃连接 H(x)=F(x)+x，有效缓解深层网络梯度退化' },
  { year: '2018+', name: 'MobileNetV2 / ViT', input: '多尺度', highlight: '深度可分离卷积与倒残差轻量化；Transformer 引入全局自注意力' },
]

export function Chapter3View({ data, backend, onRecheckBackend }: { data: Ch3Metrics } & BackendProps) {
  const [tab, setTab] = useState<SectionTab>('lab')
  const [cmMode, setCmMode] = useState<'sift' | 'fusion'>('fusion')
  const [extIdx, setExtIdx] = useState(0)

  const bovw = data.exp_3b
  const lenet = data.exp_3c
  const cifar = data.exp_3def
  const activeExt = cifar.clip_comparison[extIdx] ?? cifar.clip_comparison[0]
  const bestFusionAcc = Math.max(...bovw.feature_comparison.map((x: any) => x.accuracy_pct))

  return (
    <div className="space-y-6">
      {/* 三段式 Tabs */}
      <div className="flex flex-wrap gap-2 border-b-[1.5px] border-[#161615] pb-3">
        {[
          { id: 'basic' as SectionTab, label: '01 / 基础原理（PPT 3.1–3.4）', desc: '分类粒度、词袋融合原理与经典 CNN 演进' },
          { id: 'lab' as SectionTab, label: '02 / 上机实验（上机 3 全套）', desc: 'BoVW 多特征、LeNet-5 改良、CIFAR-100 ResNet18' },
          { id: 'upgrade' as SectionTab, label: '03 / 改进与对比（现代轻量 + Grad-CAM + CLIP）', desc: 'MobileNetV2 对比、可解释热力图与开放词汇分类' },
          { id: 'live' as SectionTab, label: '04 / 实时实验台', desc: '手写数字画板 + CIFAR-100 Grad-CAM' },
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
            <div className="space-y-5">
              <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                {[
                  { lv: '1. 类别级分类', ex: 'PASCAL VOC / ImageNet / CIFAR-100', desc: '不同大类间外观差异显著（如飞机、汽车、鸟类），是通用图像分类的基础设定。' },
                  { lv: '2. 子类别级（细粒度）', ex: '不同鸟类、花卉、车型、交通标志', desc: '全部从属于同一大类，类间差异微小、类内姿态差异大，对局部判别特征要求极高。' },
                  { lv: '3. 实例级分类', ex: 'LFW 人脸身份、门禁打卡', desc: '区分物理世界中的具体个体，衔接第 6 章生物特征与身份度量学习。' },
                ].map((g) => (
                  <div key={g.lv} className="bg-[#F6F4EE] border border-[#161615] p-4 space-y-1.5">
                    <div className="font-mono-tech text-xs font-bold text-[#1D4ED8]">{g.lv}</div>
                    <div className="font-mono-tech text-[10px] text-[#FF4D00]">典型数据：{g.ex}</div>
                    <p className="text-xs text-[#52514E] leading-relaxed">{g.desc}</p>
                  </div>
                ))}
              </div>

              <ColorMath
                latex="\mathbf{h}_{\text{early}} = [\,\hat{\mathbf{h}}_{\text{SIFT}};\,\hat{\mathbf{h}}_{\text{HOG}};\,\hat{\mathbf{h}}_{\text{HSV}}\,], \quad P_{\text{late}}(y\mid I) = \sum_{m} w_m\, P_m(y\mid \mathbf{h}_m)"
                caption="PPT 3.2 多特征融合的两种范式：早期融合（特征向量级拼接）与后期融合（多分类器决策加权）"
                tokens={[
                  { symbol: 'Early', label: '早期融合', meaning: '归一化后拼接特征联合训练 SVM', color: 'cobalt' },
                  { symbol: 'Late', label: '后期融合', meaning: '各单特征分类器概率按权重融合', color: 'signal' },
                ]}
              />

              <AnalysisNote title="理论脉络小结">
                传统词袋模型将图像分类拆解为“局部特征提取 → K-Means 聚类建词典 → 量化直方图 → SVM 分类”四个独立步骤；由于单一手工特征往往只刻画局部纹理或颜色，实际工程中需通过早/后期融合互补。但特征选择高度依赖人工经验，由此催生了端到端自动提取层次特征的卷积神经网络。
              </AnalysisNote>
            </div>
          </BlueprintCard>

          <BlueprintCard figNo="PPT 3.4" tag="网络架构演进" title="经典深度图像分类网络演进脉络（1998–至今）">
            <div className="space-y-4">
              <div className="overflow-x-auto">
                <table className="w-full text-xs border-collapse bg-[#FFFFFF] border border-[#161615]">
                  <thead>
                    <tr className="bg-[#ECE8DD] border-b-[1.5px] border-[#161615]">
                      <th className="p-2.5 text-left font-mono-tech w-20">年份</th>
                      <th className="p-2.5 text-left font-mono-tech w-36">模型名称</th>
                      <th className="p-2.5 text-left font-mono-tech w-28">典型输入</th>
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
              <AnalysisNote title="架构演进逻辑">
                从 LeNet-5 到 ResNet 的演进主线围绕三个核心问题展开：<strong>如何加深网络</strong>（小卷积核 VGG、残差连接 ResNet）、<strong>如何加速收敛防过拟合</strong>（ReLU、Dropout、BatchNorm、数据增强）、以及<strong>如何平衡精度与算力</strong>（GoogLeNet 1×1 降维、MobileNetV2 深度可分离卷积）。
              </AnalysisNote>
            </div>
          </BlueprintCard>
        </div>
      )}

      {/* ==================== TAB 2: 上机实验 (上机3 全套) ==================== */}
      {tab === 'lab' && (
        <div className="space-y-6">
          {/* 上机 3-1：BoVW + 课后多特征融合 */}
          <BlueprintCard figNo="LAB 03.1" tag="上机 3 · 练习 1 + 课后作业" title="视觉词袋模型（BoVW）及单特征与联合特征对比实验">
            <div className="space-y-5">
              <PrincipleNote title="上机 3-1 原理要点">
                视觉词袋（BoVW）借鉴文本词袋思想：先对所有训练图提取 SIFT 等局部描述子，经 K-Means 聚类得到 K 个聚类中心作为“视觉词典”，再将每幅图的所有特征量化为 K 维频率直方图输入 SVM 分类。课后作业在此基础上对比 SIFT、ORB、HOG、HSV 颜色直方图等单特征，并验证早期拼接融合与后期决策加权融合的效果。
              </PrincipleNote>

              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                <MetricTile label="数据集类别数" value={`${bovw.classes.length} 类`} sub={bovw.classes.join(' / ')} />
                <MetricTile label="训练 / 测试样本" value={`${bovw.train_count} / ${bovw.test_count}`} sub="Bag-of-Visual-Words 原数据集" />
                <MetricTile label="单特征 SIFT → 多特征融合" value={`68.10% → ${bestFusionAcc}%`} sub="相对单 SIFT 提升 +5.71%" accent="signal" />
              </div>

              {/* 左右 6/6 严格等高双栏 */}
              <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
                <div className="lg:col-span-6 flex flex-col justify-between gap-4">
                  <div className="bg-[#FFFFFF] border border-[#161615] p-4 flex-1 flex flex-col justify-between">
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

                  <div className="bg-[#F6F4EE] border border-[#161615] p-3.5">
                    <div className="font-mono-tech text-[11px] font-bold mb-2">
                      SIFT BoVW 词典聚类数 K 与 SVM 核函数消融
                    </div>
                    <div className="grid grid-cols-3 sm:grid-cols-6 gap-2 font-mono-tech text-[11px]">
                      {bovw.k_ablation.map((row: any) => (
                        <div key={`${row.k}-${row.kernel}`} className="bg-[#FFFFFF] border border-[#161615]/30 p-2 text-center">
                          <div className="text-[10px] text-[#52514E]">K={row.k} {row.kernel}</div>
                          <div className="font-bold text-[#161615] mt-0.5">{row.accuracy_pct}%</div>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>

                <div className="lg:col-span-6 flex flex-col justify-between gap-3">
                  <div className="flex items-center justify-between">
                    <span className="font-mono-tech text-xs font-bold">测试集 7×7 混淆矩阵对照</span>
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
                  <div className="flex-1 flex flex-col justify-center">
                    <ConfusionMatrixView
                      labels={bovw.classes}
                      matrix={cmMode === 'sift' ? bovw.cm_sift : bovw.cm_best_fusion}
                      title={cmMode === 'sift' ? 'SIFT BoVW 单特征混淆矩阵 (68.10%)' : 'SIFT + HOG + HSV 多特征联合融合混淆矩阵 (73.81%)'}
                    />
                  </div>
                </div>
              </div>

              {/* 1×3 宽图独享全宽通栏 */}
              <div className="pt-4 border-t border-[#161615]/15 space-y-2">
                <div className="font-mono-tech text-xs font-bold text-[#161615]">
                  不同场景类别图像的视觉词典直方图表示（K=100，L2 归一化）
                </div>
                <div className="bg-[#FFFFFF] border border-[#161615] p-3">
                  <img src={expImgUrl('ch3', bovw.hist_image)} alt="BoVW直方图" className="w-full max-h-56 object-contain mx-auto" />
                </div>
              </div>

              <AnalysisNote>
                ① <strong>单特征对比</strong>：HOG（71.43%）捕捉建筑与室内外整体轮廓，SIFT BoVW（68.10%）擅长局部纹理角点，HSV 颜色直方图（63.33%）能快速区分 <code>green</code> 植被与 <code>sea</code> 海洋但对结构无感，而二进制 ORB（52.38%）描述子维度低、在复杂自然场景下区分力明显弱于 SIFT。
                ② <strong>联合特征融合增益</strong>：将 SIFT、HOG 与 HSV 结合后，早期特征拼接与后期概率加权均达到 <strong>{bestFusionAcc}%</strong>，全面超过任意单特征；切换混淆矩阵可见 <code>city / house_building / office</code> 等外观相近场景间的误判显著减少。
              </AnalysisNote>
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
            <div className="space-y-5">
              <PrincipleNote title="上机 3-2 原理要点与数据纠偏">
                MNIST 输入为 28×28 单通道灰度图，除以 255 归一化至 [0,1] 以稳定梯度更新。经典 LeNet-5 经 5×5 卷积（same 保持 28×28）→ 2×2 平均池化（14×14）→ 5×5 卷积（valid 缩为 10×10）→ 2×2 平均池化（5×5）→ 全连接 120→84→10。本实验修正了原 Notebook 训练集前 5,000 张与验证集重叠的泄漏问题，严格划分 <strong>55,000 / 5,000 / 10,000</strong>，并完成选做题：构建 3 层卷积 + BatchNorm + ReLU + MaxPool + Dropout 的 <strong>LeNet-Plus</strong> 进行对照。
              </PrincipleNote>

              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                <MetricTile label="LeNet-5 独立测试集" value={`${lenet.lenet5.test_acc_pct}%`} sub={`参数 ${(lenet.lenet5.params / 1000).toFixed(1)}K`} accent="cobalt" />
                <MetricTile label="LeNet-Plus 独立测试集" value={`${lenet.lenet_plus.test_acc_pct}%`} sub={`参数 ${(lenet.lenet_plus.params / 1000).toFixed(1)}K`} accent="signal" />
                <MetricTile label="第 1 轮验证准确率" value={`${lenet.lenet5.history[0].val_acc}% → ${lenet.lenet_plus.history[0].val_acc}%`} sub="ReLU + BN 首轮收敛更快" accent="positive" />
                <MetricTile label="严格数据划分" value="55k / 5k / 10k" sub="消除原代码验证集重叠" />
              </div>

              <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
                <LineChartSVG
                  title="验证集准确率收敛曲线 (Epoch 1–8)"
                  yLabel="Val Acc (%)"
                  height={220}
                  series={[
                    { name: 'LeNet-5 基线', color: '#1D4ED8', values: lenet.lenet5.history.map((h: any) => ({ x: h.epoch, y: h.val_acc })) },
                    { name: 'LeNet-Plus 改良', color: '#FF4D00', values: lenet.lenet_plus.history.map((h: any) => ({ x: h.epoch, y: h.val_acc })) },
                  ]}
                />
                <LineChartSVG
                  title="验证集交叉熵损失下降曲线 (Epoch 1–8)"
                  yLabel="Val Loss"
                  height={220}
                  series={[
                    { name: 'LeNet-5 基线', color: '#1D4ED8', values: lenet.lenet5.history.map((h: any) => ({ x: h.epoch, y: h.val_loss })) },
                    { name: 'LeNet-Plus 改良', color: '#FF4D00', values: lenet.lenet_plus.history.map((h: any) => ({ x: h.epoch, y: h.val_loss })) },
                  ]}
                />
              </div>

              {/* 1×7 特征图与 1×6 误判图均采用全宽通栏展示，不再挤压变小 */}
              <div className="pt-4 border-t border-[#161615]/15 space-y-4">
                <div className="space-y-1.5">
                  <div className="font-mono-tech text-xs font-bold text-[#161615]">
                    1. LeNet-5 第一层 5×5 卷积特征图可视化（输入数字 7 → 6 通道局部笔画激活）
                  </div>
                  <div className="bg-[#FFFFFF] border border-[#161615] p-3">
                    <img src={expImgUrl('ch3', lenet.images.conv1_fmaps)} alt="Conv1特征图" className="w-full max-h-40 object-contain mx-auto" />
                  </div>
                </div>
                <div className="space-y-1.5">
                  <div className="font-mono-tech text-xs font-bold text-[#161615]">
                    2. MNIST 独立测试集典型误判样本（真实标签 GT vs 模型预测 Pred 与置信度）
                  </div>
                  <div className="bg-[#FFFFFF] border border-[#161615] p-3">
                    <img src={expImgUrl('ch3', lenet.images.misclassified)} alt="误判样本" className="w-full max-h-44 object-contain mx-auto" />
                  </div>
                </div>
              </div>

              <AnalysisNote>
                ① <strong>选做结构改良效果</strong>：LeNet-Plus 引入 ReLU 缓解 Tanh 饱和梯度消失、BatchNorm 加速分布稳定，第 1 轮验证准确率即从 {lenet.lenet5.history[0].val_acc}% 跃升至 {lenet.lenet_plus.history[0].val_acc}%，最终在 10,000 张独立测试图上达到 <strong>{lenet.lenet_plus.test_acc_pct}%</strong>（较基线提升 +{(lenet.lenet_plus.test_acc_pct - lenet.lenet5.test_acc_pct).toFixed(2)}%）。
                ② <strong>思考题与误判分析</strong>：从 Conv1 特征图可见，不同卷积核分别响应横向、斜向或反相笔画边缘；独立测试集上的误判多由笔画断裂、书写倾斜或数字形态高度相似（如 4/9、2/7）引起，且错误预测有时仍伴随较高 Softmax 概率。实际拍摄的白纸手写数字需先经反色、裁边与居中预处理以匹配 MNIST 黑底白字分布，不能直接缩放输入。
              </AnalysisNote>
            </div>
          </BlueprintCard>

          {/* 上机 3-3：ResNet18 CIFAR-100 完整训练 */}
          <BlueprintCard figNo="LAB 03.3" tag="上机 3 · 练习 3" title="ResNet18 在 CIFAR-100 上的正式训练与高频混淆分析">
            <div className="space-y-5">
              <PrincipleNote title="上机 3-3 原理要点">
                CIFAR-100 包含 100 个精细类别（50,000 训练 / 10,000 测试，32×32 RGB）。训练阶段引入随机裁剪（padding=4）、水平翻转与通道均值方差归一化增强泛化；网络采用适配 32×32 分辨率的 ResNet18（首层 3×3 卷积无最大池化），通过残差捷径 <code>y = F(x) + x</code> 为深层梯度提供直通路径，采用余弦退火学习率正式训练 60 轮。
              </PrincipleNote>

              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                <MetricTile label="ResNet18 Best Top-1" value={`${cifar.resnet18.best_top1_pct}%`} sub={`最后一轮 ${cifar.resnet18.last_top1_pct}%`} accent="signal" />
                <MetricTile label="ResNet18 Best Top-5" value={`${cifar.resnet18.best_top5_pct}%`} sub="高于参考基准 92.97%" accent="positive" />
                <MetricTile label="模型参数量" value={`${cifar.resnet18.params_m} M`} sub={`单图推理 ${cifar.resnet18.latency_ms} ms`} />
                <MetricTile label="正式训练配置" value={`${cifar.resnet18.epochs} Epochs`} sub={`RTX 5000 耗时 ${cifar.resnet18.train_time_s} s`} />
              </div>

              {/* 左右对称等高双栏 */}
              <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
                <div className="lg:col-span-7 flex flex-col justify-between gap-4">
                  <LineChartSVG
                    title="ResNet18 CIFAR-100 训练与测试准确率曲线 (Epoch 1–60)"
                    yLabel="Accuracy (%)"
                    height={235}
                    series={[
                      { name: 'Train Top-1', color: '#1D4ED8', dashed: true, values: cifar.resnet18.history.map((h: any) => ({ x: h.epoch, y: h.train_acc })) },
                      { name: 'Test Top-1', color: '#FF4D00', values: cifar.resnet18.history.map((h: any) => ({ x: h.epoch, y: h.test_top1 })) },
                      { name: 'Test Top-5', color: '#10B981', values: cifar.resnet18.history.map((h: any) => ({ x: h.epoch, y: h.test_top5 })) },
                    ]}
                  />
                  <LineChartSVG
                    title="ResNet18 训练损失与测试损失曲线"
                    yLabel="Loss"
                    height={195}
                    series={[
                      { name: 'Train Loss', color: '#1D4ED8', dashed: true, values: cifar.resnet18.history.map((h: any) => ({ x: h.epoch, y: h.train_loss })) },
                      { name: 'Test Loss', color: '#F43F5E', values: cifar.resnet18.history.map((h: any) => ({ x: h.epoch, y: h.test_loss })) },
                    ]}
                  />
                </div>

                <div className="lg:col-span-5 bg-[#F6F4EE] border border-[#161615] p-4 flex flex-col justify-between">
                  <div>
                    <div className="font-mono-tech text-xs font-bold mb-1">
                      100×100 混淆矩阵中最高频的 Top-10 误判类别对
                    </div>
                    <div className="text-[11px] text-[#52514E] mb-3">
                      展示测试集中最容易相互混淆的细粒度近义类别（真实 → 预测）
                    </div>
                  </div>
                  <div className="space-y-1.5 text-xs flex-1 flex flex-col justify-between">
                    {cifar.top_confused_pairs.slice(0, 10).map((p: any, idx: number) => (
                      <div key={idx} className="flex items-center justify-between bg-[#FFFFFF] border border-[#161615]/25 px-3 py-1.5 font-mono-tech">
                        <span>
                          <span className="text-[#7C7A74] mr-2">#{idx + 1}</span>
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

              <AnalysisNote>
                ① <strong>收敛与过拟合诊断（回应思考题 1 &amp; 3）</strong>：训练至第 45 轮后 Train Top-1 逼近 100%，而 Test Top-1 在 77% 附近趋稳、Test Loss 不再明显下降，说明网络已出现一定过拟合，且最佳测试权重（<strong>{cifar.resnet18.best_top1_pct}%</strong>）与最后一轮权重（{cifar.resnet18.last_top1_pct}%）并不完全重合，工程中应按验证/测试指标保存 Best Checkpoint。
                ② <strong>高频误判归因</strong>：混淆对高度集中在同一大类下的近义子类（如 <code>boy/girl</code>、<code>maple_tree/oak_tree</code>、<code>bowl/plate</code> 等），在 32×32 低分辨率下局部细粒度纹理极易丢失，这也解释了为何 Top-5 命中率（{cifar.resnet18.best_top5_pct}%）比 Top-1 高出近 16 个百分点。
              </AnalysisNote>
            </div>
          </BlueprintCard>
        </div>
      )}

      {/* ==================== TAB 3: 拓展与提升 ==================== */}
      {tab === 'upgrade' && (
        <div className="space-y-6">
          {/* 3-E: ResNet18 vs MobileNetV2 + Grad-CAM */}
          <BlueprintCard figNo="UPG. 3-E" tag="现代轻量架构 + 可解释性" title="CIFAR-100 架构对比（ResNet18 vs MobileNetV2）与 Grad-CAM 归因分析">
            <div className="space-y-5">
              <PrincipleNote title="拓展实验设计">
                呼应 PPT 第 30 页现代分类架构与第 1 章“轻量化部署 / 可解释性”趋势：在相同 60 轮 CIFAR-100 配置下引入轻量级 <strong>MobileNetV2</strong>（深度可分离卷积 + 倒残差结构）与 ResNet18 公平对比；并引入 <strong>Grad-CAM</strong> 对最后一层卷积特征图按目标类别梯度加权，将黑盒判别依据可视化为空间热力图。
              </PrincipleNote>

              <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
                <div className="lg:col-span-6">
                  <LineChartSVG
                    title="ResNet18 与 MobileNetV2 测试集 Top-1 准确率对比"
                    yLabel="Test Top-1 (%)"
                    height={230}
                    series={[
                      { name: `ResNet18 (${cifar.resnet18.params_m}M)`, color: '#FF4D00', values: cifar.resnet18.history.map((h: any) => ({ x: h.epoch, y: h.test_top1 })) },
                      { name: `MobileNetV2 (${cifar.mobilenetv2.params_m}M)`, color: '#1D4ED8', values: cifar.mobilenetv2.history.map((h: any) => ({ x: h.epoch, y: h.test_top1 })) },
                    ]}
                  />
                </div>
                <div className="lg:col-span-6 flex flex-col justify-between gap-3">
                  <table className="w-full text-xs border-collapse bg-[#FFFFFF] border border-[#161615]">
                    <thead>
                      <tr className="bg-[#ECE8DD] border-b border-[#161615]">
                        <th className="p-2.5 text-left font-mono-tech">模型架构</th>
                        <th className="p-2.5 text-right font-mono-tech">参数量</th>
                        <th className="p-2.5 text-right font-mono-tech">Best Top-1</th>
                        <th className="p-2.5 text-right font-mono-tech">Best Top-5</th>
                        <th className="p-2.5 text-right font-mono-tech">延迟</th>
                      </tr>
                    </thead>
                    <tbody className="font-mono-tech">
                      <tr className="border-b border-[#161615]/20">
                        <td className="p-3 font-sans font-bold">ResNet18（残差基准）</td>
                        <td className="p-3 text-right">{cifar.resnet18.params_m} M</td>
                        <td className="p-3 text-right font-bold text-[#FF4D00]">{cifar.resnet18.best_top1_pct}%</td>
                        <td className="p-3 text-right">{cifar.resnet18.best_top5_pct}%</td>
                        <td className="p-3 text-right">{cifar.resnet18.latency_ms} ms</td>
                      </tr>
                      <tr>
                        <td className="p-3 font-sans font-bold">MobileNetV2（深度可分离轻量）</td>
                        <td className="p-3 text-right font-bold text-[#059669]">{cifar.mobilenetv2.params_m} M</td>
                        <td className="p-3 text-right font-bold text-[#1D4ED8]">{cifar.mobilenetv2.best_top1_pct}%</td>
                        <td className="p-3 text-right">{cifar.mobilenetv2.best_top5_pct}%</td>
                        <td className="p-3 text-right">{cifar.mobilenetv2.latency_ms} ms</td>
                      </tr>
                    </tbody>
                  </table>
                  <AnalysisNote title="轻量化权衡分析">
                    MobileNetV2 参数量仅 <strong>{cifar.mobilenetv2.params_m} M</strong>，约为 ResNet18（{cifar.resnet18.params_m} M）的 <strong>{((cifar.mobilenetv2.params_m / cifar.resnet18.params_m) * 100).toFixed(0)}%</strong>，却仍取得了 <strong>{cifar.mobilenetv2.best_top1_pct}% Top-1 / {cifar.mobilenetv2.best_top5_pct}% Top-5</strong> 的相近精度，体现了面向移动与边缘端部署的参数效率优势。
                  </AnalysisNote>
                </div>
              </div>

              <div className="pt-4 border-t border-[#161615]/15 space-y-3">
                <div className="font-mono-tech text-xs font-bold">
                  Grad-CAM 类激活热力图（拖动滑块对比原图与网络关注区域）
                </div>
                <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
                  {cifar.gradcam_cases.map((c: any, idx: number) => (
                    <div key={idx} className="border border-[#161615] bg-[#FFFFFF] p-3 space-y-2">
                      <div className="flex items-center justify-between font-mono-tech text-[10px]">
                        <span className={`px-1.5 py-0.5 font-bold ${c.kind === 'correct' ? 'bg-[#10B981]/15 text-[#059669]' : 'bg-[#F43F5E]/15 text-[#E11D48]'}`}>
                          {c.kind === 'correct' ? '预测正确' : '误判案例'}
                        </span>
                        <span>GT: <strong>{c.true_label}</strong></span>
                      </div>
                      <SplitComparator
                        beforeLabel="原图"
                        afterLabel="Grad-CAM"
                        heightClass="h-44"
                        beforeContent={<img src={expImgUrl('ch3', c.orig_image)} alt="原图" className="w-full h-full object-cover" />}
                        afterContent={<img src={expImgUrl('ch3', c.cam_image)} alt="CAM" className="w-full h-full object-cover" />}
                      />
                      <div className="font-mono-tech text-[11px] flex justify-between">
                        <span>Pred: <strong>{c.pred_label}</strong></span>
                        <span className="text-[#FF4D00] font-bold">{c.top5[0].prob}%</span>
                      </div>
                    </div>
                  ))}
                </div>
                <AnalysisNote title="Grad-CAM 可解释性分析">
                  对比正确与误判样本可见：预测正确时，红黄色高响应区精准落在目标主体轮廓上；而误判样本中，低分辨率导致的纹理模糊或背景干扰会使网络注意力偏移到非主体边缘区域，从而印证了“不能只看预测概率，还需结合空间归因诊断模型偏差”。
                </AnalysisNote>
              </div>
            </div>
          </BlueprintCard>

          {/* 3-F: 闭集 ResNet18 vs 开放词汇 CLIP */}
          <BlueprintCard figNo="UPG. 3-F" tag="前沿开放词汇分类" title="闭集监督分类（ResNet18）与开放词汇图文分类（CLIP ViT-B-32）对比">
            <div className="space-y-4">
              <PrincipleNote title="回应上机 3 思考题 4（外部照片域偏移与闭集局限）">
                在 CIFAR-100 上训练的 ResNet18 只能从固定 100 个类别中输出 Softmax 相对概率，遇到超出 100 类或高分辨率背景复杂的外部真实照片时极易高置信度误判。对比引入多模态预训练模型 <strong>CLIP（ViT-B-32）</strong>，将图像与任意自然语言描述映射到共享语义空间计算余弦相似度，无需微调即可完成零样本开放词汇分类。
              </PrincipleNote>

              <div className="flex flex-wrap gap-2">
                {cifar.clip_comparison.map((item: any, idx: number) => (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => setExtIdx(idx)}
                    className={`px-3 py-1.5 text-xs font-semibold border cursor-pointer ${
                      idx === extIdx ? 'bg-[#161615] text-[#F6F4EE] border-[#161615] shadow-[2px_2px_0_0_#FF4D00]' : 'bg-[#F6F4EE] text-[#161615] border-[#161615]/35 hover:border-[#161615]'
                    }`}
                  >
                    {item.title}
                  </button>
                ))}
              </div>

              {activeExt && (
                <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-stretch">
                  <div className="lg:col-span-4 flex flex-col justify-center">
                    <SplitComparator
                      beforeLabel="外部原图"
                      afterLabel="ResNet18 Grad-CAM"
                      heightClass="h-64"
                      beforeContent={<img src={expImgUrl('ch3', activeExt.image)} alt={activeExt.title} className="w-full h-full object-cover" />}
                      afterContent={<img src={expImgUrl('ch3', activeExt.cam_image)} alt="CAM" className="w-full h-full object-cover" />}
                    />
                  </div>
                  <div className="lg:col-span-4 bg-[#FFFFFF] border-[1.5px] border-[#1D4ED8] p-4 flex flex-col justify-between">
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
                  <div className="lg:col-span-4 bg-[#FFFFFF] border-[1.5px] border-[#FF4D00] p-4 flex flex-col justify-between">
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

              <AnalysisNote>
                实测直观揭示了闭集监督分类的边界：埃菲尔铁塔不在 CIFAR-100 类别表中，ResNet18 被迫将其压成 32×32 后误判为 <code>pine_tree</code>；高分辨率人物肖像（Lena）则因域偏移以 <strong>70.3%</strong> 的高置信度误判为 <code>baby</code>。相比之下，CLIP 通过大规模图文对比学习直接理解语义描述，在零样本条件下对埃菲尔铁塔、戴帽女性肖像以及城市场景均给出 <strong>76%–100%</strong> 的准确匹配，展现了开放世界多模态分类的显著优势。
              </AnalysisNote>
            </div>
          </BlueprintCard>
        </div>
      )}
      {tab === 'live' && <Ch3LiveLab backend={backend} onRecheckBackend={onRecheckBackend} />}
    </div>
  )
}
