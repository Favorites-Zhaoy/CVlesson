import type { KnowledgeChapter } from '../types/knowledge'

export const knowledgeCh5to8: Record<'ch5' | 'ch6' | 'ch7' | 'ch8', KnowledgeChapter> = {
  ch5: {
    title: '目标检测',
    topics: [
      {
        id: 'classical-detectors', tab: '传统检测', title: '四种经典检测方法如何缩小搜索空间', reference: '课件 5.2、5.4 · 上机 6-1、6-2',
        overview: '检测既需要找到可能含目标的区域，也需要判断其类别并确定位置。滑窗在尺度空间显式搜索，Selective Search 用图像区域生成候选，级联逐层淘汰背景，DPM 用可变的部件布局适应姿态。',
        concepts: [
          { title: '滑窗 HOG + 线性 SVM', definition: '在多尺度窗口上统计局部梯度方向，再用最大间隔分类器打分。', details: ['上机 6-1 把候选缩放到 64×64，按 8×8 cell 统计 9 个无符号方向，2×2 cell 的 block 归一化减弱局部对比度差异。', '步长控制位置采样密度，尺度控制窗口的尺寸覆盖。热力图累积正窗后，阈值化的连通域给出外接框。'] },
          { title: 'Selective Search', definition: '从过分割区域出发，层次合并相邻区域并输出合并区域的外接框。', details: ['相似度综合颜色、纹理、尺寸和包围盒填充程度。采用不同颜色空间或初始分割可获得互补候选。', '候选具有类别无关性，后续分类器负责赋予语义。候选召回率给最终检测召回率设定上限。'] },
          { title: 'Viola–Jones 积分图与级联', definition: 'Haar 矩形特征由积分图快速求和，AdaBoost 选择弱分类器并组合成各级强分类器。', details: ['两块或多块矩形灰度和之差响应眼眶、鼻梁等区域的对比。积分图只需查询四个角即可求出单一矩形和。', '前级以高通过率快速排除容易区分的背景，后级逐渐增加计算量。各级检出率和误通过率分别相乘。'] },
          { title: 'DPM 可形变部件模型', definition: '在 HOG 金字塔上组合根模板和多个局部部件的响应，并扣除部件偏移代价。', details: ['部件在名义锚点附近独立搜索，以线性与二次位移项建模形变代价。多混合分量可表达不同视角。', '训练只标整框时，部件位置和所选混合分量可作为隐变量交替优化，难负例挖掘提高背景区分能力。'] },
        ],
        formulas: [{
          latex: String.raw`S([x_1,x_2]\times[y_1,y_2])=I_\Sigma(x_2,y_2)-I_\Sigma(x_1-1,y_2)-I_\Sigma(x_2,y_1-1)+I_\Sigma(x_1-1,y_1-1)`,
          caption: '积分图的四点矩形求和，坐标按闭区间取整，越界的前缀和为零。',
          tokens: [
            { label: '像素和', symbol: 'S', color: 'signal', meaning: '矩形内灰度总和，计算量与矩形面积无关。' },
            { label: '前缀和', symbol: 'IΣ', color: 'cobalt', meaning: '从图像原点到当前坐标的累计灰度。' },
          ],
        }],
        practice: ['上机 6-1 对同一视频调热力图阈值，记录漏检和误检。图块分类准确率只量化窗口级判别能力。', '上机 6-2 分别改变 scaleFactor 和 minNeighbors，观察搜索尺度密度与邻近候选合并门槛对耗时和召回的影响。'],
      },
      {
        id: 'two-stage', tab: '两阶段与 RoI Align', title: '从 R-CNN 到 Mask R-CNN 的六维对照', reference: '课件 5.3 · 上机 5-1、5-2',
        overview: '两阶段方法先获得候选框，再提取候选区域的特征做精分类与定位。演进的主线是共享卷积、学习候选、保留空间对齐，并把分类和回归扩展到逐实例掩码。',
        concepts: [
          { title: '从逐框卷积到共享卷积', definition: 'R-CNN 分别计算各候选的特征，Fast R-CNN 先计算整图特征。', details: ['Fast R-CNN 仍用外部候选。RoI Pooling 把大小不一的区域映射为固定尺寸，供分类和回归分支共享。', 'Faster R-CNN 的 RPN 在共享特征上预测 anchor 的前景分数和框偏移，筛选后交给第二阶段。'] },
          { title: 'RoI Pooling 与 RoI Align', definition: 'RoI Align 保留浮点边界和 bin 内采样位置，通过双线性插值得到特征。', details: ['RoI Pooling 通常对映射后的边界和各 bin 做量化，小目标的特征可能错移较大比例。', 'RoI Align 的采样点由相邻四个格点加权。对边界要求高的 mask 分支尤其受益。'] },
          { title: '掩码分支与正样本', definition: 'Mask R-CNN 在每个正 RoI 上预测局部掩码，并以对应真值类别的通道计算逐像素损失。', details: ['RoI 分类、框回归和 mask 三个分支并行。推理时按预测类别取掩码，再映射回图像坐标。', 'Mini-mask 按实例外接框裁剪和缩放真值掩码，节约存储。训练批次没有正 RoI 时，mask 分支没有监督项。'] },
        ],
        formulas: [{
          latex: String.raw`\begin{aligned}t_x&=(x^*-x_a)/w_a,& t_y&=(y^*-y_a)/h_a\\ t_w&=\log(w^*/w_a),& t_h&=\log(h^*/h_a)\end{aligned}`,
          caption: '框回归目标。解码时以参考框中心加上按尺寸缩放的偏移，以参考框尺寸乘以预测尺度偏移的指数。',
          tokens: [
            { label: '参考框', symbol: 'a', color: 'cobalt', meaning: 'RPN 可使用 anchor，第二阶段可使用传入的 proposal。' },
            { label: '标注框', symbol: '*', color: 'positive', meaning: '与参考框匹配的真值中心和宽高。' },
            { label: '尺度偏移', symbol: 't_w、t_h', color: 'signal', meaning: '宽高比值取对数。预测零偏移可恢复参考框尺寸。' },
          ],
        }],
        tables: [{
          label: '四代 R-CNN 的六个比较维度', columns: ['维度', 'R-CNN', 'Fast R-CNN', 'Faster R-CNN', 'Mask R-CNN'],
          rows: [
            ['候选来源', 'Selective Search', 'Selective Search', '共享骨干上的 RPN', '共享骨干上的 RPN，常配合 FPN'],
            ['卷积计算', '逐候选裁图并计算', '整图特征共享', 'RPN 与下游 RoI 头共享', '常用多层金字塔特征'],
            ['区域特征', '将候选图像缩放到固定尺寸', 'RoI Pooling', '原版使用 RoI Pooling', 'RoI Align 用浮点采样与插值'],
            ['分类与回归', '按类 SVM 与独立框回归器', 'Softmax 与框回归联合训练', '前景候选与多类识别分工', '框头与像素级掩码头并行'],
            ['训练方式', 'CNN 微调、SVM、框回归分步', '固定外部候选，联合学习检测头与骨干', 'RPN 与检测器可交替或近似联合训练', '分类、框与 mask 多任务训练'],
            ['输出与瓶颈', '类别与框，逐候选卷积开销大', '类别与框，候选生成耗时', '类别与框，受候选质量和 RoI 数影响', '增加实例掩码，对齐精度与掩码计算开销并存'],
          ],
        }],
        practice: ['上机 5-1 检查 RPN 正负样本和 proposal 召回率，再比较最终分类与框误差。', '上机 5-2 遇到 mask_loss 为零，先统计正 RoI 数，再核对掩码裁剪、类别通道和坐标映射。'],
      },
      {
        id: 'yolo', tab: 'YOLO 演进', title: '从 YOLOv1 网格损失到 YOLOv8 无锚解耦头', reference: '课件 5.3 · 上机 5-3、5-4',
        overview: '单阶段检测直接从稠密特征预测类别与位置。YOLOv1 以目标中心所属网格负责预测，后续版本通过先验框、多尺度预测和更灵活的正样本分配改进覆盖。',
        concepts: [
          { title: 'v1 输出、责任分配和同格限制', definition: '每格输出 B 个框，每框含中心、宽高与置信度，并共享 C 个条件类别概率。', details: ['真值中心决定所属网格，训练时该格当前与真值 IoU 最大的框预测器负责回归。负责框的置信度目标为预测框与真值的 IoU。', '同格物体共享类别分布，且原始训练表示以一个格内目标为主。物体中心聚集时，增加 B 仍无法让每个框独立表示类别。'] },
          { title: 'v2 从固定网格框到维度先验', definition: '用基于 IoU 距离的宽高聚类获得 anchor，并约束预测中心相对网格的位置。', details: ['sigmoid 将中心偏移限制在当前网格，宽高从聚类先验与指数偏移解码。', 'Batch Normalization、高分辨率分类预训练和多尺度训练改善收敛或输入尺寸适应性。'] },
          { title: 'v3 三尺度检测', definition: '把深层语义上采样并与浅层细节融合，在粗、中、细三层预测框。', details: ['以 416 输入为例，常用特征图大小为 13×13、26×26、52×52。高分辨率层通常分配较小 anchor。', '每个 anchor 的类别使用独立 sigmoid，允许多标签。置信度阈值筛候选，NMS 根据重叠抑制重复。'] },
          { title: 'v8 Anchor-Free 解耦头', definition: '分类与框回归使用独立分支，以特征图采样点为基准预测到四条框边的距离。', details: ['不再依赖预定义宽高模板。回归分支输出离散距离分布，取期望解码，并用 DFL 和 IoU 类损失监督。', '任务对齐分配综合分类分数和定位质量选择正样本。标准 YOLOv8 检测推理仍使用 NMS。'] },
        ],
        formulas: [
          {
            latex: String.raw`S\times S\times(B\cdot5+C),\qquad 7\times7\times(2\cdot5+20)=7\times7\times30`,
            caption: 'YOLOv1 输出张量。例为 VOC 设定，类别概率由同一网格的预测框共享。',
            tokens: [
              { label: '网格边长', symbol: 'S', color: 'cobalt', meaning: '每一轴划分的网格数。' },
              { label: '框数与类别数', symbol: 'B、C', color: 'signal', meaning: '每格 B 个框和一组 C 维条件类别概率。' },
            ],
          },
          {
            latex: String.raw`\begin{aligned}\mathcal L={}&\lambda_{\rm coord}\sum_{ij}\mathbb 1_{ij}^{\rm obj}[(x_i-\hat x_{ij})^2+(y_i-\hat y_{ij})^2]\\ &+\lambda_{\rm coord}\sum_{ij}\mathbb 1_{ij}^{\rm obj}[(\sqrt{w_i}-\sqrt{\hat w_{ij}})^2+(\sqrt{h_i}-\sqrt{\hat h_{ij}})^2]\\ &+\sum_{ij}\mathbb 1_{ij}^{\rm obj}(C_{ij}-\hat C_{ij})^2\\ &+\lambda_{\rm noobj}\sum_{ij}\mathbb 1_{ij}^{\rm noobj}(C_{ij}-\hat C_{ij})^2\\ &+\sum_i\mathbb 1_i^{\rm obj}\sum_c(p_i(c)-\hat p_i(c))^2.\end{aligned}`,
            caption: '五项依次为中心、宽高、负责框置信度、非负责框置信度、含目标网格的分类误差。带帽量为预测。',
            tokens: [
              { label: '定位权重', symbol: 'λcoord = 5', color: 'signal', meaning: '增强负责框的坐标监督。宽高开方提高小框相对误差的影响。' },
              { label: '背景权重', symbol: 'λnoobj = 0.5', color: 'negative', meaning: '降低大量非负责框的置信度项权重，目标置信度取零。' },
              { label: '责任掩码', symbol: '1obj', color: 'cobalt', meaning: '带 ij 的指示量指负责框，只带 i 的指示量指含目标的网格。' },
            ],
          },
        ],
        practice: ['对 YOLOv1 课程图形样例统计同格冲突，区分网格责任冲突与分数阈值导致的漏检。', '复查 YOLOv3 的 Letterbox。推理框应先去补边，再除以缩放比例，最后裁到原图范围。'],
      },
      {
        id: 'set-detection', tab: '免 NMS 与小目标', title: 'DETR 集合预测、RT-DETR 高效融合与 SAHI', reference: '课件 5.3 · Ch.5 SAHI 尺度门控实验',
        overview: 'DETR 把一次检测定义为预测集合与真值集合的一对一配对学习。RT-DETR 优化高分辨率特征处理与查询选择。SAHI 则从输入采样入手，使原图里很小的物体占据更多网络输入像素。',
        concepts: [
          { title: 'DETR 匈牙利匹配', definition: '用类别及框误差建立真值与查询预测的代价矩阵，求全局一对一分配。', details: ['匹配通常综合真实类分数、框 L1 距离和 GIoU，匹配结果决定每个预测接受哪一个真值监督。', '未匹配查询监督为无目标。每个真值只有一个正查询，重复输出受到训练惩罚，因此标准推理可直接按查询分数筛选。'] },
          { title: 'RT-DETR 的 AIFI、CCFM 与查询', definition: '高效混合编码器解耦尺度内注意力与跨尺度 CNN 融合。', details: ['AIFI 在最高语义、最低空间分辨率的特征层上执行尺度内自注意力，避免在高分辨率层承担同规模计算。', 'CCFM 通过卷积融合低层空间细节与高层语义。从编码器中选取高质量候选初始化解码器查询，可按延迟预算调解码层数。'] },
          { title: 'SAHI 切片的有效放大与合并', definition: '把原图划分为重叠切片，各切片独立缩放和推理，再投影到原图坐标进行融合。', details: ['网络输入宽度相同时，切片宽度越小，同一小目标占据的输入像素越多。重叠区提高边界目标被完整看见的机会。', '同一目标跨片可产生多个框，需合并。被截断的大框可能与完整框 IoU 很低，课程尺度门控以全图中大目标和切片小目标互补。'] },
        ],
        formulas: [{
          latex: String.raw`\hat\sigma=\arg\min_{\sigma\ {\rm injective}}\sum_{i=1}^{M}\left[-\hat p_{\sigma(i)}(c_i)+\lambda_1\lVert b_i-\hat b_{\sigma(i)}\rVert_1+\lambda_g\bigl(1-\operatorname{GIoU}(b_i,\hat b_{\sigma(i)})\bigr)\right]`,
          caption: 'DETR 的匹配代价。真值数 M 不超过查询数，匹配完成后再用分类和回归损失训练。',
          tokens: [
            { label: '查询指派', symbol: 'σ', color: 'cobalt', meaning: '把每个真值指派给一个不同的查询。' },
            { label: '匹配权重', symbol: 'λ₁、λg', color: 'signal', meaning: '平衡坐标距离和重叠质量。' },
          ],
        }],
        practice: ['同一批原图对比全图、纯切片和尺度门控三种推理，分开记录 AP_small、AR_small、总 AP50:95 和端到端延时。', '切片推理时逐个检查补边逆变换和切片原点偏移。即使切片内使用免 NMS 检测器，重叠切片之间仍可能产生重复框。'],
      },
    ],
    questions: [
      { prompt: '为什么把 YOLOv1 的 B 从 2 提高到 5，仍可能漏掉中心在同一格的两种物体？', conclusion: '定位预测器变多，网格级类别分布和训练责任约束仍然存在。', explanation: '每个格的 C 维条件类别概率由多个框共享，原版每个含目标格通常只指定一个负责框。用同格异类样例检查分类冲突，再比较细尺度特征与独立分类预测。' },
      { prompt: '某次 Mask R-CNN 训练的 mask_loss 等于零，怎样区分正常训练分支和数据问题？', conclusion: '先看是否采到正 RoI，再检查正样本的掩码监督。', explanation: '零正 RoI 时该分支没有有效监督。若连续多步为零，检查 RPN 与真值的 IoU、框坐标约定和匹配阈值。有正 RoI 时，再验证掩码裁剪、类别通道和损失日志。' },
      { prompt: '为什么纯切片的 AP_small 提升了，总 AP50:95 却可能下降？', conclusion: '采样放大了小目标，也可能截断中大目标并增加重复检测。', explanation: '截断框会损伤多 IoU 阈值下的定位和召回。碎片框与完整框的 IoU 也可能低于去重阈值。结合全图中大框与切片小框，并按尺寸统计 AP、召回和耗时，才能定位收益来源。' },
    ],
  },
  ch6: {
    title: '识别技术与人脸识别',
    topics: [
      {
        id: 'fingerprints', tab: '识别与指纹', title: '识别三要素与指纹细节点匹配', reference: '课件 6.1–6.3',
        overview: '课件从视觉单元、语义空间、决策方式三个方面定义识别问题。生物特征应用进一步明确要提取什么模板、使用何种相似度、怎样设置判决阈值。指纹以脊线结构和细节点的几何一致性建立身份匹配。',
        concepts: [
          { title: '视觉单元、语义空间、决策方式', definition: '从输入粒度、候选答案范围和输出形式共同确定识别任务。', details: ['视觉单元可为整图、区域、像素、实例、序列或跨模态数据。闭集类别、开集身份、两样本验证、检索和细粒度属性对应不同语义空间。', '输出可来自分类概率、学习到的嵌入距离、结构化预测或跨模态对齐。生物特征系统支持注册、1:1 验证和 1:N 辨识。'] },
          { title: '生物特征与采集质量', definition: '生理特征包括指纹、虹膜、人脸，步态和签名等体现行为习惯。', details: ['从普遍性、唯一性、稳定性、可采集性、准确性和安全性评估生物特征。人脸易于非接触采集，虹膜纹理区分度高，指纹采集成熟。', '光学采集用反射成像，电容采集利用脊谷与传感器的距离差，超声利用回波差异。干湿、按压与污损会改变可用纹理。'] },
          { title: '方向场与 Gabor 增强', definition: '估计局部脊线走向和频率，以匹配方向和周期的滤波器增强脊谷对比。', details: ['梯度通常垂直于脊线。用双角表示在局部窗口平滑方向，避免把相差 180° 的脊线当成反向。', '方向与频率可靠的区域用定向 Gabor 滤波。靠近核心点或三角点等曲率变化大的区域，过宽窗口会模糊结构。'] },
          { title: '细化与 Minutiae', definition: '二值化后把前景脊线细化成单像素骨架，用邻域连通变化提取端点与分叉点。', details: ['沿八邻域顺序统计 0→1 的转换，Crossing Number 为 1 和 3 通常对应端点与三叉点。边界伪点、毛刺与短断线需清理。', '模板存细节点坐标、方向、类型与质量。先用对应点估计平移和旋转，再在容差内匹配位置、方向与局部几何。'] },
        ],
        steps: [
          { title: '采集与前景分割', detail: '检查有效覆盖，剔除饱和、低对比背景，确定脊线区域。' },
          { title: '估计方向和频率', detail: '分块估计方向场与脊谷周期，用定向 Gabor 增强。' },
          { title: '二值化、细化和提点', detail: '生成单像素骨架，识别端点和分叉点并删除伪点。' },
          { title: '配准与阈值判决', detail: '按匹配细节点及几何一致性评分，用目标工况验证阈值。' },
        ],
        practice: ['在同一指纹的旋转或局部截取样例上观察匹配点数和几何残差，保留有效覆盖率作为质量指标。', '按采集设备和质量分组比较误接受率、误拒绝率。开放库提高人数时，重新验证最高相似度的拒识阈值。'],
      },
      {
        id: 'iris', tab: '虹膜编码', title: 'Daugman 虹膜定位、橡皮片与带掩码匹配', reference: '课件 6.4',
        overview: 'Daugman 流水线定位瞳孔和虹膜外缘，把随瞳孔缩放的环带展开为固定坐标，再比较局部滤波响应的二值相位码。眼睑、睫毛和高光遮挡通过有效位掩码排除。',
        concepts: [
          { title: '内外圆定位与遮挡剔除', definition: '内边界为瞳孔边界，外边界为虹膜与巩膜分界，二者可有不同圆心。', details: ['经典积分微分算子搜索使平滑后环线平均强度对半径变化最大的圆，内外边界分别约束搜索范围。', '上、下眼睑及强反光可打断边缘，定位后应建立遮挡掩码，并检查边界是否落在真实纹理环带上。'] },
          { title: '橡皮片极坐标归一化', definition: '沿角度参数逐条连接内外边界，把可变形环带展开为固定半径和角度采样网格。', details: ['归一化半径由 0 至 1，从瞳孔缘插值到虹膜外缘。边界可分别参数化以适应非同心结构。', '同步变换噪声掩码。归一化缓解瞳孔大小变化，头部或眼球平面内旋转在归一化图上表现为角向移位。'] },
          { title: '2D Gabor 相位与 IrisCode', definition: '用复数 Gabor 滤波得到实部和虚部，将符号组合量化为每个响应两位。', details: ['相位位比原始灰度更能保持局部纹理结构。低幅值响应相位不稳，可作为无效位处理。', '配对时仅比较两幅模板共同有效的位。对有限个角向循环移位取最小距离，并要求有效位数达到下限。'] },
        ],
        formulas: [
          {
            latex: String.raw`\mathbf p(r,\theta)=(1-r)\mathbf p_{\rm pupil}(\theta)+r\mathbf p_{\rm limb}(\theta),\qquad 0\le r\le1`,
            caption: '橡皮片采样。按固定 r 和 θ 网格，从原图插值得到矩形纹理。',
            tokens: [
              { label: '归一化半径', symbol: 'r', color: 'signal', meaning: '同一角度下到内外边界的相对位置。' },
              { label: '内外缘', symbol: 'p_pupil、p_limb', color: 'cobalt', meaning: '角度 θ 对应的瞳孔缘与虹膜外缘坐标。' },
            ],
          },
          {
            latex: String.raw`\operatorname{HD}(A,B)=\frac{\left\lVert (A\oplus B)\land M_A\land M_B\right\rVert_1}{\left\lVert M_A\land M_B\right\rVert_1}`,
            caption: '带掩码的归一化汉明距离，掩码 1 代表有效。分母过小或为零时应弃判。',
            tokens: [
              { label: '相位码', symbol: 'A、B', color: 'cobalt', meaning: '异或为 1 的位置相位编码不同。' },
              { label: '有效位掩码', symbol: 'M_A、M_B', color: 'positive', meaning: '取交集，只统计两模板均可靠的位置。' },
            ],
          },
        ],
        practice: ['对比同眼与异眼的距离分布，并按共同有效位数分组；同时观察眼睑遮挡、转角和定位误差对分布的影响。', '移位时同步移动模板与掩码，使用同样的移位搜索范围校准阈值。'],
      },
      {
        id: 'face-alignment', tab: '人脸检测与对齐', title: 'RetinaFace 多任务损失与 112×112 对齐', reference: '课件 6.5 · 上机 6-4',
        overview: 'RetinaFace 在多尺度特征上为人脸框、五点地标和稠密几何共享特征。五点提供稳定的二维几何参照，用同一模板裁切即可减少下游嵌入的平面内姿态差异。',
        concepts: [
          { title: '多尺度密集定位', definition: 'RetinaFace 在多尺度特征图上对候选预测人脸概率和位置，兼顾合照里的大脸与小脸。', details: ['FPN 融合不同尺度的空间信息与语义，局部上下文提高小脸和部分遮挡条件下的定位能力。', '五点依既定顺序表示双眼、鼻尖、双嘴角。训练和推理都要明确左右定义，水平翻转时同步交换对应点。'] },
          { title: '四项联合监督', definition: '分类、边界框、五点与密集三维表面分支分别约束存在性、范围、关键部位和整体外观。', details: ['分类覆盖正负样本，框、地标和 Mesh 监督应用于正样本人脸，缺少稀疏地标标注时要屏蔽对应监督。', '经典带 Mesh 的 RetinaFace 用可微渲染重建脸部表面与纹理，以像素重建误差促进稠密几何学习。轻量部署可采用只输出框和五点的版本。'] },
          { title: '五点相似变换', definition: '对预测地标和 112×112 标准模板求统一缩放、平面旋转和平移。', details: ['对两组点中心化，以最小二乘求缩放和旋转，再由质心求平移。通常限制旋转矩阵行列式为 +1，避免镜像解。', '用求得的变换执行图像重采样。严重侧脸或被遮挡的关键点会增大拟合残差，可将残差和关键点质量用于样本筛选。'] },
        ],
        formulas: [
          {
            latex: String.raw`\mathcal L_i=\mathcal L_{\rm cls}(p_i,p_i^*)+p_i^*\bigl(\lambda_b\mathcal L_{\rm box}+\lambda_l\mathcal L_{\rm landmark}+\lambda_m\mathcal L_{\rm mesh}\bigr)`,
            caption: '四项损失的结构式。实际训练还要根据各分支的可用标注屏蔽无监督项。',
            tokens: [
              { label: '正负标签', symbol: 'p_i*', color: 'cobalt', meaning: '人脸候选为 1，背景候选为 0。' },
              { label: '分支权重', symbol: 'λb、λl、λm', color: 'signal', meaning: '平衡框、五点和稠密重建监督。' },
            ],
          },
          {
            latex: String.raw`(\hat s,\hat R,\hat t)=\arg\min_{s>0,\ R\in SO(2),\ t\in\mathbb R^2}\sum_{j=1}^{5}\lVert sR\mathbf p_j+t-\mathbf q_j\rVert_2^2`,
            caption: '从原图五点到 112×112 模板的相似变换。',
            tokens: [
              { label: '变换参数', symbol: 's、R、t', color: 'signal', meaning: '等比缩放、平面旋转、二维平移。' },
              { label: '对应点', symbol: 'p_j、q_j', color: 'cobalt', meaning: '同名地标在原图与模板中的坐标。' },
            ],
          },
        ],
        practice: ['上机 6-4 先叠绘检测框和五点，再检查对齐图的眼线是否水平、头部比例是否稳定。公开样例用同样输出五点的 YuNet 复现对齐流程。', '比较仅裁框与五点对齐时同一身份的嵌入距离。固定识别器、样本对和距离度量，以隔离对齐的作用。'],
      },
      {
        id: 'face-embedding', tab: '深度人脸度量', title: 'Softmax、FaceNet 与 ArcFace 的判别几何', reference: '课件 6.5 · 上机 6-3',
        overview: '闭集分类学习已知身份的决策边界。嵌入识别进一步要求未见身份也能通过相对距离区分，并按应用场景校准验证或拒识阈值。',
        concepts: [
          { title: '从局部纹理到深度嵌入', definition: 'LBP 等方法统计局部灰度关系，深度模型用身份监督学习鲁棒的特征空间。', details: ['LBP 按邻域灰度是否大于等于中心编码，并在空间分块汇总直方图。对齐决定分块是否能比较相同部位。', '普通 Softmax 的训练信号主要是正确身份分类，特征范数和类内距离仍可能变化。推理可抽取分类头前的特征做相似度计算。'] },
          { title: 'FaceNet 半难负样本', definition: '在锚样本与同人样本之间形成正对，让异人负样本至少远离一个间隔。', details: ['半难负例满足正对距离小于负对距离，负对仍在间隔内，因而产生有效梯度。过易负例损失为零。', '训练初期优先选择最难负例易被错标或劣质样本主导。一个批次应覆盖多个身份，每个身份有多个样本供采样。'] },
          { title: 'ArcFace 加性角度间隔', definition: '归一化特征和类中心后，把真实类别的夹角增加 m 再计算交叉熵。', details: ['类别权重是单位超球面的方向，角度间隔迫使特征更靠近所属类中心。尺度 s 保持 logits 的动态范围。', '推理比较两个归一化嵌入的余弦相似度。单位向量的平方欧氏距离等于 2 减去两倍余弦相似度，两者排序等价。'] },
        ],
        formulas: [
          {
            latex: String.raw`\mathcal L_{\rm triplet}=[d_{ap}-d_{an}+\alpha]_+,\qquad d_{ap}<d_{an}<d_{ap}+\alpha,\qquad d_{ij}=\lVert f_i-f_j\rVert_2^2`,
            caption: 'FaceNet 单个三元组的损失与半难负样本区间。',
            tokens: [
              { label: '正负对', symbol: 'd_ap、d_an', color: 'cobalt', meaning: '锚点与正样本、锚点与负样本的平方欧氏距离。' },
              { label: '间隔', symbol: 'α', color: 'signal', meaning: '希望负对比正对至少远 α。' },
            ],
          },
          {
            latex: String.raw`\mathcal L_i=-\log\frac{\exp(s\cos(\theta_{y_i}+m))}{\exp(s\cos(\theta_{y_i}+m))+\sum_{j\ne y_i}\exp(s\cos\theta_j)}`,
            caption: 'ArcFace 对真实类加角度间隔，负类沿用归一化内积。',
            tokens: [
              { label: '真实类夹角', symbol: 'θ_y', color: 'cobalt', meaning: '嵌入与所属类别单位权重的夹角。' },
              { label: '角度间隔与尺度', symbol: 'm、s', color: 'signal', meaning: 'm 以弧度计，s 缩放所有类别的 logits。' },
            ],
          },
        ],
        tables: [{
          label: '三种身份学习目标', columns: ['方法', '监督单位', '几何约束', '训练与推理要点'],
          rows: [
            ['Softmax', '样本与身份标签', '由分类权重划分决策区域', '训练简单，闭集直接取最大概率；开放库需校准嵌入距离'],
            ['FaceNet', '锚点、同人正例、异人负例', '平方距离差达到间隔', '对三元组采样敏感，推理直接比对嵌入'],
            ['ArcFace', '样本与身份类中心', '对真实类加入固定角度间隔', '归一化特征与类权重；推理用嵌入余弦'],
          ],
        }],
        practice: ['上机 6-3 检查 5×5 欧氏距离矩阵的对称性及零对角线，用同人、异人样本对解释非对角值。', '按身份或采集批次隔离阈值验证与测试数据；用 ROC、目标 FAR 下的 TAR 和开集陌生人样本评价部署门槛。'],
      },
    ],
    questions: [
      { prompt: '两张虹膜码在仅剩几十个共同有效位时得到很低的距离，可以直接接受吗？', conclusion: '还应要求共同有效位达到质量下限。', explanation: '归一化汉明距离去掉了无效位，少量有效位的偶然一致仍能给出很低的比值。有效位不足时重采，阈值用采用相同遮挡与移位规则的样本校准。' },
      { prompt: '上机的人脸矩阵中，同人的异姿态距离接近异人的距离，怎样定位原因？', conclusion: '先检查检测和五点配准，再以固定样本对比较嵌入与阈值。', explanation: '叠绘五点可发现漏点、左右对应错误和裁切越界。比较仅裁框与对齐的同人距离变化，同时观察异人分布；对齐可靠时，再检查模型预处理和跨姿态数据。' },
      { prompt: '为什么测试两人验证得到的阈值，在扩大的 1:N 名册上会出现更多陌生人误认？', conclusion: '取最高分会放大多个异人比较中偶然高分的概率。', explanation: '库规模增大时，最高异人分数的分布会右移。用实际库规模、相机条件和已知与未知身份测试，联合报告检出率和误辨识率，再校准拒识阈值。' },
    ],
  },
  ch7: {
    title: '目标跟踪',
    topics: [
      {
        id: 'optical-flow', tab: '光流与 LK', title: '光流三大假设、孔径问题与金字塔跟踪', reference: '课件 7.5–7.7 · 上机 7-4',
        overview: '光流描述图像亮度模式的表观运动。Lucas–Kanade 把一个像素的欠定约束扩展为局部窗口的最小二乘拟合，角点和图像金字塔分别改善可观测性和位移范围。',
        concepts: [
          { title: '三大假设', definition: '亮度恒定、小位移可线性化、邻域运动一致。', details: ['同一图像点在相邻帧沿运动轨迹的亮度近似恒定。对亮度做一阶展开得到一个约束方程，局部位移或迭代残差需足够小。', '局部窗口内多个像素共享近似相同的二维位移。阴影、运动模糊、遮挡及运动边界会破坏这些假设。'] },
          { title: '孔径问题与结构张量', definition: '沿直边只能从亮度变化测得法向分量，切向分量在局部窗口中不可观测。', details: ['结构张量两个特征值都小表示平坦区，一大一小表示边缘，两者都大表示二维纹理充分。', 'Shi–Tomasi 以最小特征值衡量角点质量。在弱纹理或病态窗口中，微小噪声就可能引起明显的位移误差。'] },
          { title: '由粗到细的金字塔', definition: '按尺度建立并行图像金字塔，在低分辨率层估计初始位移，再逐层细化。', details: ['下采样减小像素位移。进入细一层时把粗层位移按尺度放大，用它对第二帧采样，对残差执行迭代 LK。', '过粗分辨率可能抹去细小目标。用状态标志和前后向误差筛除失跟点，并在缺少可用点时补充检测。'] },
        ],
        formulas: [{
          latex: String.raw`\begin{aligned}I_xu+I_yv+I_t&=0,\\ (A^\top A)\begin{bmatrix}u\\v\end{bmatrix}&=-A^\top\mathbf i_t,\\ A^\top A&=\sum_{p\in W}\begin{bmatrix}I_x(p)^2&I_x(p)I_y(p)\\ I_x(p)I_y(p)&I_y(p)^2\end{bmatrix}\end{aligned}`,
          caption: '无加权窗口 LK 的正规方程。最小特征值过低时拒绝该位移估计。',
          tokens: [
            { label: '图像偏导', symbol: 'I_x、I_y、I_t', color: 'cobalt', meaning: '空间水平、空间垂直和时间亮度变化。' },
            { label: '光流', symbol: 'u、v', color: 'signal', meaning: '窗口共享的水平和垂直位移。' },
          ],
        }],
        practice: ['上机 7-4 在 vtest.mp4 的同一段比较 LK 稀疏角点轨迹与 Farneback 稠密流。HSV 流图中色相编码方向，按实验设置用亮度表达大小。', '在边缘、角点和低纹理区各取窗口，比较最小特征值、迭代残差与前后向误差。'],
      },
      {
        id: 'kalman-box', tab: '卡尔曼与门控', title: '八维检测框状态、噪声权衡与马氏距离', reference: '课件 7.5 · 上机 7-5',
        overview: '卡尔曼滤波用运动模型预测状态与不确定性，再用检测更新状态。目标短暂遮挡时可保留预测，重新出现时依据预测协方差筛选可能匹配的检测。',
        concepts: [
          { title: '八维框状态空间', definition: '以 Deep SORT 常见表示为例，状态含框中心、宽高比、高度及相应四个速度。', details: ['矩阵 F 用匀速假设将速度按帧间隔累加到位置或形状；H 取前四维作为检测观测。', '状态参数化因跟踪器而异，例如原始 SORT 常用中心、面积、宽高比和三项速度。实现要与检测框坐标和 FPS 一致。'] },
          { title: '过程噪声 Q 与观测噪声 R', definition: 'Q 描述运动模型误差，R 描述检测位置与尺度的测量误差。', details: ['Q 增大时更容许加速或变化，预测协方差增大，可靠观测可以对更新产生更大影响。R 增大时减少当帧检测对更新的影响。', '遮挡期间仅预测，协方差随时间传播并累积。长时间失去观测后应结合轨迹寿命与外观重新关联。'] },
          { title: '用协方差定义门控', definition: '把检测框与预测的差异投影到观测空间，并按不确定性归一化。', details: ['相同像素残差在高方差方向影响较小。门控阵随目标尺度、姿态变化和轨迹最近更新情况而变化。', '在近似高斯条件下，四维观测可用卡方分布 95% 分位数约 9.49 对平方距离门控。只使用中心两维时应换成对应自由度。'] },
        ],
        formulas: [
          {
            latex: String.raw`\begin{aligned}\mathbf x&=(u,v,a,h,\dot u,\dot v,\dot a,\dot h)^\top,\quad H=[I_4\ \ 0]\\ \hat{\mathbf x}^{-}_t&=F\hat{\mathbf x}_{t-1},\quad P^-_t=FP_{t-1}F^\top+Q_t\\ K_t&=P^-_t H^\top(HP^-_tH^\top+R_t)^{-1}\end{aligned}`,
            caption: '八维框状态及卡尔曼增益。中心为 (u,v)，宽高比为 a，高度为 h。',
            tokens: [
              { label: '预测协方差', symbol: 'P⁻', color: 'cobalt', meaning: '包含上一帧估计的不确定性和状态模型误差。' },
              { label: '噪声协方差', symbol: 'Q、R', color: 'signal', meaning: '分别位于状态空间和观测空间。' },
            ],
          },
          {
            latex: String.raw`D^2=(\mathbf z-H\hat{\mathbf x}^{-})^\top S^{-1}(\mathbf z-H\hat{\mathbf x}^{-}),\qquad S=HP^-H^\top+R`,
            caption: '检测框的平方马氏距离。门控通过后再参与离散指派。',
            tokens: [
              { label: '观测框', symbol: 'z', color: 'cobalt', meaning: '当前帧检测提供的四维框观测。' },
              { label: '新息协方差', symbol: 'S', color: 'signal', meaning: '对预测误差与观测噪声联合定标。' },
            ],
          },
        ],
        practice: ['上机 7-5 在短遮挡时绘制预测活动区域，比较不同 Q、R 设置下恢复时的误差、滞后与误关联。', '缺失检测时跳过更新。没有物理含义的零框输入会把状态拉向图像原点。'],
      },
      {
        id: 'mot-association', tab: 'MOT 数据关联', title: '从 SORT 到 Deep SORT 与 ByteTrack 的匹配策略', reference: '课件 7.1–7.4 · 上机 7-7',
        overview: '多目标跟踪在检测之上维护跨帧身份。匈牙利算法在给定代价下求全局一对一分配，运动门控、外观特征和低分框利用方式决定什么配对能被考虑。',
        concepts: [
          { title: '匈牙利算法与 SORT', definition: '用预测轨迹框与当前检测框构造代价矩阵，对允许的配对求总成本最低的指派。', details: ['SORT 用卡尔曼预测与 IoU 代价，低重叠配对按阈值拒绝。未匹配检测可新建轨迹，未匹配轨迹按寿命规则暂留或删除。', '全局配对考虑多个轨迹对同一检测的竞争。代价区分度不足时，算法仍可能选择身份错误但总体代价低的结果。'] },
          { title: 'Deep SORT 匹配级联与 ReID', definition: '先匹配最近更新的轨迹，以运动门控限制候选，用外观嵌入距离区分身份。', details: ['对确认轨迹维护历史外观描述子，可取候选与轨迹图库的最近余弦距离。最近更新的轨迹优先，避免长期失配轨迹因大协方差抢占检测。', '对未确认和部分最近未匹配轨迹可进行 IoU 补匹配。质量差、视角差和外观同质仍会干扰 ReID。'] },
          { title: 'ByteTrack 高低分两次关联', definition: '先用高置信检测匹配现有轨迹，再用低置信检测挽回首轮未匹配的活动轨迹。', details: ['遮挡时同一真实目标的检测分数可能下降。第二轮用预测轨迹和几何重叠筛选低分候选以维持标识。', '常规流程优先用高分余量新建轨迹，低分框主要用于延续轨迹。过低门槛会增加背景关联。'] },
        ],
        tables: [{
          label: 'SORT、Deep SORT 与 ByteTrack 的关联对比', columns: ['方法', '轨迹预测', '关联线索与次序', '典型局限'],
          rows: [
            ['SORT', '匀速卡尔曼', 'IoU 代价与匈牙利分配', '遮挡与交叉时仅靠几何容易换 ID'],
            ['Deep SORT', '匀速卡尔曼及马氏门控', '最近更新优先，ReID 外观距离，随后 IoU 补匹配', '外观模型有计算成本和跨域误差'],
            ['ByteTrack', '卡尔曼框预测', '高分先关联，低分框为未匹配活动轨迹补关联', '严重遮挡下低分框质量与几何门控影响恢复效果'],
          ],
        }],
        practice: ['在上机 7-7 车流越线计数中为每个稳定 ID 记录前后有向位置，按穿越方向计数，避免同一 ID 在判定线附近重复计数。', '对同一检测序列比较 IDF1、ID Switches 与漏检。MOTA 同时计入 FP、FN、IDSW，需结合身份指标判断改动。'],
      },
      {
        id: 'single-target-trackers', tab: 'SOT 与 OPE', title: '从频域相关滤波到孪生网络与 Transformer', reference: '课件 7.2–7.7 · Ch.7 单目标跟踪拓展',
        overview: '单目标跟踪从首帧给定目标框出发，在后续帧寻找同一实例。相关滤波、孪生匹配和 Transformer 都在估计模板与搜索区域的关系，但各自的模板表示、交互方式和更新风险不同。',
        concepts: [
          { title: 'MOSSE 与 KCF', definition: '相关滤波学习使目标中心产生峰值响应的模板，借助 FFT 加速训练与定位。', details: ['MOSSE 在线更新滤波器，使样本经相关后的响应接近中心高斯图。频域相关转为逐元素乘法。', 'KCF 通过循环移位构造稠密训练样本，循环矩阵可在频域对角化，并可用核处理非线性特征。循环边界、尺度突变和遮挡仍易引发漂移。'] },
          { title: 'SiamFC 与 SiamRPN', definition: '共享权重的模板、搜索分支提取特征，再通过互相关定位目标。', details: ['SiamFC 由响应图峰值确定中心，通常用多尺度搜索处理尺寸变化。', 'SiamRPN 在相关特征上预测候选前景分数和框回归，可直接细化目标尺寸和位置。离线学习配对相似性，首帧实例定义跟踪目标。'] },
          { title: 'ViTTrack 与 OSTrack', definition: '把模板和搜索图像表示为视觉 token，通过注意力学习同一目标的跨区域关系。', details: ['可用 Transformer 提取模板、搜索区域的上下文特征。OSTrack 拼接两者的 token，在单流骨干中同时完成表征与关系建模。', '候选消除可在部分层丢弃低相关搜索 token。局部搜索窗口仍需合理覆盖快速运动，遮挡期的模板更新应依赖可信观测。'] },
          { title: 'OPE 成功率与精度', definition: 'One-Pass Evaluation 从首帧初始化后单次跟踪完整序列，统计重叠率与中心误差。', details: ['成功曲线随 IoU 阈值变化，常以曲线 AUC 汇总。精度曲线随中心误差阈值变化，常报告 20 px 精度。', '中心位置正确但尺寸错误时，中心精度可以很高而 IoU 偏低。归一化精度可减弱目标尺度和图像分辨率差异。'] },
        ],
        formulas: [{
          latex: String.raw`\begin{aligned}\operatorname{Succ}(\tau)&=\tfrac1T\sum_{t=1}^T\mathbf1[\operatorname{IoU}(B_t,G_t)>\tau]\\ \operatorname{Prec}(r)&=\tfrac1T\sum_{t=1}^T\mathbf1[\lVert c(B_t)-c(G_t)\rVert_2\le r]\end{aligned}`,
          caption: 'OPE 的两条曲线。B 为预测框、G 为标注框，c(·) 取框中心。',
          tokens: [
            { label: '重叠阈值', symbol: 'τ', color: 'signal', meaning: '从低到高扫过 [0,1] 以得到成功曲线。' },
            { label: '中心误差阈值', symbol: 'r', color: 'cobalt', meaning: '用像素或归一化尺度度量中心距离。' },
          ],
        }],
        practice: ['用相同首帧框测试尺度变化和遮挡序列，分别绘制中心误差、IoU 和置信度。', '观察响应峰值、次峰及模板更新时刻。遮挡期间保留旧模板可避免把相似干扰物写入目标表示。'],
      },
    ],
    questions: [
      { prompt: 'LK 在一个对比明显的长直边上为什么仍会漂移？加更多金字塔层能解决吗？', conclusion: '窗口缺少沿边方向的约束，需要增加可观测的二维纹理。', explanation: '直边区结构张量的最小特征值接近零，金字塔改善搜索范围但无法从同一条边恢复切向位移。改用角点或包含边缘交汇的窗口，并检查前后向误差。' },
      { prompt: '车辆被遮挡数帧后重现，为什么宽松运动门控有时能恢复轨迹，有时却导致换 ID？', conclusion: '预测不确定性增大能容纳更远的真匹配，也会放进其他车辆。', explanation: '门控负责筛除不可能的配对。拥挤场景还需用外观、合理的轨迹寿命或高低分关联降低歧义，并用 IDF1、换 ID 次数和过线计数误差共同评估。' },
      { prompt: '一个 SOT 跟踪器的 20 px 精度很高，成功曲线 AUC 却很低，应优先检查什么？', conclusion: '优先检查预测框尺度和宽高比。', explanation: '目标越小，20 px 的误差容忍度对 IoU 越宽松。即使中心完全重合，预测框尺寸翻倍也可能使交集只占并集四分之一。用分尺度曲线和框宽高误差定位问题。' },
    ],
  },
  ch8: {
    title: '人体姿态估计与行为识别',
    topics: [
      {
        id: 'pose-representation', tab: '骨架与热图', title: 'COCO-17、BODY-25 与关节坐标解码', reference: '课件 VI · 上机 7-1、7-2',
        overview: '人体骨架由带语义的关节点与连接边组成。同一人像可按不同骨架协议标注，比较模型前要统一点序、坐标系统和有效性标记。',
        concepts: [
          { title: 'COCO-17 与 BODY-25 拓扑', definition: 'COCO-17 含 5 个面部点和双侧肩、肘、腕、髋、膝、踝，BODY-25 再纳入颈、中髋及双侧大脚趾、小脚趾、足跟。', details: ['上肢沿肩—肘—腕连接，下肢沿髋—膝—踝连接。BODY-25 用颈与中髋组织躯干，并有踝与脚部边。', '转换时按语义映射共有的 17 个点，图像翻转要交换双侧关节。模型点置信度与标注可见性采用各自定义。'] },
          { title: '直接坐标回归', definition: '直接预测每个关键点的 x、y 和可选的置信度或可见性。', details: ['可从裁剪图坐标归一化后回到原图，也可从检测网格预测相对偏移。与生成密集热图相比，输出维度更低。', '遮挡导致多个候选峰时，简单的 L2 坐标监督可能拟合到中间位置。可见性和定位损失的有效点掩码需要与数据协议匹配。'] },
          { title: '高斯热图与亚像素解码', definition: '为每个关节预测空间置信图，训练目标通常以标注点为中心绘制二维高斯。', details: ['argmax 找到整数峰，量化误差会随输出步长放大。可用峰邻域方向偏移，或在对数热图上用局部二次拟合估计亚像素峰值。', '用裁图仿射逆变换恢复原图坐标。热图步长、像素中心约定和翻转校正要一致。'] },
        ],
        formulas: [{
          latex: String.raw`G_i(\mathbf u)=\exp\!\left(-\frac{\lVert\mathbf u-\boldsymbol\mu_i\rVert_2^2}{2\sigma^2}\right),\qquad \Delta\mathbf u\approx-[\nabla^2\log G_i]^{-1}\nabla\log G_i`,
          caption: '高斯监督与局部二次峰值修正。解码的梯度和 Hessian 在预测热图的整数峰处近似计算。',
          tokens: [
            { label: '关节中心', symbol: 'μ_i', color: 'cobalt', meaning: '标注映射到热图坐标后的关节位置。' },
            { label: '峰值偏移', symbol: 'Δu', color: 'signal', meaning: '对数热图在局部二阶近似下的亚像素修正。' },
          ],
        }],
        practice: ['对上机 7-1、7-2 的同帧图统一转换为 COCO-17，再统计每人有效关节和遮挡关节。', '给热图注入已知亚像素高斯峰，比较整数 argmax 与二阶修正的原图坐标误差。峰在边缘或 Hessian 病态时保留稳定的整数峰。'],
      },
      {
        id: 'pose-paradigms', tab: '三类姿态估计', title: 'AlphaPose、OpenPose、YOLOv8-Pose 与 OKS', reference: '课件 VI · 上机 7-1、7-2',
        overview: 'Top-down 先找人再分配自身关节，Bottom-up 先找全图关节再组装到人，YOLOv8-Pose 在单次稠密检测中联合输出实例框和关节。三者的典型错误分别与检测框、跨人组装和密集实例区分相关。',
        concepts: [
          { title: 'AlphaPose 的 SSTN 与 pNMS', definition: '原始框架用对称空间变换网络改善粗人体框的姿态输入，再用参数化姿态 NMS 去除重复姿态。', details: ['SSTN 将候选人体区域变换到更合适的规范区域，再把姿态预测映射回候选坐标。候选漏检仍会阻断该人的姿态预测。', 'pNMS 用关键点位置及其置信度衡量两个姿态的相似性，避免只按框重叠处理紧邻行人。课程回放具体用 YOLOv5s 与 FastPose。'] },
          { title: 'OpenPose 的 PAF 与二分组装', definition: '在全图预测关节置信图和肢体向量场，用相邻关节候选之间的方向一致性建立连接。', details: ['每种肢体的 PAF 在该肢体条带内给出由起点指向终点的向量。沿候选点连线采样，与连线单位向量做内积并积分。', '对每类肢体，在两类关节候选之间进行二分匹配，避免同类型候选被重复使用。再把确立的肢体连接合并成人体实例。'] },
          { title: 'YOLOv8-Pose 的联合预测', definition: '检测骨干共享特征，用检测和关键点分支为某个实例同时回归框和关节。', details: ['特征点经框与关键点解码得到原图实例，不需要逐人单独运行姿态网络。多人场景中前向耗时通常较稳定。', '关联来自同一实例预测的输出；重叠人群会考验检测与后处理。关键点监督按可见性或标注有效性处理。'] },
          { title: 'OKS 的尺度和关节容差', definition: 'Object Keypoint Similarity 将像素误差转为按人体尺度及关节标注变异归一化的相似度。', details: ['s 通常为标注人体实例面积的平方根。相同像素误差对小人惩罚更强。', 'k_i 是关节类型对应的无量纲容差，可由重复标注的离散性设定。按 COCOeval 的实现写法 k_i 为 2 倍对应 sigma，较大的值允许更大的同尺度偏差。'] },
        ],
        formulas: [
          {
            latex: String.raw`E_{ab}=\int_0^1\mathbf L((1-u)\mathbf a+u\mathbf b)\cdot\frac{\mathbf b-\mathbf a}{\lVert\mathbf b-\mathbf a\rVert_2}\,du`,
            caption: 'PAF 对候选肢体的方向一致性评分。实现中沿线离散取样，通常还要求足够比例的采样点支持连接。',
            tokens: [
              { label: '候选关节', symbol: 'a、b', color: 'cobalt', meaning: '某一类型肢体的两端关节位置，顺序需和 PAF 方向一致。' },
              { label: '肢体向量场', symbol: 'L', color: 'signal', meaning: '取连线上各位置的局部肢体方向与响应。' },
            ],
          },
          {
            latex: String.raw`\operatorname{OKS}=\frac{\sum_i\exp[-d_i^2/(2s^2k_i^2)]\,\mathbf1[v_i>0]}{\sum_i\mathbf1[v_i>0]}`,
            caption: '有已标注关键点的实例上计算 OKS。v=1 的遮挡但已标注关节也参与计算。',
            tokens: [
              { label: '像素误差', symbol: 'd_i', color: 'negative', meaning: '第 i 个预测关键点到对应真值的欧氏距离。' },
              { label: '尺度和容差', symbol: 's、k_i', color: 'signal', meaning: 's 随人体实例尺寸变化，k_i 随关节类型变化。' },
              { label: '标注有效性', symbol: 'v_i', color: 'cobalt', meaning: 'COCO 中 0 未标注，1 已标注但不可见，2 已标注且可见。' },
            ],
          },
        ],
        practice: ['用课程 pose.mp4 的同帧回放对比三条流水线，记录原始点序、输出人数、人均有效关节和端到端延时。', 'AlphaPose 课程封装每帧最多保留 5 人，人数差异要结合检测门槛和此上限解释。多人交叉时另检查 OpenPose 是否错连肢体。'],
      },
      {
        id: 'pose-dynamics', tab: '时序去抖与关节角', title: '定参与双自适应卡尔曼、关节运动学分析', reference: '课件 VI · Ch.8 CI-AKF 去抖实验',
        overview: '逐帧姿态受遮挡、模糊和热图量化影响。定参滤波在抑制静止段抖动与避免快速动作滞后之间存在帕累托权衡，课程 CI-AKF 用置信度与归一化新息分别调节两个噪声来源。',
        concepts: [
          { title: '定参 KF 的帕累托曲线', definition: '每个关节以坐标和速度描述状态，用固定过程和观测协方差完成因果滤波。', details: ['常用较大 R 降低野点影响，但真正的运动变化也更难及时进入状态。增大 Q 可减轻滞后，但可能跟随抖动。', '把多个定参结果画在抖动、快速段 RMSE 与滞后指标上，才能区分平滑改善和快速运动保真。'] },
          { title: 'CI-AKF 置信度与新息双自适应', definition: '用低置信度放大 R，再按高置信且大新息的条件临时放大 Q。', details: ['R 随置信度降低而升高，减小异常观测的滤波增益。关节缺失时执行预测，不把缺失坐标当作观测。', '新息按预测与观测联合方差归一化。高置信且超阈时可能发生真实运动突变，增大 Q 使状态更快更新；倍率上限防止过度反应。'] },
          { title: '二维关节夹角和动作波形', definition: '用关节为顶点构造两条骨段向量，由夹角序列描述屈伸。', details: ['角度对平移和整体等比缩放不敏感，短骨段会放大点位抖动，应屏蔽低置信和近零长度骨段。', '二维角度受视角及透视缩短影响。逐帧维持同一人的轨迹 ID，并用动作峰值、相位和有效区段比较原观测与滤波结果。'] },
        ],
        formulas: [
          {
            latex: String.raw`\begin{aligned}R_t&=R_0/\max(c_t,c_{\min})^2,\qquad d_t^2=\boldsymbol\nu_t^\top S_{t,0}^{-1}\boldsymbol\nu_t\\ Q_t&=\begin{cases}\min(g_{\max},1+\alpha(d_t^2-\tau))Q_0,&c_t\ge c_{\rm high},\ d_t^2>\tau\\ Q_0,&\text{otherwise}\end{cases}\end{aligned}`,
            caption: 'CI-AKF 的噪声调节规则。Sₜ,₀ 用基准 Q₀ 和当前 Rₜ 构造，初始化帧跳过 Q 放大。',
            tokens: [
              { label: '关节置信度', symbol: 'c_t', color: 'cobalt', meaning: '低置信度增大测量噪声，下限避免无界放大。' },
              { label: '平方归一化新息', symbol: 'd²', color: 'signal', meaning: '高置信度且新息较大时触发过程噪声增量。' },
            ],
          },
          {
            latex: String.raw`\theta=\arccos\!\left(\frac{(\mathbf a-\mathbf b)\cdot(\mathbf c-\mathbf b)}{\lVert\mathbf a-\mathbf b\rVert_2\lVert\mathbf c-\mathbf b\rVert_2}\right)`,
            caption: '点 b 为关节顶点。浮点实现应将余弦截到 [−1,1]，也可用叉积模长与内积的 atan2。',
            tokens: [
              { label: '端点与顶点', symbol: 'a、b、c', color: 'cobalt', meaning: '例如髋、膝、踝，求膝关节在图像平面的夹角。' },
              { label: '角度', symbol: 'θ', color: 'signal', meaning: '范围为 0 至 π，可转换为度数绘制时间序列。' },
            ],
          },
        ],
        practice: ['比较原始、多个固定 R、仅自适应 R、仅自适应 Q 与完整 CI-AKF 的二阶抖动、快速段 RMSE 和峰值滞后。', '分别解释模拟退化基准和真实视频结果。真实视频的平滑参考来自高置信观测，不能等同于独立标注真值。'],
      },
      {
        id: 'action-recognition', tab: '视频行为识别', title: '六种代表模型的时间建模和输入对照', reference: '课件 I–VI · 上机 7-3',
        overview: '视频分类给片段打标签，时间定位估计动作起止，时空定位还要找到执行者。下表按长时采样、显式运动、时空卷积、多速率、骨架图与注意力组织；经典 Two-Stream 的发表时间早于 TSN。',
        concepts: [
          { title: '片段级聚合与显式运动', definition: 'TSN 从长视频的多个分段采样，Two-Stream 分别编码 RGB 外观和光流运动。', details: ['TSN 可以使用双流结构，按片段分数聚合得到视频级监督，降低均匀稠密采样的开销。', '动作只出现在极短时间时，稀疏采样可能跳过关键帧。计算光流增加开销，摄像机运动也可能污染运动流。'] },
          { title: 'I3D 与 SlowFast', definition: 'I3D 用三维卷积在局部时空邻域提取特征，SlowFast 用不同采样频率分别学习语义与运动。', details: ['I3D 将预训练二维卷积核沿时间轴扩展并做尺度归一化，可初始化三维网络。', 'SlowFast 的 Slow 路径帧率较低、通道较宽；Fast 路径帧率高、通道较少，并通过侧向连接融合。'] },
          { title: 'ST-GCN 与 TimeSformer', definition: 'ST-GCN 在骨架时空图传播信息，TimeSformer 对视频 patch token 学习注意力。', details: ['ST-GCN 的空间边连接同一帧的骨段，时间边连接相邻帧的同一关节。输入紧凑，但缺少物体与场景外观线索。', 'TimeSformer 的分解注意力先后在时间与空间轴交互，控制联合时空注意力的计算量，采样仍决定能覆盖的动作时长。'] },
        ],
        tables: [{
          label: '六种代表模型的输入、机制与代价', columns: ['模型', '输入', '时间或时空机制', '优势与约束'],
          rows: [
            ['TSN', '多个分段内稀疏采样的帧或光流', '共享片段编码器，视频级共识聚合', '长时覆盖效率高，短促动作可能被跳过'],
            ['Two-Stream', 'RGB 帧与堆叠光流', '外观流与运动流分别预测并融合', '显式运动有帮助，光流带来预处理成本'],
            ['I3D', '连续 RGB 或光流片段', '膨胀二维核为三维时空卷积', '联合建模局部动态，显存随片段长度增加'],
            ['SlowFast', '不同帧率的两路 RGB', '慢语义、快动态与跨路径融合', '无需预计算光流，采样频率影响动作覆盖'],
            ['ST-GCN', '逐帧人体骨架坐标序列', '骨段空间边与同关节时间边', '结构紧凑，受姿态误差、ID 漂移与缺少环境信息影响'],
            ['TimeSformer', '连续帧的视觉 patch token', '分解时间注意力与空间注意力', '可建立长程联系，token 数和训练数据增加成本'],
          ],
        }],
        practice: ['上机 7-3 查看 I3D 的片段分类回放，比较改变帧采样和窗口起止时 Top-k 的变化，核对 RGB 与光流模型各自的预处理。', '若需要动作时间定位，绘制滑窗分数并用时间 IoU 评价起止。对芭蕾或健身等相近动作可联合关节角速度与 RGB 上下文分析混淆。'],
      },
    ],
    questions: [
      { prompt: '两人严重重叠时，AlphaPose、OpenPose 和 YOLOv8-Pose 的错误应如何分解？', conclusion: '先统一骨架和尺度，再检查框召回、肢体组装与预测去重。', explanation: 'AlphaPose 漏人时先检查检测器和每帧人数上限，人与人互换肢体时检查 OpenPose 的 PAF 连线。YOLOv8-Pose 的框和关节同时预测，需看相邻实例是否因筛选被合并或抑制。' },
      { prompt: '同一个手腕像素误差为什么在远处人身上会损失更多 OKS？', conclusion: '人体尺度小，相同像素误差占身体尺度的比例更大。', explanation: 'OKS 的核函数分母含 s²k_i²，s 变小会加重惩罚。k_i 按关节类型确定容差，因此即使尺度相同，不同关节同像素误差也可能得到不同相似度。' },
      { prompt: '去抖后关节角波形更平滑，但快速动作的峰值滞后二三帧，如何验证改进？', conclusion: '把静止抖动、快速段误差和峰值相位分别与定参基线比较。', explanation: '对相同片段消融置信度调 R 与新息调 Q。前者针对低置信野点，后者在高置信真实突变时提高响应。以相同时间戳和关节定义检查变化，防止把对齐误差算成滤波滞后。' },
    ],
  },
}
