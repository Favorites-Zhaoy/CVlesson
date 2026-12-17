export interface CvTaskNode {
  id: string
  chapterNo: string
  title: string
  enTitle: string
  question: string
  inputSpec: string
  outputSpec: string
  classicalMethods: string[]
  deepMethods: string[]
  frontierMethods: string[]
  courseHomework: string
  anchorLayerKey: 'orig' | 'ch2' | 'ch4' | 'ch5' | 'ch6' | 'ch7' | 'ch8' | 'ch9'
  status: 'ready' | 'planned'
  route?: string
  dependencies: string[]
  summary: string
}

export interface IndustryPipeline {
  id: string
  label: string
  nodeIds: string[]
  constraints: string[]
  description: string
}

export const CV_TASK_NODES: CvTaskNode[] = [
  {
    id: 'ch2',
    chapterNo: '第 02 章',
    title: '视觉基础与图像拼接',
    enTitle: 'IMAGE BASIS & STITCHING',
    question: '图像如何数字化表示？如何去噪、提取特征并完成配准？',
    inputSpec: '二维灰度 / RGB / HSV / RGB-D / 点云',
    outputSpec: '规范化图像、梯度图、局部特征描述子、单应性全景图',
    classicalMethods: ['灰度与几何变换', '均值/高斯/中值滤波', 'LBP / HOG / SIFT', 'RANSAC + 单应性'],
    deepMethods: ['二维卷积操作', '最大/平均池化'],
    frontierMethods: ['XFeat (CVPR 2024) 轻量深度特征'],
    courseHomework: '上机 1（读写/灰度/几何/融合）+ 上机 2（滤波/梯度/SIFT 拼接）',
    anchorLayerKey: 'ch2',
    status: 'ready',
    route: '/chapter/ch2',
    dependencies: [],
    summary: '为后续所有高层视觉任务提供数字图像表示、空域去噪、几何对齐与局部特征提取基础。',
  },
  {
    id: 'ch3',
    chapterNo: '第 03 章',
    title: '图像分类',
    enTitle: 'IMAGE CLASSIFICATION',
    question: '整幅图像中主要包含什么类别的物体或场景？',
    inputSpec: 'H × W × 3 数字图像',
    outputSpec: '类别标签与概率分布 P(y | I)',
    classicalMethods: ['SIFT/HOG/颜色直方图', 'K-Means 视觉词袋 BoVW', '早期与后期特征融合、SVM'],
    deepMethods: ['LeNet-5', 'AlexNet / VGG / GoogLeNet', 'ResNet18 / MobileNetV2'],
    frontierMethods: ['CLIP 图文对比零样本开放分类'],
    courseHomework: '上机 3（BoVW + 多特征对比、LeNet-5 + 选做、CIFAR-100 ResNet18）',
    anchorLayerKey: 'orig',
    status: 'ready',
    route: '/chapter/ch3',
    dependencies: ['ch2'],
    summary: '计算机视觉最基础的语义定性任务，也是分割与检测网络骨干特征提取器的来源。',
  },
  {
    id: 'ch4',
    chapterNo: '第 04 章',
    title: '图像语义分割',
    enTitle: 'SEMANTIC SEGMENTATION',
    question: '图像中每一个像素分别属于哪一类物体或背景？',
    inputSpec: 'H × W × 3 数字图像',
    outputSpec: 'H × W 像素级语义类别掩码（密集预测）',
    classicalMethods: ['K-Means / Mean Shift / SLIC 超像素', 'Canny 边缘检测', '自适应阈值 / 标记分水岭'],
    deepMethods: ['转置卷积上采样', 'FCN-32s / 16s / 8s', 'DeepLabv3 / SegFormer-B2'],
    frontierMethods: ['SAM / MobileSAM 提示式通用分割'],
    courseHomework: '上机 4（Mean Shift、SLIC、Canny 从零、反卷积、FCN 32/16/8）',
    anchorLayerKey: 'ch4',
    status: 'ready',
    route: '/chapter/ch4',
    dependencies: ['ch2', 'ch3'],
    summary: '将图像理解从整图级细化到像素级，解决“有什么以及精确轮廓在哪里”的问题。',
  },
  {
    id: 'ch5',
    chapterNo: '第 05 章',
    title: '目标检测',
    enTitle: 'OBJECT DETECTION',
    question: '图像中有哪些目标实例，各自的边界框位置在哪里？',
    inputSpec: 'H × W × 3 图像',
    outputSpec: '目标集合 { (x, y, w, h), class, confidence }',
    classicalMethods: ['滑动窗口 + 模板匹配', 'HOG + SVM', 'Viola-Jones (Haar + AdaBoost)'],
    deepMethods: ['Faster R-CNN / Mask R-CNN', 'YOLOv1 / YOLOv3 / SSD'],
    frontierMethods: ['DETR / RT-DETR'],
    courseHomework: '上机 5（Faster/Mask R-CNN、YOLOv3/v1）+ 上机 6-1/2（滑窗车辆、Viola-Jones）',
    anchorLayerKey: 'ch5',
    status: 'ready',
    route: '/chapter/ch5',
    dependencies: ['ch2', 'ch3'],
    summary: '同时完成多目标类别识别与空间定位，是自动驾驶、安防监控与后续跟踪/识别的前置核心。',
  },
  {
    id: 'ch6',
    chapterNo: '第 06 章',
    title: '识别',
    enTitle: 'IDENTITY RECOGNITION',
    question: '目标区域对应物理世界中的哪一个具体个体？',
    inputSpec: '对齐后的局部视觉单元（如人脸/指纹/虹膜）',
    outputSpec: '特征嵌入向量与身份比对距离',
    classicalMethods: ['局部纹理特征', '指纹细节点 / 虹膜编码'],
    deepMethods: ['RetinaFace 人脸定位', 'FaceNet 特征嵌入与度量学习'],
    frontierMethods: ['ArcFace / 活体与抗攻击识别'],
    courseHomework: '上机 6-3（FaceNet 身份识别）+ 上机 6-4（RetinaFace 检测）',
    anchorLayerKey: 'ch6',
    status: 'ready',
    route: '/chapter/ch6',
    dependencies: ['ch3', 'ch5'],
    summary: '从类别级识别进一步细化到实例级个体身份判别，关注类内姿态光照变化与特征空间度量。',
  },
  {
    id: 'ch7',
    chapterNo: '第 07 章',
    title: '目标跟踪',
    enTitle: 'OBJECT TRACKING',
    question: '连续视频帧中同一目标下一时刻出现在哪里？运动轨迹是什么？',
    inputSpec: '连续视频帧序列 I_1, I_2, …, I_T',
    outputSpec: '带持续 ID 编号的目标时空轨迹',
    classicalMethods: ['光流法（Optical Flow）', '卡尔曼滤波（Kalman Filter）'],
    deepMethods: ['YOLOv5 + Deep SORT 多目标跟踪'],
    frontierMethods: ['ByteTrack / 端到端视频跟踪'],
    courseHomework: '上机 7-4/5/7（光流、卡尔曼滤波、YOLOv5 + Deep SORT）',
    anchorLayerKey: 'ch7',
    status: 'ready',
    route: '/chapter/ch7',
    dependencies: ['ch2', 'ch5'],
    summary: '将静态单帧视觉扩展到时间维度，综合表观特征与运动状态估计维持跨帧身份一致性。',
  },
  {
    id: 'ch8',
    chapterNo: '第 08 章',
    title: '人体动作识别',
    enTitle: 'HUMAN ACTION RECOGNITION',
    question: '视频中的人处于什么姿态、正在执行什么行为动作？',
    inputSpec: '单帧人体图像或视频片段（RGB / 骨架）',
    outputSpec: '人体关节点骨架坐标与时序行为类别',
    classicalMethods: ['时空特征点', '光流直方图', '人体关节点卡尔曼跟踪'],
    deepMethods: ['AlphaPose / OpenPose 姿态估计', 'I3D 3D 卷积视频行为识别'],
    frontierMethods: ['时空图卷积 / 视频基础模型'],
    courseHomework: '上机 7-1/2/3/6（AlphaPose、OpenPose、I3D、人体关节点卡尔曼跟踪）',
    anchorLayerKey: 'ch8',
    status: 'ready',
    route: '/chapter/ch8',
    dependencies: ['ch5', 'ch7'],
    summary: '结合人体空间结构（关节点骨架）与视频时序演变，理解动态场景中的人类行为语义。',
  },
  {
    id: 'ch9',
    chapterNo: '第 09 章',
    title: '视觉问答与多模态前沿',
    enTitle: 'VQA & MULTIMODAL',
    question: '如何结合自然语言对视觉内容进行开放式推理与交互？',
    inputSpec: '图像 / 视频 + 自然语言提示或问题',
    outputSpec: '开放词汇匹配、提示掩码或自然语言回答',
    classicalMethods: ['早期手工属性描述'],
    deepMethods: ['视觉特征与文本编码融合'],
    frontierMethods: ['CLIP 图文对齐', 'SAM 提示分割', '大视觉语言模型 (VLM)'],
    courseHomework: '承接第 2–8 章的特征学习、提示交互与时序建模',
    anchorLayerKey: 'ch9',
    status: 'planned',
    dependencies: ['ch3', 'ch4', 'ch5', 'ch8'],
    summary: '打破封闭类别集与单一模态限制，连接视觉感知、语言理解与开放世界通用推理。',
  },
]

export const INDUSTRY_PIPELINES: IndustryPipeline[] = [
  {
    id: 'all',
    label: '全部任务全景',
    nodeIds: ['ch2', 'ch3', 'ch4', 'ch5', 'ch6', 'ch7', 'ch8', 'ch9'],
    constraints: ['回答：有什么、在哪里、像素轮廓、是谁、去向何处、在做什么'],
    description: '按王风华老师课程内容体系排列的完整视觉任务图谱，展示从底层像素信号到高层时空与跨模态理解的递进关系。',
  },
  {
    id: 'driving',
    label: '智能交通与自动驾驶',
    nodeIds: ['ch2', 'ch4', 'ch5', 'ch7'],
    constraints: ['极端天气（雨雪雾逆光）干扰', '夜间弱光对比度低', '高速行驶毫秒级实时推理'],
    description: '图像去噪与几何校准（第 02 章）→ 车道线与可行驶区域语义分割（第 04 章）→ 车辆/行人目标检测（第 05 章）→ 多目标连续跟踪与轨迹预测（第 07 章）。',
  },
  {
    id: 'industry',
    label: '工业智能制造质检',
    nodeIds: ['ch2', 'ch3', 'ch4', 'ch5'],
    constraints: ['容错率极低、高精度测量', '场景高度碎片化需强适配', '嵌入式边缘端侧实时部署'],
    description: '光学成像与预处理标定（第 02 章）→ 边缘/区域缺陷分割（第 04 章）→ 良品/缺陷分类与精确定位（第 03 章 / 第 05 章）。',
  },
  {
    id: 'security',
    label: '安防与智慧城市',
    nodeIds: ['ch5', 'ch6', 'ch7', 'ch8'],
    constraints: ['复杂人群遮挡与跨摄像头一致', '光照变化与低分辨率人脸', '异常行为实时预警'],
    description: '目标与人脸检测（第 05 章）→ 生物特征身份比对（第 06 章）→ 电子围栏路径跟踪（第 07 章）→ 跌倒/入侵等异常动作识别（第 08 章）。',
  },
  {
    id: 'foundation',
    label: '视觉基础模型拓展',
    nodeIds: ['ch2', 'ch3', 'ch4', 'ch5', 'ch6', 'ch7', 'ch8', 'ch9'],
    constraints: ['减少对海量人工像素标注依赖', '突破闭集固定类别限制', '兼顾通用泛化与端侧计算开销'],
    description: '第 02–04 章从 XFeat 局部特征、CLIP 开放词汇分类讲到 MobileSAM 提示式分割。第 05–08 章依次延伸到 RT-DETR 端到端检测、对齐的人脸特征嵌入、ViTTrack 单目标跟踪和时序姿态分析，由此引出第 09 章的多模态视觉推理。',
  },
]

export const HISTORY_STAGES = [
  {
    period: '20 世纪 50–70 年代',
    title: '萌芽与早期探索',
    keyPoints: 'Hubel & Wiesel 视觉皮层分层发现、MIT 积木世界（1963）与夏季视觉项目（1966），以简单边缘和几何推理为主。',
  },
  {
    period: '20 世纪 80 年代',
    title: '理论奠基与几何视觉',
    keyPoints: 'Marr《Vision》三层计算理论、Horn-Schunck 光流、相机标定、Snake 主动轮廓，强调自底向上数学建模。',
  },
  {
    period: '20 世纪 90 年代至 21 世纪初',
    title: '统计学习与手工特征',
    keyPoints: 'SIFT、HOG、LBP、Viola-Jones 人脸检测与 BoW+SVM 词袋模型成为主流范式（手工特征 + 浅层分类器）。',
  },
  {
    period: '2012–2020',
    title: '端到端深度学习',
    keyPoints: 'ImageNet 与 AlexNet 推动卷积网络普及，VGG、ResNet、FCN、DeepLab 以及 R-CNN、YOLO 等模型相继用于分类、分割与检测。',
  },
  {
    period: '2020–至今',
    title: '基础模型与多模态前沿',
    keyPoints: 'ViT、自监督学习、CLIP 图文对齐、SAM 提示分割、NeRF/3DGS 及视觉语言大模型推动开放世界理解。',
  },
]

export const PARADIGM_COMPARISON = [
  { dim: '硬件算力需求', classical: '计算量相对有限，一般 CPU 即可运行', deep: '高维权重与海量矩阵运算，通常需要 GPU 并行加速' },
  { dim: '数据量敏感度', classical: '适合小规模数据，数据继续增大后性能提升趋缓', deep: '海量训练数据下可持续释放高表达能力' },
  { dim: '问题建模方式', classical: '逐层人工分解（预处理→特征提取→特征选择→分类器）', deep: '端到端（End-to-End）联合优化特征提取与判别' },
  { dim: '特征获取方式', classical: '依赖领域专家手工设计（如 SIFT、HOG、LBP）', deep: '通过多层神经网络从像素数据中自动学习层次特征' },
  { dim: '特征可解释性', classical: '物理与几何意义明确，可解释性强', deep: '深层特征语义抽象，需借助 Grad-CAM 等手段辅助解释' },
]
