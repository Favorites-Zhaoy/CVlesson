# CV ATLAS 计算机视觉大作业申优全量实施规划与开发注意事项

> **文档说明**：本文档整合了前期开发与审阅中沉淀的**核心规范与已纠正红线（零、开发注意事项）**，以及面向 Ch.1–Ch.8 全量闭环与 8 个端到端实战应用的**申优全量实施规划（一至六）**。后续每个 Phase 的开发与验收均须先对照「零、开发注意事项」逐项核验。

---

## 零、 开发过程注意事项与重点纠正红线（最高优先级）

### 0.1 已明确纠正的内容、文案与排版红线

1. **内容做减法，拒绝信息负担**
   - **删去无用装饰与偏题内容**：如已删除的第 2 章「薄透镜成像几何」及各章顶部容易造成阅读负担的「五步技术流程导览框（TECHNICAL FLOW）」，进入章节直接切入核心 Tab。
   - **前沿/拓展少而精**：不堆砌繁杂算法，**每章只精选最具代表性且好实现的前沿对比**（如 Ch.2 XFeat、Ch.3 CLIP、Ch.4 MobileSAM、Ch.5 RT-DETR、Ch.6 ArcFace、Ch.7 ByteTrack、Ch.8 YOLOv8-Pose），突出清晰的代际演进与定量对比。
   - **差异化定位**：不重复学长的纯前端教具模拟器路线，紧扣王风华老师课件逻辑，用一条清晰的技术演进主线串联每章全部模块。

2. **文案风格：平实学术、有讲有析**
   - **严格贴合老师 PPT 语言**：使用规范的计算机视觉课程术语，**严禁使用跨行业比喻或夸张修饰语**。
   - **上机实验必须有“简明原理要点”**：不能只贴效果图，必须按老师上机作业的逻辑简要说明实验原理（精炼即可，不写长篇大论）。
   - **实验结果必须有“实验结果分析”**：每一组图表/指标下方都必须配齐结合实测数字的简明结论分析，避免只有图没有解读。

3. **图文排版：不拥挤、不留白、对齐统一**
   - **同组对比图必须尺寸一致且够大**：例如 RGB 与 HSV 三通道分解图必须等高、清晰，不能忽大忽小或缩成小缩略图。
   - **宽联图一律通栏展示**：多图并排（1×3、1×4、1×5、伽马变换、跨分辨率融合、几何仿射、模型横向对比图等）绝不硬塞进半宽列，不吝啬版面空间。
   - **杜绝左右双栏大面积留白**：高矮不一的模块必须按功能解耦拆分成独立等高行（`items-stretch`），做到“既不拥挤，也不浪费空间”。

4. **实时实验台必须覆盖每个章节（重要纠正）**
   - 不能只放在顶部独立的 `/live` 页面，也不能只在第 3 章留一个手写数字识别跳转入口。
   - **每个章节（Ch.02–Ch.08）页内都必须直接嵌入专属的「实时实验台」Tab（第 4 个 Tab）**，做到“学完本章即可就地动手验证”；顶部 `/live` 页面作为全课程总汇总台，直接**复用同一套 `src/components/live/` 子组件**，不写重复代码。
   - **离线兜底与在线升级兼顾**：静态真实产物（图表 + H.264 演示视频）保证 GitHub Pages 纯静态零故障浏览，前端轻量交互可本地离线体验，连接本地或 4090 FastAPI 后端后无缝解锁 GPU 毫秒级实时推理。

5. **实验数据与基准的真实性**
   - **不沿用旧实验产物**：旧作业仅参考**任务要求**与素材/代码路径，所有展示图表、视频与定量指标均须重新规范跑出、真实可复现。
   - **权威/课程数据集优先**：优先复用课程与上机指定数据及领域公认权威数据集（MNIST、CIFAR-100、PASCAL VOC 2012、COCO 2017、LFW、WIDER FACE、Kinetics-400 等）。

### 0.2 工程落地、算力与安全避坑清单

1. **前端渲染与视觉自检红线**
   - TSX 正文中不要直接写 `$...$`（页面不会自动按 Markdown 解析，会原样露出美元符），公式改用 HTML 上下标（`<sup>`/`<sub>`）或 Unicode 符号。
   - 每章完成后必须先通过 `npm.cmd run build`（`tsc -b && vite build` 0 报错），再在 `1440×900` 桌面浏览器视口下逐屏实测：**0 破图、0 控制台报错、同组图高度一致、双栏无异常留白**，验收通过后再部署。

2. **Windows 与远程 GPU 环境兼容**
   - Windows PowerShell 5.1 下统一使用 `npm.cmd`，不混用 `&&`/`||` 链式语法；复杂脚本统一落盘 `.py` 文件执行，避免内联引号转义问题。
   - 大数据集（COCO / VOC / LFW 等）直接在远程高速 GPU 节点拉取镜像（如 BCEBOS / `hf-mirror` / sklearn 自动下载）并就地运行评测，仅将精简后的 PNG、H.264 视频与 `metrics.json` 同步回 `public/experiments/`；非交互调用 `torch.hub.load` 需加 `trust_repo=True` 防挂起。
   - 演示视频统一使用 `ffmpeg -vcodec libx264 -pix_fmt yuv420p` 转码压至 2–6 MB，确保所有浏览器原生流畅播放且符合 GitHub Pages 体积限制。

3. **仓库安全与体积控制**
   - **严禁将服务器 IP、SSH 密码硬编码进脚本或文档**：远程连接统一通过环境变量（`CV_REMOTE_HOST` / `CV_REMOTE_USER` / `CV_REMOTE_PASS`）或 `~/.ssh/config` 读取，每次推送前做全仓库敏感词扫描。
   - 原始数据集与大体积模型权重（`.pth` / `.pt` / `.caffemodel` / `.onnx` 等）保持在 `.gitignore` 中，只保留精简可视化产物与源码入库。

---

## 目标定位

在现有 `CV`（CV ATLAS，已完成 Ch.1–Ch.4）基础上，完整补齐 **Ch.5–Ch.8**，并为 **Ch.2–Ch.8 全部 7 个核心章节**落地 **8 个端到端可交互实战应用（Mini-Systems）**，依托 **RTX 4090 远程服务器**完成权威数据集定量评测与 GPU 实时推理，打造零短板、强交互、经得起深度盘问的申优级计算机视觉综合平台。

---

## 一、 顶层设计：四段式章节规范与双模算力架构

### 1.1 统一展示规范（延续 CV ATLAS 工程蓝图美学）

保持现有 `#F6F4EE`（纸张米白）+ `#161615`（墨黑描边）+ `#FF4D00`（信号橙）+ `#1D4ED8`（钴蓝）视觉体系与 `BlueprintCard` / `SplitComparator` / `MetricTile` / `HorizontalBarList` 组件库，将每章升级为**四段式 Tab 结构**（无顶部冗余导览框，进入章节直达 4 个 Tab）：

1. **01 / 基础原理可视化**：核心公式、几何/网络机制与流程拆解（紧扣课件，平实学术表达）。
2. **02 / 上机实验完整复现**：严格对应第 1–7 次上机任务，配齐「上机原理要点」与「实验结果分析」，数据与结果均来自真实代码运行。
3. **03 / 算法改进与前沿对比**：针对传统/经典方法痛点做消融改进，并引入 2022–2025 前沿方法同台定量对比。
4. **04 / 端到端实战应用（本章实时实验台）**：每章配备 1 个（Ch.2 配备 2 个）解决真实业务痛点的闭环可交互应用，**直接在各章节第 4 个 Tab 内嵌运行**，同时顶部「实时实验台（`/live`）」复用同一套组件提供全课程一键汇总切换。

### 1.2 双模算力架构（离线零故障 + 4090 GPU 现场实时推理）

- **离线静态兜底**：即使答辩现场断网或仅打开 GitHub Pages，全 8 章的图表、指标、对比图与 H.264 演示视频仍可 100% 流畅播放（每个视频用 `ffmpeg -vcodec libx264 -pix_fmt yuv420p` 压至 2–6 MB，兼容所有浏览器且满足 GitHub 单文件限制）。
- **4090 在线实时加速**：通过一条 SSH 隧道命令将远程 4090 的 FastAPI `:8000` 映射到本地 `127.0.0.1:8000`，前端无需改地址即可获得 RTX 4090 毫秒级实时推理（同时在前端顶部状态栏展示 `GPU ONLINE · RTX 4090`，并支持手动切换自定义 `API_BASE` 或回退本机 CPU 轻量模式）。

---

## 二、 已有素材盘点与 4090 权威数据集/权重总表

> **原则**：优先复用课程原图、视频与历次上机资产，不足部分在 4090 上自动拉取公开权威 benchmark，确保每一项指标真实可复现。

| 章节 | 本地已有资产（直接复用） | 4090 自动拉取数据集 / 测试素材 | 使用模型权重与库 |
| :--- | :--- | :--- | :--- |
| **Ch.2** | `experiments/assets/hw1_images`, `hw2_images`（含拼接原图与上机 1/2 资产） | 4 组倾斜+不均匀光照文档/课本实景图（含合成透视真值基准，用于角点误差定量评测） | OpenCV (`SIFT`, `ORB`, 拉普拉斯金字塔融合, 轮廓透视矫正) |
| **Ch.3** | `backend/weights/lenet5_mnist.pth`, `lenet_plus_mnist.pth`, `resnet18_cifar100.pth` | 延续 MNIST / CIFAR-100 + 自定义开放场景测试图 | 新增 `open_clip` (`ViT-B-32`, `laion2b` / 多语言中文支持) 接入实时推理后端 |
| **Ch.4** | PASCAL VOC 2012 实验图、DeepLabv3-ResNet50 | 复用 VOC 实景图 + 人像/物体前景抠图测试集 | 新增 MobileSAM (`mobile_sam.pt`) 或 SAM-ViT-B（4090 毫秒级） |
| **Ch.5** | `1126/work/ex1/练习1/vehicle-detection/`（17k 车辆/非车辆图 + `test_images` + `project_video.mp4`）；`1126/viola-jones.ipynb`；`11.12/05-YOLOv1.zip`；`12.3/.../yolov5s.pt` | PASCAL VOC 2012 val（500 张精选）或 COCO128 / COCO val2017 子集 + 高分辨率远景/航拍小目标实景图（用于 SAHI 切片消融） | OpenCV Haar (`haarcascade_frontalface_default.xml`), `torchvision` (Faster R-CNN R50-FPN, Mask R-CNN R50-FPN), `ultralytics` (YOLOv3u, YOLOv8s, RT-DETR-L) |
| **Ch.6** | `1126/Retinaface.zip`（RetinaFace 代码与权重）；`1126/facenet.zip`（FaceNet 权重、合照与参考人脸图库 + ChokePoint XML） | LFW 官方验证集 6000 对（`sklearn.datasets.fetch_lfw_pairs` 一键拉取，用于 ROC / TAR@FAR 定量评测）+ 8–10 人模拟考勤库（含库内 + 库外陌生人） | RetinaFace (MobileNet0.25/ResNet50), `facenet-pytorch` (InceptionResnetV1), `insightface` (`buffalo_l` / ArcFace `w600k_r50`) |
| **Ch.7** | `12.3/.../04_optical_flow/images/vtest.mp4`（行人监控 6MB）；`1126/.../project_video.mp4`（高速车流 24MB）；`yolov5s.pt`；`mobilenetv2_bottleneck_wts.pt`（ReID） | 复用 `vtest.mp4`（人流越线+电子围栏）与 `project_video.mp4`（多车道车流），并截取遮挡高发片段做 SORT/DeepSORT/ByteTrack IDSW 评测 | OpenCV (LK / Farneback 光流, `KalmanFilter`), `ultralytics` (YOLOv8s), `deep-sort-realtime`, `supervision` / ByteTrack |
| **Ch.8** | `12.3/.../01_alphapose/pretrained/fast_res50_256x192.pth`；`02_openpose/.../pose_iter_584000.caffemodel`；`03_i3d/.../rgb_imagenet.pt`；`pose.mp4`, `archery.mp4`, `basketball.mp4`, `keypoints.json` | 复用 `pose.mp4` / `archery.mp4` / `basketball.mp4` + 2 段公开/实拍健身深蹲与室内跌倒演示短视频（H.264，各 5–10 秒） | AlphaPose (FastPose R50), OpenPose (BODY_25), YOLOv8s-Pose, I3D (Kinetics-400), 自研关节点卡尔曼平滑器 + 角度/跌倒状态机 |

---

## 三、 分章节详细实验与实战规划

### Ch.2 视觉基础与图像拼接（增量实战升级）

- **已有完成度**：上机 1/2 全套、多频段金字塔无缝融合、XFeat (CVPR 2024) 均已落地。
- **增量离线实验（`experiments/ch2/run_ch2_docscan.py`）**：
  - 新增 `exp_2h_docscan`：4 组倾斜/光照不均文档测试图，对比「原图 → 边缘轮廓定位 → 透视矫正 → 全局 Otsu 二值化 vs 局部自适应阈值去阴影」，计算文字区域对比度提升与 4 角点定位像素误差。
- **实战应用 2A · 交互式无缝全景拼接台（内嵌 Ch.2 Tab 04 + 接入 LiveLab）**：
  - 后端接口：`POST /api/ch2/stitch`（输入 `image1`, `image2`, `detector: sift|orb`, `blend: direct|feather|multiband`, `ratio`）。
  - 核心输出：匹配连线图（绿=内点、红=外点）、单应性矩阵 3×3、接缝梯度量化对比（直接覆盖 vs 多频段融合）、自动裁黑边全景图。
- **实战应用 2B · 智能文档扫描矫正仪（内嵌 Ch.2 Tab 04 + 接入 LiveLab）**：
  - 后端接口：
    - `POST /api/ch2/doc_detect`：自动返回检测到的文档 4 个角点归一化坐标 `[(x,y)×4]` 与边缘叠加预览图；
    - `POST /api/ch2/doc_warp`：接收用户拖动微调后的 4 角点 + 增强模式（`color_enhance | adaptive_bw | otsu | gamma`），输出拉直扫描件。
  - 前端交互：SVG 覆层可拖拽 4 个角点控制柄 + 实时滑动对比（`SplitComparator`）。

---

### Ch.3 图像分类（增量实战升级）

- **已有完成度**：BoVW 多特征融合、LeNet-5 vs LeNet-Plus、CIFAR-100 ResNet18 vs MobileNetV2、Grad-CAM、CLIP 离线实验均已落地；实时台已有手写画板与 ResNet18+Grad-CAM。
- **实战应用 3 · 开放词汇零样本分类 & 可解释错例诊断台（内嵌 Ch.3 Tab 04 + 升级 LiveLab）**：
  - 后端接口：`POST /api/ch3/clip_zero_shot`（输入 `image`, `labels: string[]`）。
  - 实现细节：在 4090 上常驻 `open_clip` ViT-B-32（支持中英双语模板 prompt，如自动扩展 `"a photo of {label}"` 并内置常见中文标签映射词典或直接接入 CN-CLIP / 多语言 `xlm-roberta-base-ViT-B-32` 实现原生中文自由标签输入）。
  - 前端交互：保留「手写数字画板」+「CIFAR-100 + Grad-CAM 归因」，新增「开放词汇零样本模式」：提供 3 组一键场景模板（安全合规：戴安全帽/未戴安全帽/反光衣、垃圾分类：塑料瓶/果皮/废纸/电池、校园场景），并允许答辩老师现场手输任意新类别词实时验证。

---

### Ch.4 图像语义分割（增量实战升级）

- **已有完成度**：上机 4 全套（Mean Shift / SLIC / Canny / 反卷积 / FCN-32/16/8）+ DeepLabv3 + MobileSAM 离线实验均已落地；实时台已有 K-Means / 自适应阈值 / Canny / DeepLabv3。
- **实战应用 4 · 交互式点选抠图与智能证件照/背景虚化系统（内嵌 Ch.4 Tab 04 + 升级 LiveLab）**：
  - 后端接口：`POST /api/ch4/sam_matting`（输入 `image`, `points: [{x, y, label: 1|0}]`, `box?: [x1,y1,x2,y2]`, `effect: mask|cutout|id_blue|id_red|id_white|blur|replace`, `bg_image?`, `feather: int`）。
  - 实现细节：
    - 4090 GPU 上运行 MobileSAM（或 SAM-ViT-B），对图像编码做内存 LRU 缓存（同一张图连续点击多个正/负样本点时仅重新运行 10ms 级别的 Mask Decoder，指哪抠哪零延迟）；
    - 对输出二值掩码做形态学闭运算 + 高斯羽化边缘抗锯齿；
    - 按 `effect` 合成输出（透明 PNG 抠图、标准红/蓝/白证件照、背景景深虚化、自定义风景换底），同时返回前景像素面积占比与 IoU 置信度分数。
  - 前端交互：画布支持左键点绿点（前景）、右键点红点（背景）、撤销点位、效果一键切换与下载合成图。

---

### Ch.5 目标检测（全新全章开发 + 实战 5）

- **离线实验脚本（`experiments/ch5/run_ch5_on_4090.py` → `public/experiments/ch5/`）**：
  - `exp_5a_sliding_hog`（上机 6-1）：在 1126 车辆数据集（GTI+KITTI）上复现 HOG + 线性 SVM + 多尺度滑动窗口 + 热力图 NMS 车辆检测，输出检测准确率、单帧耗时与热力图可视化。
  - `exp_5b_viola_jones`（上机 6-2）：复现 Haar 特征 + 积分图 + AdaBoost 级联人脸检测，对比不同 `scaleFactor`（1.05 / 1.1 / 1.3）与 `minNeighbors`（2 / 5 / 8）下的检出数、误检数与耗时消融。
  - `exp_5c_twostage`（上机 5-1 & 5-2）：在课程实景图与 VOC 样本上运行 Faster R-CNN (ResNet50-FPN) 与 Mask R-CNN (ResNet50-FPN)，可视化「目标检测框 vs 实例级像素掩码」核心差异。
  - `exp_5d_onestage`（上机 5-3 & 5-4）：YOLOv1 网格划分与边界框预测机制图解 + YOLOv3 多尺度特征金字塔（13×13 / 26×26 / 52×52）检测复现。
  - `exp_5e_frontier_benchmark`（前沿横评）：在统一测试集（COCO128 / VOC val 300 张）上定量评测 Faster R-CNN vs Mask R-CNN vs YOLOv3 vs YOLOv8s vs RT-DETR-L，产出 `mAP@50`、`mAP@50:95`、单图推理延迟（4090 ms）、FPS、参数量（M）完整对比表与精度-速度散点图数据。
  - `exp_5f_sahi_ablation`（自有改进创新）：针对远景/密集小目标漏检痛点，实现 SAHI（Slicing Aided Hyper Inference）滑窗切片 + NMS 合并推理，在高分辨率街景/航拍图上对比「全图直接 YOLOv8s vs SAHI 切片 YOLOv8s」，量化小目标检出数量提升率（例如 +60%~150%）与耗时权衡。
- **前端章节页（`src/components/chapters/Chapter5View.tsx`）**：
  - 交互式 IoU 与 NMS 原理演示卡片 + `5a–5f` 全部实验可视对照（含 `SplitComparator` 对比原生 YOLO 与 SAHI 切片小目标检出差异，每项配齐上机原理要点与实验结果分析）。
- **实战应用 5 · 多模型目标统计与 SAHI 小目标增强检测台（内嵌 Ch.5 Tab 04 + 接入 LiveLab）**：
  - 后端接口：`POST /api/ch5/detect`（输入 `image`, `model: viola_jones|faster_rcnn|mask_rcnn|yolov3|yolov8s|rtdetr`, `conf: 0.05..0.95`, `iou: 0.1..0.9`, `use_sahi: bool`, `slice_size: 320|512`）。
  - 前端交互：上传街景/合照/远景图 → 自由切换 6 种检测器 → 实时拖动 Conf 与 NMS IoU 滑块动态演示漏检/误检/重复框变化 → 一键开启 SAHI 切片增强对比前后新增小目标高亮框 + 自动生成分类别目标计数柱状报表。

---

### Ch.6 识别技术（全新全章开发 + 老师点名实战 6）

- **离线实验脚本（`experiments/ch6/run_ch6_on_4090.py` → `public/experiments/ch6/`）**：
  - `exp_6a_biometrics_lbp`（课件 6.2–6.5 理论补齐）：LBP 纹理特征提取可视化 + 传统 LBPH 人脸识别基线（与深度学习方法形成鲜明代际对比）。
  - `exp_6b_retinaface`（上机 6-4）：RetinaFace 多人脸/密集合照检测可视化（红框 + 置信度 + 5 个彩色面部关键点），并做置信度阈值与 NMS 阈值消融曲线（直接回应上机 6 思考题 3）。
  - `exp_6c_alignment_ablation`（关键原理消融）：对比「直接裁框不做对齐 vs 基于 RetinaFace 5 关键点做相似仿射对齐」在侧脸/歪头样本上的余弦相似度提升，用量化数据回答上机 6 思考题 1（“为什么要同时预测 5 个关键点？”）。
  - `exp_6d_facenet_group`（上机 6-3）：复现 FaceNet 特征嵌入，在多人合照（含 `1126/facenet` 参考库与合照样图）上输出距离矩阵热力图与身份标注，并专项测试库外陌生人拒识与小脸/遮挡边界案例。
  - `exp_6e_lfw_benchmark`（前沿定量评测：FaceNet vs ArcFace）：在权威 LFW 6000 对验证集上对比 LBPH vs FaceNet (InceptionResnetV1) vs ArcFace (ResNet50)，产出 Accuracy、ROC-AUC、`TAR@FAR=1e-3`、类内/类间相似度分布双峰直方图与 FAR/FRR 随阈值变化曲线。
- **前端章节页（`src/components/chapters/Chapter6View.tsx`）**：
  - 完整呈现生物特征谱系（指纹/虹膜/人脸）+ 端到端人脸识别 4 步流水线图解 + `6a–6e` 全量图表（含类内/类间双峰分布图与 ROC 曲线交互，配齐原理要点与结果分析）。
- **实战应用 6 · 端到端人脸门禁 / 考勤识别系统（老师点名申优核心，内嵌 Ch.6 Tab 04 + 接入 LiveLab）**：
  - 后端持久化库：`backend/data/face_db/`（存储缩略图 + `db.json` 含姓名、512 维 ArcFace 向量与 128 维 FaceNet 向量，预置 6–8 名测试人员底库以便打开即演示）。
  - 后端接口：
    - `GET /api/ch6/gallery`：查询当前已注册底库列表；
    - `POST /api/ch6/register`：上传单人照（或摄像头抓拍）+ 姓名 → RetinaFace 检出最大人脸 → 5 点仿射对齐 → 提取 ArcFace + FaceNet 特征入库；
    - `DELETE /api/ch6/gallery/{person_id}`：删除底库人员；
    - `POST /api/ch6/recognize`：上传单人门禁照或多人合照 + 选用模型（`arcface | facenet`）+ 相似度阈值 `threshold` → 输出标注结果图（绿框=已识别姓名+分数，红框=`Unknown` 陌生人拒识）、识别明细表与一键导出考勤签到状态（已到/未到/未知人员告警）；
    - `POST /api/ch6/verify_pair`：上传两张照片进行 1:1 核验，输出对齐人脸并排对照与余弦相似度仪表盘。

---

### Ch.7 目标跟踪（全新全章开发 + 老师点名实战 7）

- **离线实验脚本（`experiments/ch7/run_ch7_on_4090.py` → `public/experiments/ch7/`）**：
  - `exp_7a_optical_flow`（上机 7-4）：在 `vtest.mp4` 上复现 Lucas-Kanade 稀疏光流轨迹与 Farneback 稠密光流 HSV 方向-速度热力场，产出对比图与 H.264 演示视频。
  - `exp_7b_kalman_filter`（上机 7-5）：1D/2D 恒速运动模型卡尔曼滤波实验，模拟测量噪声与连续 15 帧目标丢失（遮挡）期间纯靠状态预测维持轨迹，输出真实轨迹 vs 观测噪声 vs 卡尔曼滤波误差 RMSE 对比数据。
  - `exp_7c_deepsort_repro`（上机 7-7）：在 `vtest.mp4` 完整复现 YOLOv5s + DeepSORT 多目标跟踪，产出带 ID 轨迹的 H.264 视频与轨迹统计表。
  - `exp_7d_mot_ablation`（前沿定量对比：SORT vs DeepSORT vs ByteTrack）：在 `vtest.mp4` 及遮挡交叉密集片段上，用统一检测器（YOLOv8s）分别驱动 SORT（纯运动+IoU）、DeepSORT（运动+ReID 级联匹配）、ByteTrack（高低分框二次关联），量化对比：
    - 唯一 ID 总数（越贴近真实人数说明碎片越少）、遮挡段 ID 切换次数（IDSW）、平均轨迹存活帧数、处理速度 FPS；
    - 抽取同一遮挡关键帧（`t-10`, `t`, `t+10`）三行并排展示 ByteTrack 如何在目标置信度骤降至 0.25 时依然保住原 ID。
  - `exp_7e_security_traffic_demos`（实战场景离线高清样例）：
    - 样例 1（`vtest.mp4`）：双向人流越线统计 + 多边形禁区电子围栏入侵实时红框告警（含抓拍帧与事件时间轴）；
    - 样例 2（`project_video.mp4`）：高速公路多车道车流量越线统计与车速相对估计。
- **前端章节页（`src/components/chapters/Chapter7View.tsx`）**：
  - 光流/卡尔曼/MOT 关联机制拆解 + `7a–7e` 全量视频播放器与定量指标对照表（配齐原理要点与结果分析）。
- **实战应用 7 · 智慧安防/交通视频分析系统（越线计数 + 电子围栏入侵告警）（老师点名申优核心，内嵌 Ch.7 Tab 04 + 接入 LiveLab）**：
  - 后端接口：
    - `GET /api/ch7/presets`：返回内置预设视频列表（`vtest_pedestrian.mp4`、`highway_traffic.mp4`）及默认推荐计数线/围栏坐标；
    - `POST /api/ch7/upload_video`：上传用户自定义 MP4（限 15 秒内快速演示）并返回首帧 Base64 预览图 + 视频元信息（宽高/FPS/总帧数）；
    - `POST /api/ch7/analyze_video`：接收 `{ video_id, tracker: sort|deepsort|bytetrack, target_classes: ['person'|'car'], count_line: [[x1,y1],[x2,y2]], roi_polygon: [[x,y],...], conf }` → 4090 GPU 逐帧完成检测 + 跟踪 + 向量叉积越线方向判定 + `cv2.pointPolygonTest` 电子围栏入侵与停留时长统计 → 编码 H.264 输出视频 URL + 完整结构化分析报告（`in_count`, `out_count`, `total_unique_ids`, `fps`, `intrusion_events: [{track_id, enter_sec, dwell_sec, snapshot_b64}]`）。
  - 前端交互：在视频首帧交互画布上，用户可鼠标两点画计数线、多点围合自定义电子围栏区域、一键切换 SORT / DeepSORT / ByteTrack、点击运行后直接在网页播放带实时计数看板和围栏红闪告警的结果视频，并在下方展示入侵抓拍事件时间轴。

---

### Ch.8 人体姿态估计与动作识别（全新全章开发 + 实战 8）

- **离线实验脚本（`experiments/ch8/run_ch8_on_4090.py` → `public/experiments/ch8/`）**：
  - `exp_8a_pose_paradigms`（上机 7-1 & 7-2）：在 `pose.mp4` 与多人图像上运行自顶向下 AlphaPose（YOLOv5s+FastPose）、自底向上 OpenPose（BODY_25 PAF）与前沿单阶段 YOLOv8s-Pose，定量对比单帧耗时、多人场景耗时增长趋势（验证自顶向下随人数线性增长 vs 自底向上恒定）、关键点检出率与置信度分布。
  - `exp_8b_joint_kalman`（上机 7-6 深度消融）：对比原始骨架序列与卡尔曼滤波平滑后骨架序列的关节点坐标轨迹（肘/膝/腕），绘制 `X(t), Y(t)` 曲线对比图，量化帧间加速度抖动（Jitter RMS）降低百分比与延迟权衡。
  - `exp_8c_i3d_action`（上机 7-3）：复现 3D 卷积网络 I3D (RGB, Kinetics-400) 在 `archery.mp4`、`basketball.mp4`（及裁剪短片段）上的视频动作分类，输出 Top-5 预测概率柱状图与 2D CNN vs 3D CNN 时序建模对比解析。
  - `exp_8d_fitness_fall_demos`（实战应用离线样例）：
    - 样例 1（健身动作计数）：深蹲/开合跳视频运行 YOLOv8s-Pose + 卡尔曼滤波，输出带骨架与实时角度标注的 H.264 视频 + 膝/肘关节角度随帧变化波形图 + 自动波谷计数与动作规范提示；
    - 样例 2（异常跌倒监测）：室内人员跌倒测试视频运行多特征融合跌倒检测（躯干倾角 > 55° + 边界框宽高比反转 + 髋部质心瞬时垂直下落速度 + 持续低位确认），输出告警时间轴与抓拍图。
- **前端章节页（`src/components/chapters/Chapter8View.tsx`）**：
  - Top-Down vs Bottom-Up vs One-Stage 姿态架构对比 + 关节点卡尔曼去抖曲线 + I3D 时序动作展示 + 健身/跌倒实战案例展示（配齐原理要点与结果分析）。
- **实战应用 8 · AI 健身动作计数与异常跌倒监测系统（内嵌 Ch.8 Tab 04 + 接入 LiveLab）**：
  - 后端接口：
    - `POST /api/ch8/analyze_pose_video`：接收 `{ video_id / uploaded_video, mode: squat|pushup|jumping_jack|fall_detect, use_kalman: bool, run_i3d: bool }` → 输出带 17 关键点骨架、实时关节角度/躯干倾角 HUD 的 H.264 视频 + 角度波形数组 + 动作总计数/规范度报告或跌倒告警事件列表 +（可选）I3D 全局行为 Top-3 识别标签；
    - `POST /api/ch8/pose_frame`：单帧极速姿态推理接口（支持前端开启本机摄像头 Webcam 抽帧实时做深蹲计数或跌倒状态监测）。

---

## 四、 前后端代码结构重构与接口规划

### 4.1 后端模块化重构（`CV/backend/`）

避免把 8 章全部塞进单个 2000 行的 `app.py`，采用扁平清晰的模块化路由：

```text
CV/backend/
├── app.py                 # 主入口：CORS、/api/health（汇报GPU型号与已加载模块）、挂载静态临时输出
├── core/
│   ├── media.py           # Base64 编解码、FFmpeg H.264 转码封装、临时视频缓存管理
│   └── registry.py        # 懒加载模型缓存（显存友好，用时加载，支持 4090 CUDA / CPU 自动降级）
├── data/
│   ├── face_db/           # Ch.6 人脸门禁持久化底库（预置样本 + 用户现场注册持久保存）
│   └── presets/           # Ch.7 / Ch.8 内置短视频预设（vtest, highway, squat, fall, archery）
├── routers/
│   ├── ch2_vision.py      # /api/ch2/{process, match, stitch, doc_detect, doc_warp}
│   ├── ch3_classify.py    # /api/ch3/{mnist, classify, clip_zero_shot}
│   ├── ch4_segment.py     # /api/ch4/{segment, sam_matting}
│   ├── ch5_detect.py      # /api/ch5/detect（含 SAHI 切片）
│   ├── ch6_face.py        # /api/ch6/{gallery, register, recognize, verify_pair}
│   ├── ch7_track.py       # /api/ch7/{presets, upload_video, analyze_video}
│   └── ch8_pose.py        # /api/ch8/{presets, analyze_pose_video, pose_frame}
├── models.py              # 已有 LeNet5 / LeNetPlus / ResNet18 定义
└── requirements.txt       # 精简依赖清单（区分轻量本地版与 4090 全功能版 requirements-gpu.txt）
```

### 4.2 前端扩展规划（`CV/src/`）

- **`src/lib/api.ts`**：
  - 将 `fetchExperimentJson` 与 `expImgUrl` 类型扩展至 `'ch1' | 'ch2' | 'ch3' | 'ch4' | 'ch5' | 'ch6' | 'ch7' | 'ch8'`，新增 `expVideoUrl(chapter, filename)`；
  - `API_BASE` 支持读取 `localStorage.getItem('cv_api_base') || 'http://127.0.0.1:8000'`，方便现场在 UI 右上角一键修改远程地址或使用 SSH 隧道默认值。
- **`src/data/taskMap.ts` & `src/pages/HomePage.tsx`**：
  - 将 `ch5`, `ch6`, `ch7`, `ch8` 的 `status` 全部改为 `'ready'` 并配置 `/chapter/ch5`–`/chapter/ch8` 路由；
  - 首页章节卡片扩展为 Ch.02–Ch.08 全 7 张卡片，顶部导航文案由 `CH.02–04` 升级为 `CH.02–08`。
- **新增 4 个章节展示组件**：
  - `src/components/chapters/Chapter5View.tsx`
  - `src/components/chapters/Chapter6View.tsx`
  - `src/components/chapters/Chapter7View.tsx`
  - `src/components/chapters/Chapter8View.tsx`
  - 在 `src/pages/ChapterPage.tsx` 接入全 7 章路由与顶部快速切换条，并向各章传入 `backend` 与 `onRecheckBackend` 以支撑**各章节内嵌的第 4 个「实时实验台」Tab**。
- **实战工作台全面升级（拆分独立子组件，章节页与 `/live` 共享复用）**：
  - 拆分为 `src/components/live/` 下的 8 个干净子组件，避免单文件臃肿：
    - `Ch2DocScanLab.tsx`（文档扫描 4 点拖拽矫正）+ `Ch2StitchLab.tsx`（全景无缝拼接）
    - `Ch3ClassifyLab.tsx`（手写画板 + ResNet18 Grad-CAM + CLIP 开放词汇零样本）
    - `Ch4SamMattingLab.tsx`（传统/DeepLabv3 + MobileSAM 点选抠图换底/虚化）
    - `Ch5DetectLab.tsx`（多检测器切换 + Conf/NMS 滑块 + SAHI 小目标对比）
    - `Ch6FaceSystemLab.tsx`（人脸库注册管理 + 1:N 多人考勤点名 + 1:1 核验）
    - `Ch7TrackSecurityLab.tsx`（首帧画计数线 & 多边形围栏 + SORT/DeepSORT/ByteTrack 视频分析 + 入侵时间轴）
    - `Ch8PoseActionLab.tsx`（健身计数/跌倒监测视频分析 + 卡尔曼去抖开关 + Webcam 实时计数）
- **`src/pages/BenchmarksPage.tsx`**：
  - 扩展为 Ch.02–Ch.08 全课程定量评测总表，一页总览全部 7 章的核心精度、速度与改进提升幅度（答辩汇报开场/收尾的“成绩单页”）。

---

## 五、 分阶段执行路线图与指令清单

严格按“先搭 4090 环境 → 先攻申优核心（Ch.5–Ch.8 逐章闭环）→ 再升级 Ch.2–Ch.4 → 全站联调与答辩验收”的顺序推进，每完成一个 Phase 都可独立验收，绝不堆叠半成品：

### Phase 0：RTX 4090 环境探针与基础架构准备
- **核心任务**：
  - 配置远程 4090 SSH 连接（通过环境变量 `CV_REMOTE_HOST`、`CV_REMOTE_USER`、`CV_REMOTE_PASS` / SSH Key），运行 `experiments/remote_util.py` 探测 GPU 型号、显存、CUDA 版本、FFmpeg 及已有 Conda 环境；
  - 在 4090 建立统一环境 `cv_atlas`（Python 3.10 + PyTorch CUDA + `ultralytics`, `open_clip_torch`, `insightface`, `onnxruntime-gpu`, `facenet-pytorch`, `deep-sort-realtime`, `supervision`, `scikit-learn`, `fastapi`, `uvicorn`, `mobile-sam`）；
  - 同步本地上机 5–7 精选视频与权重资产到 4090 工作目录 `~/cv_atlas_work/assets/`；
  - 将本地 `backend/app.py` 重构为 `backend/core/` + `backend/routers/` 模块化骨架（保持已有 Ch.2–Ch.4 接口 100% 向后兼容）。
- **验收标准**：4090 上 `torch.cuda.is_available() == True` 且 `ffmpeg -encoders | grep libx264` 可用；重构后的 `/api/health` 返回正常。

### Phase 1：Ch.5 目标检测全章闭环（离线实验 + 前端 + 实战 5）
- **核心任务**：
  - 在 4090 运行 `experiments/ch5/run_ch5_on_4090.py`（产出 `exp_5a–exp_5f` 全部图表与 `metrics.json`），回传至 `public/experiments/ch5/`；
  - 实现 `backend/routers/ch5_detect.py`（支持 6 种检测器 + 实时 Conf/NMS + SAHI 切片增强）；
  - 开发 `Chapter5View.tsx` 与 `Ch5DetectLab.tsx` 并接入路由与章节内嵌实时 Tab。
- **验收标准**：`#/chapter/ch5` 全部实验指标与 SAHI 消融图正常加载、排版无留白/拥挤；实时台拖动 Conf/NMS 滑块与切换 SAHI 响应 `< 300ms`（4090）。

### Phase 2：Ch.6 识别技术与端到端人脸考勤系统闭环（老师点名重点）
- **核心任务**：
  - 在 4090 运行 `experiments/ch6/run_ch6_on_4090.py`（LBPH / RetinaFace / 5 点对齐消融 / FaceNet 合照 / LFW 6000 对 FaceNet vs ArcFace ROC 与双峰分布），回传至 `public/experiments/ch6/`；
  - 实现 `backend/routers/ch6_face.py` 及 `backend/data/face_db/` 预置底库（含注册、删除、1:N 多人考勤、未知拒识、1:1 核验）；
  - 开发 `Chapter6View.tsx` 与 `Ch6FaceSystemLab.tsx`（内嵌至 Ch.6 第 4 Tab）。
- **验收标准**：能现场上传新人物照完成注册入库，随后在多人合照中准确标出新注册姓名，且将库外陌生人正确判定为 `Unknown`。

### Phase 3：Ch.7 目标跟踪与越线计数/电子围栏系统闭环（老师点名重点）
- **核心任务**：
  - 在 4090 运行 `experiments/ch7/run_ch7_on_4090.py`（光流、卡尔曼遮挡预测、YOLOv5+DeepSORT、SORT vs DeepSORT vs ByteTrack 遮挡 IDSW 消融、人流+车流实战视频渲染），回传 H.264 视频与 `metrics.json` 至 `public/experiments/ch7/`；
  - 实现 `backend/routers/ch7_track.py`（视频首帧提取 + 自定义计数线/多边形 ROI + 三跟踪器切换 + H.264 结果视频生成与入侵事件抓拍）；
  - 开发 `Chapter7View.tsx` 与 `Ch7TrackSecurityLab.tsx`（含首帧交互绘制线段与多边形 Canvas，内嵌至 Ch.7 第 4 Tab）。
- **验收标准**：在浏览器首帧自由画线和围栏后提交，4090 在数秒内返回可流畅播放的标注视频，准确统计双向进出人数并列出所有围栏入侵事件抓拍图。

### Phase 4：Ch.8 人体姿态估计、动作识别与健身/跌倒监测闭环
- **核心任务**：
  - 在 4090 运行 `experiments/ch8/run_ch8_on_4090.py`（AlphaPose vs OpenPose vs YOLOv8-Pose 对比、关节点卡尔曼去抖消融、I3D 行为识别、健身计数与跌倒检测演示视频），回传至 `public/experiments/ch8/`；
  - 实现 `backend/routers/ch8_pose.py`（视频姿态分析 + 卡尔曼开关 + 健身计数/跌倒检测 + 单帧 Webcam 实时姿态接口）；
  - 开发 `Chapter8View.tsx` 与 `Ch8PoseActionLab.tsx`（含角度波形图与 Webcam 实时演示开关，内嵌至 Ch.8 第 4 Tab）。
- **验收标准**：卡尔曼滤波前后抖动定量对比清晰；上传/选用深蹲与跌倒视频能准确计数与触发跌倒告警；摄像头实时帧接口流畅。

### Phase 5：Ch.2–Ch.4 实战应用升级（补全最后 4 个实战闭环并内嵌章节 Tab）
- **核心任务**：
  - Ch.2：新增文档扫描离线实验与 `ch2_vision.py` 下的 `stitch` / `doc_detect` / `doc_warp` 接口，前端落地 `Ch2DocScanLab.tsx`（4 角点拖拽）与 `Ch2StitchLab.tsx` 并内嵌 Ch.2 第 4 Tab；
  - Ch.3：在 `ch3_classify.py` 新增 `clip_zero_shot` 接口（支持自由文本标签），升级 `Ch3ClassifyLab.tsx` 并内嵌 Ch.3 第 4 Tab；
  - Ch.4：在 `ch4_segment.py` 新增 `sam_matting`（MobileSAM 点选缓存 + 证件照换底/虚化/自定义背景），升级 `Ch4SamMattingLab.tsx` 并内嵌 Ch.4 第 4 Tab。
- **验收标准**：Ch.2–Ch.4 四个实时应用全部在 4090 后端毫秒级响应，且不破坏原有 Ch.2–Ch.4 页面任何已有实验数据与排版。

### Phase 6：全站集成收口与 4090 一键启停脚本
- **核心任务**：
  - 更新 `taskMap.ts`、`HomePage.tsx`、`AppShell.tsx`、`ChapterPage.tsx`、`BenchmarksPage.tsx` 与 `README.md`，全面点亮 Ch.1–Ch.8；
  - 在 `LiveLabPage.tsx` 做好 8 个实战系统的分组侧边栏/标签切换及 GPU 状态/自定义 `API_BASE` 设置；
  - 编写 `scripts/start_4090_backend.ps1`（一键启动远程 4090 FastAPI 并建立本地 8000 SSH 隧道），以及本地 CPU 轻量启动说明。

### Phase 7：全量验证、构建检查与申优答辩材料
- **核心任务**：
  - 执行 `npm.cmd run build` 验证 TypeScript 与 Vite 生产构建零错误、零警告死链；
  - 分别在「纯离线静态模式（`npm.cmd run preview`）」与「4090 GPU 在线模式」下，在 `1440×900` 视口对 Ch.1–Ch.8 页面、全 8 个实战应用及 Benchmarks 总表做端到端冒烟与排版核验；
  - 核查 `public/experiments/` 总体积与单文件大小，做敏感词安全扫描，确保可直接推送 GitHub Pages；
  - 整理一份《10 分钟申优答辩演示路线图 + 老师高频追问 Q&A 速查表》（覆盖所有上机思考题与自有改进原理）。

---

## 六、 开工前需确认的事项

1. **方案审定**：上述全 8 章实验内容与 8 个端到端实战系统设计，是否有需要增删或微调的地方？
2. **RTX 4090 连接方式**：准备开工 Phase 0 时，远程 4090 服务器是通过 SSH 地址 + 用户名 + 密码/密钥（沿用 `CV_REMOTE_HOST` / `CV_REMOTE_USER` / `CV_REMOTE_PASS` 环境变量或 `~/.ssh/config` 别名）连接吗？远程服务器上是否已经有配好的 PyTorch/Conda 环境？
3. **部署约束确认**：是否继续保持兼容 GitHub Pages（即把静态演示视频压缩至每个 2–6MB、总静态资产体积克制）？
