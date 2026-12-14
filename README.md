# CV ATLAS · 计算机视觉课程知识与实验可视化平台

中国石油大学（华东）计算机视觉课程可视化网站，包含第 1–8 章与第 9 章扩展入口。

- **在线预览（GitHub Pages）**：https://favorites-zhaoy.github.io/CVlesson/
- **内容组织**：按基础原理、上机实验和拓展提升组织课程内容。评测使用课程素材、MNIST、CIFAR-100 和 PASCAL VOC 2012 等数据。
- **后续实施**：[第 1–8 章与 8 个实战应用的实施与验收方案](docs/CV_ATLAS_实施与验收方案.md)。
- **第 5–8 章实测**。COCO val2017 全量检测、LFW View 2 十折核验、MOT17 单序列追踪，以及 AlphaPose 和 OpenPose 课程短片回放。 [实验队列与复现方法](experiments/ch5_8/README.md)

## 章节与核心内容（第 1–4 章）

1. **第 1 章 · 计算机视觉概述（课程全景）**：交互式「计算机视觉任务全景图」、典型应用场景任务链路高亮、同一 PASCAL VOC 实景图的多任务输出层联动、8×8 像素矩阵对照、发展历程与传统/深度方法对比。
2. **第 2 章 · 视觉基础与图像拼接**：图像表示、LBP/HOG/SIFT 手工特征对比、上机 1（压缩/插值/LUT/Gamma/仿射/跨分辨率融合）、上机 2（空域滤波去噪 PSNR/SSIM 消融、微分梯度算子、SIFT+RANSAC 图像拼接）、多频段拉普拉斯金字塔融合，以及 **SIFT vs XFeat (CVPR 2024)** 对比。
3. **第 3 章 · 图像分类**：BoVW 视觉词袋与多特征早/后期融合（课后作业）、MNIST 严格划分（55k/5k/10k）下 LeNet-5 与改良 LeNet-Plus 对比、CIFAR-100 ResNet18（Top-1 77.40%）与轻量 MobileNetV2（Top-1 73.72%）对照、Grad-CAM 可解释热力图与 **CLIP ViT-B-32** 开放词汇零样本分类。
4. **第 4 章 · 图像语义分割**：K-Means（RGB vs RGB+XY）、光照不均局部自适应阈值、标记控制分水岭、上机 4 全套（Mean Shift 2D/3D/图像分割、SLIC 参数与迭代收敛、从零实现 Canny 6 步、转置卷积矩阵实验、PASCAL VOC 2012 FCN-32s/16s/8s 跳跃连接消融）、**DeepLabv3 (ASPP, mIoU 70.58%)** 误差边界图对照与 **MobileSAM** 提示式通用分割。

## 本地运行

### 1. 启动前端（离线静态模式即可完整浏览全部实验结果）
```bash
npm install
npm run dev
```

### 2. 启动轻量级本地推理后端（可选，用于「实时实验台」上传图片与手写画板实时推理）
```bash
cd backend
pip install -r requirements.txt
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Windows 可一键启动：`powershell -ExecutionPolicy Bypass -File scripts/start_backend.ps1`。脚本会选用已装好依赖的 Python，并在 8000 被占用时顺延端口。端口不是 8000，或要连接远程 GPU 的 SSH 隧道时，在任一实时实验台的「后端地址」中填写，也可以执行 `localStorage.setItem('cv_api_base', 'http://127.0.0.1:8001')`。

第 2–8 章每章的第 4 个栏目「04 / 实时实验台」和顶部 `/live` 页使用同一组组件（`src/components/live/`）：

- Ch.2、Ch.4、Ch.5 在浏览器中直接运行，不需要后端。Ch.2 是灰度、Gamma、滤波、Sobel 与 Canny；Ch.4 是 Otsu、自适应阈值、Canny 与 K-Means；Ch.5 对实测候选框做置信度过滤和 NMS。
- Ch.6–Ch.8 没有后端时使用预计算特征，或叠加在课程视频真实帧上回放。
- 后端在线后可额外使用：SIFT/ORB 匹配、DeepLabv3、YOLOv8n/SAHI/Viola–Jones/Faster R-CNN、人脸注册识别、视频跟踪与姿态估计。
- 后端在线后的综合实战：Ch.2 文档扫描矫正（四角拖拽 + 透视变换 + 去阴影）与全景拼接（SIFT/ORB + RANSAC + 三种融合）；Ch.3 CLIP 开放词汇零样本分类；Ch.5 摄像头实时检测；Ch.8 摄像头实时姿态、屈伸计数与跌倒预警；Ch.6 班级出勤系统（见下）。
- 未安装 `deep_sort_realtime`/`lap` 时，跟踪接口自动改用内置的 SORT 与 ByteTrack-Lite（`backend/trackers.py`）。
- CLIP（`openai/clip-vit-base-patch32`）权重缓存在用户目录 `~/.cache/huggingface`，不进入仓库。加载顺序为本地缓存 → `HF_ENDPOINT`（默认 hf-mirror.com）→ huggingface.co；后端启动时在后台预加载，设置 `CV_PRELOAD_CLIP=0` 可关闭。

后端冒烟测试：`cd backend && python smoke_test.py`（FastAPI TestClient，逐个调用全部接口；未建班级库时对应 3 项记为跳过）。

### 班级出勤库（仅存本机）

```bash
python backend/build_class_attendance.py --source <本地班级活动照片目录>   # 也可通过环境变量 CV_CLASS_PHOTOS 指定
```

脚本用 YuNet + SFace 提取德智体美劳活动合照中的全部人脸，以余弦距离平均链接层次聚类（同一张合照里的两张脸不能是同一人）建立班级名册，并输出留一原型验证准确率。照片、对齐头像、特征向量、姓名与出勤记录只写入 `backend/data/class_attendance/`，整个 `backend/data/` 已被 `.gitignore` 忽略，前端只通过本机后端接口 `/api/ch6/class/*` 读取，且仅接受本机页面或 `CV_CLASS_ORIGINS` 中列出的站点来源。在页面上改名、合并、删除或注册后重新建库，手动修改会自动沿用。

### 第 5–8 章可视化资产

```bash
python experiments/ch5_8/build_visual_assets.py            # 全部章节
python experiments/ch5_8/build_visual_assets.py --only ch7 # 单章
```

脚本读取课程原始视频与图像（默认在 CV 的上级目录，可用 `--course` 指定），用 OpenCV、torchvision、Ultralytics 实际运行模型后，生成对比图和视频背景帧，输出到 `public/experiments/ch5..ch8/`。运行结果以增量方式写入各章 `metrics.json` 的 `visuals` 字段，其他字段保持不变，结束时会自检所有产物。

### 3. 浏览离线答辩包

在解压后包含 `index.html` 的目录启动静态服务，再访问 [本机离线页](http://127.0.0.1:4173/)。

```bash
python -m http.server 4173 --bind 127.0.0.1
```

预录实验、评测表及骨架与轨迹回放可离线使用。上传推理需要已配置模型的本机后端。 [模型与后端设置](experiments/ch5_8/README.md)
