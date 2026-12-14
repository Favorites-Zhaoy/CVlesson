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

### 3. 浏览离线答辩包

在解压后包含 `index.html` 的目录启动静态服务，再访问 [本机离线页](http://127.0.0.1:4173/)。

```bash
python -m http.server 4173 --bind 127.0.0.1
```

预录实验、评测表及骨架与轨迹回放可离线使用。上传推理需要已配置模型的本机后端。 [模型与后端设置](experiments/ch5_8/README.md)
