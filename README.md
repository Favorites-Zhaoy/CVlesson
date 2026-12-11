# CV ATLAS · 计算机视觉课程知识与实验可视化平台

中国石油大学（华东）计算机视觉课程可视化展示网站（当前已完成第 1–4 章，预留第 5–9 章扩展接口）。

- **在线预览（GitHub Pages）**：https://favorites-zhaoy.github.io/CVlesson/
- **内容组织**：紧扣课程课件与上机作业，按 **基础原理 + 上机实验 + 拓展提升** 三部分组织，全部实验指标与可视化结果均来自真实代码在课程原图及权威数据集（MNIST、CIFAR-100、PASCAL VOC 2012）上的运行产出。

## 章节与核心内容（第 1–4 章）

1. **第 1 章 · 计算机视觉概述（课程全景）**：交互式「计算机视觉任务全景图」、典型应用场景任务链路高亮、同一 PASCAL VOC 实景图的多任务输出层联动、8×8 像素矩阵对照、发展历程与传统/深度方法对比。
2. **第 2 章 · 视觉基础与图像拼接**：图像表示与薄透镜几何、LBP/HOG/SIFT 手工特征对比、上机 1（压缩/插值/LUT/Gamma/仿射/跨分辨率融合）、上机 2（空域滤波去噪 PSNR/SSIM 消融、微分梯度算子、SIFT+RANSAC 图像拼接）、多频段拉普拉斯金字塔无缝融合改进、以及 **SIFT vs XFeat (CVPR 2024)** 前沿对比。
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
