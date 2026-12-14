# 第 5–8 章首批实验

`run_queue.py` 按输入可用性逐项运行，在 `queue.json` 中记录时间、状态、命令和输入、代码与产物的 SHA-256。每项任务有独立日志与结果目录。重启同一批次时会继续未成功的任务，已完成的任务直接复用。

| 任务 | 首批实验输入与输出 |
| --- | --- |
| `ch5_tiles` | Chelsea 尺度合成样例。输出 YOLOv8n 全图与切片的检测框、参考框、计时、命中和漏检。 |
| `ch6_face` | 两张公开样例及其翻转和亮度变换。输出四组 YuNet + SFace 余弦分数。 |
| `ch7_flow`, `ch7_kalman` | 课件 vtest 光流和固定种子恒速仿真，保存光流图、轨迹和误差。 |
| `ch7_track` | 课程 vtest 的同一批 YOLOv8n 行人检测框，逐帧保存 Deep SORT 与 ByteTrack 输出。 |
| `ch8_alphapose`, `ch8_openpose` | 课程姿态短片。运行 AlphaPose FastPose 和 OpenPose BODY_25，按 PAF 将同一帧的关节点组装为人体。前端将共有的 COCO-17 关节点并排回放。 |
| `ch8_i3d`, `ch8_joint_kalman` | 课程射箭、篮球片段的 I3D Top-5，以及原始与滤波关节轨迹。 |

批次结构为 `code/`、`course/`、`models/`、`data/`、`logs/`、`results/` 和 `queue.json`。将 `run_queue.py`、`tasks.py`、`benchmarks.py`、`backend/advanced.py` 和 `backend/pose_association.py` 放入 `code/`。`course/` 保留上机 7 的目录结构与所需权重、输入和上游源码。YOLOv8n、YuNet 和 SFace 权重放入 `models/`。任务列表和确切输入见 `run_queue.py`。

GPU 批次需要 PyTorch CUDA、Torchvision、NumPy、OpenCV、Pillow、scikit-image、Matplotlib、Ultralytics、`lap`、`deep-sort-realtime` 与 FastAPI。运行课程 YOLOv5 额外需要 IPython、Pandas、Seaborn 和 PyYAML。BODY_25 Caffe 任务使用含 `readNetFromCaffe` 的 OpenCV 4。队列中的 `logs/dependencies.exit` 与 `logs/dependencies-api.exit` 由依赖安装结束后写入，内容为安装退出码。可安装到批次内的 `deps/` 和 `deps_api/`，保持原 Python 环境独立。

```sh
cd "$CV_EXPERIMENT_RUN"
nohup python -u code/run_queue.py "$PWD" </dev/null >>logs/queue.log 2>&1 &
```

将完整批次备份到本地 `experiments/runs/`。核对 `queue.json` 的 SHA-256 后，用 `publish_results.py <首批> --benchmark-batch <基准批次> --joint-source <关节点上机原始 pose.mp4>` 生成网页资产。公开导出包含结果、CC0 图像和派生轨迹。原始课程视频、人脸照片、描述子、权重和服务器日志留在批次目录。

站点上传实验使用本地 FastAPI。检测需要 `pip install ultralytics`，并在 `backend/weights/` 放置 `yolov8n.pt`，或通过 `CV_DETECTION_WEIGHTS` 指定路径。人脸实验读取 `face_detection_yunet_2023mar.onnx` 与 `face_recognition_sface_2021dec.onnx`，也可通过 `CV_YUNET_WEIGHTS`、`CV_SFACE_WEIGHTS` 指定路径。

## 基准批次

- `ch5_coco` 用 pycocotools 评估 COCO val2017 的 YOLOv8n 全图和切片模式。检测阈值、NMS IoU 和输入尺度在两种模式一致。`ch5_twostage` 用固定随机种子 42 抽取 300 张，对照 YOLOv8n、Faster R-CNN 和 Mask R-CNN，实例掩码 AP 单列。 [COCO 下载](https://cocodataset.org/#download) [COCO Python API](https://github.com/cocodataset/cocoapi)
- `ch6_lfw` 用原始 LFW View 2 图片及官方配对，对照直接裁框和五点对齐。每折的阈值只在其余九折拟合，每对只评估一次，检测失败计为拒绝。公开指标保留总对数、检测失败数、十折准确率、AUC、TAR 和实测误接受数。 [配对和原图数据](https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/datasets/_lfw.py)
- `ch7_mot` 用 MOT17-02-FRCNN 训练序列的官方公开 MP4 和对应标注。视频帧按标注分辨率还原尺寸，逐帧使用同一 YOLOv8n 检测数组驱动两个跟踪器，TrackEval 计算 HOTA、IDF1、MOTA 和 IDSW。报道范围为这个 600 帧序列。 [MOT17](https://motchallenge.net/data/MOT17/) [TrackEval](https://github.com/JonathonLuiten/TrackEval)
- `ch8_openpose` 使用课程 BODY_25 Caffe 模型，经热图局部峰值提取、PAF 方向积分、每类肢体匹配与人体组装输出多人骨架。课程短片缺少逐人关键点真值，报告输出帧数及处理延迟。 [OpenPose BODY_25 参数](https://github.com/CMU-Perceptual-Computing-Lab/openpose/blob/master/src/openpose/pose/poseParameters.cpp)

## 课堂复现与上传实验

- 用 `classroom.py ch5_yolov1 --course <课程目录> --output <批次>/course-results/ch5_yolov1` 生成课程几何图形并执行 YOLOv1 初始化前向。`ch5_classical` 复现 HOG 车辆图块分类、整图滑窗及 Haar 参数观察。`ch5_yolov3` 读取 `--darknet-models` 内的原版 `yolov3.cfg`、`yolov3.weights` 与 `coco.names`，对 `--image` 指定的图片推理。 [Darknet YOLO](https://pjreddie.com/darknet/yolo/) [Chelsea 样例与许可](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.chelsea)
- `classroom.py ch6_course_models` 使用课程的 RetinaFace 权重和冻结 FaceNet 图在本机运行。公开页展示输出脸数与特征维度。合照与人脸描述子保留在本机实验环境。 `classroom.py ch7_yolov5_deepsort` 的 `--course` 指向上机 7 实验代码目录，复现课程 YOLOv5s 权重上的前 100 帧。
- 跟踪上传实验另需 `deep-sort-realtime==1.3.2` 和 `lap`。姿态视频使用 `backend/weights/yolov8n-pose.pt` 或 `CV_POSE_WEIGHTS`。也可用 `CV_OPENPOSE_PROTO` 和 `CV_OPENPOSE_WEIGHTS` 指定课程 Caffe 权重，通过 OpenCV 4 做 CPU 推理。浏览器对最长 15 秒的视频按 5 FPS 取样，原视频保留在用户当前设备中。 [YOLOv8 权重](https://github.com/ultralytics/assets/releases/tag/v8.3.0) [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) [SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface)
