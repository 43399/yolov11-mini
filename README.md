# YOLO11-Mini（基于 Ultralytics 8.3.85 极致精简版）

本项目在官方 `ultralytics-8.3.85` 代码基础上进行**原位精准裁剪**（保留原版目录结构、类名、方法签名与代码风格），仅保留核心目标检测与旋转框检测功能：

1. **任务精简**：仅保留 **Detection** 与 **OBB** 任务，移除 Segment / Pose / Classify / World / SAM / FastSAM / RTDETR / NAS / Trackers / Solutions / HUB；
2. **模式精简**：仅保留 **`train`** 与 **`predict`**，移除 `val` / `export` / `track` / `benchmark` / `tune` 及所有第三方实验日志回调；
3. **输入精简**：推理仅兼容 **单张图片路径** 与 **图片文件夹路径**，拒绝视频流、摄像头、RTSP、YouTube、截屏等输入；
4. **推理引擎精简**：仅保留 **PyTorch (`*.pt` / `nn.Module`)** 推理后端，移除 ONNX / TensorRT / OpenVINO / CoreML / TFLite / Paddle / NCNN / Triton 等多格式后端。

---

## 代码规模对比

| 版本阶段 | `.py` 文件数 | 代码总行数 | 累计缩减 | 数值回归对齐 |
| :--- | :---: | :---: | :---: | :---: |
| 原版 `ultralytics-8.3.85` (`v0.0`) | 144 | 47,110 | — | 黄金基线 |
| **当前 `yolov11-mini` (`v0.5`)** | **46** | **15,805** | **-66.5%** | **ALL PASS（误差 `0.0000`）** |

---

## 核心目录结构

```text
ultralytics/
├── cfg/
│   ├── default.yaml                  # 默认训练/推理超参
│   ├── models/11/                    # 仅保留 yolo11.yaml 与 yolo11-obb.yaml
│   └── datasets/                     # 示例 coco8.yaml 与 dota8.yaml
├── data/
│   ├── loaders.py                    # 仅保留单图与文件夹加载 (LoadImagesAndVideos)
│   ├── build.py                      # 训练 DataLoader 与推理源校验
│   ├── dataset.py                    # 仅保留 YOLODataset
│   ├── base.py / augment.py / utils.py
├── engine/
│   ├── model.py                      # Model 基类（仅暴露 train / predict）
│   ├── trainer.py                    # BaseTrainer（按负训练总 loss 保存 best.pt）
│   ├── predictor.py                  # BasePredictor（单图/文件夹推理）
│   └── results.py                    # Results / Boxes / OBB
├── models/yolo/
│   ├── model.py                      # YOLO（仅注册 detect / obb）
│   ├── detect/ (train.py, predict.py)
│   └── obb/    (train.py, predict.py)
├── nn/
│   ├── autobackend.py                # 纯 PyTorch 推理封装
│   ├── tasks.py                      # BaseModel / DetectionModel / OBBModel
│   └── modules/ (conv.py, block.py, head.py)  # 仅保留 YOLO11 Detect/OBB 15 个算子
└── utils/
    ├── loss.py                       # 仅保留 v8DetectionLoss / v8OBBLoss
    ├── metrics.py                    # 仅保留框与旋转框 IoU / ProbIoU
    └── tal.py / ops.py / plotting.py / checks.py / torch_utils.py ...
```

---

## 快速使用

### 1. Predict 推理（单图 / 文件夹，仅支持 PyTorch `*.pt`）

```python
from ultralytics import YOLO

# Detect 推理
model = YOLO("yolo11n.pt")
results_single = model.predict("ultralytics/assets/bus.jpg", imgsz=640, conf=0.25)
results_folder = model.predict("ultralytics/assets/", imgsz=640, conf=0.25)

# OBB 推理
obb_model = YOLO("yolo11n-obb.pt")
obb_results = obb_model.predict("ultralytics/assets/bus.jpg", imgsz=640, conf=0.25)
```

### 2. Train 训练（Detect / OBB）

```python
from ultralytics import YOLO

# Detect 训练
YOLO("ultralytics/cfg/models/11/yolo11.yaml").train(data="coco8.yaml", epochs=10, imgsz=640, batch=8)

# OBB 训练
YOLO("ultralytics/cfg/models/11/yolo11-obb.yaml").train(data="dota8.yaml", epochs=10, imgsz=640, batch=8)
```

---

## 自动化回归与等价性验证

运行以下脚本即可自动校验精简版与原版黄金基线的推理数值误差（Detect `xyxy`、OBB `xywhr`、置信度 `conf`）以及训练闭环：

```powershell
python tests_verify/run_regression.py --target . --mode verify --device 0
```

详细阶段进展与汇报材料见 [report/progress_report.md](./report/progress_report.md)。
