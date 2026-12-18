# YOLO11 代码极致简化进度汇报

> **基准版本**：`ultralytics-8.3.85`（原版目录保留不动，用于黄金基线对照）  
> **精简仓库**：`yolov11-mini`（独立 Git 仓库，按 `v0.0 → v0.6` 逐步推进，每次裁剪均经自动化数值回归验证）  
> **测试环境**：Windows 11 / Python 3.13.7 / PyTorch 2.6.0+cu124 / RTX 4060 Laptop (8GB)

---

## 一、任务目标与完成情况对照

| 需求项 | 具体要求 | 精简落地措施 | 验收状态 |
| :---: | :--- | :--- | :---: |
| **(1)** | 保留基本 `detection`、`obb` 任务；其他任务删除 | 删除 `classify/pose/segment/world/sam/fastsam/rtdetr/nas/trackers/solutions/hub` 及非 YOLO11 算子，仅保留 `DetectionModel`、`OBBModel` 与 15 个 YOLO11 核心算子 | **PASS** |
| **(2)** | 保留 `train`、`predict` | `Model` 仅暴露 `train()` 与 `predict()`；移除 `validator`、`exporter`、`tuner`、`benchmarks` 及 9 个第三方日志回调；训练按 `-train_loss` 自动保存 `best.pt` / `last.pt` | **PASS** |
| **(3)** | 输入仅兼容单张图片与图片文件夹 | 原位精简 `loaders.py` 与 `build.py`，仅支持单图与图片文件夹，传入摄像头/视频/列表等直接抛出 `TypeError` | **PASS** |
| **(4)** | 保留 PyTorch 推理引擎 | 原位精简 `autobackend.py`，移除 ONNX/TRT/OpenVINO/TFLite/CoreML/Triton 等 15 种后端，仅支持 `*.pt` / `nn.Module` | **PASS** |
| **工程规范** | 保留原版代码风格与格式 | 全程采用**原位删减 + AST 精准抽取**，保留原版类名、方法签名、目录结构与注释风格 | **PASS** |

---

## 二、Git 分阶段瘦身演进数据

| Git Tag | 阶段说明 | `.py` 文件数 | 代码总行数 | 累计缩减 | 冷启动 `import` | 回归对齐 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `v0.0-baseline` | 原版 `ultralytics-8.3.85` 基线 | 144 | 47,110 | — | 6.171 s | 黄金基线 |
| `v0.1-golden-baseline` | 搭建离线 4 链路回归脚本与黄金基准 JSON | 144 | 47,110 | — | 6.171 s | 4/4 PASS |
| `v0.2-coarse-prune` | 第一刀：整目录删无关任务/模型/回调/`validator` | 49 | 24,848 | -47.3% | 5.576 s | ALL PASS (`0.0000`) |
| `v0.3-infer-prune` | 推理链路原位瘦身（纯 PyTorch + 单图/文件夹） | 49 | 22,684 | -51.8% | 5.452 s | ALL PASS (`0.0000`) |
| `v0.4-core-prune` | 模型/算子/损失/指标/数据集仅留 YOLO11 Detect & OBB | 46 | 17,453 | -63.0% | 5.484 s | ALL PASS (`0.0000`) |
| **`v0.5-utils-prune`** | **AST 可达性扫描清理外围工具库不可达死代码** | **46** | **15,805** | **-66.5%** | **5.396 s** | **ALL PASS (`0.0000`)** |

> 注：同时移除了仓库外围 `docs/`、`docker/`、`examples/`、`tests/`、`.github/` 等非运行文件，仓库累计净删减超 **10.5 万行**。

---

## 三、精简后的核心架构图

```mermaid
flowchart LR
    subgraph Predict["推理主链路 (PyTorch Only · 单图 / 文件夹)"]
        P1["单张图片 / 图片文件夹"] --> P2["LoadImagesAndVideos<br/>(data/loaders.py)"]
        P2 --> P3["LetterBox 预处理<br/>(engine/predictor.py)"]
        P3 --> P4["AutoBackend (PyTorch *.pt)<br/>(nn/autobackend.py)"]
        P4 --> P5["DetectionModel / OBBModel<br/>(nn/tasks.py + modules)"]
        P5 --> P6["NMS / OBB-NMS<br/>(utils/ops.py)"]
        P6 --> P7["Results (Boxes / OBB)<br/>(engine/results.py)"]
    end

    subgraph Train["训练主链路 (Detect / OBB)"]
        T1["YOLO YAML + 数据集"] --> T2["YOLODataset + Augment<br/>(data/dataset.py, augment.py)"]
        T2 --> T3["DetectionTrainer / OBBTrainer<br/>(engine/trainer.py)"]
        T3 --> T4["v8DetectionLoss / v8OBBLoss<br/>(utils/loss.py + tal.py)"]
        T4 --> T5["Optimizer + EMA<br/>按 -train_loss 存 best.pt / last.pt"]
    end
```

---

## 四、如何验证精简后代码“完全正常且等价”？

为避免“凭肉眼觉得没删坏”，项目建立了 4 层自动化验证机制（脚本见 `tests_verify/run_regression.py`）：

1. **包路径严格隔离**：通过 `sys.path.insert(0, target_repo)` 强制加载待测目录的 `ultralytics` 并打印 `ultralytics.__file__`，杜绝误加载系统环境中的原版包。
2. **黄金基线（Golden Baseline）机制**：在原版 `ultralytics-8.3.85` 上使用官方预训练权重 `yolo11n.pt` / `yolo11n-obb.pt` 及标准 `COCO8` / `DOTA8` 数据集运行 4 条核心用例，将每张图的类别 `cls`、置信度 `conf`、框坐标 `xyxy`（Detect）与旋转框 `xywhr`（OBB）保存为 `golden_baseline.json`。
3. **四条核心链路全自动回归**：
   - **Test 1（Detect Predict）**：官方 `yolo11n.pt` + `COCO8 val` 单图及 4 图文件夹推理，逐框比对 `max_conf_diff` 与 `max_xyxy_diff`；
   - **Test 2（Detect Train）**：官方 `COCO8` 数据集训练 2 epochs，验证 `last.pt` 生成并**重新加载该权重完成一次推理闭环**；
   - **Test 3（OBB Train）**：官方 `DOTA8` 航拍数据集训练 2 epochs，验证 `box_loss / cls_loss / dfl_loss` 每步数值与原版一致并完成权重重载闭环；
   - **Test 4（OBB Predict）**：官方 `yolo11n-obb.pt` + `DOTA8 val` 单图及 4 张真实航拍图文件夹推理，逐框比对 `max_conf_diff` 与 `max_xywhr_diff`。
4. **边界拦截测试**：主动测试非法输入（摄像头 `0`、列表、`dummy.onnx`）并检查 `YOLO` 实例方法，验证不支持的功能已被彻底删除/拦截。

### 实测对齐结果（`v0.5` vs 原版 `v0.0`，官方权重 + 标准 COCO8 / DOTA8）

| 测试用例 | 原版输出 | 精简版输出 | 最大误差 | 结论 |
| :--- | :--- | :--- | :---: | :---: |
| Detect 单图 (`COCO8 val`) | 2 框 | 2 框 | `conf=0.000000`, `xyxy=0.0000` | **PASS** |
| Detect 文件夹 (`COCO8 val` 4 图) | `[2, 2, 8, 2]` 框 | `[2, 2, 8, 2]` 框 | `conf=0.000000`, `xyxy=0.0000` | **PASS** |
| OBB 单图 (`DOTA8 val`) | 4 旋转框 | 4 旋转框 | `conf=0.000000`, `xywhr=0.0000` | **PASS** |
| OBB 文件夹 (`DOTA8 val` 4 图) | `[4, 1, 3, 1]` 旋转框 | `[4, 1, 3, 1]` 旋转框 | `conf=0.000000`, `xywhr=0.0000` | **PASS** |
| Detect / OBB 训练闭环 (`COCO8` / `DOTA8`) | 2 epochs + 剥离优化器 | 2 epochs + 剥离优化器（loss 逐 step 一致） | `0.0000` | **PASS** |

---

## 五、原版 vs 精简版多图可视化对比（各 4 组真实场景）

### 1. Detect 推理对比（官方 `yolo11n.pt` · `COCO8 val` 4 图文件夹）
![Detect 4图对比](./assets/compare_detect_coco8_4imgs.jpg)

### 2. OBB 旋转目标推理对比（官方 `yolo11n-obb.pt` · `DOTA8` 4 张航拍图：港口船只 / 网球场泳池车辆 / 机场飞机）
![OBB 4图对比](./assets/compare_obb_dota8_4imgs.jpg)

---

## 六、关键架构理解与踩坑总结

1. **官方 `.pt` 权重反序列化耦合**：Ultralytics 的 `.pt` 权重通过 `torch.save` 直接序列化模型对象，依赖 `ultralytics.nn.tasks` 与 `ultralytics.nn.modules` 的模块路径与类名。通过保留原包路径与 15 个 YOLO11 实际算子（`Conv/DWConv/Concat/DFL/SPPF/C2f/C3/Bottleneck/C3k2/C3k/Attention/PSABlock/C2PSA/Detect/OBB`），实现了对官方预训练权重的零修改无缝加载。
2. **Detect 与 OBB 的核心差异点**：
   - **网络头**：`OBB` 继承自 `Detect`，额外增加角度预测分支 `cv4` 与旋转框解码 `dist2rbox`；
   - **损失函数**：`v8OBBLoss` 使用 `RotatedTaskAlignedAssigner` 与基于高斯协方差矩阵的 `ProbIoU` 旋转框损失；
   - **后处理与结果**：`ops.non_max_suppression(..., rotated=True)` 调用 `batch_probiou` 完成旋转 NMS，输出 `OBB` (`xywhr` / `xyxyxyxy`)。
3. **移除 `validator` 后的训练闭环处理**：原版 `BaseTrainer` 强依赖 `validator` 计算 `fitness` 保存 `best.pt` 并在训练末尾调用 `validator` 评估。精简后在 `BaseTrainer.validate()` 中以 `-train_loss` 作为 `fitness`，并在 `final_eval()` 中保留 `strip_optimizer` 剥离优化器状态，既去除了全部验证代码，又保证了训练与权重导出的完整闭环。
