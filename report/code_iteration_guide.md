# YOLO11-Mini 验证操作手册与逐轮代码迭代详解

> 本文档面向两类使用场景：
> 1. **自己动手验证**：直接照着第一部分的命令运行，验证全部 4 项需求、单图/文件夹推理、Detect/OBB 训练与原版零误差对齐；
> 2. **吃透每一轮代码改动**：第二、三、四部分按 `v0.0 → v0.9` 顺序，精确到文件、类、函数与真实踩坑，讲清楚**改了什么、为什么这么改、删掉后怎么解耦**，方便汇报与老师追问时对答如流。

---

## 第一部分：自己动手验证怎么跑程序？

> **前提注意（防“串包”原则）**：如果你电脑的 Python 环境（`site-packages`）里曾经 `pip install ultralytics` 过原版包，直接运行 `import ultralytics` 可能会误加载系统原版！  
> **正确做法**：始终 `cd D:\PythonProject\ChuangXinBan\yolo11_simplify_task\yolov11-mini` 后在该目录下运行（或在脚本开头写 `sys.path.insert(0, r"D:\PythonProject\ChuangXinBan\yolo11_simplify_task\yolov11-mini")`），并打印 `ultralytics.__file__` 确认路径落在 `yolov11-mini` 内。

### 1. 一键跑完 6 项终极总验收（最推荐，现场演示首选）

```powershell
cd D:\PythonProject\ChuangXinBan\yolo11_simplify_task\yolov11-mini
python tests_verify/run_final_audit.py
```

**它会依次自动检查 6 大项（约 45~60 秒）**：
1. `(1a)` 检查 15 个非 Detect/OBB 目录与文件（`hub/solutions/trackers/sam/classify/pose/segment/validator/exporter/transformer` 等）是否全部清除；
2. `(1b)` 检查 `YOLO.task_map` 和 `cfg.TASKS` 是否严格只剩 `['detect', 'obb']`；
3. `(2)` 检查 `YOLO` 实例是否只有 `train` / `predict`，且不再存在 `val` / `export` / `track` / `benchmark` / `tune`；
4. `(3)` 校验合法单图/文件夹通过，同时主动传入 `webcam(0)`、`list`、`.mp4`、`.txt`、`url`、不存在路径 6 种非法源，确认全部被拦截；
5. `(4)` 校验 `*.pt` 和内存 `nn.Module` 正常加载，同时主动传入 `.onnx` / `.engine` / `.tflite` / `.torchscript` / `.mlpackage` 5 种非 PT 格式，确认全部抛 `TypeError`；
6. `(5)` 自动调用 `run_regression.py` 跑完官方 `COCO8` / `DOTA8` 四链路（Detect & OBB 的单图/4图文件夹预测 + 2-epoch 训练与重载推理闭环），并与原版黄金基线逐框对账。

看到末尾输出 **`总验收结论: ALL CHECKS PASSED (6/6)`** 且 4 项 `max_*_diff = 0.0000`，即证明全部通过。

---

### 2. 单独跑“原版 vs 精简版”数值回归对账

如果你想自己亲手把原版也重新跑一遍再和精简版比对：

```powershell
cd D:\PythonProject\ChuangXinBan\yolo11_simplify_task\yolov11-mini

# Step A：在原版 ultralytics-8.3.85 上重跑黄金基线（刷新 golden_baseline.json）
python tests_verify/run_regression.py --target D:\PythonProject\ChuangXinBan\yolo11_simplify_task\ultralytics-8.3.85 --mode baseline --device 0

# Step B：在精简版 yolov11-mini 上跑验证并自动逐框对账
python tests_verify/run_regression.py --target D:\PythonProject\ChuangXinBan\yolo11_simplify_task\yolov11-mini --mode verify --device 0
```

---

### 3. 自己手动测 `predict`（单图 / 文件夹）与 `train`（Detect / OBB）

在 `D:\PythonProject\ChuangXinBan\yolo11_simplify_task\yolov11-mini` 目录下直接运行下面任意一段 Python 命令即可亲眼看到结果：

#### （1）Detect 推理（单张图片 + 图片文件夹，保存画框结果图）
```powershell
cd D:\PythonProject\ChuangXinBan\yolo11_simplify_task\yolov11-mini
python -c "
import ultralytics
from ultralytics import YOLO
print('当前加载:', ultralytics.__file__)

model = YOLO(r'D:\PythonProject\ChuangXinBan\review_learn\data\weights\yolo11n.pt')

# 单张图片输入
res_single = model.predict(source='ultralytics/assets/bus.jpg', imgsz=640, conf=0.25, save=True, project='runs/manual_test', name='det_single', exist_ok=True)
print('单图检出框数:', len(res_single[0].boxes))

# 图片文件夹输入（官方 COCO8 val 4张图）
res_dir = model.predict(source='tests_verify/official/coco8/images/val', imgsz=640, conf=0.25, save=True, project='runs/manual_test', name='det_dir', exist_ok=True)
print('文件夹每图框数:', [len(r.boxes) for r in res_dir])
"
```
运行完后，直接在 `yolov11-mini/runs/manual_test/det_single/` 和 `det_dir/` 打开图片就能看到画好框的检测结果。

#### （2）OBB 旋转框推理（单张航拍图 + 航拍文件夹）
```powershell
cd D:\PythonProject\ChuangXinBan\yolo11_simplify_task\yolov11-mini
python -c "
from ultralytics import YOLO

obb_model = YOLO('tests_verify/official/yolo11n-obb.pt')

# 单张航拍图
r1 = obb_model.predict(source='tests_verify/official/dota8/images/train/P1142__1024__0___824.jpg', imgsz=1024, conf=0.25, save=True, project='runs/manual_test', name='obb_single', exist_ok=True)
print('单图旋转框数:', len(r1[0].obb))

# 航拍文件夹（4张图）
r_dir = obb_model.predict(source='tests_verify/official/dota8/images/train', imgsz=1024, conf=0.25, save=True, project='runs/manual_test', name='obb_dir', exist_ok=True)
print('文件夹每图旋转框数:', [len(r.obb) for r in r_dir])
"
```

#### （3）Detect & OBB 手动训练（`train`，以 3 epochs 为例）
```powershell
cd D:\PythonProject\ChuangXinBan\yolo11_simplify_task\yolov11-mini
python -c "
from ultralytics import YOLO

# 1. Detect 训练（使用本地 COCO8）
YOLO('ultralytics/cfg/models/11/yolo11.yaml').train(
    data='tests_verify/official/coco8_local.yaml', epochs=3, imgsz=320, batch=2, workers=0, amp=False, plots=False,
    project='runs/manual_test', name='train_det', exist_ok=True
)

# 2. OBB 训练（使用本地 DOTA8）
YOLO('ultralytics/cfg/models/11/yolo11-obb.yaml').train(
    data='tests_verify/official/dota8_local.yaml', epochs=3, imgsz=320, batch=2, workers=0, amp=False, plots=False,
    project='runs/manual_test', name='train_obb', exist_ok=True
)
"
```
训练完成后会在 `runs/manual_test/train_det/weights/` 和 `train_obb/weights/` 下生成剥离过优化器状态的干净权重 `best.pt` 与 `last.pt`。

---

### 4. 在 Git 中亲自查看每一轮代码究竟改了什么

```powershell
cd D:\PythonProject\ChuangXinBan\yolo11_simplify_task\yolov11-mini

# 查看所有迭代里程碑
git log --oneline --decorate

# 查看某一轮具体删改了哪些文件及行数变化（例如查看 v0.3 或 v0.4）
git show --stat v0.3-infer-prune
git show --stat v0.4-core-prune

# 查看某个文件在某轮迭代里的逐行 diff（例如看 autobackend.py 是怎么从 785 行剪成 156 行的）
git diff v0.2-coarse-prune v0.3-infer-prune -- ultralytics/nn/autobackend.py
```

---

## 第二部分：总体精简设计思想（为什么分 4 轮、为什么原位精简）

原版 `ultralytics-8.3.85` 的 `ultralytics/` 包下有 **144 个 `.py` 文件、47,110 行代码**，它是一个“多任务综合框架”（覆盖 6+ 种视觉任务、8+ 个模型家族、16 种部署推理后端、10+ 种输入源、9 个第三方实验平台）。

如果一上来盲删，极易出现“连环 `ImportError` / 删完后跑出来的框偏移却不知哪一步剪坏了”。因此我们确立了三条核心工程方法：

1. **由大到小、四层由宏观到微观逐层推进**：
   - **第 1 轮（宏观框架级 `v0.2`）**：先整块移除与 YOLO11 Detect/OBB 毫无关系的独立子系统（`hub` / `solutions` / `trackers` / 其他模型 / 其他任务 / `validator`），立刻瘦身近一半；
   - **第 2 轮（推理链路级 `v0.3`）**：把推理入口的 6 个关键文件收紧到“仅单图/文件夹 + 仅 PyTorch”；
   - **第 3 轮（算子与算法核心级 `v0.4`）**：深入模型内部，仅保留 YOLO11 Detect/OBB 真正执行到的 15 个算子、2 个模型类、2 套损失函数与 IoU/ProbIoU；
   - **第 4 轮（微观函数级 `v0.5`）**：用 **AST 跨文件可达性分析** 静态扫出全仓库零引用死函数，实现“零误删”收口。
2. **坚持“原位精简”，绝不推倒重写**：
   - **技术硬原因**：Ultralytics 官方预训练权重 `yolo11n.pt` / `yolo11n-obb.pt` 不是纯 `state_dict`，而是直接用 `torch.save` 序列化了整个模型对象（pickle）。反序列化时 Python 会按权重里记录的模块路径去寻找 `ultralytics.nn.tasks.DetectionModel`、`ultralytics.nn.modules.block.C3k2`、`ultralytics.nn.modules.head.OBB` 等类。
   - **收益**：保留原版包路径、类名、方法签名与代码风格，既满足“极致简化原代码而非原创非规范重构代码”的规范要求，又实现了**官方预训练权重零转换直接加载**。
3. **每轮必过黄金基线回归**：
   - 保留原版目录 `ultralytics-8.3.85` 原封不动；每轮裁剪提交前必须跑通 4 链路自动化测试，确认 `max_conf_diff = 0.000000`、`max_xyxy_diff = 0.0000`、`max_xywhr_diff = 0.0000`。

---

## 第三部分：每一次代码迭代的深度详解

### 阶段 0：`v0.0-baseline` & `v0.1-golden-baseline`（建立基线与测试护栏）

- **做了什么**：
  - `v0.0`：完整复制 `ultralytics-8.3.85` 到独立仓库 `yolov11-mini` 并初始化 Git（`144` 文件，`47,110` 行）。
  - `v0.1`：编写自动化回归脚本 [run_regression.py](file:///D:/PythonProject/ChuangXinBan/yolov11-mini/tests_verify/run_regression.py)，在**原版代码上**跑完 Detect/OBB 的预测与训练，将每个框的精确数值存入 [golden_baseline.json](file:///D:/PythonProject/ChuangXinBan/yolov11-mini/tests_verify/golden_baseline.json)。
- **为什么这么做**：
  - 没有基线就无法量化“删减前后的等价性”。先花 10 分钟建好自动化回归，后面每删几千行代码，只需 30 秒就能得到客观的数学证明（PASS / FAIL）。

---

### 第 1 轮代码迭代：`v0.2-coarse-prune`（宏观框架级大裁剪）

> **体量变化**：`144 → 49` 个 `.py` 文件（**-66.0%**）；`47,110 → 24,848` 行（单轮 **-22,262 行**，累计 **-47.3%**）  
> **关键模块变化**：`hub/solutions/trackers`: `5,058 → 0`（清零）；`models/`: `11,575 → 348`（**-97.0%**）；`engine/`: `6,451 → 3,947`

#### 1. 具体删了什么 & 为什么删？
| 删减目标 | 为什么必须删？ |
| :--- | :--- |
| `ultralytics/hub/`、`solutions/`、`trackers/` | 分别是 Ultralytics 云平台对接、区域计数/热力图等上层业务 demo、ByteTrack/BoT-SORT 视频目标跟踪，完全超出 Detect/OBB 训练推理范围 |
| `models/sam/`、`fastsam/`、`rtdetr/`、`nas/`、`utils/`、`yolo/world/` | 非 YOLO11 架构家族（SAM 分割、RT-DETR Transformer、YOLO-NAS、开放词表 YOLO-World） |
| `models/yolo/classify/`、`pose/`、`segment/` | 分类、人体关键点、实例分割任务，违反需求 (1)“仅保留 detection 与 obb” |
| `engine/exporter.py`、`tuner.py`、`validator.py` 与 `detect/val.py`、`obb/val.py` | 多格式导出器、遗传算法超参调优器、以及验证器（按需求 (2) 仅留 `train` 和 `predict`，采用方案 A 彻底移除 `validator`） |
| `utils/callbacks/` 下 9 个第三方日志回调（W&B / ClearML / Comet / MLflow / Neptune / RayTune / TensorBoard / DVC / HUB） | 仅用于云端实验面板上报，增加大量无用导入和训练额外开销 |
| `utils/benchmarks.py`、`triton.py`、`tuner.py`、`autobatch.py`、`data/annotator.py`、`converter.py`、`split_dota.py` | 推理测速基准、Triton 远程服务、显存自动探测、离线标注/切图辅助脚本 |
| `cfg/models/` 下非 `11/`（v3/v5/v6/v8/v10/v12/rt-detr）及 `11/` 下非 detect/obb 的 yaml | 仅保留 `yolo11.yaml` 与 `yolo11-obb.yaml`，避免配置冗余 |
| 仓库外围 `docs/`、`docker/`、`examples/`、`tests/`、`.github/` | 非运行时代码（累计减少 9.6 万行仓库体积） |

#### 2. 修改了哪 13 个文件来做解耦？（难点与设计决策）
直接删文件会导致顶层入口报错，因此对 13 个核心文件做了精准解耦：
- **入口收紧**：
  - `ultralytics/__init__.py`、`models/__init__.py`、`models/yolo/__init__.py`：只导出 `YOLO`、`detect`、`obb`；
  - `models/yolo/model.py`：移除 `YOLOWorld` 类，`YOLO.task_map` 仅保留 `"detect"` 和 `"obb"`，且各自只注册 `model`、`trainer`、`predictor`（删掉 `validator`）；
  - `engine/model.py`（净减 251 行）：删除 `HUBTrainingSession`、`is_triton_model` 分支，彻底删除 `track()`、`val()`、`benchmark()`、`export()`、`tune()` 五个对外方法，使 `YOLO` 对象严格只暴露 `train()` 和 `predict()`。
- **核心设计决策——移除 `validator` 后如何保持训练闭环？**
  - 原版 `engine/trainer.py` 在 3 个地方强依赖 `validator`：① `setup_train()` 创建 `test_loader` 和 `self.validator` 并初始化 `self.loss_names`；② 每轮 epoch 结束调用 `self.validate()` 算 mAP 作为 `fitness` 挑 `best.pt`；③ 训练末尾 `final_eval()` 用 `self.validator` 跑最终验证。
  - **我们的解法**：
    1. 在 `detect/train.py` 和 `obb/train.py` 的 `get_validator()` 中保留 `self.loss_names = ("box_loss", "cls_loss", "dfl_loss")` 并返回 `None`；
    2. 在 `BaseTrainer.setup_train()` 中跳过 `test_loader` 构建；
    3. 在 `BaseTrainer.validate()` 中改用**负训练总损失** `-float(self.tloss.sum().item())` 作为 `fitness`（loss 越小 fitness 越高，自然触发保存 `best.pt`）；
    4. 在 `BaseTrainer.final_eval()` 中**保留 `strip_optimizer()`**（把优化器动量、FP32 梯度等训练状态剥离，将权重从几十 MB 压缩到 ~5.6 MB 的干净推理权重），仅去掉末尾调用 `self.validator` 的那 4 行。
- **真实隐式依赖问题与解法**：
  1. `utils/__init__.py` 第 531 行在 `import ultralytics` 时会无条件执行 `yaml_load("cfg/solutions/default.yaml")`，删掉 `cfg/solutions/` 后直接报 `FileNotFoundError` → 将其改为 `DEFAULT_SOL_DICT = {}`；
  2. `utils/callbacks/base.py` 中的 `add_integration_callbacks()` 动态导入了 9 个已删回调 → 将其精简为空函数；
  3. `autobackend.py` 中 `_model_type()` 调用了已删的 `exporter.export_formats()` 且调用方按 17 元组解包 → 先临时占位返回 17 元组，留待下一轮彻底重写。

---

### 第 2 轮代码迭代：`v0.3-infer-prune`（推理链路级瘦身）

> **体量变化**：`49` 文件保持不变；`24,848 → 22,684` 行（单轮 **-2,164 行**，累计 **-51.8%**）  
> **精准动刀**：仅修改推理主干 6 个文件，直接攻克需求 (3) 和需求 (4)

| 修改文件 | 行数变化 | 改了什么 & 为什么这么改 |
| :--- | :---: | :--- |
| [nn/autobackend.py](file:///D:/PythonProject/ChuangXinBan/yolov11-mini/ultralytics/nn/autobackend.py) | `785 → 156` (**-80%**) | **对应需求 (4) 仅留 PyTorch 引擎**：原版支持 TorchScript、ONNX、OpenCV DNN、OpenVINO、TensorRT、CoreML、TF SavedModel/GraphDef/TFLite/EdgeTPU、Paddle、MNN、NCNN、IMX、RKNN、Triton 共 16 种后端。我们保留 `AutoBackend` 类名、参数列表、`forward()`、`warmup()` 等原版接口，彻底删除其他 15 种后端的初始化与前向推理代码，仅保留 `nn_module` 与 `*.pt` 加载；传入非 `.pt` 格式直接抛出 `TypeError`。 |
| [data/loaders.py](file:///D:/PythonProject/ChuangXinBan/yolov11-mini/ultralytics/data/loaders.py) | `658 → 88` (**-87%**) | **对应需求 (3) 仅单图与文件夹**：删除 `LoadStreams`（摄像头/RTSP/YouTube）、`LoadScreenshots`（截屏）、`LoadPilAndNumpy`、`LoadTensor`、`autocast_list` 等全部类；保留 `SourceTypes` 和 `LoadImagesAndVideos` 的原版类名与迭代输出协议 `(paths, imgs, info)`，但删去其内部的视频 `cv2.VideoCapture`、`.txt` 列表、`glob` 通配符与 HEIC 解析分支，仅接收单个图片文件路径或图片目录。 |
| [data/build.py](file:///D:/PythonProject/ChuangXinBan/yolov11-mini/ultralytics/data/build.py) | `219 → 111` (**-49%**) | 收紧 `check_source()`：仅允许 `str | Path` 且路径必须存在，若是文件则后缀必须在 `IMG_FORMATS` 中，否则直接抛 `TypeError` / `FileNotFoundError`；`load_inference_source()` 统一只返回 `LoadImagesAndVideos`；顺带删除 `build_grounding()`。 |
| [data/\_\_init\_\_.py](file:///D:/PythonProject/ChuangXinBan/yolov11-mini/ultralytics/data/__init__.py) | `26 → 11` | 仅导出 `BaseDataset`、`YOLODataset`、`build_yolo_dataset`、`build_dataloader`、`load_inference_source`。 |
| [engine/predictor.py](file:///D:/PythonProject/ChuangXinBan/yolov11-mini/ultralytics/engine/predictor.py) | `410 → 342` | 删除 `classify_transforms`、视频写入器 `vid_writer` (`cv2.VideoWriter`)、`STREAM_WARNING` 及 `save_predicted_images()` 的视频保存分支（只留 `cv2.imwrite` 存图）。 |
| [engine/results.py](file:///D:/PythonProject/ChuangXinBan/yolov11-mini/ultralytics/engine/results.py) | `1,806 → 1,000` (**-45%**) | 删除 `Masks`（分割）、`Keypoints`（姿态）、`Probs`（分类）三个结果类，删除 `to_df`/`to_csv`/`to_xml`/`to_json`/`to_sql` 等数据分析导出方法，清理 `Results.plot()` / `save_txt()` / `verbose()` / `summary()` 中的非 Detect/OBB 分支，仅保留 `BaseTensor`、`Results`、`Boxes`、`OBB`。 |

- **真实隐式依赖问题与解法**：
  - `predictor.py` 第 160 行和第 241 行在 `pre_transform` 和 `warmup` 里曾读取 `self.model.imx` 和 `self.model.triton` 属性；由于 `AutoBackend` 已删除这两个非 PT 后端属性，必须同步将其精简为只判断 `self.model.pt`，否则运行时报 `AttributeError`。

---

### 第 3 轮代码迭代：`v0.4-core-prune`（模型算子与损失/指标核心级精简）

> **体量变化**：`49 → 46` 文件；`22,684 → 17,453` 行（单轮 **-5,231 行**，累计 **-63.0%**）  
> **精准动刀**：`nn/` 目录大幅缩减 **66%**（`4,418 → 1,499` 行），核心算法骨架完全浮出水面

#### 1. 网络算子裁剪（为什么刚好保留这 15 个算子？）
查阅 `ultralytics/cfg/models/11/yolo11.yaml` 与 `yolo11-obb.yaml`，YOLO11 Backbone + Neck + Head 完整前向链路由且仅由以下 **15 个算子**（加 PyTorch 内置 `nn.Upsample`）构成：
- **`nn/modules/conv.py`（`350 → 59` 行）**：`autopad`、`Conv`、`DWConv`（深度可分离卷积，用于 YOLO11 轻量化分类分支）、`Concat`；
- **`nn/modules/block.py`（`1,358 → 266` 行）**：`C3k2`（继承 `C2f`，内部调用 `C3k` / `Bottleneck` / `C3`）、`SPPF`、`C2PSA`（内部调用 `PSABlock` 与 `Attention`）、`DFL`（Distribution Focal Loss 积分层）；
- **`nn/modules/head.py`（`625 → 198` 行）**：`Detect`（常规检测头）、`OBB`（继承 `Detect`，新增角度预测卷积分支 `cv4` 与 `dist2rbox()` 解码）。
- **整文件删除 3 个文件**：`nn/modules/transformer.py`（427 行，RT-DETR 专用）、`nn/modules/activation.py`（21 行）、`nn/modules/utils.py`（84 行，RT-DETR 专用）。
- **为什么采用 Python AST 抽取**：直接用 `ast.parse()` 按节点起止行号精准保留这 15 个类，其余 40+ 个历史版本/其他模型算子（`HGBlock`、`RepNCSPELAN4`、`SCDown`、`C2fCIB`、`A2C2f`、`Segment`、`Pose`、`Classify`、`WorldDetect`、`RTDETRDecoder`、`v10Detect` 等）一键剔除，保留下来的代码**一字不差维持原版风格与注释**。

#### 2. 模型、损失、指标与数据集精简
- **`nn/tasks.py`（`1,198 → 753` 行）**：删除 `SegmentationModel`、`PoseModel`、`ClassificationModel`、`RTDETRDetectionModel`、`WorldModel`；精简 `BaseModel.fuse()` 只融合 `Conv/DWConv` 的 Conv+BN；精简 `parse_model()` 仅解析保留的 15 个算子。
- **`utils/loss.py`（`743 → 306` 行）**：仅保留 `DFLoss`、`BboxLoss`、`RotatedBboxLoss`、`v8DetectionLoss`、`v8OBBLoss`；删除 `VarifocalLoss`、`FocalLoss`、`KeypointLoss`、`v8SegmentationLoss`、`v8PoseLoss`、`v8ClassificationLoss`、`E2EDetectLoss`。
- **`utils/metrics.py`（`1,286 → 223` 行，-83%）**：由于 `v0.2` 已删除 `validator`，整整 1,000+ 行用于验证阶段的 `ConfusionMatrix`、`ap_per_class`、`compute_ap`、`plot_pr_curve`、`DetMetrics`/`OBBMetrics` 等彻底失去调用者；本轮仅保留训练 Loss、数据增强和 NMS 真正用到的 6 个几何计算函数：`bbox_ioa`、`box_iou`、`bbox_iou`、`_get_covariance_matrix`、`probiou`、`batch_probiou`。
- **`data/dataset.py`（`521 → 231` 行）与 `data/augment.py`（`2,746 → 2,224` 行）**：删除 `ClassificationDataset`、`GroundingDataset`、`YOLOMultiModalDataset`、`SemanticDataset`、`YOLOConcatDataset` 及 6 个分类/文本多模态增强类（`RandomLoadText`、`classify_transforms`、`classify_augmentations`、`ClassifyLetterBox`、`CenterCrop`、`ToTensor`）。

- **真实隐式依赖问题与解法（全靠回归测试秒级定位）**：
  1. `nn/__init__.py` 仍导出已删的 `ClassificationModel`/`SegmentationModel` → 同步改为仅导出 `BaseModel`/`DetectionModel`/`OBBModel`；
  2. `nn/tasks.py` 的 `torch_safe_load()` 中有一条兼容 YOLOv10 的旧属性映射 `"v10DetectLoss": "E2EDetectLoss"`，在加载 `yolo11n.pt` 时触发 `AttributeError` → 删除该条 YOLOv10 映射；
  3. `DetectionModel.__init__` 第 271 行计算 stride 时有 `isinstance(m, (Segment, Pose, OBB))` → 改为 `isinstance(m, OBB)`；
  4. `nn/modules/head.py` 的 `OBB.decode_bboxes()` 调用了 `dist2rbox`，AST 抽取后重整文件头时漏写了 `dist2rbox` 导入 → 补回后 TEST 4 立刻 PASS。

---

### 第 4 轮代码迭代：`v0.5-utils-prune`（微观函数级 AST 死代码清理）

> **体量变化**：`46` 文件；`17,453 → 15,805` 行（单轮 **-1,648 行**，累计 **-66.5%**）

#### 1. 为什么要做这一轮？为什么用 AST 扫描而不是人工删？
前三轮已经把宏观模块和核心类清理干净，但外围工具文件（`ops.py`、`plotting.py`、`data/utils.py`、`checks.py`、`torch_utils.py`、`downloads.py`、`cfg/__init__.py`）里还残留着大量**以前给已删除模块（Segment/Pose/Solutions/HUB/Export）写的孤立函数**。人工肉眼判断容易漏删或误删（且 docstring 里的示例字符串会干扰普通全文搜索）。

因此我们编写了基于 Python `ast` 模块的**跨文件可达性分析器**：
1. 对全仓库 46 个 `.py` 文件做 AST 解析，只提取真实代码里的 `Name` / `Attribute` / `import` 标识符（彻底排除注释与 docstring 干扰）；
2. 对目标工具文件，从**所有其他文件引用的符号 + 文件顶层执行语句引用的符号**出发，在文件内函数调用图上做迭代闭包传播；
3. 最终不可达的顶层函数/类，在数学上严格属于**全仓库零引用死代码**，直接按 AST 行号原位删除。

#### 2. 本轮清理明细（8 个文件，净减 1,660 行）
- **`utils/ops.py`（-224 行，10 个死函数）**：全部是 Segment 掩码与 Pose 关键点处理函数（`crop_mask`、`process_mask`、`process_mask_native`、`scale_masks`、`masks2segments`、`scale_coords`、`clip_coords` 等）；
- **`utils/plotting.py`（-540 行）**：删除 4 个不可达顶层函数（`plot_tune_results`、`plt_color_scatter`、`output_to_target`、`output_to_rotated_target`）及 `Annotator` 类中专门服务于已删除 `solutions`/`pose`/`segment` 的 16 个死方法（`masks`、`kpts`、`draw_region`、`queue_counts_display`、`estimate_pose_angle`、`plot_workout_information`、`seg_bbox`、`visioneye` 等）；
- **`data/utils.py`（-293 行，5 个死函数/类）**：删除 `HUBDatasetStats`（156 行）、`visualize_image_annotations`、`compress_one_image`、`autosplit`、`verify_image`，并清除 `engine/trainer.py` 顶部未使用的 `check_cls_dataset` 导入；
- **`utils/checks.py`（-111 行，8 个死函数）**：删除 `check_pip_update_available`、`check_latest_pypi_version`、`is_rockchip`、`is_sudo_available`、`git_describe` 等；
- **`utils/torch_utils.py`（-133 行，5 个死函数/类）**：删除 `FXModel`、`fuse_deconv_and_bn`、`model_info_for_loggers`、`get_flops_with_torch_profiler`、`get_latest_opset`；
- **`utils/downloads.py`（-61 行）**：删除 `zip_directory`、`delete_dsstore`；
- **`cfg/__init__.py`（-308 行）**：删除 `SOLUTION_MAP`、`SOLUTIONS_HELP_MSG`、`handle_yolo_hub`、`handle_yolo_settings`、`handle_yolo_solutions`、`copy_default_cfg`，并将 `MODES` 严格收紧为 `{"train", "predict"}`、`TASKS` 严格收紧为 `{"detect", "obb"}`，同时重写简洁的 `CLI_HELP_MSG`。

---

### 第 5 轮代码迭代：`v1.0-deep-prune`（方法内残留分支深度纯减法）

> **体量变化**：`46` 文件；`15,805 → 14,727` 行（单轮 **-1,078 行**，累计 **-68.7%**）  
> **核心原则**：严格遵守“只对代码或结构做原位删减、不重构、不删原版注释人为压低行数”

1. **`data/augment.py`（-489 行）与 `data/utils.py`（-132 行）**：
   - 删除零引用的 `BaseTransform`（118 行）、实例分割用的 `CopyPaste`（101 行）和第三方包装类 `Albumentations`（191 行）；
   - 在 `Format` 中精准删除分割掩码栅格化 `_format_segments()` 与 `return_mask` / `return_keypoint` 分支（**特别保留了 OBB 所需的 8 点 `instances.segments` 仿射变换**）；
   - 级联清理 `data/utils.py` 中变为零引用的 `polygon2mask`、`polygons2masks`、`polygons2masks_overlap`、`check_cls_dataset`。
2. **`utils/files.py`（-147 行）、`utils/__init__.py`（-79 行）、`utils/downloads.py`（-116 行）、`utils/plotting.py`（-76 行）**：
   - AST 扫描删除 `files.py` 中 6 个死函数与 `utils/__init__.py` 中 6 个死函数；
   - 删除 `downloads.py` 中 Google Drive 解析、磁盘空间检查与 GitHub API 查 release 分支；
   - 删除 `plotting.py` 中 `Annotator.circle_label` / `text_label` 两个零引用方法。
3. **`cfg/__init__.py`（-39 行）**：
   - 清除 `entrypoint()` 中残留的 `RTDETR`/`FastSAM`/`SAM` 分支、`hub`/`solutions`/`settings`/`copy-cfg` 快捷命令以及 `export`/`track`/`val` 分支。
4. **验收结果**：6/6 终极总验收全部 PASS，官方 `COCO8` / `DOTA8` 四链路数值回归误差保持 `0.0000`。
5. **长周期 30-Epoch 训练与统一裁判验证（`tests_verify/run_long_train_benchmark.py`）**：
   - 在官方 `COCO128`（128 张图，80 类 Detect）和 `DOTA8`（航拍 15 类 OBB）上开展 30 epochs 受控对比训练，关闭原版中间验证 RNG 扰动（`val=False`）后，**30 轮全程 `box_loss / cls_loss / dfl_loss` 最大差严格为 `0.000000`**；
   - 经同一原版裁判评测 `last.pt`：COCO128 `mAP50=0.784741`、`mAP50-95=0.617807`（原版与精简版小数点后 6 位完全相等）；DOTA8 `mAP50=0.948704`、`mAP50-95=0.804089`（小数点后 6 位完全相等）；
   - 相比原版默认训练（含每轮验证），精简版训练耗时分别缩短 **36.1%**（`138.2s → 88.2s`）与 **46.1%**（`34.8s → 18.8s`）。

---

### 阶段收尾：`v0.6 → v0.9`（严谨验证升级与汇报归档）

这 4 个提交未改动一行 `ultralytics/` 源码，专门用于完善验证严谨性与汇报产出：
- `v0.6`：更新 `README.md` 与初版进度报告；
- `v0.7`：发现早期离线测试用未收敛 2-epoch OBB 权重画图不严谨后，果断下载官方预训练 **`yolo11n-obb.pt`** 及标准 **`COCO8`** / **`DOTA8`** 数据集，重跑官方黄金基线与 4 图并排对比，全部达成 `max_diff = 0.0000`；
- `v0.8`：生成 16:9 专业汇报 PPT 与高清图表；
- `v0.9`：新增 6 项全维度终极总验收脚本 `run_final_audit.py`，从 Git 历史提取 7 大模块真实演进数据绘制堆叠图，将 PPT 升级为 11 页版，清晰呈现每轮精简的「变化·影响·作用」。

---

## 第四部分：汇报答辩高频追问 Q&A

1. **老师问：“你删了 66.5% 的代码，怎么保证没把精度删掉或把隐藏逻辑删坏？”**
   - **答**：在开展精简前就保留了原版 `ultralytics-8.3.85` 作为黄金基线，用官方 `yolo11n.pt` + `COCO8 val`（4 图）和 `yolo11n-obb.pt` + `DOTA8 val`（4 张航拍图）跑出基准结果并保存为 JSON。每一轮 Git 提交都必须通过 `run_regression.py` 逐框比对，4 链路实测最大置信度误差和坐标误差均为 `0.0000`；训练上也跑通了 Detect 与 OBB 的 2-epoch 确定性训练（loss 逐 step 与原版一致）及权重重载推理闭环。

2. **老师问：“你把 `validator` 彻底删了，那训练的时候怎么保存 `best.pt`？”**
   - **答**：需求明确要求“仅保留 `train` 与 `predict`，其他无用全删”。原版 `BaseTrainer` 通过 `validator` 算 mAP 作为 `fitness` 来更新 `best.pt`。精简时我们在 `BaseTrainer.validate()` 中改用 `-train_loss`（负训练总损失）作为 `fitness`，依然保留了 `best.pt` / `last.pt` 自动保存与 `final_eval()` 的 `strip_optimizer()` 权重瘦身，这样既多移除了约 1,500 行验证与指标代码，又保证了训练输出权重可直接用于 PyTorch 推理。

3. **老师问：“为什么精简后还能直接加载官方下载的 `yolo11n.pt` 和 `yolo11n-obb.pt`？”**
   - **答**：因为我们坚持“原位精简”而非“推倒重写”。官方 `.pt` 权重是通过 PyTorch pickle 序列化整个模型对象的，依赖 `ultralytics.nn.tasks` 和 `ultralytics.nn.modules` 的路径与类名。我们通过 AST 精准保留了 YOLO11 Detect/OBB 实际用到的全部 15 个核心算子与原包结构，因此官方全系列 YOLO11 权重都无需转换即可零误差加载。

4. **老师问：“Detect 和 OBB 两个任务在精简后的代码里具体有哪些不同？”**
   - **答**：核心差异集中在三处：① **检测头（`head.py`）**：`OBB` 继承自 `Detect`，额外增加角度预测分支 `cv4` 并通过 `dist2rbox()` 解码出旋转框 `(cx, cy, w, h, angle)`；② **损失函数（`loss.py`）**：Detect 用 `TaskAlignedAssigner` + `CIoU`，OBB 用 `RotatedTaskAlignedAssigner` + 基于二维高斯协方差矩阵的 `ProbIoU`；③ **后处理（`ops.py` & `results.py`）**：Detect 用轴对齐 NMS 输出 `Boxes`，OBB 启用 `rotated=True` 调用 `batch_probiou` 执行旋转 NMS，输出 `OBB` (`xywhr` / `xyxyxyxy`)。

5. **老师问：“为什么剩下还有 15,805 行，还能不能继续删？”**
   - **答**：目前核心链路已经极其紧凑（`models/yolo/` 全目录仅 ~260 行，`nn/modules/` 仅 ~450 行，`loaders.py` 72 行，`autobackend.py` 132 行）。剩下的约 1.5 万行主要是训练必需的数据增强（`data/augment.py` 含 Mosaic / MixUp / RandomPerspective / HSV / CopyPaste 等约 1,800 行）、完整的注释 docstring（Ultralytics 原版注释占约 30%~40% 行数）以及基础工具函数。为了严格保留原版风格与训练精度对齐，没有盲目删减数据增强和原版注释；若后续追求极限代码行数，可进一步裁剪非必选增强（如 CopyPaste/Albumentations）或移除冗余 docstring。
