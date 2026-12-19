"""
YOLO11-Mini 任务目标终极总验收脚本。

逐条验证 4 项核心需求 + 工程规范 + 回归等价性：
  (1) 仅保留 detection 与 obb 任务，其余任务/模型目录已彻底删除；
  (2) 仅保留 train 与 predict，无 val/export/track/benchmark/tune；
  (3) 输入仅兼容单张图片路径与图片文件夹路径，拒绝视频/摄像头/列表/URL/不存在路径；
  (4) 仅保留 PyTorch (*.pt / nn.Module) 推理引擎，拒绝 onnx/engine/tflite 等其他格式；
  (5) 保留原版 Ultralytics 代码结构与官方 .pt 权重无缝兼容；
  (6) 官方 COCO8 / DOTA8 四链路回归对账误差为 0.0000。
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(r"D:\PythonProject\ChuangXinBan\yolov11-mini")
os.environ["YOLO_CONFIG_DIR"] = str(ROOT / "tests_verify" / "config")
os.environ["ULTRALYTICS_AUTOINSTALL"] = "false"
sys.path.insert(0, str(ROOT))


def run_audit():
    import ultralytics
    from ultralytics import YOLO
    from ultralytics.cfg import MODES, TASKS
    from ultralytics.data.build import check_source
    from ultralytics.nn.autobackend import AutoBackend

    print("=" * 64)
    print("  YOLO11-Mini 任务目标终极总验收")
    print("=" * 64)
    print(f"[INFO] 加载包路径: {ultralytics.__file__}")
    assert str(ROOT) in str(ultralytics.__file__), "未加载精简版仓库！"

    results = []

    def record(item_id, name, passed, detail):
        status = "PASS" if passed else "FAIL"
        results.append((item_id, name, status, detail))
        print(f"  [{status}] {item_id} {name}: {detail}")

    # ------------------------------------------------------------------
    # 验收 (1)：仅保留 detection 与 obb 任务，其他任务与模型彻底删除
    # ------------------------------------------------------------------
    deleted_paths = [
        "ultralytics/hub",
        "ultralytics/solutions",
        "ultralytics/trackers",
        "ultralytics/models/fastsam",
        "ultralytics/models/nas",
        "ultralytics/models/rtdetr",
        "ultralytics/models/sam",
        "ultralytics/models/yolo/classify",
        "ultralytics/models/yolo/pose",
        "ultralytics/models/yolo/segment",
        "ultralytics/models/yolo/world",
        "ultralytics/engine/validator.py",
        "ultralytics/engine/exporter.py",
        "ultralytics/engine/tuner.py",
        "ultralytics/nn/modules/transformer.py",
    ]
    still_exists = [p for p in deleted_paths if (ROOT / p).exists()]
    record("(1a)", "无关目录与模型删除检查", len(still_exists) == 0, f"15 项关键无关目录/文件全部清除" if not still_exists else f"残留: {still_exists}")

    det_weight = Path(r"D:\PythonProject\ChuangXinBan\review_learn\data\weights\yolo11n.pt")
    obb_weight = ROOT / "tests_verify" / "official" / "yolo11n-obb.pt"
    m_det = YOLO(str(det_weight))
    m_obb = YOLO(str(obb_weight))
    ok_tasks = set(m_det.task_map.keys()) == {"detect", "obb"} and TASKS == frozenset({"detect", "obb"})
    record("(1b)", "任务注册与配置收紧", ok_tasks, f"task_map={sorted(m_det.task_map.keys())}, cfg.TASKS={sorted(TASKS)}")

    # ------------------------------------------------------------------
    # 验收 (2)：仅保留 train 与 predict
    # ------------------------------------------------------------------
    forbidden_methods = ("val", "export", "track", "benchmark", "tune")
    found_forbidden = [fn for fn in forbidden_methods if hasattr(m_det, fn)]
    ok_modes = (
        hasattr(m_det, "train")
        and hasattr(m_det, "predict")
        and len(found_forbidden) == 0
        and MODES == frozenset({"train", "predict"})
    )
    record("(2) ", "模式与接口约束 (仅 train/predict)", ok_modes, f"MODES={sorted(MODES)}, 无 val/export/track/benchmark/tune")

    # ------------------------------------------------------------------
    # 验收 (3)：输入仅兼容单张图片与图片文件夹
    # ------------------------------------------------------------------
    coco8_val = ROOT / "tests_verify" / "official" / "coco8" / "images" / "val"
    single_img = sorted(coco8_val.glob("*.jpg"))[0]
    # 合法输入
    check_source(str(single_img))
    check_source(single_img)
    check_source(str(coco8_val))
    check_source(coco8_val)

    # 非法输入拦截：整数(摄像头)、列表、URL、视频文件(.mp4)、文本文件(.txt)、不存在路径
    rejected_all = True
    reject_cases = []
    with tempfile.TemporaryDirectory() as td:
        fake_mp4 = Path(td) / "demo.mp4"
        fake_mp4.write_bytes(b"fake")
        fake_txt = Path(td) / "list.txt"
        fake_txt.write_text("a.jpg", encoding="utf-8")

        bad_inputs = [
            ("webcam(0)", 0, TypeError),
            ("list", [str(single_img)], TypeError),
            ("video(.mp4)", str(fake_mp4), TypeError),
            ("txt(.txt)", str(fake_txt), TypeError),
            ("url", "https://example.com/a.jpg", FileNotFoundError),
            ("nonexistent", str(Path(td) / "no_such_file.jpg"), FileNotFoundError),
        ]
        for label, val, expected_exc in bad_inputs:
            try:
                check_source(val)
                rejected_all = False
                reject_cases.append(f"{label}:NOT_REJECTED")
            except expected_exc:
                reject_cases.append(f"{label}:OK")
    record("(3) ", "输入源严格边界拦截", rejected_all, ", ".join(reject_cases))

    # ------------------------------------------------------------------
    # 验收 (4)：仅保留 PyTorch 推理引擎
    # ------------------------------------------------------------------
    bad_backends = ["model.onnx", "model.engine", "model.tflite", "model.torchscript", "model.mlpackage"]
    pt_only_ok = True
    for bw in bad_backends:
        try:
            AutoBackend(weights=bw)
            pt_only_ok = False
        except TypeError:
            pass
    # 验证 in-memory nn.Module 与 *.pt 均正常支持
    ab_mem = AutoBackend(weights=m_det.model, verbose=False)
    ab_pt = AutoBackend(weights=str(det_weight), verbose=False)
    pt_only_ok = pt_only_ok and ab_mem.pt and ab_pt.pt
    record("(4) ", "纯 PyTorch 推理引擎校验", pt_only_ok, f"支持 *.pt 与 nn.Module；成功拒绝 {len(bad_backends)} 种非 PT 格式")

    # ------------------------------------------------------------------
    # 验收 (5)：官方权重推理 + 训练闭环全回归（调用 run_regression.py）
    # ------------------------------------------------------------------
    print("\n[INFO] 启动官方 COCO8 / DOTA8 四链路全自动数值回归对账...")
    reg_cmd = [
        sys.executable,
        str(ROOT / "tests_verify" / "run_regression.py"),
        "--target",
        str(ROOT),
        "--mode",
        "verify",
        "--device",
        "0",
    ]
    proc = subprocess.run(reg_cmd, capture_output=True, text=True)
    reg_ok = proc.returncode == 0 and "ALL PASS" in proc.stdout
    # 抽取关键对账行
    summary_lines = [ln.strip() for ln in proc.stdout.splitlines() if any(k in ln for k in ("文件数:", "总行数:", "Import 耗时:", "Detect 单图", "Detect 文件夹", "OBB 单图", "OBB 文件夹", "[RESULT]"))]
    for sl in summary_lines:
        print("  ", sl)
    record("(5) ", "官方 COCO8/DOTA8 全链路回归对齐", reg_ok, "4 链路推理误差 0.0000 + Detect/OBB 训练闭环通过" if reg_ok else proc.stderr[-300:])

    print("\n" + "=" * 64)
    all_passed = all(r[2] == "PASS" for r in results)
    print(f"  总验收结论: {'ALL CHECKS PASSED (6/6)' if all_passed else 'FAILED'}")
    print("=" * 64)
    if not all_passed:
        sys.exit(1)


if __name__ == "__main__":
    run_audit()
