"""
YOLO11 极简重构自动化回归与基线对比脚本。

支持两种模式：
1. baseline：在原版 ultralytics-8.3.85 上运行 4 条核心用例，保存黄金基线 JSON 与 OBB 参考权重。
2. verify：在精简版 yolov11-mini 上运行相同用例，自动对比代码量缩减与推理数值误差。
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

# 关闭在线检查与自动安装，确保完全离线可复现
os.environ["ULTRALYTICS_AUTOINSTALL"] = "false"
os.environ["YOLO_AUTOINSTALL"] = "false"
os.environ["GIT_PYTHON_REFRESH"] = "quiet"

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / "data"
WEIGHTS_DIR = SCRIPT_DIR / "weights"
OUTPUTS_DIR = SCRIPT_DIR / "outputs"
CONFIG_DIR = SCRIPT_DIR / "config"
CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ["YOLO_CONFIG_DIR"] = str(CONFIG_DIR)
BASELINE_JSON = SCRIPT_DIR / "golden_baseline.json"
LATEST_JSON = SCRIPT_DIR / "latest_verify.json"

LOCAL_DET_WEIGHT = Path("D:/PythonProject/ChuangXinBan/review_learn/data/weights/yolo11n.pt")


def prepare_offline_datasets(assets_dir: Path) -> dict:
    """基于自带 assets 图片构造离线极简 Detect 与 OBB 数据集及推理文件夹。"""
    bus_img = assets_dir / "bus.jpg"
    zidane_img = assets_dir / "zidane.jpg"
    if not bus_img.exists() or not zidane_img.exists():
        raise FileNotFoundError(f"未找到示例图片: {assets_dir}")

    # 1. 推理测试目录（2 张图）
    predict_dir = DATA_DIR / "predict_dir"
    predict_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(bus_img, predict_dir / "bus.jpg")
    shutil.copy2(zidane_img, predict_dir / "zidane.jpg")

    # 2. 极简 Detect 数据集（4 train + 2 val）
    det_root = DATA_DIR / "mini_det"
    for split in ("train", "val"):
        (det_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (det_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    det_samples = {
        "train": [
            ("bus_0.jpg", bus_img, "0 0.50 0.50 0.40 0.50\n1 0.25 0.60 0.18 0.35\n"),
            ("zidane_0.jpg", zidane_img, "0 0.45 0.55 0.35 0.60\n"),
            ("bus_1.jpg", bus_img, "0 0.50 0.50 0.40 0.50\n1 0.75 0.60 0.18 0.35\n"),
            ("zidane_1.jpg", zidane_img, "0 0.60 0.50 0.30 0.55\n"),
        ],
        "val": [
            ("bus_val.jpg", bus_img, "0 0.50 0.50 0.40 0.50\n"),
            ("zidane_val.jpg", zidane_img, "0 0.45 0.55 0.35 0.60\n"),
        ],
    }
    for split, items in det_samples.items():
        for name, src, label_txt in items:
            shutil.copy2(src, det_root / "images" / split / name)
            (det_root / "labels" / split / f"{Path(name).stem}.txt").write_text(label_txt, encoding="utf-8")

    det_yaml = det_root / "mini_det.yaml"
    det_yaml.write_text(
        f"path: {det_root.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: person\n"
        "  1: bus\n",
        encoding="utf-8",
    )

    # 3. 极简 OBB 数据集（4 train + 2 val，标准 8 点归一化坐标）
    obb_root = DATA_DIR / "mini_obb"
    for split in ("train", "val"):
        (obb_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (obb_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    obb_samples = {
        "train": [
            ("bus_0.jpg", bus_img, "0 0.30 0.30 0.70 0.30 0.70 0.70 0.30 0.70\n1 0.15 0.40 0.35 0.45 0.30 0.75 0.10 0.70\n"),
            ("zidane_0.jpg", zidane_img, "0 0.25 0.25 0.65 0.30 0.60 0.80 0.20 0.75\n"),
            ("bus_1.jpg", bus_img, "0 0.30 0.30 0.70 0.30 0.70 0.70 0.30 0.70\n"),
            ("zidane_1.jpg", zidane_img, "1 0.40 0.20 0.80 0.25 0.75 0.75 0.35 0.70\n"),
        ],
        "val": [
            ("bus_val.jpg", bus_img, "0 0.30 0.30 0.70 0.30 0.70 0.70 0.30 0.70\n"),
            ("zidane_val.jpg", zidane_img, "0 0.25 0.25 0.65 0.30 0.60 0.80 0.20 0.75\n"),
        ],
    }
    for split, items in obb_samples.items():
        for name, src, label_txt in items:
            shutil.copy2(src, obb_root / "images" / split / name)
            (obb_root / "labels" / split / f"{Path(name).stem}.txt").write_text(label_txt, encoding="utf-8")

    obb_yaml = obb_root / "mini_obb.yaml"
    obb_yaml.write_text(
        f"path: {obb_root.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: obj_a\n"
        "  1: obj_b\n",
        encoding="utf-8",
    )

    return {
        "predict_single": str(predict_dir / "bus.jpg"),
        "predict_dir": str(predict_dir),
        "det_yaml": str(det_yaml),
        "obb_yaml": str(obb_yaml),
    }


def collect_code_stats(repo_path: Path) -> dict:
    """统计 ultralytics 包内的 .py 文件数量、总行数、总字节数与冷启动 import 耗时。"""
    pkg_dir = repo_path / "ultralytics"
    py_files = list(pkg_dir.rglob("*.py"))
    total_lines = 0
    total_bytes = 0
    for f in py_files:
        text = f.read_text(encoding="utf-8", errors="ignore")
        total_lines += len(text.splitlines())
        total_bytes += f.stat().st_size

    # 子进程测量冷启动 import 耗时
    code = (
        f"import sys, time; sys.path.insert(0, r'{repo_path}'); "
        "t0 = time.perf_counter(); import ultralytics; "
        "print(f'{(time.perf_counter() - t0):.4f}')"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    import_sec = float(res.stdout.strip().splitlines()[-1])

    return {
        "py_files": len(py_files),
        "total_lines": total_lines,
        "total_bytes": total_bytes,
        "import_sec": import_sec,
    }


def serialize_det_results(results) -> list:
    """提取 Detect 推理结果的类别、置信度与 xyxy 框坐标，便于数值对齐。"""
    out = []
    for r in results:
        boxes = r.boxes
        item = {
            "path": Path(r.path).name,
            "num_boxes": int(len(boxes)) if boxes is not None else 0,
            "cls": boxes.cls.cpu().tolist() if boxes is not None and len(boxes) else [],
            "conf": [round(x, 6) for x in boxes.conf.cpu().tolist()] if boxes is not None and len(boxes) else [],
            "xyxy": [[round(v, 4) for v in row] for row in boxes.xyxy.cpu().tolist()] if boxes is not None and len(boxes) else [],
        }
        out.append(item)
    return out


def serialize_obb_results(results) -> list:
    """提取 OBB 推理结果的类别、置信度与 xywhr 旋转框坐标，便于数值对齐。"""
    out = []
    for r in results:
        obb = r.obb
        item = {
            "path": Path(r.path).name,
            "num_boxes": int(len(obb)) if obb is not None else 0,
            "cls": obb.cls.cpu().tolist() if obb is not None and len(obb) else [],
            "conf": [round(x, 6) for x in obb.conf.cpu().tolist()] if obb is not None and len(obb) else [],
            "xywhr": [[round(v, 4) for v in row] for row in obb.xywhr.cpu().tolist()] if obb is not None and len(obb) else [],
        }
        out.append(item)
    return out


def compare_predictions(name: str, base_list: list, cur_list: list, box_key: str, tol: float = 1e-2) -> tuple[bool, str]:
    """逐图对比检测框数量、类别及最大坐标/置信度误差。"""
    if len(base_list) != len(cur_list):
        return False, f"{name}: 图像数量不一致 ({len(base_list)} vs {len(cur_list)})"

    max_conf_diff = 0.0
    max_box_diff = 0.0
    for b, c in zip(base_list, cur_list):
        if b["path"] != c["path"] or b["num_boxes"] != c["num_boxes"]:
            return False, f"{name} [{b['path']}]: 框数量不一致 ({b['num_boxes']} vs {c['num_boxes']})"
        if b["cls"] != c["cls"]:
            return False, f"{name} [{b['path']}]: 类别列表不一致"
        for bc, cc in zip(b["conf"], c["conf"]):
            max_conf_diff = max(max_conf_diff, abs(bc - cc))
        for brow, crow in zip(b[box_key], c[box_key]):
            for bv, cv in zip(brow, crow):
                max_box_diff = max(max_box_diff, abs(bv - cv))

    ok = max_conf_diff <= tol and max_box_diff <= tol
    msg = f"{name}: {'PASS' if ok else 'FAIL'} (max_conf_diff={max_conf_diff:.6f}, max_{box_key}_diff={max_box_diff:.4f})"
    return ok, msg


def main():
    parser = argparse.ArgumentParser(description="YOLO11 极简重构回归测试脚本")
    parser.add_argument("--target", type=str, required=True, help="待测代码仓库根目录路径")
    parser.add_argument("--mode", choices=["baseline", "verify"], required=True, help="baseline 保存基准 / verify 对比基准")
    parser.add_argument("--device", type=str, default="0", help="推理与训练设备，默认 0 (GPU)")
    args = parser.parse_args()

    repo_path = Path(args.target).resolve()
    sys.path.insert(0, str(repo_path))

    import torch
    import ultralytics
    from ultralytics import YOLO

    print(f"[INFO] 加载 ultralytics 路径: {ultralytics.__file__}")
    print(f"[INFO] PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}")

    # 统计代码规模
    stats = collect_code_stats(repo_path)
    print(
        f"[STATS] py_files={stats['py_files']}, total_lines={stats['total_lines']}, "
        f"import_sec={stats['import_sec']:.3f}s"
    )

    # 准备离线数据集
    assets_dir = repo_path / "ultralytics" / "assets"
    paths = prepare_offline_datasets(assets_dir)
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    run_out_dir = OUTPUTS_DIR / args.mode
    if run_out_dir.exists():
        shutil.rmtree(run_out_dir)
    run_out_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "mode": args.mode,
        "target": str(repo_path),
        "ultralytics_file": str(ultralytics.__file__),
        "stats": stats,
        "tests": {},
    }

    # ------------------------------------------------------------------
    # 测试 1：Detect Predict（单图 + 文件夹，使用本地真实 yolo11n.pt）
    # ------------------------------------------------------------------
    print("\n[TEST 1/4] Detect Predict (单图 + 文件夹)...")
    if not LOCAL_DET_WEIGHT.exists():
        raise FileNotFoundError(f"未找到本地 Detect 权重: {LOCAL_DET_WEIGHT}")
    det_model = YOLO(str(LOCAL_DET_WEIGHT))
    t0 = time.perf_counter()
    det_single = det_model.predict(
        source=paths["predict_single"], imgsz=640, conf=0.25, device=args.device, verbose=False, save=False
    )
    det_dir = det_model.predict(
        source=paths["predict_dir"], imgsz=640, conf=0.25, device=args.device, verbose=False, save=False
    )
    report["tests"]["detect_predict"] = {
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "single": serialize_det_results(det_single),
        "dir": serialize_det_results(det_dir),
    }
    print(
        f"  单图检测框数: {report['tests']['detect_predict']['single'][0]['num_boxes']}, "
        f"文件夹检测框数: {[x['num_boxes'] for x in report['tests']['detect_predict']['dir']]}"
    )

    # ------------------------------------------------------------------
    # 测试 2：Detect Train（2 epochs 离线烟雾训练 + 权重闭环加载推理）
    # ------------------------------------------------------------------
    print("\n[TEST 2/4] Detect Train (mini_det, 2 epochs)...")
    t0 = time.perf_counter()
    det_train_model = YOLO(str(repo_path / "ultralytics" / "cfg" / "models" / "11" / "yolo11.yaml"))
    det_train_model.train(
        data=paths["det_yaml"],
        epochs=2,
        imgsz=320,
        batch=2,
        device=args.device,
        workers=0,
        seed=42,
        deterministic=True,
        amp=False,
        plots=False,
        val=False,
        project=str(run_out_dir),
        name="det_train",
        exist_ok=True,
        verbose=False,
    )
    det_last_pt = run_out_dir / "det_train" / "weights" / "last.pt"
    assert det_last_pt.exists(), f"Detect 训练未生成权重: {det_last_pt}"
    # 闭环验证：加载刚训完的权重做一次推理
    _ = YOLO(str(det_last_pt)).predict(
        source=paths["predict_single"], imgsz=320, conf=0.01, device=args.device, verbose=False, save=False
    )
    report["tests"]["detect_train"] = {
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "last_pt_exists": True,
        "last_pt_bytes": det_last_pt.stat().st_size,
    }
    print(f"  Detect Train PASS ({report['tests']['detect_train']['elapsed_sec']}s)")

    # ------------------------------------------------------------------
    # 测试 3：OBB Train（2 epochs 离线烟雾训练）
    # ------------------------------------------------------------------
    print("\n[TEST 3/4] OBB Train (mini_obb, 2 epochs)...")
    t0 = time.perf_counter()
    obb_train_model = YOLO(str(repo_path / "ultralytics" / "cfg" / "models" / "11" / "yolo11-obb.yaml"))
    obb_train_model.train(
        data=paths["obb_yaml"],
        epochs=2,
        imgsz=320,
        batch=2,
        device=args.device,
        workers=0,
        seed=42,
        deterministic=True,
        amp=False,
        plots=False,
        val=False,
        project=str(run_out_dir),
        name="obb_train",
        exist_ok=True,
        verbose=False,
    )
    obb_last_pt = run_out_dir / "obb_train" / "weights" / "last.pt"
    assert obb_last_pt.exists(), f"OBB 训练未生成权重: {obb_last_pt}"
    obb_ref_pt = WEIGHTS_DIR / "obb_ref.pt"
    if args.mode == "baseline":
        shutil.copy2(obb_last_pt, obb_ref_pt)
    report["tests"]["obb_train"] = {
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "last_pt_exists": True,
        "last_pt_bytes": obb_last_pt.stat().st_size,
    }
    print(f"  OBB Train PASS ({report['tests']['obb_train']['elapsed_sec']}s)")

    # ------------------------------------------------------------------
    # 测试 4：OBB Predict（单图 + 文件夹，使用固定参考权重 obb_ref.pt）
    # ------------------------------------------------------------------
    print("\n[TEST 4/4] OBB Predict (单图 + 文件夹)...")
    if not obb_ref_pt.exists():
        raise FileNotFoundError(f"未找到 OBB 参考权重，请先运行 --mode baseline: {obb_ref_pt}")
    obb_model = YOLO(str(obb_ref_pt))
    t0 = time.perf_counter()
    obb_single = obb_model.predict(
        source=paths["predict_single"], imgsz=320, conf=0.001, max_det=10, device=args.device, verbose=False, save=False
    )
    obb_dir = obb_model.predict(
        source=paths["predict_dir"], imgsz=320, conf=0.001, max_det=10, device=args.device, verbose=False, save=False
    )
    report["tests"]["obb_predict"] = {
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "single": serialize_obb_results(obb_single),
        "dir": serialize_obb_results(obb_dir),
    }
    print(
        f"  单图 OBB 框数: {report['tests']['obb_predict']['single'][0]['num_boxes']}, "
        f"文件夹 OBB 框数: {[x['num_boxes'] for x in report['tests']['obb_predict']['dir']]}"
    )

    # 保存报告
    out_json = BASELINE_JSON if args.mode == "baseline" else LATEST_JSON
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[SAVED] 报告已保存至: {out_json}")

    # 如果是 verify 模式，与 golden_baseline.json 自动对账
    if args.mode == "verify":
        if not BASELINE_JSON.exists():
            raise FileNotFoundError(f"未找到黄金基线文件: {BASELINE_JSON}")
        base = json.loads(BASELINE_JSON.read_text(encoding="utf-8"))
        print("\n================ 回归对比报告 ================")
        b_files, c_files = base["stats"]["py_files"], stats["py_files"]
        b_lines, c_lines = base["stats"]["total_lines"], stats["total_lines"]
        print(f"文件数: {b_files} -> {c_files} (缩减 {(1 - c_files / b_files) * 100:.1f}%)")
        print(f"总行数: {b_lines} -> {c_lines} (缩减 {(1 - c_lines / b_lines) * 100:.1f}%)")
        print(f"Import 耗时: {base['stats']['import_sec']:.3f}s -> {stats['import_sec']:.3f}s")

        checks = [
            compare_predictions(
                "Detect 单图", base["tests"]["detect_predict"]["single"], report["tests"]["detect_predict"]["single"], "xyxy"
            ),
            compare_predictions(
                "Detect 文件夹", base["tests"]["detect_predict"]["dir"], report["tests"]["detect_predict"]["dir"], "xyxy"
            ),
            compare_predictions(
                "OBB 单图", base["tests"]["obb_predict"]["single"], report["tests"]["obb_predict"]["single"], "xywhr"
            ),
            compare_predictions(
                "OBB 文件夹", base["tests"]["obb_predict"]["dir"], report["tests"]["obb_predict"]["dir"], "xywhr"
            ),
        ]
        all_ok = True
        for ok, msg in checks:
            print(f"  - {msg}")
            all_ok = all_ok and ok

        if not all_ok:
            print("\n[RESULT] FAIL: 存在与原版不一致的项目！")
            sys.exit(1)
        print("\n[RESULT] ALL PASS: 精简版与原版完全对齐！")


if __name__ == "__main__":
    main()
