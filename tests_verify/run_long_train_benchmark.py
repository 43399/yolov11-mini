"""
YOLO11-Mini 长周期受控对比训练与统一裁判评测脚本。

实验设计：
1. Detect（官方 COCO128，128 张真实图像，80 类）：
   - 原版 ultralytics-8.3.85 vs 精简版 yolov11-mini v1.0
   - 起点：yolo11n.pt，epochs=30, imgsz=640, batch=8, seed=42, deterministic=True, workers=0, amp=False
2. OBB（官方 DOTA8，真实航拍 15 类密集旋转目标）：
   - 原版 ultralytics-8.3.85 vs 精简版 yolov11-mini v1.0
   - 起点：yolo11n-obb.pt，epochs=30, imgsz=640, batch=4, seed=42, deterministic=True, workers=0, amp=False
3. 统一裁判评测：
   - 全部训练产出（orig/mini 的 last.pt 与 best.pt）均交由同一原版 ultralytics-8.3.85 的 val() 评测 mAP50 与 mAP50-95。
"""

import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

MINI_ROOT = Path(__file__).resolve().parent.parent
TASK_ROOT = MINI_ROOT.parent
ORIG_ROOT = TASK_ROOT / "ultralytics-8.3.85"

OFFICIAL_DIR = MINI_ROOT / "tests_verify" / "official"
OUT_ROOT = MINI_ROOT / "tests_verify" / "outputs" / "long_train_30ep"
CONFIG_DIR = MINI_ROOT / "tests_verify" / "config"
CONFIG_DIR.mkdir(parents=True, exist_ok=True)

DET_WEIGHT = Path("D:/PythonProject/ChuangXinBan/review_learn/data/weights/yolo11n.pt")
OBB_WEIGHT = OFFICIAL_DIR / "yolo11n-obb.pt"
RESULT_JSON = MINI_ROOT / "tests_verify" / "long_train_benchmark.json"


def prepare_local_yamls() -> tuple[Path, Path]:
    """生成指向本地绝对路径的 coco128_local.yaml 与 dota8_local.yaml。"""
    def rewrite(src_yaml: Path, local_dir: Path, dst_yaml: Path):
        out_lines = []
        for line in src_yaml.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("path:"):
                out_lines.append(f"path: {local_dir.as_posix()}")
            elif line.strip().startswith("download:"):
                continue
            else:
                out_lines.append(line)
        dst_yaml.write_text("\n".join(out_lines) + "\n", encoding="utf-8")

    coco128_yaml = OFFICIAL_DIR / "coco128_local.yaml"
    dota8_yaml = OFFICIAL_DIR / "dota8_local.yaml"
    rewrite(ORIG_ROOT / "ultralytics" / "cfg" / "datasets" / "coco128.yaml", OFFICIAL_DIR / "coco128", coco128_yaml)
    rewrite(ORIG_ROOT / "ultralytics" / "cfg" / "datasets" / "dota8.yaml", OFFICIAL_DIR / "dota8", dota8_yaml)
    return coco128_yaml, dota8_yaml


def run_train_subprocess(repo: Path, weight: Path, data_yaml: Path, run_name: str, epochs: int, imgsz: int, batch: int, enable_val: bool):
    """在独立子进程中执行训练，确保包路径与随机状态严格隔离。"""
    code = f"""
import os, sys, time
os.environ['YOLO_CONFIG_DIR'] = r'{CONFIG_DIR}'
os.environ['ULTRALYTICS_AUTOINSTALL'] = 'false'
os.environ['YOLO_AUTOINSTALL'] = 'false'
sys.path.insert(0, r'{repo}')
import ultralytics
from ultralytics import YOLO
print('[TRAIN] pkg:', ultralytics.__file__, flush=True)
t0 = time.perf_counter()
model = YOLO(r'{weight}')
model.train(
    data=r'{data_yaml}',
    epochs={epochs},
    imgsz={imgsz},
    batch={batch},
    device='0',
    workers=0,
    seed=42,
    deterministic=True,
    amp=False,
    plots=False,
    val={enable_val},
    close_mosaic=10,
    project=r'{OUT_ROOT}',
    name='{run_name}',
    exist_ok=True,
    verbose=False,
)
print(f'[ELAPSED] {{time.perf_counter() - t0:.2f}}', flush=True)
"""
    t0 = time.perf_counter()
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    wall_sec = round(time.perf_counter() - t0, 2)
    if proc.returncode != 0:
        print(f"[ERROR] {run_name} failed:\n{proc.stdout[-1500:]}\n{proc.stderr[-1500:]}")
        raise RuntimeError(f"Training failed for {run_name}")
    # 提取子进程内训练耗时
    train_sec = wall_sec
    for ln in proc.stdout.splitlines():
        if ln.startswith("[ELAPSED]"):
            train_sec = float(ln.split()[1])
    print(f"  -> {run_name} 完成 (train_sec={train_sec:.2f}s, wall_sec={wall_sec:.2f}s)", flush=True)
    return train_sec


def parse_results_csv(csv_path: Path) -> list[dict]:
    """读取 Ultralytics 输出的 results.csv 提取每 epoch 的训练损失。"""
    rows = []
    with open(csv_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            clean = {k.strip(): v.strip() for k, v in row.items() if k is not None}
            rows.append(
                {
                    "epoch": int(float(clean["epoch"])),
                    "time": float(clean["time"]),
                    "box_loss": float(clean["train/box_loss"]),
                    "cls_loss": float(clean["train/cls_loss"]),
                    "dfl_loss": float(clean["train/dfl_loss"]),
                }
            )
    return rows


def evaluate_with_referee(weight_path: Path, data_yaml: Path, imgsz: int, batch: int) -> dict:
    """使用原版 ultralytics-8.3.85 作为统一第三方裁判评测权重 mAP50 与 mAP50-95。"""
    code = f"""
import json, os, sys
os.environ['YOLO_CONFIG_DIR'] = r'{CONFIG_DIR}'
os.environ['ULTRALYTICS_AUTOINSTALL'] = 'false'
sys.path.insert(0, r'{ORIG_ROOT}')
from ultralytics import YOLO
m = YOLO(r'{weight_path}')
metrics = m.val(data=r'{data_yaml}', imgsz={imgsz}, batch={batch}, device='0', workers=0, plots=False, verbose=False)
out = {{
    'mAP50': round(float(metrics.box.map50), 6),
    'mAP50_95': round(float(metrics.box.map), 6),
    'precision': round(float(metrics.box.mp), 6),
    'recall': round(float(metrics.box.mr), 6),
}}
print('REFEREE_JSON:' + json.dumps(out))
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    if proc.returncode != 0:
        print(f"[ERROR] referee val failed on {weight_path}:\n{proc.stderr[-1000:]}")
        raise RuntimeError(f"Referee val failed: {weight_path}")
    for ln in proc.stdout.splitlines():
        if ln.startswith("REFEREE_JSON:"):
            return json.loads(ln[len("REFEREE_JSON:") :])
    raise RuntimeError(f"未能解析裁判输出: {proc.stdout[-500:]}")


def compare_curves(orig_rows: list[dict], mini_rows: list[dict]) -> dict:
    """计算 30 epoch 全程两条曲线的最大绝对差与末轮数值。"""
    assert len(orig_rows) == len(mini_rows), f"epoch 数不一致: {len(orig_rows)} vs {len(mini_rows)}"
    summary = {}
    for key in ("box_loss", "cls_loss", "dfl_loss"):
        diffs = [abs(a[key] - b[key]) for a, b in zip(orig_rows, mini_rows)]
        summary[key] = {
            "orig_ep1": orig_rows[0][key],
            "orig_ep_last": orig_rows[-1][key],
            "mini_ep1": mini_rows[0][key],
            "mini_ep_last": mini_rows[-1][key],
            "max_abs_diff": round(max(diffs), 6),
            "mean_abs_diff": round(sum(diffs) / len(diffs), 6),
        }
    return summary


def main():
    if OUT_ROOT.exists():
        shutil.rmtree(OUT_ROOT)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    coco128_yaml, dota8_yaml = prepare_local_yamls()
    report = {"config": {"epochs": 30, "seed": 42, "deterministic": True, "amp": False}, "tasks": {}}

    experiments = [
        ("detect_coco128", DET_WEIGHT, coco128_yaml, 30, 640, 8),
        ("obb_dota8", OBB_WEIGHT, dota8_yaml, 30, 640, 4),
    ]

    for task_key, weight, data_yaml, epochs, imgsz, batch in experiments:
        print(f"\n================ {task_key} ({epochs} epochs) ================", flush=True)
        # 1. 原版训练（val=True，保留原版完整训练+每轮验证行为）
        orig_name = f"{task_key}_orig"
        orig_sec = run_train_subprocess(ORIG_ROOT, weight, data_yaml, orig_name, epochs, imgsz, batch, enable_val=True)

        # 2. 精简版训练（无 validator，按 -train_loss 选 best.pt）
        mini_name = f"{task_key}_mini"
        mini_sec = run_train_subprocess(MINI_ROOT, weight, data_yaml, mini_name, epochs, imgsz, batch, enable_val=False)

        orig_rows = parse_results_csv(OUT_ROOT / orig_name / "results.csv")
        mini_rows = parse_results_csv(OUT_ROOT / mini_name / "results.csv")
        curve_cmp = compare_curves(orig_rows, mini_rows)

        # 3. 统一第三方裁判（原版 val()）分别评测 orig/mini 的 last.pt 与 best.pt
        print(f"  [REFEREE] 统一裁判评测 {task_key} 产出的 4 份权重...", flush=True)
        val_orig_last = evaluate_with_referee(OUT_ROOT / orig_name / "weights" / "last.pt", data_yaml, imgsz, batch)
        val_mini_last = evaluate_with_referee(OUT_ROOT / mini_name / "weights" / "last.pt", data_yaml, imgsz, batch)
        val_orig_best = evaluate_with_referee(OUT_ROOT / orig_name / "weights" / "best.pt", data_yaml, imgsz, batch)
        val_mini_best = evaluate_with_referee(OUT_ROOT / mini_name / "weights" / "best.pt", data_yaml, imgsz, batch)

        report["tasks"][task_key] = {
            "epochs": epochs,
            "imgsz": imgsz,
            "batch": batch,
            "orig_train_sec": orig_sec,
            "mini_train_sec": mini_sec,
            "speedup_pct": round((1 - mini_sec / orig_sec) * 100, 1),
            "curve_diff": curve_cmp,
            "orig_curve": orig_rows,
            "mini_curve": mini_rows,
            "referee_val": {
                "orig_last": val_orig_last,
                "mini_last": val_mini_last,
                "orig_best": val_orig_best,
                "mini_best": val_mini_best,
            },
        }
        print(f"  [SUMMARY {task_key}]", flush=True)
        print(f"    耗时: orig={orig_sec:.1f}s vs mini={mini_sec:.1f}s (提速 {report['tasks'][task_key]['speedup_pct']}%)", flush=True)
        print(f"    Loss 最大差: box={curve_cmp['box_loss']['max_abs_diff']}, cls={curve_cmp['cls_loss']['max_abs_diff']}, dfl={curve_cmp['dfl_loss']['max_abs_diff']}", flush=True)
        print(f"    统一裁判 last.pt mAP50: orig={val_orig_last['mAP50']} vs mini={val_mini_last['mAP50']} | mAP50-95: orig={val_orig_last['mAP50_95']} vs mini={val_mini_last['mAP50_95']}", flush=True)
        print(f"    统一裁判 best.pt mAP50: orig={val_orig_best['mAP50']} vs mini={val_mini_best['mAP50']} | mAP50-95: orig={val_orig_best['mAP50_95']} vs mini={val_mini_best['mAP50_95']}", flush=True)

    RESULT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[SAVED] 长周期对照结果已保存至: {RESULT_JSON}")


if __name__ == "__main__":
    main()
