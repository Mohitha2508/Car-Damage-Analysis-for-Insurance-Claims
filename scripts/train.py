"""Train a YOLOv5 (YOLOv5u) vehicle-damage detector on a YOLO-format dataset.

Examples (PowerShell, from the project root):
  # validate the dataset only
  .venv\\Scripts\\python scripts\\train.py --check-only
  # transfer learning from COCO-pretrained YOLOv5s backbone (downloaded once by ultralytics)
  .venv\\Scripts\\python scripts\\train.py --weights yolov5su.pt --epochs 100 --batch 16 --export
  # train from scratch (no download; needs a large dataset)
  .venv\\Scripts\\python scripts\\train.py --weights yolov5su.yaml --epochs 300

Notes:
  * COCO-pretrained weights are only an INITIALISATION for fine-tuning; the
    resulting model is a damage detector only after training on damage data.
  * --export copies runs/train/<name>/weights/best.pt to models/best.pt so the
    app uses it, plus models/training_info.json with the real logged metrics.
  * RTX 4060 8 GB: --batch 16 at --imgsz 640 fits for yolov5s/m; use 8 for yolov5l.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import PATHS  # noqa: E402
from src.detection.evaluation import plot_training_curves  # noqa: E402
from src.detection.training import train_model, validate_dataset  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=PATHS.dataset_yaml)
    p.add_argument("--weights", default="yolov5su.pt", help="yolov5{n,s,m,l,x}u.pt (pretrained) or .yaml (scratch)")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="auto", help="auto | cpu | 0")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--name", default=None)
    p.add_argument("--project", type=Path, default=PATHS.base / "runs" / "train")
    p.add_argument("--no-amp", action="store_true", help="disable mixed precision")
    p.add_argument("--export", action="store_true", help="copy best.pt to models/best.pt after training")
    p.add_argument("--check-only", action="store_true", help="validate the dataset and exit")
    args = p.parse_args()

    report = validate_dataset(args.data)
    print(json.dumps({k: v for k, v in report.items() if k != "classes"}, indent=2))
    if not report["ok"]:
        sys.exit("Dataset is not ready for training. See docs/DATASET.md.")
    if args.check_only:
        return

    info = train_model(args.data, weights=args.weights, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                       device=args.device, project=args.project, name=args.name, workers=args.workers,
                       patience=args.patience, seed=args.seed, amp=not args.no_amp, export_to_models=args.export)
    results_csv = Path(info["run_dir"]) / "results.csv"
    if results_csv.is_file():
        curve = plot_training_curves(results_csv, Path(info["run_dir"]) / "training_curves.png")
        print(f"Training curves: {curve}")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
