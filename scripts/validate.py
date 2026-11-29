"""Evaluate trained weights on the val or test split.

Two engines:
  ultralytics (default) - official YOLO validation: P, R, mAP@0.5, mAP@0.5:0.95,
                           confusion matrix and PR curves in outputs/evaluation/.
  custom                - runs inference with this project's DamageDetector and
                           computes metrics with src/detection/evaluation.py.

Examples:
  .venv\\Scripts\\python scripts\\validate.py --weights models\\best.pt --split test
  .venv\\Scripts\\python scripts\\validate.py --weights models\\best.pt --split test --engine custom
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import PATHS, load_yaml, model_config  # noqa: E402
from src.detection.training import IMAGE_EXTS, class_names_from, labels_dir_for, validate_model  # noqa: E402


def custom_eval(weights: Path, data: Path, split: str, conf: float) -> dict:
    import numpy as np

    from src.detection.detector import DamageDetector
    from src.detection.evaluation import evaluate_detections, load_yolo_labels, plot_confusion_matrix, save_metrics_json
    from src.utils.image_utils import load_bgr

    cfg = load_yaml(data)
    names = class_names_from(cfg)
    root = Path(cfg.get("path") or ".")
    root = root if root.is_absolute() else (data.parent / root).resolve()
    img_dir = (root / cfg[split]).resolve()
    lbl_dir = labels_dir_for(img_dir)
    detector = DamageDetector({**model_config(), "weights": str(weights), "confidence_threshold": 0.001,
                               "max_working_side": 100000, "force_demo": False})
    if detector.is_demo:
        sys.exit(f"Cannot evaluate: {detector.status.reason}")
    model_names = getattr(detector._backend, "names", [])
    if [n.lower() for n in model_names] != [n.lower() for n in names]:
        print(f"WARNING: model classes {model_names} differ from dataset classes {names}; class ids are compared directly.")
    preds, gts = [], []
    images = sorted(p for p in img_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    if not images:
        sys.exit(f"No images in {img_dir}")
    for img_path in images:
        img = load_bgr(img_path)
        h, w = img.shape[:2]
        res = detector.predict(img)
        preds.append(np.array([[*d.bbox, d.confidence, d.class_id] for d in res.detections], float).reshape(-1, 6))
        gts.append(load_yolo_labels(lbl_dir / img_path.relative_to(img_dir).with_suffix(".txt"), w, h))
    result = evaluate_detections(preds, gts, names, conf_threshold=conf)
    out = PATHS.outputs / "evaluation" / f"custom_{split}_{datetime.now():%Y%m%d_%H%M%S}"
    plot_confusion_matrix(result.confusion_matrix, names, out / "confusion_matrix.png")
    save_metrics_json(result, out / "metrics.json")
    data_out = result.to_dict()
    data_out["save_dir"] = str(out)
    return data_out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", type=Path, default=PATHS.models / "best.pt")
    p.add_argument("--data", type=Path, default=PATHS.dataset_yaml)
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--engine", default="ultralytics", choices=["ultralytics", "custom"])
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="auto")
    p.add_argument("--conf", type=float, default=0.25, help="custom engine: confidence for P/R + confusion matrix")
    args = p.parse_args()
    if not args.weights.is_file():
        sys.exit(f"Weights not found: {args.weights}. Train a model first (scripts/train.py).")
    if args.engine == "ultralytics":
        result = validate_model(args.weights, args.data, args.split, args.imgsz, args.batch, args.device)
    else:
        result = custom_eval(args.weights, args.data.resolve(), args.split, args.conf)
    print(json.dumps({k: v for k, v in result.items() if k != "confusion_matrix"}, indent=2))
    print(f"Artifacts saved in: {result.get('save_dir')}")


if __name__ == "__main__":
    main()
