"""Dataset validation and YOLOv5 training / validation wrappers.

Training uses the ``ultralytics`` package with the YOLOv5u architecture
(``yolov5{n,s,m,l,x}u``). Classic YOLOv5-repository training is documented in
docs/TRAINING.md; its checkpoints are also loadable by the detector.
"""
from __future__ import annotations

import json
import os
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from config import PATHS, load_yaml

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "val", "test")


def _dataset_root(dataset_yaml: Path, cfg: dict[str, Any]) -> Path:
    root = Path(cfg.get("path") or ".")
    return root if root.is_absolute() else (dataset_yaml.parent / root).resolve()


def class_names_from(cfg: dict[str, Any]) -> list[str]:
    names = cfg.get("names", [])
    if isinstance(names, dict):
        return [names[k] for k in sorted(names, key=int)]
    return list(names)


def labels_dir_for(img_dir: Path) -> Path:
    """YOLO convention: replace the last 'images' path component with 'labels'."""
    parts = list(img_dir.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            return Path(*parts)
    return img_dir


def validate_dataset(dataset_yaml: Path) -> dict[str, Any]:
    """Inspect a YOLO dataset and report REAL counts and problems."""
    dataset_yaml = Path(dataset_yaml).resolve()
    cfg = load_yaml(dataset_yaml)
    names = class_names_from(cfg)
    root = _dataset_root(dataset_yaml, cfg)
    report: dict[str, Any] = {"dataset_yaml": str(dataset_yaml), "root": str(root), "classes": names, "splits": {}, "errors": []}
    for split in SPLITS:
        rel = cfg.get(split)
        if not rel:
            continue
        img_dir = (root / rel).resolve()
        lbl_dir = labels_dir_for(img_dir)
        images = sorted(p for p in img_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS) if img_dir.is_dir() else []
        counts: Counter = Counter()
        missing, invalid, background = 0, [], 0
        for img in images:
            label = lbl_dir / img.relative_to(img_dir).with_suffix(".txt")
            if not label.is_file():
                missing += 1
                continue
            lines = [l for l in label.read_text(encoding="utf-8").splitlines() if l.strip()]
            if not lines:
                background += 1
            for n, line in enumerate(lines, 1):
                parts = line.split()
                try:
                    c = int(parts[0])
                    vals = [float(v) for v in parts[1:]]
                    ok = len(parts) == 5 and 0 <= c < len(names) and all(0.0 <= v <= 1.0 for v in vals) and vals[2] > 0 and vals[3] > 0
                except (ValueError, IndexError):
                    ok = False
                if ok:
                    counts[names[c]] += 1
                elif len(invalid) < 20:
                    invalid.append(f"{label.name}:{n}: '{line.strip()[:60]}'")
        report["splits"][split] = {
            "image_dir": str(img_dir),
            "images": len(images),
            "missing_labels": missing,
            "background_images": background,
            "invalid_label_lines": invalid,
            "instances_per_class": {n: counts.get(n, 0) for n in names},
            "total_instances": int(sum(counts.values())),
        }
        if not img_dir.is_dir():
            report["errors"].append(f"{split}: directory not found: {img_dir}")
        elif not images:
            report["errors"].append(f"{split}: no images found in {img_dir}")
        if invalid:
            report["errors"].append(f"{split}: {len(invalid)}+ invalid label line(s)")
    if "train" not in report["splits"] or "val" not in report["splits"]:
        report["errors"].append("dataset.yaml must define both 'train' and 'val' splits")
    report["ok"] = not report["errors"]
    return report


def resolved_dataset_yaml(dataset_yaml: Path, out_dir: Path) -> Path:
    """Write a copy of dataset.yaml with an absolute `path`.

    ultralytics resolves relative dataset paths against its own global
    datasets directory, not the YAML location, so we pin it explicitly.
    """
    dataset_yaml = Path(dataset_yaml).resolve()
    cfg = load_yaml(dataset_yaml)
    cfg["path"] = str(_dataset_root(dataset_yaml, cfg))
    cfg["names"] = {i: n for i, n in enumerate(class_names_from(cfg))}
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "dataset.resolved.yaml"
    out.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return out


def _ultralytics():
    os.environ.setdefault("YOLO_OFFLINE", "True")
    from ultralytics import YOLO, settings

    try:
        settings.update({"sync": False})  # no usage analytics
    except Exception:
        pass
    return YOLO


def train_model(
    dataset_yaml: Path,
    weights: str = "yolov5su.pt",
    epochs: int = 100,
    imgsz: int = 640,
    batch: int = 16,
    device: str = "auto",
    project: Path | None = None,
    name: str | None = None,
    workers: int = 4,
    patience: int = 30,
    seed: int = 42,
    amp: bool = True,
    plots: bool = True,
    export_to_models: bool = False,
) -> dict[str, Any]:
    """Train a YOLOv5u detector and return paths + final metrics read from results.csv."""
    from src.detection.detector import resolve_device

    report = validate_dataset(dataset_yaml)
    if not report["ok"]:
        raise ValueError("Dataset validation failed:\n" + "\n".join(report["errors"]))
    project = Path(project or PATHS.base / "runs" / "train").resolve()
    name = name or f"damage_{datetime.now():%Y%m%d_%H%M%S}"
    data_file = resolved_dataset_yaml(dataset_yaml, project / name)
    dev, _, _, _ = resolve_device(device)

    YOLO = _ultralytics()
    model = YOLO(weights)
    model.train(data=str(data_file), epochs=epochs, imgsz=imgsz, batch=batch, device=dev, project=str(project),
                name=name, exist_ok=True, workers=workers, patience=patience, seed=seed, amp=amp, plots=plots,
                verbose=True)
    run_dir = Path(model.trainer.save_dir)
    best = run_dir / "weights" / "best.pt"
    info = {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "base_weights": weights,
        "dataset_yaml": str(Path(dataset_yaml).resolve()),
        "dataset_summary": {s: {"images": v["images"], "instances": v["total_instances"]} for s, v in report["splits"].items()},
        "epochs_requested": epochs,
        "imgsz": imgsz,
        "device": dev,
        "run_dir": str(run_dir),
        "best_weights": str(best),
        "final_metrics": final_metrics(run_dir / "results.csv"),
    }
    (run_dir / "training_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    if export_to_models and best.is_file():
        PATHS.models.mkdir(exist_ok=True)
        shutil.copy2(best, PATHS.models / "best.pt")
        (PATHS.models / "training_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        info["exported_to"] = str(PATHS.models / "best.pt")
    return info


def final_metrics(results_csv: Path) -> dict[str, float]:
    """Read the last epoch's validation metrics actually logged during training."""
    from src.detection.evaluation import read_results_csv

    if not results_csv.is_file():
        return {}
    cols = read_results_csv(results_csv)
    wanted = {"metrics/precision(B)": "precision", "metrics/recall(B)": "recall",
              "metrics/mAP50(B)": "mAP50", "metrics/mAP50-95(B)": "mAP50-95"}
    return {label: round(cols[k][-1], 4) for k, label in wanted.items() if cols.get(k)}


def validate_model(weights: Path, dataset_yaml: Path, split: str = "val", imgsz: int = 640, batch: int = 16,
                   device: str = "auto", conf: float = 0.001, iou: float = 0.6, project: Path | None = None,
                   plots: bool = True) -> dict[str, Any]:
    """Run ultralytics validation (precision, recall, mAP50, mAP50-95, confusion matrix)."""
    from src.detection.detector import resolve_device

    project = Path(project or PATHS.outputs / "evaluation").resolve()
    name = f"{split}_{datetime.now():%Y%m%d_%H%M%S}"
    data_file = resolved_dataset_yaml(dataset_yaml, project / name)
    dev, _, _, _ = resolve_device(device)
    YOLO = _ultralytics()
    model = YOLO(str(weights))
    m = model.val(data=str(data_file), split=split, imgsz=imgsz, batch=batch, device=dev, conf=conf, iou=iou,
                  project=str(project), name=name, exist_ok=True, plots=plots, verbose=True)
    names = m.names if isinstance(m.names, dict) else dict(enumerate(m.names))
    per_class = []
    for i, c in enumerate(m.box.ap_class_index):
        p, r, ap50, ap = m.box.class_result(i)
        per_class.append({"class_name": names[int(c)], "precision": round(float(p), 4), "recall": round(float(r), 4),
                          "ap50": round(float(ap50), 4), "ap50_95": round(float(ap), 4)})
    result = {
        "weights": str(weights), "split": split, "save_dir": str(m.save_dir),
        "precision": round(float(m.box.mp), 4), "recall": round(float(m.box.mr), 4),
        "mAP50": round(float(m.box.map50), 4), "mAP50-95": round(float(m.box.map), 4),
        "per_class": per_class,
        "confusion_matrix": m.confusion_matrix.matrix.astype(int).tolist() if getattr(m, "confusion_matrix", None) is not None else None,
    }
    (Path(m.save_dir) / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
