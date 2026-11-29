"""Detection evaluation: IoU, precision, recall, AP/mAP, confusion matrix, plots.

These are independent numpy implementations (COCO-style 101-point AP) so the
metrics can be computed and unit-tested without the training framework.
Nothing here produces numbers without real predictions and ground truth.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between (N,4) and (M,4) boxes in x1,y1,x2,y2."""
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(br - tl, 0, None), axis=2)
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
    return inter / np.clip(area_a[:, None] + area_b[None, :] - inter, 1e-9, None)


def compute_ap(recall: np.ndarray, precision: np.ndarray) -> float:
    """COCO 101-point interpolated average precision.

    For each recall threshold r in {0, 0.01, ..., 1} take the maximum precision
    achieved at any recall >= r (0 if r is never reached), then average.
    ``recall`` must be non-decreasing (cumulative TP / #GT).
    """
    rec = np.asarray(recall, dtype=float)
    prec = np.asarray(precision, dtype=float)
    if rec.size == 0:
        return 0.0
    envelope = np.flip(np.maximum.accumulate(np.flip(prec)))
    x = np.linspace(0, 1, 101)
    idx = np.searchsorted(rec, x - 1e-12, side="left")
    values = np.where(idx < len(rec), envelope[np.minimum(idx, len(rec) - 1)], 0.0)
    return float(np.mean(values))


def _match(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Return (P, T) bool matrix: prediction p is a TP at IoU threshold t."""
    correct = np.zeros((len(pred), len(IOU_THRESHOLDS)), dtype=bool)
    if len(pred) == 0 or len(gt) == 0:
        return correct
    iou = box_iou(pred[:, :4], gt[:, 1:5])
    same_class = pred[:, 5:6].astype(int) == gt[:, 0].astype(int)[None, :]
    iou = iou * same_class
    order = np.argsort(-pred[:, 4], kind="stable")
    for t, thr in enumerate(IOU_THRESHOLDS):
        taken = np.zeros(len(gt), dtype=bool)
        for p in order:
            candidates = np.where((iou[p] >= thr) & ~taken)[0]
            if len(candidates):
                g = candidates[np.argmax(iou[p, candidates])]
                taken[g] = True
                correct[p, t] = True
    return correct


@dataclass
class EvaluationResult:
    class_names: list[str]
    precision: float
    recall: float
    map50: float
    map50_95: float
    per_class: list[dict[str, Any]] = field(default_factory=list)
    confusion_matrix: list[list[int]] = field(default_factory=list)
    num_images: int = 0
    num_ground_truth: int = 0
    num_predictions: int = 0
    conf_threshold: float = 0.25

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


def evaluate_detections(
    predictions: Sequence[np.ndarray],
    ground_truths: Sequence[np.ndarray],
    class_names: list[str],
    conf_threshold: float = 0.25,
    cm_iou: float = 0.45,
) -> EvaluationResult:
    """Evaluate per-image predictions against ground truth.

    predictions[i]:   (K, 6) array  x1, y1, x2, y2, confidence, class_id
    ground_truths[i]: (G, 5) array  class_id, x1, y1, x2, y2
    AP is computed over all predictions; precision/recall are reported at
    ``conf_threshold`` and IoU 0.5.
    """
    if len(predictions) != len(ground_truths):
        raise ValueError("predictions and ground_truths must have the same length")
    nc = len(class_names)
    all_correct, all_conf, all_cls = [], [], []
    gt_counts = np.zeros(nc, dtype=int)
    cm = np.zeros((nc + 1, nc + 1), dtype=int)  # rows = predicted, cols = true; last = background

    for pred, gt in zip(predictions, ground_truths):
        pred = np.asarray(pred, dtype=float).reshape(-1, 6)
        gt = np.asarray(gt, dtype=float).reshape(-1, 5)
        for c in gt[:, 0].astype(int):
            if 0 <= c < nc:
                gt_counts[c] += 1
        all_correct.append(_match(pred, gt))
        all_conf.append(pred[:, 4])
        all_cls.append(pred[:, 5].astype(int))
        _update_confusion(cm, pred[pred[:, 4] >= conf_threshold], gt, cm_iou, nc)

    correct = np.concatenate(all_correct) if all_correct else np.zeros((0, len(IOU_THRESHOLDS)), bool)
    conf = np.concatenate(all_conf) if all_conf else np.zeros(0)
    cls = np.concatenate(all_cls) if all_cls else np.zeros(0, int)

    per_class = []
    for c in range(nc):
        mask = cls == c
        n_gt = int(gt_counts[c])
        if n_gt == 0 and not mask.any():
            continue
        order = np.argsort(-conf[mask], kind="stable")
        tp = correct[mask][order]
        c_conf = conf[mask][order]
        tpc = np.cumsum(tp, axis=0)
        fpc = np.cumsum(~tp, axis=0)
        aps = []
        for t in range(len(IOU_THRESHOLDS)):
            if n_gt == 0 or len(tp) == 0:
                aps.append(0.0)
                continue
            rec = tpc[:, t] / n_gt
            prec = tpc[:, t] / np.maximum(tpc[:, t] + fpc[:, t], 1e-9)
            aps.append(compute_ap(rec, prec))
        keep = c_conf >= conf_threshold
        tp_at = int(tp[keep, 0].sum()) if len(tp) else 0
        n_pred_at = int(keep.sum())
        per_class.append({
            "class_id": c,
            "class_name": class_names[c],
            "ground_truth": n_gt,
            "predictions": n_pred_at,
            "precision": tp_at / n_pred_at if n_pred_at else 0.0,
            "recall": tp_at / n_gt if n_gt else 0.0,
            "ap50": aps[0],
            "ap50_95": float(np.mean(aps)),
        })

    with_gt = [p for p in per_class if p["ground_truth"] > 0]
    mean = lambda key: float(np.mean([p[key] for p in with_gt])) if with_gt else 0.0  # noqa: E731
    return EvaluationResult(
        class_names=class_names,
        precision=mean("precision"),
        recall=mean("recall"),
        map50=mean("ap50"),
        map50_95=mean("ap50_95"),
        per_class=per_class,
        confusion_matrix=cm.tolist(),
        num_images=len(predictions),
        num_ground_truth=int(gt_counts.sum()),
        num_predictions=int(len(conf)),
        conf_threshold=conf_threshold,
    )


def _update_confusion(cm: np.ndarray, pred: np.ndarray, gt: np.ndarray, iou_thr: float, nc: int) -> None:
    bg = nc
    if len(gt) == 0:
        for c in pred[:, 5].astype(int):
            cm[c, bg] += 1
        return
    if len(pred) == 0:
        for c in gt[:, 0].astype(int):
            cm[bg, c] += 1
        return
    iou = box_iou(pred[:, :4], gt[:, 1:5])
    pairs = np.argwhere(iou >= iou_thr)
    matched_p, matched_g = set(), set()
    if len(pairs):
        pairs = pairs[np.argsort(-iou[pairs[:, 0], pairs[:, 1]])]
        for p, g in pairs:
            if p in matched_p or g in matched_g:
                continue
            matched_p.add(p)
            matched_g.add(g)
            cm[int(pred[p, 5]), int(gt[g, 0])] += 1
    for p in range(len(pred)):
        if p not in matched_p:
            cm[int(pred[p, 5]), bg] += 1
    for g in range(len(gt)):
        if g not in matched_g:
            cm[bg, int(gt[g, 0])] += 1


# ---------------------------------------------------------------------------
# Label IO
# ---------------------------------------------------------------------------
def load_yolo_labels(label_path: Path, width: int, height: int) -> np.ndarray:
    """Read a YOLO txt label file into (G, 5) class, x1, y1, x2, y2 pixels."""
    rows = []
    if label_path.is_file():
        for line in label_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            c, xc, yc, w, h = int(float(parts[0])), *map(float, parts[1:])
            rows.append([c, (xc - w / 2) * width, (yc - h / 2) * height, (xc + w / 2) * width, (yc + h / 2) * height])
    return np.array(rows, dtype=float).reshape(-1, 5)


# ---------------------------------------------------------------------------
# Plots (matplotlib, headless)
# ---------------------------------------------------------------------------
def plot_confusion_matrix(matrix: list[list[int]], class_names: list[str], out_path: Path, normalize: bool = True) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = np.asarray(matrix, dtype=float)
    labels = list(class_names) + ["background"]
    if normalize:
        col = m.sum(axis=0, keepdims=True)
        m = np.divide(m, col, out=np.zeros_like(m), where=col > 0)
    fig, ax = plt.subplots(figsize=(1.0 + 0.75 * len(labels), 0.8 + 0.7 * len(labels)), dpi=130)
    im = ax.imshow(m, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    ax.set_xlabel("True class")
    ax.set_ylabel("Predicted class")
    ax.set_title("Confusion matrix" + (" (column-normalised)" if normalize else ""))
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            if m[i, j]:
                ax.text(j, i, f"{m[i, j]:.2f}" if normalize else int(m[i, j]), ha="center", va="center", fontsize=7,
                        color="white" if m[i, j] > (0.5 if normalize else m.max() / 2) else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def read_results_csv(path: Path) -> dict[str, list[float]]:
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        cols: dict[str, list[float]] = {}
        for row in reader:
            for k, v in row.items():
                try:
                    cols.setdefault(k.strip(), []).append(float(v))
                except (TypeError, ValueError):
                    pass
    return cols


def plot_training_curves(results_csv: Path, out_path: Path) -> Path:
    """Plot losses and validation metrics from an ultralytics results.csv."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cols = read_results_csv(results_csv)
    epochs = cols.get("epoch") or list(range(1, len(next(iter(cols.values()), [])) + 1))
    loss_keys = [k for k in cols if "loss" in k]
    metric_keys = [k for k in cols if k.startswith("metrics/")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), dpi=120)
    for k in loss_keys:
        axes[0].plot(epochs, cols[k], label=k, linestyle="--" if k.startswith("val") else "-")
    axes[0].set_title("Training / validation loss")
    axes[0].set_xlabel("epoch")
    axes[0].legend(fontsize=7)
    for k in metric_keys:
        axes[1].plot(epochs, cols[k], label=k.replace("metrics/", ""))
    axes[1].set_title("Validation metrics")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylim(0, 1)
    axes[1].legend(fontsize=7)
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def save_metrics_json(result: EvaluationResult | dict[str, Any], out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data = result.to_dict() if isinstance(result, EvaluationResult) else result
    out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return out_path
