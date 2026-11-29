"""Bounding-box and label rendering for annotated inspection images."""
from __future__ import annotations

from typing import Iterable, Mapping

import cv2
import numpy as np

SEVERITY_COLORS_BGR = {"MINOR": (80, 175, 76), "MODERATE": (0, 152, 255), "SEVERE": (54, 67, 244)}


def _color_for(class_name: str, colors: Mapping[str, Iterable[int]] | None) -> tuple[int, int, int]:
    colors = colors or {}
    value = colors.get(class_name) or colors.get("default") or (120, 120, 120)
    return tuple(int(c) for c in value)  # type: ignore[return-value]


def format_label(class_name: str, confidence: float | None, severity: str | None = None, index: int | None = None) -> str:
    parts = []
    if index is not None:
        parts.append(f"#{index}")
    parts.append(class_name)
    # Confidence is only shown for genuine model predictions.
    parts.append(f"{confidence * 100:.0f}%" if confidence is not None else "demo")
    if severity:
        parts.append(severity)
    return " | ".join(parts)


def draw_detections(
    image_bgr: np.ndarray,
    detections: list[Mapping],
    colors: Mapping[str, Iterable[int]] | None = None,
    severities: list[str | None] | None = None,
    demo: bool = False,
) -> np.ndarray:
    """Return a NEW image with boxes and labels drawn; the input is not modified."""
    canvas = image_bgr.copy()
    h, w = canvas.shape[:2]
    scale = max(0.45, min(1.4, max(h, w) / 1400))
    thickness = max(2, int(round(3 * scale)))
    font = cv2.FONT_HERSHEY_SIMPLEX

    for i, det in enumerate(detections):
        x1, y1, x2, y2 = (int(v) for v in det["bbox"])
        severity = severities[i] if severities and i < len(severities) else None
        color = _color_for(det["class_name"], colors)
        if demo:  # dashed-looking double outline for simulated boxes
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (255, 255, 255), thickness + 2)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

        label = format_label(det["class_name"], det.get("confidence"), severity, index=i + 1)
        (tw, th), base = cv2.getTextSize(label, font, 0.55 * scale, max(1, thickness - 1))
        ty = y1 - 6 if y1 - th - 10 > 0 else y1 + th + 10
        bg_top = ty - th - 6
        cv2.rectangle(canvas, (x1, bg_top), (min(w - 1, x1 + tw + 10), ty + base), color, -1)
        if severity in SEVERITY_COLORS_BGR:
            cv2.rectangle(canvas, (x1, ty + base), (min(w - 1, x1 + tw + 10), ty + base + 4), SEVERITY_COLORS_BGR[severity], -1)
        cv2.putText(canvas, label, (x1 + 5, ty - 2), font, 0.55 * scale, (255, 255, 255), max(1, thickness - 1), cv2.LINE_AA)

    if demo:
        banner = "DEMO MODE - SIMULATED DETECTIONS, NOT MODEL PREDICTIONS"
        fs = 0.5 * scale
        (tw, th), _ = cv2.getTextSize(banner, font, fs, 1)
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, 0), (w, th + 16), (40, 40, 40), -1)
        canvas = cv2.addWeighted(overlay, 0.75, canvas, 0.25, 0)
        cv2.putText(canvas, banner, (max(5, (w - tw) // 2), th + 8), font, fs, (0, 215, 255), 1, cv2.LINE_AA)
    return canvas
