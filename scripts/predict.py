"""Run damage detection on images from the command line.

Prints structured JSON per image and writes annotated copies (originals are
never modified). Clearly reports demo mode when trained weights are missing.

Examples:
  .venv\\Scripts\\python scripts\\predict.py assets\\sample_images\\sample_front_headlight_bumper.jpg
  .venv\\Scripts\\python scripts\\predict.py path\\to\\folder --weights models\\best.pt --conf 0.3 --out outputs\\predictions
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import PATHS, model_config  # noqa: E402
from src.assessment.damage_analysis import analyze_detections  # noqa: E402
from src.detection.annotation import draw_detections  # noqa: E402
from src.detection.detector import DamageDetector  # noqa: E402
from src.detection.preprocessing import prepare_image  # noqa: E402
from src.utils.image_utils import save_bgr  # noqa: E402
from src.utils.validators import validate_image_bytes  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source", type=Path, help="image file or folder")
    p.add_argument("--weights", default=None)
    p.add_argument("--conf", type=float, default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--view", default="Unknown", help="Front | Rear | Left Side | Right Side | Unknown")
    p.add_argument("--out", type=Path, default=PATHS.outputs / "predictions")
    args = p.parse_args()

    cfg = dict(model_config())
    for key, val in (("weights", args.weights), ("confidence_threshold", args.conf), ("device", args.device)):
        if val is not None:
            cfg[key] = val
    detector = DamageDetector(cfg)
    print(f"Mode: {detector.mode.upper()} - {detector.status.reason} (device {detector.status.device})", file=sys.stderr)

    files = [args.source] if args.source.is_file() else sorted(
        f for f in args.source.rglob("*") if f.suffix.lower() in (".jpg", ".jpeg", ".png"))
    out_dir = args.out / datetime.now().strftime("%Y%m%d_%H%M%S")
    results = []
    for f in files:
        data = f.read_bytes()
        check = validate_image_bytes(data, f.name)
        if not check.ok:
            results.append({"file": f.name, "error": check.message})
            continue
        prepared = prepare_image(data, int(cfg.get("max_working_side", 1920)))
        res = detector.predict(prepared.working_bgr, image_key=prepared.sha256)
        dets = [d.to_dict() for d in res.detections]
        analyzed = analyze_detections(dets, res.image_width, res.image_height, args.view)
        annotated = draw_detections(prepared.working_bgr, dets, detector.colors, [a.severity.level for a in analyzed], res.is_demo)
        out_path = save_bgr(annotated, out_dir / f"{f.stem}_annotated.jpg")
        entry = res.to_dict()
        entry.update(file=f.name, annotated=str(out_path),
                     analysis=[{"class_name": a.class_name, "component": a.component, "severity": a.severity.level,
                                "reasons": a.severity.reasons} for a in analyzed])
        results.append(entry)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
