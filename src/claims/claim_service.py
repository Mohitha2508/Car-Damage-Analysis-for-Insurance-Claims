"""Claim workflow orchestration: validate -> store -> detect -> assess -> estimate -> persist.

The AI pipeline only ever creates claims in 'Pending Review'. Status changes
require an authenticated human ``Reviewer`` object.
"""
from __future__ import annotations

import shutil
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from config import CLAIM_STATUSES, FINAL_STATUSES, PATHS, UPLOADS, VEHICLE_VIEWS, model_config
from src.assessment.cost_estimator import estimate_claim, load_pricing
from src.assessment.damage_analysis import analyze_detections
from src.assessment.severity import assess_overall, load_rules
from src.claims.auth import Reviewer
from src.claims.claim_id import generate_unique_claim_id
from src.database.repository import ClaimRepository, now_iso
from src.database.schema import initialize_database
from src.detection.annotation import draw_detections
from src.detection.detector import DamageDetector
from src.detection.preprocessing import prepare_image
from src.reporting.report_templates import build_ai_summary
from src.utils.image_utils import save_bgr
from src.utils.logger import get_logger
from src.utils.validators import (ValidationError, clean_text, normalize_registration, safe_join,
                                  sanitize_filename, validate_image_bytes, validate_year)

log = get_logger("claims")

# Allowed status transitions for human reviewers.
TRANSITIONS = {
    "Pending Review": {"Under Review", "Approved", "Rejected"},
    "Under Review": {"Pending Review", "Approved", "Rejected"},
    "Approved": {"Under Review"},   # re-open only
    "Rejected": {"Under Review"},   # re-open only
}


@dataclass
class ClaimForm:
    claimant_name: str | None = None
    policy_number: str | None = None
    incident_date: str | None = None
    incident_description: str | None = None
    registration_number: str | None = None
    manufacturer: str | None = None
    model: str | None = None
    manufacture_year: int | str | None = None
    color: str | None = None

    def cleaned(self) -> dict[str, Any]:
        return {
            "claimant_name": clean_text(self.claimant_name, 100, "Claimant name"),
            "policy_number": clean_text(self.policy_number, 40, "Policy number"),
            "incident_date": clean_text(self.incident_date, 10, "Incident date"),
            "incident_description": clean_text(self.incident_description, 1000, "Incident description"),
            "registration_number": normalize_registration(self.registration_number),
            "manufacturer": clean_text(self.manufacturer, 60, "Manufacturer"),
            "model": clean_text(self.model, 60, "Model"),
            "manufacture_year": validate_year(self.manufacture_year),
            "color": clean_text(self.color, 30, "Colour"),
        }


@dataclass
class UploadedImage:
    filename: str
    data: bytes
    view: str = "Unknown"


@dataclass
class InspectionOutcome:
    claim_id: str
    detection_mode: str
    num_images: int
    num_damages: int
    overall_severity: str
    total: float
    warnings: list[str] = field(default_factory=list)


class ClaimService:
    def __init__(self, db_path: Path | str | None = None, storage_dir: Path | None = None, outputs_dir: Path | None = None):
        self.db_path = db_path
        self.repo = ClaimRepository(db_path)
        self.uploads_dir = Path(storage_dir) / "uploads" if storage_dir else PATHS.uploads
        self.annotated_dir = Path(outputs_dir) / "annotated" if outputs_dir else PATHS.annotated
        self.reports_dir = Path(outputs_dir) / "reports" if outputs_dir else PATHS.reports
        for d in (self.uploads_dir, self.annotated_dir, self.reports_dir):
            d.mkdir(parents=True, exist_ok=True)
        initialize_database(db_path)

    # ------------------------------------------------------------- paths
    def original_path(self, stored_rel: str) -> Path:
        return safe_join(self.uploads_dir, *Path(stored_rel).parts)

    def annotated_path(self, rel: str) -> Path:
        return safe_join(self.annotated_dir, *Path(rel).parts)

    # ------------------------------------------------------------- inspection
    def validate_uploads(self, images: list[UploadedImage]) -> list[str]:
        errors = []
        if not images:
            errors.append("Please upload at least one vehicle photograph.")
        if len(images) > UPLOADS.max_files_per_claim:
            errors.append(f"At most {UPLOADS.max_files_per_claim} photos can be submitted per claim.")
        for img in images:
            res = validate_image_bytes(img.data, img.filename)
            if not res.ok:
                errors.append(f"{sanitize_filename(img.filename)}: {res.message}")
            if img.view not in VEHICLE_VIEWS:
                errors.append(f"{sanitize_filename(img.filename)}: invalid photo view '{img.view}'.")
        return errors

    def run_inspection(
        self,
        form: ClaimForm,
        images: list[UploadedImage],
        detector: DamageDetector,
        is_sample: bool = False,
        progress: Callable[[float, str], None] | None = None,
        created_at: str | None = None,
    ) -> InspectionOutcome:
        """Run the full pipeline. ``created_at`` may only be overridden for sample data."""
        if created_at and not is_sample:
            raise ValueError("created_at can only be overridden for sample records")
        progress = progress or (lambda *_: None)
        fields = form.cleaned()  # raises ValidationError
        errors = self.validate_uploads(images)
        if errors:
            raise ValidationError("\n".join(errors))

        rules, pricing = load_rules(), load_pricing()
        cfg = model_config()
        claim_id = generate_unique_claim_id(self.repo.claim_exists, datetime.fromisoformat(created_at) if created_at else None)
        upload_dir = safe_join(self.uploads_dir, claim_id)
        annotated_dir = safe_join(self.annotated_dir, claim_id)
        created: list[Path] = [upload_dir, annotated_dir]
        upload_dir.mkdir(parents=True, exist_ok=False)
        annotated_dir.mkdir(parents=True, exist_ok=True)

        try:
            inspections, all_damages, warnings = [], [], []
            for n, img in enumerate(images, start=1):
                progress((n - 1) / len(images), f"Analysing photo {n} of {len(images)}…")
                prepared = prepare_image(img.data, int(cfg.get("max_working_side", 1920)))
                # Store the ORIGINAL bytes untouched under a generated, safe name.
                ext = Path(sanitize_filename(img.filename)).suffix.lower() or ".jpg"
                stored_name = f"img{n:02d}_{uuid.uuid4().hex[:10]}{ext}"
                stored = safe_join(upload_dir, stored_name)
                stored.write_bytes(img.data)

                result = detector.predict(prepared.working_bgr, image_key=prepared.sha256)
                warnings.extend(w for w in result.warnings if w not in warnings)
                det_dicts = [d.to_dict() for d in result.detections]
                analyzed = analyze_detections(det_dicts, result.image_width, result.image_height, img.view, rules)
                annotated = draw_detections(prepared.working_bgr, det_dicts, detector.colors,
                                            [a.severity.level for a in analyzed], demo=result.is_demo)
                annotated_name = f"img{n:02d}_annotated.jpg"
                save_bgr(annotated, safe_join(annotated_dir, annotated_name))

                damages = [a.to_dict() for a in analyzed]
                for d in damages:
                    d["image_index"] = n
                all_damages.extend(damages)
                inspections.append({
                    "image_index": n,
                    "original_filename": sanitize_filename(img.filename),
                    "stored_path": f"{claim_id}/{stored_name}",
                    "annotated_path": f"{claim_id}/{annotated_name}",
                    "photo_view": img.view,
                    "image_sha256": prepared.sha256,
                    "width": prepared.width,
                    "height": prepared.height,
                    "original_width": prepared.original_width,
                    "original_height": prepared.original_height,
                    "inference_mode": result.mode,
                    "model_name": result.model_name,
                    "device": result.device,
                    "inference_ms": round(result.inference_ms, 2),
                    "damages": damages,
                })

            progress(0.95, "Estimating repair costs…")
            overall = assess_overall([d["severity"]["level"] for d in all_damages], rules)
            cost = estimate_claim([
                {"component": d["component"], "damage_type": d["class_name"], "severity": d["severity"]["level"],
                 "damage_ref": f"IMG{d['image_index']}-#{d['index']}"}
                for d in all_damages
            ], pricing)
            mode = "demo" if any(i["inference_mode"] == "demo" for i in inspections) else "model"
            summary = build_ai_summary(len(images), all_damages, overall.level, cost.total if all_damages else 0.0,
                                       cost.currency_symbol, mode)
            bundle = {
                "claim": {
                    "claim_id": claim_id,
                    "claimant_name": fields["claimant_name"],
                    "policy_number": fields["policy_number"],
                    "incident_date": fields["incident_date"],
                    "incident_description": fields["incident_description"],
                    "detection_mode": mode,
                    "overall_severity": overall.level,
                    "severity_reasons": overall.reasons,
                    "ai_summary": summary,
                    "is_sample": is_sample,
                    "created_at": created_at or now_iso(),
                },
                "vehicle": {k: fields[k] for k in ("registration_number", "manufacturer", "model", "manufacture_year", "color")},
                "inspections": inspections,
                "cost": cost.to_dict(),
            }
            self.repo.insert_claim(bundle)
            progress(1.0, "Analysis complete.")
            log.info("Claim %s created: %d image(s), %d damage(s), mode=%s", claim_id, len(images), len(all_damages), mode)
            return InspectionOutcome(claim_id, mode, len(images), len(all_damages), overall.level, cost.total, warnings)
        except Exception:
            log.exception("Inspection failed; cleaning up files for %s", claim_id)
            for p in created:
                shutil.rmtree(p, ignore_errors=True)
            raise

    # ------------------------------------------------------------- queries
    def get_claim(self, claim_id: str) -> dict[str, Any] | None:
        return self.repo.get_claim(claim_id)

    def list_claims(self, **kwargs) -> list[dict[str, Any]]:
        return self.repo.list_claims(**kwargs)

    # ------------------------------------------------------------- review
    def update_status(self, claim_id: str, new_status: str, reviewer: Reviewer, notes: str | None = None) -> dict[str, Any]:
        """Change claim status. Only an authenticated human reviewer can do this."""
        if not isinstance(reviewer, Reviewer):
            raise PermissionError("Only an authenticated human reviewer can change a claim status.")
        if new_status not in CLAIM_STATUSES:
            raise ValidationError(f"Unknown status '{new_status}'.")
        claim = self.repo.get_claim(claim_id)
        if claim is None:
            raise ValidationError(f"Claim {claim_id} was not found.")
        current = claim["status"]
        if new_status == current:
            raise ValidationError(f"Claim is already '{current}'.")
        if new_status not in TRANSITIONS[current]:
            raise ValidationError(f"Cannot move a claim from '{current}' to '{new_status}'.")
        notes = clean_text(notes, 1000, "Review notes")
        if new_status in FINAL_STATUSES and not notes:
            raise ValidationError("Review notes are required to approve or reject a claim.")
        log.info("Claim %s: %s -> %s by %s", claim_id, current, new_status, reviewer.username)
        return self.repo.update_status(claim_id, new_status, f"{reviewer.display_name} ({reviewer.username})", notes)

    def delete_claim(self, claim_id: str, confirmation: str, reviewer: Reviewer) -> bool:
        if not isinstance(reviewer, Reviewer):
            raise PermissionError("Only an authenticated reviewer can delete claims.")
        deleted = self.repo.delete_claim(claim_id, confirmation)
        if deleted:
            for base in (self.uploads_dir, self.annotated_dir):
                shutil.rmtree(safe_join(base, claim_id), ignore_errors=True)
            for report in self.reports_dir.glob(f"{claim_id}_*.pdf"):
                report.unlink(missing_ok=True)
            log.info("Claim %s deleted by %s", claim_id, reviewer.username)
        return deleted

    # ------------------------------------------------------------- report
    def generate_report(self, claim_id: str) -> Path:
        from src.reporting.pdf_generator import generate_claim_report

        claim = self.repo.get_claim(claim_id)
        if claim is None:
            raise ValidationError(f"Claim {claim_id} was not found.")
        return generate_claim_report(claim, self, self.reports_dir)
