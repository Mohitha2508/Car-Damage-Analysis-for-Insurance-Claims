"""Deterministic text templates for the AI assessment summary and disclaimers.

No generative model is used: the same inputs always produce the same text.
"""
from __future__ import annotations

from collections import Counter
from typing import Any

from src.assessment.cost_estimator import format_money

DISCLAIMERS = [
    "This is a PRELIMINARY, AI-assisted assessment. It is not a final claim decision.",
    "Severity levels are rule-based estimates from photographs and must be verified by a qualified human assessor.",
    "Repair costs are calculated from an illustrative, configurable rate card and are not an insurer-approved quotation.",
    "Approval or rejection of a claim can only be recorded by an authorised human reviewer.",
    "Hidden, mechanical or structural damage cannot be assessed from exterior photographs.",
]

DEMO_DISCLAIMER = (
    "DEMONSTRATION MODE: trained damage-detection weights were not available. Detections in this report "
    "are SIMULATED to demonstrate the workflow and are NOT predictions of an AI model."
)


def _join(items: list[str]) -> str:
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + " and " + items[-1]


def build_ai_summary(
    num_images: int,
    damages: list[dict[str, Any]],
    overall_severity: str,
    total: float | None,
    currency_symbol: str,
    detection_mode: str,
) -> str:
    """Compose the assessment summary from structured results."""
    parts: list[str] = []
    source = "simulated (demo-mode)" if detection_mode == "demo" else "AI model"
    if not damages:
        parts.append(
            f"{num_images} photo(s) were analysed and the {source} detection found no damaged regions above the "
            "configured confidence threshold."
        )
        parts.append("Absence of detections does not guarantee the vehicle is undamaged; manual inspection is recommended.")
        return " ".join(parts)

    types = Counter(d["class_name"] for d in damages)
    type_text = _join([f"{n} {name.lower()}{'' if n == 1 else ' regions'}" for name, n in types.most_common()])
    components = sorted({d.get("component") for d in damages if d.get("component")})
    parts.append(f"{num_images} photo(s) were analysed; {len(damages)} damaged region(s) were identified by {source} detection: {type_text}.")
    if components:
        parts.append(f"Affected components (heuristically inferred): {_join(components)}.")
    sev = Counter(d["severity"]["level"] if isinstance(d.get("severity"), dict) else d.get("severity") for d in damages)
    sev_text = _join([f"{sev[l]} {l}" for l in ("SEVERE", "MODERATE", "MINOR") if sev.get(l)])
    parts.append(f"Region severity breakdown: {sev_text}. Preliminary overall severity: {overall_severity}.")
    if total is not None:
        parts.append(f"Illustrative estimated repair cost: {format_money(total, currency_symbol)} including tax.")
    confs = [d.get("confidence") for d in damages if d.get("confidence") is not None]
    if confs:
        low = sum(1 for d in damages if (d.get("severity") or {}).get("low_confidence"))
        parts.append(f"Model confidence ranged from {min(confs) * 100:.0f}% to {max(confs) * 100:.0f}%" +
                     (f"; {low} low-confidence region(s) need particular attention." if low else "."))
    parts.append("Status: awaiting human review. This summary is not a claim decision.")
    return " ".join(parts)
