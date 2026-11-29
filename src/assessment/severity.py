"""Rule-based PRELIMINARY severity assessment.

Severity here is an explainable heuristic built from visual proxies (damage
class, relative box area, component). It is not a measurement of physical
damage and must be verified by a human assessor. Model confidence is used
only to flag uncertain detections - it never changes the severity score.
See configs/severity_rules.yaml for the documented assumptions.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from config import PATHS, SEVERITY_LEVELS, load_yaml

LEVEL_RANK = {lvl: i for i, lvl in enumerate(SEVERITY_LEVELS)}


@dataclass
class SeverityAssessment:
    level: str
    score: float
    reasons: list[str] = field(default_factory=list)
    needs_verification: bool = True   # always True: human verification is mandatory
    low_confidence: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class OverallSeverity:
    level: str
    reasons: list[str]
    counts: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@lru_cache(maxsize=4)
def _load_rules_cached(path: str, mtime: float) -> dict[str, Any]:
    return load_yaml(Path(path))


def load_rules(path: Path | None = None) -> dict[str, Any]:
    path = Path(path or PATHS.severity_rules)
    return _load_rules_cached(str(path), path.stat().st_mtime)


def max_level(a: str, b: str) -> str:
    return a if LEVEL_RANK[a] >= LEVEL_RANK[b] else b


def score_to_level(score: float, rules: dict[str, Any]) -> str:
    t = rules.get("thresholds", {})
    if score < float(t.get("minor_max", 2.5)):
        return "MINOR"
    if score < float(t.get("moderate_max", 4.25)):
        return "MODERATE"
    return "SEVERE"


def assess_detection(
    class_name: str,
    relative_area: float,
    confidence: float | None,
    component: str | None = None,
    rules: dict[str, Any] | None = None,
) -> SeverityAssessment:
    """Assess one detected region and explain every contributing factor."""
    rules = rules or load_rules()
    reasons: list[str] = []

    base = float(rules.get("class_base_score", {}).get(class_name, rules.get("default_base_score", 2.0)))
    reasons.append(f"Damage type '{class_name}' has a base score of {base:.2f}.")
    score = base

    ratio = max(0.0, min(1.0, float(relative_area or 0.0)))
    for band in rules.get("area_bands", []):
        if ratio <= float(band["max_ratio"]):
            add = float(band.get("add", 0))
            score += add
            reasons.append(
                f"Region covers {ratio * 100:.1f}% of the photo ({band.get('label', '')}): +{add:.2f}. "
                "Area is a weak proxy that depends on camera distance."
            )
            break

    if component:
        inc = float(rules.get("component_increment", {}).get(component, 0.0))
        if inc:
            score += inc
            reasons.append(f"Safety-relevant component '{component}': +{inc:.2f}.")

    level = score_to_level(score, rules)
    reasons.append(f"Total score {score:.2f} maps to {level}.")

    floor = rules.get("class_minimum_severity", {}).get(class_name)
    if floor and LEVEL_RANK[floor] > LEVEL_RANK[level]:
        level = floor
        reasons.append(f"'{class_name}' has a minimum severity of {floor}; raised to {floor}.")

    low_conf = False
    if confidence is None:
        reasons.append("No model confidence available (demo/simulated detection) - verify manually.")
    else:
        threshold = float(rules.get("low_confidence_threshold", 0.5))
        if confidence < threshold:
            low_conf = True
            reasons.append(
                f"Model confidence {confidence * 100:.0f}% is below {threshold * 100:.0f}%: the presence of this damage "
                "is uncertain. (Confidence does not indicate severity.)"
            )
    reasons.append("Preliminary AI-assisted assessment - requires verification by a human assessor.")
    return SeverityAssessment(level=level, score=round(score, 2), reasons=reasons, low_confidence=low_conf)


def assess_overall(levels: list[str], rules: dict[str, Any] | None = None) -> OverallSeverity:
    """Combine region severities into a claim-level preliminary severity."""
    rules = rules or load_rules()
    counts = {lvl: levels.count(lvl) for lvl in SEVERITY_LEVELS}
    if not levels:
        return OverallSeverity("NONE", ["No damaged regions were detected in the submitted photos."], counts)

    worst = "MINOR"
    for lvl in levels:
        worst = max_level(worst, lvl)
    reasons = [f"Worst individual region is {worst} ({len(levels)} region(s) detected)."]
    esc = rules.get("escalation", {})
    n = len(levels)
    if worst == "MINOR" and n >= int(esc.get("minor_to_moderate_count", 3)):
        worst = "MODERATE"
        reasons.append(f"{n} separate damaged regions suggest a wider incident: escalated to MODERATE.")
    elif worst == "MODERATE" and counts["MODERATE"] >= int(esc.get("moderate_to_severe_count", 3)):
        worst = "SEVERE"
        reasons.append(f"{counts['MODERATE']} separate MODERATE regions suggest extensive damage: escalated to SEVERE.")
    reasons.append("The same damage photographed from several angles may be counted more than once.")
    return OverallSeverity(worst, reasons, counts)
