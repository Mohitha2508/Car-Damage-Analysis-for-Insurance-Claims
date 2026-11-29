"""Per-detection damage analysis: component inference + severity.

The detector reports damage *types*; it does not segment vehicle parts. The
damaged component is therefore INFERRED heuristically from the damage type,
the photo view chosen by the user (front/rear/side) and the box position.
Every inference records its basis so a reviewer can correct it.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Mapping

from src.assessment.severity import SeverityAssessment, assess_detection


@dataclass
class AnalyzedDamage:
    index: int
    class_name: str
    confidence: float | None
    bbox: list[int]
    relative_area: float
    source: str
    component: str
    component_basis: str
    severity: SeverityAssessment
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["severity"] = self.severity.to_dict()
        return d


def infer_component(class_name: str, bbox: list[int] | tuple, image_w: int, image_h: int, view: str = "Unknown") -> tuple[str, str]:
    """Return (component, basis). Heuristic - documented and overridable."""
    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) / 2 / max(1, image_w)
    cy = (y1 + y2) / 2 / max(1, image_h)
    view = view or "Unknown"
    side = view in ("Left Side", "Right Side")

    if class_name == "Broken Headlight":
        if view == "Rear":
            return "Tail Light Assembly", "Lamp damage on a rear-view photo"
        return "Headlight Assembly", "Lamp damage (front or unspecified view)"
    if class_name == "Broken Glass":
        if view == "Rear":
            return "Rear Windshield", "Glass damage on a rear-view photo"
        if side:
            return "Side Window Glass", "Glass damage on a side-view photo"
        return "Windshield", "Glass damage (front or unspecified view)"
    if class_name == "Bumper Damage":
        if view == "Rear":
            return "Rear Bumper", "Bumper damage on a rear-view photo"
        return "Front Bumper", "Bumper damage (front or unspecified view)"

    pos = f"box centre at {cx * 100:.0f}% across, {cy * 100:.0f}% down"
    if view == "Front":
        return ("Front Bumper", f"Front view, lower region ({pos})") if cy >= 0.62 else ("Bonnet / Hood", f"Front view, upper region ({pos})")
    if view == "Rear":
        return ("Rear Bumper", f"Rear view, lower region ({pos})") if cy >= 0.62 else ("Boot Lid / Tailgate", f"Rear view, upper region ({pos})")
    if side:
        if cy >= 0.75:
            return "Side Sill / Lower Panel", f"Side view, bottom region ({pos})"
        if cy < 0.30:
            return "Roof Panel", f"Side view, top region ({pos})"
        if cx < 0.28 or cx > 0.72:
            return "Fender / Quarter Panel", f"Side view, end region ({pos})"
        return "Door Panel", f"Side view, middle region ({pos})"
    return "Body Panel (unspecified)", "Photo view not specified - component could not be inferred"


def analyze_detections(
    detections: list[Mapping[str, Any]],
    image_w: int,
    image_h: int,
    view: str = "Unknown",
    rules: dict[str, Any] | None = None,
) -> list[AnalyzedDamage]:
    analyzed = []
    for i, det in enumerate(detections, start=1):
        component, basis = infer_component(det["class_name"], det["bbox"], image_w, image_h, view)
        sev = assess_detection(det["class_name"], det.get("relative_area", 0.0), det.get("confidence"), component, rules)
        analyzed.append(AnalyzedDamage(
            index=i,
            class_name=det["class_name"],
            confidence=det.get("confidence"),
            bbox=[int(v) for v in det["bbox"]],
            relative_area=float(det.get("relative_area", 0.0)),
            source=det.get("source", "model"),
            component=component,
            component_basis=basis,
            severity=sev,
        ))
    return analyzed
