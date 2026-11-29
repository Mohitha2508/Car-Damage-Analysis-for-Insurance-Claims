"""Configurable rule-based repair cost estimation.

All prices come from configs/pricing.yaml (ILLUSTRATIVE demonstration values).
Estimates are preliminary and are not insurer-approved repair quotations.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from config import PATHS, load_yaml

GENERIC_COMPONENT = "Body Panel (unspecified)"
ACTION_REPAIR = "Repair"
ACTION_REPLACE = "Replace"
ACTION_COVERED = "Covered by replacement"

DISCLAIMER = (
    "Preliminary estimate generated from an illustrative, configurable rate card. It is not an "
    "insurer-approved quotation; final costs require physical inspection by a qualified assessor."
)


@dataclass
class CostLine:
    damage_ref: str                  # e.g. "IMG1-#2"
    component: str
    damage_type: str
    severity: str
    action: str
    repair_cost: float = 0.0
    replacement_cost: float = 0.0
    labour_hours: float = 0.0
    labour_cost: float = 0.0
    paint_cost: float = 0.0
    notes: list[str] = field(default_factory=list)

    @property
    def total(self) -> float:
        return round(self.repair_cost + self.replacement_cost + self.labour_cost + self.paint_cost, 2)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["total"] = self.total
        return d


@dataclass
class CostEstimate:
    lines: list[CostLine]
    currency: str
    currency_symbol: str
    tax_rate: float
    tax_label: str
    pricing_version: str
    disclaimer: str = DISCLAIMER

    @property
    def parts_and_repair(self) -> float:
        return round(sum(l.repair_cost + l.replacement_cost + l.paint_cost for l in self.lines), 2)

    @property
    def labour(self) -> float:
        return round(sum(l.labour_cost for l in self.lines), 2)

    @property
    def subtotal(self) -> float:
        return round(sum(l.total for l in self.lines), 2)

    @property
    def tax(self) -> float:
        return round(self.subtotal * self.tax_rate, 2)

    @property
    def total(self) -> float:
        return round(self.subtotal + self.tax, 2)

    def to_dict(self) -> dict[str, Any]:
        return {
            "lines": [l.to_dict() for l in self.lines],
            "currency": self.currency,
            "currency_symbol": self.currency_symbol,
            "tax_rate": self.tax_rate,
            "tax_label": self.tax_label,
            "pricing_version": self.pricing_version,
            "parts_and_repair": self.parts_and_repair,
            "labour": self.labour,
            "subtotal": self.subtotal,
            "tax": self.tax,
            "total": self.total,
            "disclaimer": self.disclaimer,
        }


def load_pricing(path: Path | None = None) -> dict[str, Any]:
    """Load the rate card fresh each time so edits apply without a restart."""
    pricing = load_yaml(Path(path or PATHS.pricing))
    validate_pricing(pricing)
    return pricing


def validate_pricing(pricing: dict[str, Any]) -> None:
    if "components" not in pricing or not pricing["components"]:
        raise ValueError("pricing.yaml must define at least one component")
    if float(pricing.get("labour_rate_per_hour", -1)) < 0:
        raise ValueError("labour_rate_per_hour must be >= 0")
    if not 0 <= float(pricing.get("tax_rate", 0)) < 1:
        raise ValueError("tax_rate must be between 0 and 1")
    for name, comp in pricing["components"].items():
        for key in ("repair", "repair_hours"):
            for sev in ("MINOR", "MODERATE", "SEVERE"):
                if float(comp.get(key, {}).get(sev, -1)) < 0:
                    raise ValueError(f"pricing component '{name}' is missing {key}.{sev}")


def estimate_line(component: str, damage_type: str, severity: str, pricing: dict[str, Any], damage_ref: str = "") -> CostLine:
    comps = pricing["components"]
    notes: list[str] = []
    if component not in comps:
        notes.append(f"No rate for '{component}'; generic body-panel rates used.")
        component_key = GENERIC_COMPONENT if GENERIC_COMPONENT in comps else next(iter(comps))
    else:
        component_key = component
    comp = comps[component_key]
    rule = pricing.get("damage_rules", {}).get(damage_type) or pricing.get("default_damage_rule", {})
    rate = float(pricing.get("labour_rate_per_hour", 0))

    replaceable = comp.get("replacement") not in (None, 0)
    if severity in rule.get("replace_at", []) and replaceable:
        hours = float(comp.get("replace_hours", 0))
        line = CostLine(damage_ref, component, damage_type, severity, ACTION_REPLACE,
                        replacement_cost=float(comp["replacement"]), labour_hours=hours, labour_cost=round(hours * rate, 2))
        if rule.get("paint") and comp.get("paint"):
            line.paint_cost = float(comp["paint"])
            notes.append("Replacement part requires refinishing.")
        notes.append(f"{severity} {damage_type.lower()} on this component is normally replaced.")
    else:
        factor = float(rule.get("repair_factor", 1.0))
        hours = float(comp["repair_hours"][severity]) * factor
        line = CostLine(damage_ref, component, damage_type, severity, ACTION_REPAIR,
                        repair_cost=round(float(comp["repair"][severity]) * factor, 2),
                        labour_hours=round(hours, 2), labour_cost=round(hours * rate, 2))
        if rule.get("paint"):
            line.paint_cost = float(comp.get("paint", pricing.get("paint_cost_default", 0)) or 0)
        if severity in rule.get("replace_at", []) and not replaceable:
            notes.append("Component is not replaceable as a single part; extended repair assumed.")
    line.notes = notes
    return line


def consolidate(lines: list[CostLine]) -> list[CostLine]:
    """Avoid double-charging the same component.

    * If a component is replaced, other damage lines on it are covered.
    * Paint/refinish is charged once per component.
    """
    replaced = {l.component for l in lines if l.action == ACTION_REPLACE}
    painted: set[str] = set()
    for line in lines:
        if line.component in replaced and line.action != ACTION_REPLACE:
            line.action = ACTION_COVERED
            line.repair_cost = line.labour_cost = line.labour_hours = line.paint_cost = 0.0
            line.notes.append("Component is being replaced; no separate repair charged.")
            continue
        if line.paint_cost:
            if line.component in painted:
                line.paint_cost = 0.0
                line.notes.append("Refinish already charged for this component.")
            else:
                painted.add(line.component)
    # Only one replacement charge per component.
    seen_replacements: set[str] = set()
    for line in lines:
        if line.action == ACTION_REPLACE:
            if line.component in seen_replacements:
                line.action = ACTION_COVERED
                line.replacement_cost = line.labour_cost = line.labour_hours = line.paint_cost = 0.0
                line.notes.append("Replacement already charged for this component.")
            seen_replacements.add(line.component)
    return lines


def estimate_claim(items: list[dict[str, str]], pricing: dict[str, Any] | None = None) -> CostEstimate:
    """``items``: dicts with keys component, damage_type, severity, damage_ref."""
    pricing = pricing or load_pricing()
    lines = [estimate_line(i["component"], i["damage_type"], i["severity"], pricing, i.get("damage_ref", "")) for i in items]
    return CostEstimate(
        lines=consolidate(lines),
        currency=str(pricing.get("currency", "INR")),
        currency_symbol=str(pricing.get("currency_symbol", "₹")),
        tax_rate=float(pricing.get("tax_rate", 0.0)),
        tax_label=str(pricing.get("tax_label", "Tax")),
        pricing_version=str(pricing.get("version", "unversioned")),
    )


def format_money(amount: float, symbol: str = "₹") -> str:
    """Indian digit grouping, e.g. 1234567.5 -> ₹12,34,567.50."""
    negative = amount < 0
    whole, frac = f"{abs(amount):.2f}".split(".")
    if len(whole) > 3:
        head, tail = whole[:-3], whole[-3:]
        groups = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        if head:
            groups.insert(0, head)
        whole = ",".join(groups + [tail])
    return f"{'-' if negative else ''}{symbol}{whole}.{frac}"
