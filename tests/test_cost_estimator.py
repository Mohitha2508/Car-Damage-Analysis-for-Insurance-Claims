import pytest

from src.assessment.cost_estimator import (ACTION_COVERED, ACTION_REPAIR, ACTION_REPLACE, estimate_claim, estimate_line,
                                           format_money, load_pricing, validate_pricing)

PRICING = {
    "version": "test",
    "currency": "INR",
    "currency_symbol": "₹",
    "labour_rate_per_hour": 1000,
    "tax_rate": 0.10,
    "components": {
        "Door Panel": {"repair": {"MINOR": 1000, "MODERATE": 2000, "SEVERE": 3000}, "replacement": 20000,
                       "repair_hours": {"MINOR": 1, "MODERATE": 2, "SEVERE": 3}, "replace_hours": 4, "paint": 500},
        "Body Panel (unspecified)": {"repair": {"MINOR": 100, "MODERATE": 200, "SEVERE": 300}, "replacement": None,
                                     "repair_hours": {"MINOR": 1, "MODERATE": 1, "SEVERE": 1}, "replace_hours": 0, "paint": 50},
    },
    "damage_rules": {"Dent": {"replace_at": ["SEVERE"], "paint": True, "repair_factor": 1.0},
                     "Scratch": {"replace_at": [], "paint": True, "repair_factor": 0.5}},
    "default_damage_rule": {"replace_at": ["SEVERE"], "paint": True, "repair_factor": 1.0},
}


def test_repair_line_calculation():
    line = estimate_line("Door Panel", "Dent", "MODERATE", PRICING)
    assert line.action == ACTION_REPAIR
    assert line.repair_cost == 2000 and line.labour_hours == 2 and line.labour_cost == 2000 and line.paint_cost == 500
    assert line.total == 4500


def test_repair_factor_applies():
    line = estimate_line("Door Panel", "Scratch", "MINOR", PRICING)
    assert line.repair_cost == 500 and line.labour_cost == 500 and line.total == 1500


def test_severe_dent_replaces_part():
    line = estimate_line("Door Panel", "Dent", "SEVERE", PRICING)
    assert line.action == ACTION_REPLACE and line.replacement_cost == 20000 and line.labour_cost == 4000
    assert line.repair_cost == 0 and line.total == 24500


def test_unknown_component_falls_back_to_generic():
    line = estimate_line("Spoiler", "Dent", "MINOR", PRICING)
    assert line.repair_cost == 100 and any("generic" in n for n in line.notes)


def test_claim_totals_tax_and_consolidation():
    est = estimate_claim([
        {"component": "Door Panel", "damage_type": "Dent", "severity": "SEVERE", "damage_ref": "IMG1-#1"},
        {"component": "Door Panel", "damage_type": "Scratch", "severity": "MINOR", "damage_ref": "IMG1-#2"},
        {"component": "Body Panel (unspecified)", "damage_type": "Scratch", "severity": "MINOR", "damage_ref": "IMG2-#1"},
        {"component": "Body Panel (unspecified)", "damage_type": "Dent", "severity": "MINOR", "damage_ref": "IMG2-#2"},
    ], PRICING)
    actions = [l.action for l in est.lines]
    assert actions[1] == ACTION_COVERED and est.lines[1].total == 0  # covered by door replacement
    assert est.lines[3].paint_cost == 0                               # paint charged once per component
    expected_sub = 24500 + 0 + (50 + 500 + 50) + (100 + 1000)
    assert est.subtotal == pytest.approx(expected_sub)
    assert est.tax == pytest.approx(expected_sub * 0.10)
    assert est.total == pytest.approx(expected_sub * 1.10)
    d = est.to_dict()
    assert d["currency"] == "INR" and len(d["lines"]) == 4 and "not an insurer-approved" in d["disclaimer"]


def test_empty_claim_costs_zero():
    est = estimate_claim([], PRICING)
    assert est.total == 0 and est.lines == []


def test_shipped_pricing_file_is_valid():
    pricing = load_pricing()
    assert pricing["currency"] == "INR"
    for sev in ("MINOR", "MODERATE", "SEVERE"):
        assert estimate_line("Front Bumper", "Bumper Damage", sev, pricing).total > 0


def test_invalid_pricing_rejected():
    with pytest.raises(ValueError):
        validate_pricing({"components": {}})
    with pytest.raises(ValueError):
        validate_pricing({**PRICING, "tax_rate": 1.5})


def test_indian_money_format():
    assert format_money(1234567.5) == "₹12,34,567.50"
    assert format_money(999) == "₹999.00"
    assert format_money(100000, "INR ") == "INR 1,00,000.00"
