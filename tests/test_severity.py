from src.assessment.damage_analysis import analyze_detections, infer_component
from src.assessment.severity import assess_detection, assess_overall, load_rules


def test_small_scratch_is_minor_with_reasons():
    s = assess_detection("Scratch", 0.01, 0.9)
    assert s.level == "MINOR" and s.needs_verification
    assert any("base score" in r for r in s.reasons)
    assert any("human assessor" in r for r in s.reasons)


def test_larger_area_increases_severity():
    small = assess_detection("Dent", 0.01, 0.9)
    large = assess_detection("Dent", 0.25, 0.9)
    assert large.score > small.score
    assert small.level == "MINOR" and large.level in ("MODERATE", "SEVERE")


def test_collision_damage_large_is_severe_and_glass_has_floor():
    assert assess_detection("Collision Damage", 0.3, 0.8).level == "SEVERE"
    glass = assess_detection("Broken Glass", 0.001, 0.8)
    assert glass.level in ("MODERATE", "SEVERE")


def test_confidence_does_not_change_score_only_flags():
    hi = assess_detection("Dent", 0.05, 0.95)
    lo = assess_detection("Dent", 0.05, 0.30)
    assert hi.score == lo.score and hi.level == lo.level
    assert lo.low_confidence and not hi.low_confidence


def test_demo_detection_without_confidence():
    s = assess_detection("Scratch", 0.05, None)
    assert not s.low_confidence and any("demo" in r for r in s.reasons)


def test_unknown_class_uses_default_score():
    rules = load_rules()
    s = assess_detection("Tyre Damage", 0.0, 0.9, rules=rules)
    assert s.score == rules["default_base_score"]


def test_overall_escalation_and_empty():
    assert assess_overall([]).level == "NONE"
    assert assess_overall(["MINOR"]).level == "MINOR"
    assert assess_overall(["MINOR", "MINOR", "MINOR"]).level == "MODERATE"
    assert assess_overall(["MODERATE"] * 3).level == "SEVERE"
    # many minor regions plus one moderate is not escalated to SEVERE
    assert assess_overall(["MODERATE"] + ["MINOR"] * 4).level == "MODERATE"
    assert assess_overall(["MINOR", "SEVERE"]).level == "SEVERE"


def test_component_inference():
    assert infer_component("Broken Headlight", [0, 0, 10, 10], 100, 100, "Rear")[0] == "Tail Light Assembly"
    assert infer_component("Broken Glass", [0, 0, 10, 10], 100, 100, "Left Side")[0] == "Side Window Glass"
    assert infer_component("Dent", [40, 70, 60, 90], 100, 100, "Front")[0] == "Front Bumper"
    assert infer_component("Dent", [40, 40, 60, 60], 100, 100, "Right Side")[0] == "Door Panel"
    assert infer_component("Scratch", [40, 40, 60, 60], 100, 100, "Unknown")[0] == "Body Panel (unspecified)"


def test_analyze_detections_attaches_component_and_severity():
    dets = [{"class_name": "Bumper Damage", "bbox": [0, 300, 200, 400], "confidence": 0.7, "relative_area": 0.1, "source": "model"}]
    out = analyze_detections(dets, 400, 400, "Rear")
    assert out[0].component == "Rear Bumper" and out[0].severity.level in ("MODERATE", "SEVERE")
    assert out[0].to_dict()["severity"]["reasons"]
