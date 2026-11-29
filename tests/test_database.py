from datetime import date

import pytest

from src.claims.auth import Reviewer, authenticate, create_reviewer, hash_password, verify_password
from src.claims.claim_id import generate_claim_id, generate_unique_claim_id
from src.claims.claim_service import ClaimForm, UploadedImage
from src.database.connection import DatabaseError
from src.detection.detector import DamageDetector
from src.utils.validators import ValidationError, is_valid_claim_id
from tests.conftest import make_image_bytes

NAMES = ["scratch", "dent", "crack", "broken headlight", "broken glass", "bumper damage", "paint damage", "collision damage"]
PASSWORD = "a-test-only-passphrase"


@pytest.fixture
def detector(model_cfg, fake_backend_cls):
    outputs = [([50, 300, 250, 420], 0.88, 1), ([400, 100, 600, 200], 0.35, 0)]
    return DamageDetector(model_cfg, backend=fake_backend_cls(NAMES, outputs))


@pytest.fixture
def reviewer(tmp_service):
    create_reviewer("reviewer1", PASSWORD, "Test Reviewer", db_path=tmp_service.db_path)
    who = authenticate("reviewer1", PASSWORD, db_path=tmp_service.db_path)
    assert who is not None
    return who


def _run(service, detector, reg="TN 09 AB 1234", n_images=2):
    form = ClaimForm(claimant_name="Test", registration_number=reg, manufacturer="Tata", model="Nexon", manufacture_year=2023)
    imgs = [UploadedImage(f"photo{i}.jpg", make_image_bytes("JPEG", color=(100 + i, 120, 140)), "Front") for i in range(n_images)]
    return service.run_inspection(form, imgs, detector)


def test_claim_id_generation_is_unique_and_formatted():
    ids = {generate_claim_id() for _ in range(200)}
    assert len(ids) == 200 and all(is_valid_claim_id(i) for i in ids)
    taken = {"x"}
    assert generate_unique_claim_id(lambda c: c in taken) not in taken


def test_insert_and_retrieve_full_claim(tmp_service, detector):
    out = _run(tmp_service, detector)
    assert out.num_images == 2 and out.num_damages == 4 and out.detection_mode == "model"
    claim = tmp_service.get_claim(out.claim_id)
    assert claim["status"] == "Pending Review"  # AI never decides
    assert claim["vehicle"]["registration_number"] == "TN 09 AB 1234"
    assert len(claim["inspections"]) == 2
    d = claim["inspections"][0]["damages"][0]
    assert d["class_name"] == "Dent" and d["confidence"] == pytest.approx(0.88) and d["severity_reasons"]
    assert claim["cost_summary"]["total"] > 0 and len(claim["cost_lines"]) == 4
    assert claim["review_history"][0]["reviewer"] == "system"
    # original upload stored untouched, annotated image written separately
    orig = tmp_service.original_path(claim["inspections"][0]["stored_path"])
    assert orig.read_bytes() == make_image_bytes("JPEG", color=(100, 120, 140))
    assert tmp_service.annotated_path(claim["inspections"][0]["annotated_path"]).is_file()


def test_demo_mode_claim_is_marked(tmp_service, model_cfg):
    out = _run(tmp_service, DamageDetector(model_cfg), n_images=1)
    claim = tmp_service.get_claim(out.claim_id)
    assert claim["detection_mode"] == "demo"
    assert all(d["confidence"] is None and d["source"] == "demo" for i in claim["inspections"] for d in i["damages"])


def test_search_and_filters(tmp_service, detector):
    a = _run(tmp_service, detector, reg="KA 01 AA 1111", n_images=1).claim_id
    _run(tmp_service, detector, reg="MH 02 BB 2222", n_images=1)
    assert [r["claim_id"] for r in tmp_service.list_claims(search=a)] == [a]
    assert len(tmp_service.list_claims(search="MH 02")) == 1
    today = date.today().isoformat()
    assert len(tmp_service.list_claims(date_from=today, date_to=today)) == 2
    assert tmp_service.list_claims(date_from="2000-01-01", date_to="2000-01-02") == []
    assert len(tmp_service.list_claims(statuses=["Pending Review"])) == 2
    assert tmp_service.list_claims(statuses=["Approved"]) == []
    # parameterised queries: injection text is just a non-matching search
    assert tmp_service.list_claims(search="' OR 1=1 --") == []


def test_status_update_requires_authenticated_reviewer(tmp_service, detector, reviewer):
    cid = _run(tmp_service, detector, n_images=1).claim_id
    with pytest.raises(PermissionError):
        tmp_service.update_status(cid, "Approved", "ai-system", "auto")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        tmp_service.update_status(cid, "Approved", reviewer, "")  # notes required for decisions
    tmp_service.update_status(cid, "Under Review", reviewer, "Looking at photos")
    tmp_service.update_status(cid, "Approved", reviewer, "Damage consistent with incident")
    claim = tmp_service.get_claim(cid)
    assert claim["status"] == "Approved"
    assert [h["new_status"] for h in claim["review_history"]] == ["Pending Review", "Under Review", "Approved"]
    assert "reviewer1" in claim["review_history"][-1]["reviewer"]
    with pytest.raises(ValidationError):
        tmp_service.update_status(cid, "Rejected", reviewer, "flip")  # final -> final not allowed; must re-open


def test_delete_requires_confirmation(tmp_service, detector, reviewer):
    cid = _run(tmp_service, detector, n_images=1).claim_id
    folder = tmp_service.original_path(tmp_service.get_claim(cid)["inspections"][0]["stored_path"]).parent
    with pytest.raises(ValueError):
        tmp_service.delete_claim(cid, "wrong", reviewer)
    assert tmp_service.get_claim(cid) is not None
    assert tmp_service.delete_claim(cid, cid, reviewer)
    assert tmp_service.get_claim(cid) is None and not folder.exists()
    assert tmp_service.repo.get_review_history(cid) == []


def test_invalid_upload_rejected_and_nothing_saved(tmp_service, detector):
    form = ClaimForm()
    with pytest.raises(ValidationError):
        tmp_service.run_inspection(form, [UploadedImage("bad.jpg", b"not an image")], detector)
    with pytest.raises(ValidationError):
        tmp_service.run_inspection(form, [], detector)
    assert tmp_service.list_claims() == []


def test_update_unknown_claim(tmp_service, reviewer):
    with pytest.raises(ValidationError):
        tmp_service.update_status("CLM-20000101-000000", "Under Review", reviewer)
    with pytest.raises(DatabaseError):
        tmp_service.repo.update_status("CLM-20000101-000000", "Under Review", "x")


def test_password_hashing_and_auth(tmp_service):
    h, salt = hash_password("correct horse battery")
    assert verify_password("correct horse battery", h, salt, 310_000)
    assert not verify_password("wrong", h, salt, 310_000)
    create_reviewer("alice", PASSWORD, db_path=tmp_service.db_path)
    assert isinstance(authenticate("alice", PASSWORD, db_path=tmp_service.db_path), Reviewer)
    assert authenticate("alice", "nope-nope-nope", db_path=tmp_service.db_path) is None
    assert authenticate("bob", PASSWORD, db_path=tmp_service.db_path) is None
    with pytest.raises(ValueError):
        create_reviewer("alice", PASSWORD, db_path=tmp_service.db_path)
    with pytest.raises(ValueError):
        create_reviewer("carol", "short", db_path=tmp_service.db_path)


def test_pdf_report_generation(tmp_service, detector, model_cfg):
    cid = _run(tmp_service, detector, n_images=2).claim_id
    pdf = tmp_service.generate_report(cid)
    data = pdf.read_bytes()
    assert data.startswith(b"%PDF") and len(data) > 20_000
    demo_cid = _run(tmp_service, DamageDetector(model_cfg), n_images=1).claim_id
    assert tmp_service.generate_report(demo_cid).read_bytes().startswith(b"%PDF")
