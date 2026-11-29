"""Create clearly-labelled SAMPLE claims for demonstrations.

Sample claims are produced by running the real pipeline on the bundled
synthetic illustrations in DEMO MODE (simulated detections). Every record is
stored with is_sample=1 and shown with a SAMPLE badge; review entries are
attributed to "sample-data" rather than a real reviewer.

Usage:  python scripts/seed_sample_data.py [--count 12]
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import PATHS, model_config  # noqa: E402

SAMPLE_VEHICLES = [
    ("Maruti Suzuki", "Swift", 2021, "Blue", "TN 09 AB 1234"),
    ("Hyundai", "Creta", 2022, "White", "KA 03 MN 4521"),
    ("Tata", "Nexon", 2023, "Grey", "MH 12 QX 7788"),
    ("Honda", "City", 2020, "Silver", "DL 8C AF 9012"),
    ("Mahindra", "XUV700", 2024, "Black", "TS 07 GH 3456"),
    ("Toyota", "Innova Crysta", 2019, "Bronze", "KL 07 CD 6655"),
]
SAMPLE_SETS = [
    [("sample_side_scratch_dent.jpg", "Left Side")],
    [("sample_front_headlight_bumper.jpg", "Front")],
    [("sample_rear_bumper_scratch.jpg", "Rear")],
    [("sample_side_glass_dent.jpg", "Right Side"), ("sample_front_headlight_bumper.jpg", "Front")],
    [("sample_side_no_damage.jpg", "Left Side")],
    [("sample_side_scratch_dent.jpg", "Right Side"), ("sample_rear_bumper_scratch.jpg", "Rear")],
]
REVIEW_PLAN = [None, "Under Review", "Approved", None, "Rejected", "Approved", None, "Under Review", None, "Approved", None, None]


def seed(service=None, count: int = 12) -> int:
    from src.claims.claim_service import ClaimForm, ClaimService, UploadedImage
    from src.detection.detector import DamageDetector

    service = service or ClaimService()
    detector = DamageDetector({**model_config(), "force_demo": True})  # sample data is always demo-mode
    now = datetime.now()
    created = 0
    for i in range(count):
        make, model, year, color, reg = SAMPLE_VEHICLES[i % len(SAMPLE_VEHICLES)]
        images = []
        for name, view in SAMPLE_SETS[i % len(SAMPLE_SETS)]:
            path = PATHS.sample_images / name
            if not path.is_file():
                raise FileNotFoundError(f"{path} missing - run scripts/generate_sample_assets.py first")
            images.append(UploadedImage(name, path.read_bytes(), view))
        when = now - timedelta(days=int((count - i) * 330 / count), hours=i * 3 % 9)
        form = ClaimForm(claimant_name=f"Sample Claimant {i + 1}", policy_number=f"SAMPLE-POL-{1000 + i}",
                         incident_date=(when - timedelta(days=2)).date().isoformat(),
                         incident_description="SAMPLE RECORD for demonstration - synthetic vehicle illustration.",
                         registration_number=reg, manufacturer=make, model=model, manufacture_year=year, color=color)
        outcome = service.run_inspection(form, images, detector, is_sample=True, created_at=when.isoformat(timespec="seconds"))
        target = REVIEW_PLAN[i % len(REVIEW_PLAN)]
        if target:
            if target in ("Approved", "Rejected"):
                service.repo.update_status(outcome.claim_id, "Under Review", "sample-data (not a real reviewer)", "Sample review step.")
            service.repo.update_status(outcome.claim_id, target, "sample-data (not a real reviewer)",
                                       "SAMPLE decision for demonstration only.")
        created += 1
    return created


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--count", type=int, default=12)
    args = parser.parse_args()
    PATHS.ensure()
    print(f"Created {seed(count=args.count)} SAMPLE claims (demo-mode detections).")


if __name__ == "__main__":
    main()
