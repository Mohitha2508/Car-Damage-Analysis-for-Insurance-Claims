"""Unique claim identifiers: CLM-YYYYMMDD-XXXXXX (random hex suffix)."""
from __future__ import annotations

import secrets
from datetime import datetime
from typing import Callable


def generate_claim_id(when: datetime | None = None) -> str:
    when = when or datetime.now()
    return f"CLM-{when:%Y%m%d}-{secrets.token_hex(3).upper()}"


def generate_unique_claim_id(exists: Callable[[str], bool], when: datetime | None = None, attempts: int = 20) -> str:
    for _ in range(attempts):
        cid = generate_claim_id(when)
        if not exists(cid):
            return cid
    raise RuntimeError("Could not generate a unique claim ID")
