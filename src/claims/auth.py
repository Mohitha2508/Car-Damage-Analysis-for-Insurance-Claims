"""Reviewer accounts. Only authenticated human reviewers may change claim status.

Passwords are stored as salted PBKDF2-HMAC-SHA256 hashes. No credentials are
hard-coded; accounts are created with scripts/create_reviewer.py.
"""
from __future__ import annotations

import hashlib
import hmac
import re
import secrets
from dataclasses import dataclass
from pathlib import Path

from src.database.repository import ClaimRepository

PBKDF2_ITERATIONS = 310_000
USERNAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{2,31}$")
MIN_PASSWORD_LENGTH = 10


@dataclass(frozen=True)
class Reviewer:
    """An authenticated human reviewer. Only created by ``authenticate``."""
    username: str
    display_name: str
    role: str


def hash_password(password: str, salt: str | None = None, iterations: int = PBKDF2_ITERATIONS) -> tuple[str, str]:
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt), iterations)
    return digest.hex(), salt


def verify_password(password: str, password_hash: str, salt: str, iterations: int) -> bool:
    candidate, _ = hash_password(password, salt, iterations)
    return hmac.compare_digest(candidate, password_hash)


def create_reviewer(username: str, password: str, display_name: str | None = None, role: str = "reviewer",
                    db_path: Path | str | None = None) -> int:
    if not USERNAME_RE.match(username or ""):
        raise ValueError("Username must be 3-32 characters: letters, digits, '.', '_' or '-', starting with a letter.")
    if len(password or "") < MIN_PASSWORD_LENGTH:
        raise ValueError(f"Password must be at least {MIN_PASSWORD_LENGTH} characters.")
    if role not in ("reviewer", "admin"):
        raise ValueError("Role must be 'reviewer' or 'admin'.")
    repo = ClaimRepository(db_path)
    if repo.get_reviewer(username):
        raise ValueError(f"Reviewer '{username}' already exists.")
    pw_hash, salt = hash_password(password)
    return repo.insert_reviewer(username, display_name or username, pw_hash, salt, PBKDF2_ITERATIONS, role)


def authenticate(username: str, password: str, db_path: Path | str | None = None) -> Reviewer | None:
    row = ClaimRepository(db_path).get_reviewer((username or "").strip())
    if not row or not row["is_active"]:
        # Spend comparable time to avoid revealing whether the user exists.
        hash_password(password or "", "00" * 16)
        return None
    if not verify_password(password or "", row["password_hash"], row["salt"], int(row["iterations"])):
        return None
    return Reviewer(username=row["username"], display_name=row["display_name"] or row["username"], role=row["role"])
