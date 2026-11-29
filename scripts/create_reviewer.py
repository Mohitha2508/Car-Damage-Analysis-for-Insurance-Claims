"""Create a human reviewer account (password is prompted, never passed on the command line).

Usage:  python scripts/create_reviewer.py --username reviewer1 [--name "A. Kumar"] [--role reviewer|admin]
"""
from __future__ import annotations

import argparse
import getpass
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import PATHS  # noqa: E402
from src.claims.auth import MIN_PASSWORD_LENGTH, create_reviewer  # noqa: E402
from src.database.schema import initialize_database  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a reviewer account")
    parser.add_argument("--username", required=True)
    parser.add_argument("--name", default=None, help="Display name")
    parser.add_argument("--role", default="reviewer", choices=["reviewer", "admin"])
    args = parser.parse_args()
    PATHS.ensure()
    initialize_database()
    password = getpass.getpass(f"Password for {args.username} (min {MIN_PASSWORD_LENGTH} chars): ")
    if password != getpass.getpass("Repeat password: "):
        sys.exit("Passwords do not match.")
    try:
        create_reviewer(args.username, password, args.name, args.role)
    except ValueError as exc:
        sys.exit(f"Error: {exc}")
    print(f"Reviewer '{args.username}' created.")


if __name__ == "__main__":
    main()
