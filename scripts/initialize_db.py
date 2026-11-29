"""Create the SQLite database and storage folders.

Usage:  python scripts/initialize_db.py [--db storage/claims.db]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import PATHS  # noqa: E402
from src.database.schema import initialize_database  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Initialise the claims database")
    parser.add_argument("--db", type=Path, default=PATHS.database)
    args = parser.parse_args()
    PATHS.ensure()
    initialize_database(args.db)
    print(f"Database ready at {args.db}")


if __name__ == "__main__":
    main()
