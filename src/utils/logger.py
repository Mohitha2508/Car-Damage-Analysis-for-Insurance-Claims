"""Application logging: console + rotating file under logs/."""
from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler

from config import PATHS

_CONFIGURED = False


def get_logger(name: str = "cda") -> logging.Logger:
    global _CONFIGURED
    if not _CONFIGURED:
        PATHS.logs.mkdir(parents=True, exist_ok=True)
        root = logging.getLogger("cda")
        root.setLevel(logging.INFO)
        fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
        file_handler = RotatingFileHandler(PATHS.logs / "app.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8")
        file_handler.setFormatter(fmt)
        console = logging.StreamHandler()
        console.setFormatter(fmt)
        root.addHandler(file_handler)
        root.addHandler(console)
        root.propagate = False
        _CONFIGURED = True
    return logging.getLogger(name if name.startswith("cda") else f"cda.{name}")
