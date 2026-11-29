"""Normalised SQLite schema for claims, vehicles, inspections, detections,
cost estimates, review history and reviewer accounts."""
from __future__ import annotations

from pathlib import Path

from src.database.connection import get_connection

SCHEMA_VERSION = 1

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schema_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS vehicles (
    vehicle_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    registration_number TEXT,
    manufacturer        TEXT,
    model               TEXT,
    manufacture_year    INTEGER,
    color               TEXT,
    created_at          TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_vehicles_registration ON vehicles(registration_number);

CREATE TABLE IF NOT EXISTS claims (
    claim_id             TEXT PRIMARY KEY,
    vehicle_id           INTEGER REFERENCES vehicles(vehicle_id) ON DELETE SET NULL,
    claimant_name        TEXT,
    policy_number        TEXT,
    incident_date        TEXT,
    incident_description TEXT,
    status               TEXT NOT NULL DEFAULT 'Pending Review'
                         CHECK (status IN ('Pending Review', 'Under Review', 'Approved', 'Rejected')),
    detection_mode       TEXT NOT NULL CHECK (detection_mode IN ('model', 'demo')),
    overall_severity     TEXT CHECK (overall_severity IN ('NONE', 'MINOR', 'MODERATE', 'SEVERE')),
    severity_reasons     TEXT,               -- JSON list of strings
    ai_summary           TEXT,
    is_sample            INTEGER NOT NULL DEFAULT 0 CHECK (is_sample IN (0, 1)),
    created_at           TEXT NOT NULL,
    updated_at           TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_claims_created ON claims(created_at);
CREATE INDEX IF NOT EXISTS idx_claims_status ON claims(status);

CREATE TABLE IF NOT EXISTS inspections (
    inspection_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    claim_id          TEXT NOT NULL REFERENCES claims(claim_id) ON DELETE CASCADE,
    image_index       INTEGER NOT NULL,
    original_filename TEXT,
    stored_path       TEXT NOT NULL,         -- relative to the storage directory
    annotated_path    TEXT,                  -- relative to the outputs directory
    photo_view        TEXT,
    image_sha256      TEXT,
    width             INTEGER,
    height            INTEGER,
    original_width    INTEGER,
    original_height   INTEGER,
    inference_mode    TEXT NOT NULL CHECK (inference_mode IN ('model', 'demo')),
    model_name        TEXT,
    device            TEXT,
    inference_ms      REAL,
    created_at        TEXT NOT NULL,
    UNIQUE (claim_id, image_index)
);
CREATE INDEX IF NOT EXISTS idx_inspections_claim ON inspections(claim_id);

CREATE TABLE IF NOT EXISTS damage_detections (
    detection_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    inspection_id    INTEGER NOT NULL REFERENCES inspections(inspection_id) ON DELETE CASCADE,
    region_index     INTEGER NOT NULL,
    class_name       TEXT NOT NULL,
    confidence       REAL CHECK (confidence IS NULL OR (confidence >= 0 AND confidence <= 1)),
    x1               INTEGER NOT NULL,
    y1               INTEGER NOT NULL,
    x2               INTEGER NOT NULL,
    y2               INTEGER NOT NULL,
    relative_area    REAL,
    source           TEXT NOT NULL CHECK (source IN ('model', 'demo')),
    component        TEXT,
    component_basis  TEXT,
    severity         TEXT NOT NULL CHECK (severity IN ('MINOR', 'MODERATE', 'SEVERE')),
    severity_score   REAL,
    severity_reasons TEXT,                   -- JSON list of strings
    low_confidence   INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_detections_inspection ON damage_detections(inspection_id);

CREATE TABLE IF NOT EXISTS cost_estimates (
    estimate_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    claim_id         TEXT NOT NULL REFERENCES claims(claim_id) ON DELETE CASCADE,
    detection_id     INTEGER REFERENCES damage_detections(detection_id) ON DELETE CASCADE,
    damage_ref       TEXT,
    component        TEXT NOT NULL,
    damage_type      TEXT NOT NULL,
    severity         TEXT NOT NULL,
    action           TEXT NOT NULL,
    repair_cost      REAL NOT NULL DEFAULT 0,
    replacement_cost REAL NOT NULL DEFAULT 0,
    labour_hours     REAL NOT NULL DEFAULT 0,
    labour_cost      REAL NOT NULL DEFAULT 0,
    paint_cost       REAL NOT NULL DEFAULT 0,
    line_total       REAL NOT NULL DEFAULT 0,
    notes            TEXT                    -- JSON list of strings
);
CREATE INDEX IF NOT EXISTS idx_costs_claim ON cost_estimates(claim_id);

CREATE TABLE IF NOT EXISTS cost_summaries (
    claim_id        TEXT PRIMARY KEY REFERENCES claims(claim_id) ON DELETE CASCADE,
    currency        TEXT NOT NULL,
    currency_symbol TEXT NOT NULL,
    subtotal        REAL NOT NULL,
    tax_rate        REAL NOT NULL,
    tax_label       TEXT,
    tax_amount      REAL NOT NULL,
    total           REAL NOT NULL,
    pricing_version TEXT,
    created_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS review_history (
    review_id  INTEGER PRIMARY KEY AUTOINCREMENT,
    claim_id   TEXT NOT NULL REFERENCES claims(claim_id) ON DELETE CASCADE,
    old_status TEXT,
    new_status TEXT NOT NULL,
    reviewer   TEXT NOT NULL,
    notes      TEXT,
    changed_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_reviews_claim ON review_history(claim_id);

CREATE TABLE IF NOT EXISTS reviewers (
    reviewer_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    username      TEXT NOT NULL UNIQUE COLLATE NOCASE,
    display_name  TEXT,
    password_hash TEXT NOT NULL,
    salt          TEXT NOT NULL,
    iterations    INTEGER NOT NULL,
    role          TEXT NOT NULL DEFAULT 'reviewer' CHECK (role IN ('reviewer', 'admin')),
    is_active     INTEGER NOT NULL DEFAULT 1,
    created_at    TEXT NOT NULL
);
"""


def initialize_database(db_path: Path | str | None = None) -> None:
    with get_connection(db_path) as conn:
        conn.executescript(SCHEMA_SQL)
        conn.execute(
            "INSERT INTO schema_meta(key, value) VALUES ('schema_version', ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (str(SCHEMA_VERSION),),
        )
