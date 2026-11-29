"""Data-access layer. Every query is parameterised; no SQL is built from user input."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from config import CLAIM_STATUSES
from src.database.connection import DatabaseError, get_connection


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _json(value: Any) -> str:
    return json.dumps(value or [], ensure_ascii=False)


def _loads(value: str | None) -> list:
    if not value:
        return []
    try:
        return json.loads(value)
    except ValueError:
        return []


class ClaimRepository:
    def __init__(self, db_path: Path | str | None = None):
        self.db_path = db_path

    # ------------------------------------------------------------------ insert
    def claim_exists(self, claim_id: str) -> bool:
        with get_connection(self.db_path) as conn:
            return conn.execute("SELECT 1 FROM claims WHERE claim_id = ?", (claim_id,)).fetchone() is not None

    def insert_claim(self, bundle: dict[str, Any]) -> str:
        """Insert a claim with vehicle, inspections, detections and costs atomically."""
        claim, vehicle = bundle["claim"], bundle.get("vehicle") or {}
        ts = claim.get("created_at") or now_iso()
        with get_connection(self.db_path) as conn:
            cur = conn.execute(
                "INSERT INTO vehicles(registration_number, manufacturer, model, manufacture_year, color, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (vehicle.get("registration_number"), vehicle.get("manufacturer"), vehicle.get("model"),
                 vehicle.get("manufacture_year"), vehicle.get("color"), ts),
            )
            vehicle_id = cur.lastrowid
            conn.execute(
                "INSERT INTO claims(claim_id, vehicle_id, claimant_name, policy_number, incident_date, incident_description, "
                "status, detection_mode, overall_severity, severity_reasons, ai_summary, is_sample, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, 'Pending Review', ?, ?, ?, ?, ?, ?, ?)",
                (claim["claim_id"], vehicle_id, claim.get("claimant_name"), claim.get("policy_number"),
                 claim.get("incident_date"), claim.get("incident_description"), claim["detection_mode"],
                 claim.get("overall_severity"), _json(claim.get("severity_reasons")), claim.get("ai_summary"),
                 1 if claim.get("is_sample") else 0, ts, ts),
            )
            ref_to_detection: dict[str, int] = {}
            for insp in bundle.get("inspections", []):
                cur = conn.execute(
                    "INSERT INTO inspections(claim_id, image_index, original_filename, stored_path, annotated_path, photo_view, "
                    "image_sha256, width, height, original_width, original_height, inference_mode, model_name, device, "
                    "inference_ms, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (claim["claim_id"], insp["image_index"], insp.get("original_filename"), insp["stored_path"],
                     insp.get("annotated_path"), insp.get("photo_view"), insp.get("image_sha256"), insp.get("width"),
                     insp.get("height"), insp.get("original_width"), insp.get("original_height"), insp["inference_mode"],
                     insp.get("model_name"), insp.get("device"), insp.get("inference_ms"), ts),
                )
                inspection_id = cur.lastrowid
                for dmg in insp.get("damages", []):
                    sev = dmg["severity"]
                    x1, y1, x2, y2 = dmg["bbox"]
                    cur = conn.execute(
                        "INSERT INTO damage_detections(inspection_id, region_index, class_name, confidence, x1, y1, x2, y2, "
                        "relative_area, source, component, component_basis, severity, severity_score, severity_reasons, "
                        "low_confidence) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (inspection_id, dmg["index"], dmg["class_name"], dmg.get("confidence"), x1, y1, x2, y2,
                         dmg.get("relative_area"), dmg.get("source", "model"), dmg.get("component"),
                         dmg.get("component_basis"), sev["level"], sev.get("score"), _json(sev.get("reasons")),
                         1 if sev.get("low_confidence") else 0),
                    )
                    ref_to_detection[f"IMG{insp['image_index']}-#{dmg['index']}"] = cur.lastrowid
            cost = bundle.get("cost")
            if cost:
                for line in cost["lines"]:
                    conn.execute(
                        "INSERT INTO cost_estimates(claim_id, detection_id, damage_ref, component, damage_type, severity, action, "
                        "repair_cost, replacement_cost, labour_hours, labour_cost, paint_cost, line_total, notes) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (claim["claim_id"], ref_to_detection.get(line.get("damage_ref", "")), line.get("damage_ref"),
                         line["component"], line["damage_type"], line["severity"], line["action"], line["repair_cost"],
                         line["replacement_cost"], line["labour_hours"], line["labour_cost"], line["paint_cost"],
                         line["total"], _json(line.get("notes"))),
                    )
                conn.execute(
                    "INSERT INTO cost_summaries(claim_id, currency, currency_symbol, subtotal, tax_rate, tax_label, tax_amount, "
                    "total, pricing_version, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (claim["claim_id"], cost["currency"], cost["currency_symbol"], cost["subtotal"], cost["tax_rate"],
                     cost.get("tax_label"), cost["tax"], cost["total"], cost.get("pricing_version"), ts),
                )
            conn.execute(
                "INSERT INTO review_history(claim_id, old_status, new_status, reviewer, notes, changed_at) VALUES (?, NULL, ?, ?, ?, ?)",
                (claim["claim_id"], "Pending Review", "system", "Claim created; preliminary AI assessment awaiting human review.", ts),
            )
        return claim["claim_id"]

    # ---------------------------------------------------------------- retrieve
    def get_claim(self, claim_id: str) -> dict[str, Any] | None:
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT c.*, v.registration_number, v.manufacturer, v.model, v.manufacture_year, v.color "
                "FROM claims c LEFT JOIN vehicles v ON v.vehicle_id = c.vehicle_id WHERE c.claim_id = ?",
                (claim_id,),
            ).fetchone()
            if row is None:
                return None
            claim = dict(row)
            claim["severity_reasons"] = _loads(claim.get("severity_reasons"))
            claim["vehicle"] = {k: claim.pop(k) for k in ("registration_number", "manufacturer", "model", "manufacture_year", "color")}
            inspections = [dict(r) for r in conn.execute(
                "SELECT * FROM inspections WHERE claim_id = ? ORDER BY image_index", (claim_id,))]
            for insp in inspections:
                dets = [dict(r) for r in conn.execute(
                    "SELECT * FROM damage_detections WHERE inspection_id = ? ORDER BY region_index", (insp["inspection_id"],))]
                for d in dets:
                    d["severity_reasons"] = _loads(d.get("severity_reasons"))
                    d["bbox"] = [d["x1"], d["y1"], d["x2"], d["y2"]]
                insp["damages"] = dets
            claim["inspections"] = inspections
            lines = [dict(r) for r in conn.execute(
                "SELECT * FROM cost_estimates WHERE claim_id = ? ORDER BY estimate_id", (claim_id,))]
            for l in lines:
                l["notes"] = _loads(l.get("notes"))
            summary = conn.execute("SELECT * FROM cost_summaries WHERE claim_id = ?", (claim_id,)).fetchone()
            claim["cost_lines"] = lines
            claim["cost_summary"] = dict(summary) if summary else None
            claim["review_history"] = self._history(conn, claim_id)
            return claim

    @staticmethod
    def _history(conn, claim_id: str) -> list[dict[str, Any]]:
        return [dict(r) for r in conn.execute(
            "SELECT review_id, old_status, new_status, reviewer, notes, changed_at FROM review_history "
            "WHERE claim_id = ? ORDER BY review_id", (claim_id,))]

    def get_review_history(self, claim_id: str) -> list[dict[str, Any]]:
        with get_connection(self.db_path) as conn:
            return self._history(conn, claim_id)

    def list_claims(
        self,
        search: str | None = None,
        statuses: list[str] | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        include_sample: bool = True,
        limit: int = 500,
    ) -> list[dict[str, Any]]:
        """List claims with aggregates. ``search`` matches claim ID or registration (prefix/contains)."""
        sql = [
            "SELECT c.claim_id, c.status, c.detection_mode, c.overall_severity, c.is_sample, c.created_at, c.updated_at,",
            " c.claimant_name, v.registration_number, v.manufacturer, v.model,",
            " (SELECT COUNT(*) FROM inspections i WHERE i.claim_id = c.claim_id) AS num_images,",
            " (SELECT COUNT(*) FROM damage_detections d JOIN inspections i ON i.inspection_id = d.inspection_id",
            "   WHERE i.claim_id = c.claim_id) AS num_damages,",
            " COALESCE(s.total, 0) AS estimated_total, s.currency_symbol",
            "FROM claims c LEFT JOIN vehicles v ON v.vehicle_id = c.vehicle_id",
            "LEFT JOIN cost_summaries s ON s.claim_id = c.claim_id WHERE 1 = 1",
        ]
        params: list[Any] = []
        if search:
            sql.append("AND (c.claim_id LIKE ? OR v.registration_number LIKE ? OR c.claimant_name LIKE ?)")
            like = f"%{search.strip()}%"
            params += [like, like, like]
        if statuses:
            valid = [s for s in statuses if s in CLAIM_STATUSES]
            if valid:
                sql.append(f"AND c.status IN ({','.join('?' * len(valid))})")
                params += valid
        if date_from:
            sql.append("AND date(c.created_at) >= date(?)")
            params.append(date_from)
        if date_to:
            sql.append("AND date(c.created_at) <= date(?)")
            params.append(date_to)
        if not include_sample:
            sql.append("AND c.is_sample = 0")
        sql.append("ORDER BY c.created_at DESC, c.claim_id DESC LIMIT ?")
        params.append(int(limit))
        with get_connection(self.db_path) as conn:
            return [dict(r) for r in conn.execute(" ".join(sql), params)]

    def list_detections(self, include_sample: bool = True) -> list[dict[str, Any]]:
        sql = (
            "SELECT d.class_name, d.severity, d.confidence, d.source, d.component, c.claim_id, c.created_at "
            "FROM damage_detections d JOIN inspections i ON i.inspection_id = d.inspection_id "
            "JOIN claims c ON c.claim_id = i.claim_id"
        )
        if not include_sample:
            sql += " WHERE c.is_sample = 0"
        with get_connection(self.db_path) as conn:
            return [dict(r) for r in conn.execute(sql)]

    # ------------------------------------------------------------------ update
    def update_status(self, claim_id: str, new_status: str, reviewer: str, notes: str | None = None) -> dict[str, Any]:
        if new_status not in CLAIM_STATUSES:
            raise ValueError(f"Invalid status '{new_status}'")
        ts = now_iso()
        with get_connection(self.db_path) as conn:
            row = conn.execute("SELECT status FROM claims WHERE claim_id = ?", (claim_id,)).fetchone()
            if row is None:
                raise DatabaseError(f"Claim {claim_id} not found")
            old = row["status"]
            conn.execute("UPDATE claims SET status = ?, updated_at = ? WHERE claim_id = ?", (new_status, ts, claim_id))
            conn.execute(
                "INSERT INTO review_history(claim_id, old_status, new_status, reviewer, notes, changed_at) VALUES (?, ?, ?, ?, ?, ?)",
                (claim_id, old, new_status, reviewer, notes, ts),
            )
        return {"claim_id": claim_id, "old_status": old, "new_status": new_status, "changed_at": ts}

    # ------------------------------------------------------------------ delete
    def delete_claim(self, claim_id: str, confirmation: str) -> bool:
        """Delete a claim and its child rows. ``confirmation`` must repeat the claim ID."""
        if confirmation != claim_id:
            raise ValueError("Deletion not confirmed: the confirmation text must match the claim ID exactly.")
        with get_connection(self.db_path) as conn:
            row = conn.execute("SELECT vehicle_id FROM claims WHERE claim_id = ?", (claim_id,)).fetchone()
            if row is None:
                return False
            conn.execute("DELETE FROM claims WHERE claim_id = ?", (claim_id,))
            if row["vehicle_id"] is not None:
                conn.execute(
                    "DELETE FROM vehicles WHERE vehicle_id = ? AND NOT EXISTS (SELECT 1 FROM claims WHERE vehicle_id = ?)",
                    (row["vehicle_id"], row["vehicle_id"]),
                )
        return True

    # --------------------------------------------------------------- reviewers
    def insert_reviewer(self, username: str, display_name: str, password_hash: str, salt: str, iterations: int, role: str) -> int:
        with get_connection(self.db_path) as conn:
            cur = conn.execute(
                "INSERT INTO reviewers(username, display_name, password_hash, salt, iterations, role, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (username, display_name, password_hash, salt, iterations, role, now_iso()),
            )
            return int(cur.lastrowid)

    def get_reviewer(self, username: str) -> dict[str, Any] | None:
        with get_connection(self.db_path) as conn:
            row = conn.execute("SELECT * FROM reviewers WHERE username = ?", (username,)).fetchone()
            return dict(row) if row else None

    def count_reviewers(self) -> int:
        with get_connection(self.db_path) as conn:
            return int(conn.execute("SELECT COUNT(*) FROM reviewers WHERE is_active = 1").fetchone()[0])
