"""
repository.py
-------------
Every SQL statement in the app lives here. Routes call these functions;
they never write SQL themselves.

Two rules this file obeys:

  1. We NEVER write total_detected / total_masked. The
     trg_update_sanitization_totals trigger owns those columns and
     recomputes them from masking_entries on every insert/update/delete.

  2. masking_entries has a UNIQUE index on
     (log_id, entity_type, detection_method, masking_method),
     so inserts are upserts. Two Presidio labels that collapse to the
     same DB entity_type (LOCATION + ADDRESS -> 'ADDRESS') must ADD
     their counts, not collide.
"""

from __future__ import annotations

from typing import Any

from app.db import get_cursor

# Mirrors the CHECK constraint on masking_entries.entity_type.
ALLOWED_ENTITY_TYPES = {
    "EMAIL", "PHONE", "SSN", "ADDRESS", "CREDIT_CARD",
    "PERSON", "API_KEY", "PASSWORD", "MEDICAL_DATA", "OTHER",
}

# Presidio emits its own labels. Anything not mapped here falls to
# 'OTHER' rather than blowing up the CHECK constraint.
PRESIDIO_TO_DB = {
    "EMAIL_ADDRESS": "EMAIL",
    "PHONE_NUMBER": "PHONE",
    "US_SSN": "SSN",
    "US_ITIN": "SSN",
    "LOCATION": "ADDRESS",
    "US_DRIVER_LICENSE": "OTHER",
    "US_PASSPORT": "OTHER",
    "DATE_TIME": "OTHER",
    "NRP": "OTHER",
    "IP_ADDRESS": "OTHER",
    "URL": "OTHER",
    "MEDICAL_LICENSE": "MEDICAL_DATA",
    "IBAN_CODE": "CREDIT_CARD",
}


def to_db_entity(label: str) -> str:
    """Presidio label (or our own regex label) -> a value the CHECK allows."""
    key = (label or "").strip().upper()
    if key in PRESIDIO_TO_DB:
        return PRESIDIO_TO_DB[key]
    return key if key in ALLOWED_ENTITY_TYPES else "OTHER"


# ----------------------------------------------------------------------
# WRITES
# ----------------------------------------------------------------------

def create_log(
    *,
    activity_title: str,
    input_type: str,               # PROMPT | PDF | IMAGE | DOCX
    status: str = "COMPLETED",     # PROCESSING | COMPLETED | FAILED
    masking_method: str | None = None,
    file_name: str | None = None,
    processing_time_ms: int | None = None,
) -> int:
    """Creates the parent row and returns its log_id."""
    with get_cursor() as cur:
        cur.execute(
            """
            INSERT INTO sanitization_logs
                (activity_title, input_type, status,
                 masking_method, file_name, processing_time_ms)
            VALUES (%s, %s, %s, %s, %s, %s)
            RETURNING log_id
            """,
            (
                activity_title[:150],
                input_type,
                status,
                masking_method,
                file_name[:255] if file_name else None,
                processing_time_ms,
            ),
        )
        return cur.fetchone()["log_id"]


def finish_log(
    log_id: int,
    *,
    status: str,
    processing_time_ms: int | None = None,
) -> None:
    """Closes out a row that was opened as PROCESSING."""
    with get_cursor() as cur:
        cur.execute(
            """
            UPDATE sanitization_logs
               SET status = %s,
                   processing_time_ms = COALESCE(%s, processing_time_ms)
             WHERE log_id = %s
            """,
            (status, processing_time_ms, log_id),
        )


def record_detections(
    log_id: int,
    entities_found: dict[str, int] | None,
    *,
    detection_method: str = "PRESIDIO",   # REGEX | PRESIDIO | OCR | OLLAMA_VISION
    masking_method: str = "PLACEHOLDER",  # PLACEHOLDER | FULL_REDACTION | PARTIAL_MASK
    confidence: float | None = None,
) -> None:
    """
    Writes the child rows. The trigger then recomputes the parent totals,
    so we deliberately don't touch them.

    Note this uses executemany rather than one multi-VALUES INSERT:
    ON CONFLICT can't see rows inserted by the *same* statement, so a
    batch insert would raise a duplicate-key error the moment two labels
    map to the same entity_type. Separate statements resolve correctly.
    """
    rows: list[tuple[Any, ...]] = []
    for label, count in (entities_found or {}).items():
        count = int(count or 0)
        if count <= 0:
            continue   # occurrence_count CHECK is > 0
        rows.append(
            (log_id, to_db_entity(label), detection_method,
             masking_method, count, confidence)
        )

    if not rows:
        return

    with get_cursor() as cur:
        cur.executemany(
            """
            INSERT INTO masking_entries
                (log_id, entity_type, detection_method,
                 masking_method, occurrence_count, confidence)
            VALUES (%s, %s, %s, %s, %s, %s)
            ON CONFLICT (log_id, entity_type, detection_method, masking_method)
            DO UPDATE SET
                occurrence_count = masking_entries.occurrence_count
                                   + EXCLUDED.occurrence_count,
                -- GREATEST ignores NULLs in Postgres, so this keeps the
                -- highest score we've seen and stays NULL if none exist.
                confidence = GREATEST(masking_entries.confidence,
                                      EXCLUDED.confidence)
            """,
            rows,
        )


# ----------------------------------------------------------------------
# READS
# ----------------------------------------------------------------------

def fetch_recent_logs(limit: int = 50) -> list[dict]:
    """
    One row per scan, with its entity breakdown rolled up into a JSON
    object so the dashboard gets the same {LABEL: count} shape the
    in-memory log used to hand it.
    """
    with get_cursor() as cur:
        cur.execute(
            """
            SELECT l.log_id,
                   l.activity_title,
                   l.input_type,
                   l.status,
                   l.total_detected,
                   l.total_masked,
                   l.masking_method,
                   l.file_name,
                   l.processing_time_ms,
                   l.created_at,
                   COALESCE((
                       SELECT jsonb_object_agg(e.entity_type, e.total)
                         FROM (
                             SELECT entity_type,
                                    SUM(occurrence_count)::int AS total
                               FROM masking_entries
                              WHERE log_id = l.log_id
                              GROUP BY entity_type
                         ) e
                   ), '{}'::jsonb) AS entities_found
              FROM sanitization_logs l
             ORDER BY l.created_at DESC, l.log_id DESC
             LIMIT %s
            """,
            (limit,),
        )
        rows = cur.fetchall()

    for r in rows:
        # Keep the epoch float the old in-memory log returned, so nothing
        # downstream breaks, and add a proper ISO string alongside it.
        r["timestamp"] = r["created_at"].timestamp()
        r["created_at"] = r["created_at"].isoformat()
    return rows

# ----------------------------------------------------------------------
# LEARNED CANDIDATES
#
# Rows here hold NO raw values — only a label anchor and a character
# shape. See app/learning.py: skeletonize() discards the value before
# anything reaches this module. The DB enforces it too, via the
# chk_anchor_no_digits constraint.
# ----------------------------------------------------------------------

def record_candidates(candidates: list[dict]) -> None:
    """
    Upsert skeletons, incrementing support on repeat sightings.

    executemany rather than one multi-VALUES INSERT for the same reason
    record_detections uses it: ON CONFLICT can't see rows inserted by
    the same statement, so two identical skeletons in one prompt would
    raise a duplicate-key error.
    """
    rows: list[tuple[Any, ...]] = []
    for c in candidates or []:
        anchor = (c.get("anchor") or "").strip()
        shape = (c.get("shape") or "").strip()
        entity_type = (c.get("entity_type") or "OTHER_PII").strip()
        # Mirror the CHECK constraints so a bad row is skipped here
        # rather than raising out of the background task.
        if not (2 <= len(anchor) <= 40) or not (1 <= len(shape) <= 200):
            continue
        if any(ch.isdigit() for ch in anchor):
            continue
        rows.append((anchor, shape, entity_type))

    if not rows:
        return

    with get_cursor() as cur:
        cur.executemany(
            """
            INSERT INTO learned_candidates (anchor, shape, entity_type)
            VALUES (%s, %s, %s)
            ON CONFLICT (anchor, shape, entity_type)
            DO UPDATE SET
                support   = learned_candidates.support + 1,
                last_seen = now()
            """,
            rows,
        )


def fetch_candidates(
    status: str = "PENDING",
    min_support: int = 1,
    limit: int = 100,
) -> list[dict]:
    """Feeds the review screen: strongest candidates first."""
    with get_cursor() as cur:
        cur.execute(
            """
            SELECT candidate_id, anchor, shape, entity_type,
                   support, status, first_seen, last_seen
              FROM learned_candidates
             WHERE status = %s AND support >= %s
             ORDER BY support DESC, last_seen DESC
             LIMIT %s
            """,
            (status, min_support, limit),
        )
        rows = cur.fetchall()

    for r in rows:
        r["first_seen"] = r["first_seen"].isoformat()
        r["last_seen"] = r["last_seen"].isoformat()
    return rows


def set_candidate_status(candidate_id: int, status: str) -> bool:
    """PENDING -> SHADOW | APPROVED | REJECTED, from the review screen."""
    with get_cursor() as cur:
        cur.execute(
            "UPDATE learned_candidates SET status = %s WHERE candidate_id = %s",
            (status, candidate_id),
        )
        return cur.rowcount > 0