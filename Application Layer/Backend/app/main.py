"""
main.py
-------
Entry point. Run it with:

    uvicorn app.main:app --reload

Live at http://127.0.0.1:8000, interactive docs at /docs

Flow (no API keys, no in-house LLM call):

  1. Input    -> POST /v1/proxy/chat  {prompt, provider}
  2. Mask     -> redactor.redact()
  3. Redirect -> we DON'T call an LLM API. We hand back the masked
                 prompt plus the web-chat URL for the provider the
                 user picked (Claude / ChatGPT / Grok). The frontend
                 copies masked_prompt to the clipboard and opens
                 redirect_url in a new tab.
  4. Respond  -> masked_prompt + entities_found + redirect_url + session_id
  5. Log      -> Postgres audit trail (entity counts only, never the
                 raw or masked prompt). Best-effort: a dead DB must
                 never break the product.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import (
    BackgroundTasks,
    FastAPI,
    File,
    HTTPException,
    Query,
    UploadFile,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool

from app.db import close_pool, open_pool
from app.redactor import get_redactor, get_session, redact
from app.repository import (
    create_log,
    fetch_candidates,
    fetch_recent_logs,
    finish_log,
    record_candidates,
    record_detections,
    set_candidate_status,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
)
logger = logging.getLogger("promptarmor")


# =======================================================================
# CONFIG
# =======================================================================

MAX_PROMPT_CHARS = 100_000          # Presidio slows to a crawl past this
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
UPLOAD_CHUNK = 1024 * 1024

# Comma-separated list, e.g. "http://localhost:5173,https://promptarmor.app"
ALLOWED_ORIGINS = [
    o.strip()
    for o in os.getenv("PROMPTARMOR_ALLOWED_ORIGINS", "*").split(",")
    if o.strip()
] or ["*"]

ProviderName = Literal["claude", "gpt", "grok"]

PROVIDER_URLS: dict[str, str] = {
    "claude": "https://claude.ai/new",
    "gpt": "https://chatgpt.com/",
    "grok": "https://grok.com/",
}
PROVIDER_LABELS = {"claude": "Claude", "gpt": "ChatGPT", "grok": "Grok"}

IMAGE_MEDIA_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",     # NOT image/jpg
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
    ".tiff": "image/tiff",
    ".tif": "image/tiff",     # NOT image/tif
}
IMAGE_SUFFIXES = set(IMAGE_MEDIA_TYPES)

SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
UNSAFE_FILENAME_CHARS = re.compile(r"[^A-Za-z0-9._-]+")


# =======================================================================
# LIFESPAN
#
# Loads Presidio's spaCy model once at boot so the first real user
# doesn't eat a multi-second cold start. Postgres failure at startup is
# logged and tolerated - audit logging degrades, the product keeps
# working. The redactor is NOT optional, so a failure there is fatal.
# =======================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        await run_in_threadpool(open_pool)
        app.state.db_ready = True
        logger.info("Postgres pool opened")
    except Exception:
        app.state.db_ready = False
        logger.exception("Postgres unavailable at startup - audit logging disabled")

    await run_in_threadpool(get_redactor().warmup)
    logger.info("Redactor warm")

    # Needs the pool, so it comes after both.
    await run_in_threadpool(refresh_learned_patterns)

    yield

    if getattr(app.state, "db_ready", False):
        try:
            await run_in_threadpool(close_pool)
        except Exception:
            logger.exception("Error closing Postgres pool")


app = FastAPI(title="PromptArmor", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =======================================================================
# HELPERS
# =======================================================================

def safe_filename(raw: str | None, fallback: str = "upload") -> str:
    """Strip directories and anything that could poison a header."""
    base = Path(raw or "").name
    cleaned = UNSAFE_FILENAME_CHARS.sub("_", base).strip("._")
    return (cleaned or fallback)[:100]


def resolve_session_id(session: Any, requested: str | None) -> str | None:
    """The redactor owns session identity; fall back to what was sent."""
    for attr in ("session_id", "id"):
        value = getattr(session, attr, None)
        if isinstance(value, str) and value:
            return value
    if isinstance(session, dict):
        value = session.get("session_id") or session.get("id")
        if isinstance(value, str) and value:
            return value
    return requested

def learn_from(prompt: str, findings: list[dict]) -> None:
    """
    Best-effort. Persists (anchor, shape) skeletons only — skeletonize()
    discards the raw value before returning, so nothing sensitive
    reaches the database.
    """
    try:
        from app.learning import skeletonize
        record_candidates(skeletonize(prompt, findings))
    except Exception:
        logger.exception("Failed to record learning candidates")

def refresh_learned_patterns() -> int:
    """
    Rebuild the learned half of the pattern set from APPROVED rows.

    Best-effort: a dead DB means no learned patterns, not a dead API.
    """
    try:
        from app.synthesis import load_approved
        rows = fetch_candidates(status="APPROVED", min_support=1, limit=500)
        specs = load_approved(rows)
        count = get_redactor().install_learned(specs)
        logger.info("Learned patterns active: %d", count)
        return count
    except Exception:
        logger.exception("Could not refresh learned patterns")
        return 0

def log_redaction(
    entities_found: dict[str, int],
    findings: list[dict],
    provider: str,
    status: str = "COMPLETED",
    processing_time_ms: int | None = None,
) -> None:
    """Best-effort audit write. Never raises into the request path."""
    sources = {f.get("source") for f in findings if f.get("source")}
    method = "+".join(sorted(sources)).upper()[:32] if sources else "NONE"
    label = PROVIDER_LABELS.get(provider, provider)
    verb = "masked" if status == "COMPLETED" else "blocked"
    try:
        log_id = create_log(
            activity_title=f"Prompt {verb} → {label}",
            input_type="PROMPT",
            status=status,
            masking_method="PLACEHOLDER",
            processing_time_ms=processing_time_ms,
        )
        if entities_found:
            record_detections(
                log_id,
                entities_found,
                detection_method=method,
                masking_method="PLACEHOLDER",
            )
    except Exception:
        logger.exception("Failed to persist redaction audit entry")


def try_create_log(**kwargs) -> int | None:
    try:
        return create_log(**kwargs)
    except Exception:
        logger.exception("Failed to open audit entry")
        return None


def try_finish_log(log_id: int | None, **kwargs) -> None:
    if log_id is None:
        return
    try:
        finish_log(log_id, **kwargs)
    except Exception:
        logger.exception("Failed to close audit entry")


# =======================================================================
# SCHEMAS
# =======================================================================

class PromptRequest(BaseModel):
    prompt: str = Field(
        ...,
        min_length=1,
        max_length=MAX_PROMPT_CHARS,
        description="The raw user prompt.",
    )
    provider: ProviderName = Field(...)
    session_id: str | None = Field(
        None, description="Echo back to keep placeholders stable."
    )


class ChatResponse(BaseModel):
    masked_prompt: str
    entities_found: dict[str, int]
    provider: str
    redirect_url: str
    session_id: str | None
    degraded_layers: list[str] = []
    sources: list[str] = []


# =======================================================================
# ROUTES
# =======================================================================

@app.get("/")
def health_check():
    """Hit this first when debugging. Reports subsystem status."""
    return {
        "status": "PromptArmor is running",
        "database": "up" if getattr(app.state, "db_ready", False) else "degraded",
    }


@app.post("/v1/proxy/chat", response_model=ChatResponse)
async def proxy_chat(body: PromptRequest, background: BackgroundTasks):
    """
    The core endpoint. The prompt is sanitized before it goes anywhere
    near an external chat UI, and this backend never sees an LLM API key.
    """
    # Validate the redirect target up front, before doing any work.
    redirect_url = PROVIDER_URLS.get(body.provider)
    if redirect_url is None:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown provider '{body.provider}'. "
            f"Choose one of: {', '.join(PROVIDER_URLS)}.",
        )

    if body.session_id is not None and not SESSION_ID_RE.match(body.session_id):
        raise HTTPException(status_code=400, detail="Malformed session_id.")

    # Step 2: Mask. redact() is CPU-bound (spaCy), so keep it off the loop.
    session = get_session(body.session_id)
    started = time.perf_counter()
    try:
        result = await run_in_threadpool(redact, body.prompt, session=session)
    except Exception:
        logger.exception("Redactor raised while sanitizing")
        raise HTTPException(status_code=500, detail="Sanitization engine error.")
    elapsed_ms = int((time.perf_counter() - started) * 1000)

    entities_found = result.get("entities_found") or {}
    findings = result.get("findings") or []

    # Fail-closed: Layer 5 re-scanned our own output. If anything survived,
    # or the input was refused, do NOT hand back a "sanitized" prompt.
    if result.get("blocked") or not result.get("verified"):
        reason = result.get("block_reason") or "Prompt could not be sanitized safely."
        logger.error("Sanitization not certified: %s", reason)
        # A refusal is exactly the event an audit trail should record.
        background.add_task(
            log_redaction, entities_found, findings, body.provider, "BLOCKED", elapsed_ms
        )
        background.add_task(learn_from, body.prompt, findings)
        raise HTTPException(status_code=422, detail=reason)

    # Step 5: Log after the response is sent (metadata only, never the prompt).
    background.add_task(
        log_redaction, entities_found, findings, body.provider, "COMPLETED", elapsed_ms
    )
    background.add_task(learn_from, body.prompt, findings)

    # Step 4: Respond. session_id goes back so the client can reuse it.
    return ChatResponse(
        masked_prompt=result["masked_text"],
        entities_found=entities_found,
        provider=body.provider,
        redirect_url=redirect_url,
        session_id=resolve_session_id(session, body.session_id),
        degraded_layers=result.get("degraded_layers") or [],
        sources=sorted({f["source"] for f in findings}),
    )


@app.post("/v1/proxy/sanitize-file")
async def proxy_sanitize_file(file: UploadFile = File(...)):
    """
    Takes a PDF or image and returns a sanitized version in the same
    format. Processors are imported lazily so that a missing PyMuPDF or
    Tesseract doesn't stop the rest of the app from booting.
    """
    name = safe_filename(file.filename)
    suffix = Path(name).suffix.lower()

    if suffix == ".pdf":
        kind, input_type, media = "pdf", "PDF", "application/pdf"
    elif suffix in IMAGE_SUFFIXES:
        kind, input_type, media = "image", "IMAGE", IMAGE_MEDIA_TYPES[suffix]
    else:
        raise HTTPException(status_code=400, detail="Please upload a PDF or an image.")

    if file.size is not None and file.size > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=400, detail="File too large (15MB limit).")

    work_dir = tempfile.mkdtemp(prefix="promptarmor_upload_")

    def cleanup() -> None:
        shutil.rmtree(work_dir, ignore_errors=True)

    input_path = str(Path(work_dir) / f"input{suffix}")
    output_path = str(Path(work_dir) / f"sanitized_{name}")

    # Stream to disk instead of holding the whole file in RAM, and stop
    # the moment the cap is exceeded (file.size can be absent or lie).
    try:
        total = 0
        with open(input_path, "wb") as fh:
            while chunk := await file.read(UPLOAD_CHUNK):
                total += len(chunk)
                if total > MAX_UPLOAD_BYTES:
                    cleanup()
                    raise HTTPException(
                        status_code=400, detail="File too large (15MB limit)."
                    )
                fh.write(chunk)
        if total == 0:
            cleanup()
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    except HTTPException:
        raise
    except Exception:
        cleanup()
        logger.exception("Failed to spool upload to disk")
        raise HTTPException(status_code=500, detail="Could not read the uploaded file.")

    log_id = await run_in_threadpool(
        try_create_log,
        activity_title=f"{input_type} sanitized",
        input_type=input_type,
        status="PROCESSING",
        masking_method="FULL_REDACTION",
        file_name=name,
    )

    started = time.perf_counter()
    try:
        if kind == "pdf":
            from app.pdf_processor import sanitize_pdf
            await run_in_threadpool(sanitize_pdf, input_path, output_path)
        else:
            from app.ocr_processor import sanitize_image
            await run_in_threadpool(sanitize_image, input_path, output_path)

        # A processor that returns without writing anything would
        # otherwise fail mid-response and leak the temp directory.
        if not Path(output_path).exists() or Path(output_path).stat().st_size == 0:
            raise RuntimeError("processor produced no output file")
    except Exception:
        cleanup()
        logger.exception("Sanitization failed for %s", name)
        await run_in_threadpool(
            try_finish_log,
            log_id,
            status="FAILED",
            processing_time_ms=int((time.perf_counter() - started) * 1000),
        )
        # Deliberately generic - don't leak internals to the client.
        raise HTTPException(
            status_code=500, detail="Sanitization failed for this file."
        )

    await run_in_threadpool(
        try_finish_log,
        log_id,
        status="COMPLETED",
        processing_time_ms=int((time.perf_counter() - started) * 1000),
    )

    return FileResponse(
        output_path,
        media_type=media,
        filename=f"sanitized_{name}",
        background=BackgroundTask(cleanup),
    )


@app.get("/v1/audit-log")
async def audit_log(limit: int = Query(50, ge=1, le=500)):
    """Lets the dashboard (or a judge) see the audit trail directly."""
    try:
        return await run_in_threadpool(fetch_recent_logs, limit)
    except Exception:
        logger.exception("Failed to read audit log")
        # The dashboard polls this every 15s - give it something it can
        # render as a degraded state rather than an opaque 500.
        raise HTTPException(
            status_code=503, detail="Audit log temporarily unavailable."
        )

CANDIDATE_STATUSES = {"PENDING", "SHADOW", "APPROVED", "REJECTED"}


class CandidateDecision(BaseModel):
    status: Literal["SHADOW", "APPROVED", "REJECTED"]


@app.get("/v1/learned-candidates")
async def learned_candidates(
    status: str = Query("PENDING"),
    min_support: int = Query(1, ge=1, le=1000),
    limit: int = Query(100, ge=1, le=500),
):
    """Field formats mined from traffic, awaiting human review."""
    if status not in CANDIDATE_STATUSES:
        raise HTTPException(
            status_code=400,
            detail=f"status must be one of: {', '.join(sorted(CANDIDATE_STATUSES))}.",
        )
    try:
        return await run_in_threadpool(fetch_candidates, status, min_support, limit)
    except Exception:
        logger.exception("Failed to read learned candidates")
        raise HTTPException(
            status_code=503, detail="Candidate list temporarily unavailable."
        )


@app.post("/v1/learned-candidates/{candidate_id}/decision")
async def decide_candidate(candidate_id: int, body: CandidateDecision):
    """A human approves, shadows, or rejects a proposed pattern."""
    try:
        updated = await run_in_threadpool(
            set_candidate_status, candidate_id, body.status
        )
    except Exception:
        logger.exception("Failed to update candidate %s", candidate_id)
        raise HTTPException(status_code=503, detail="Could not record the decision.")

    if not updated:
        raise HTTPException(status_code=404, detail="No such candidate.")

    # An approval changes what Layer 1 masks — apply it now, not at
    # the next restart.
    if body.status == "APPROVED":
        await run_in_threadpool(refresh_learned_patterns)

    return {"candidate_id": candidate_id, "status": body.status}