"""
synthesis.py
------------
Turns an approved (anchor, shape) skeleton into a real PatternSpec.

Two rules govern everything here:

  1. A synthesised pattern ALWAYS requires its label anchor. It has no
     validator behind it, so an unanchored one is a false-positive
     machine — see the POSTAL_CODE and CREDIT_CARD comments in
     pdf_processor.py for what shape-only patterns did in practice.

  2. Nothing is installed until it passes the must_keep gate. A rule
     that masks something the regression suite says must survive is
     rejected outright, no human review needed.
"""

from __future__ import annotations

import logging
import re

from app.redactor import (
    ENTITY_TAGS,
    PATTERNS,
    TEST_CASES,
    PatternSpec,
    _labelled,
)

LOGGER = logging.getLogger("prompt_armour.synthesis")

# Learned patterns enter demoted: no validator, no checksum, no human
# reasoning behind them. merge_findings() uses this to stop them
# out-labelling a validated deterministic hit.
LEARNED_CONFIDENCE = 0.70

# How many distinct sightings before a candidate may be promoted.
# A bare digit run is a much weaker signal than a structured shape,
# so it needs more evidence.
MIN_SUPPORT_STRUCTURED = 3
MIN_SUPPORT_WEAK = 10

# Labels the hand-written registry already owns. A learned rule must
# never shadow one — those specs have validators and careful scoping
# that a mined shape does not, and the gate corpus is too small to
# catch every collision on its own.
RESERVED_ANCHORS = frozenset(
    """
    password passwd pwd passphrase passkey pin secret token credential
    api key access private auth bearer aws ssn aadhaar pan gstin ifsc
    upi card credit debit cvv cvc expiry email phone mobile address
    name dob birth age patient mrn employee account iban routing
    version release commit build port exit code status latency
    """.split()
)

def anchor_is_reserved(anchor: str) -> bool:
    return any(word in RESERVED_ANCHORS for word in anchor.lower().split())

def is_weak_shape(shape: str) -> bool:
    """True for single-class shapes like \\d{8} — no separator, no mix."""
    return re.fullmatch(r"(?:\\d|\[A-Z\]|\[a-z\])\{\d+\}", shape) is not None


def required_support(shape: str) -> int:
    return MIN_SUPPORT_WEAK if is_weak_shape(shape) else MIN_SUPPORT_STRUCTURED


def anchor_to_regex(anchor: str) -> str:
    """
    'gr number' -> 'gr[\\s_-]*number'

    Each word escaped, joined by flexible separators so "GR_Number"
    and "gr number" both match the one rule.
    """
    words = [re.escape(w) for w in anchor.split() if w]
    if not words:
        return ""
    return r"[\s_-]*".join(words)


def build_pattern(anchor: str, shape: str) -> str | None:
    """Assemble the full regex string, or None if the inputs are unusable."""
    label = anchor_to_regex(anchor)
    if not label or not shape:
        return None

    # The trailing guard stops \d{8} matching the first 8 digits of a
    # longer number. Zero-width, so it sits safely inside the group.
    value = shape + r"(?![A-Za-z0-9])"

    # qualifier="" because the anchor already carries its own tail
    # ("no", "number", "id") — it was mined from real text.
    return _labelled(label, value, qualifier="")


# =====================================================================
# THE GATE
#
# Every must_keep string in the regression suite is something a
# previous bug over-masked. A new rule that touches any of them is
# repeating a bug we already fixed.
# =====================================================================

def _gate_corpus() -> list[str]:
    """Everything a learned pattern must leave alone."""
    corpus: list[str] = []
    for case in TEST_CASES:
        corpus.extend(case.get("must_keep", []))
        # Cases that expect zero entities are clean text end to end.
        if not case.get("expect"):
            corpus.append(case["text"])
    return corpus


def gate(pattern: str) -> tuple[bool, str | None]:
    """
    Returns (passed, reason_if_failed).

    Compiled with the same flags _spec() uses for labelled patterns
    (IGNORECASE), so the gate tests exactly what would run in Layer 1.
    """
    try:
        compiled = re.compile(pattern, re.IGNORECASE)
    except re.error as exc:
        return False, f"does not compile ({exc})"

    for sample in _gate_corpus():
        match = compiled.search(sample)
        if match:
            return False, f"would mask inside {sample[:48]!r}"

    # A pattern that matches nothing anywhere is useless but harmless;
    # a pattern that matches the empty string is neither.
    if compiled.search("") is not None:
        return False, "matches the empty string"

    return True, None


def synthesize(candidate: dict) -> PatternSpec | None:
    """
    Skeleton -> PatternSpec, or None if it fails the gate.

    `candidate` is a row from learned_candidates.
    """
    anchor = (candidate.get("anchor") or "").strip()
    shape = (candidate.get("shape") or "").strip()
    entity_type = (candidate.get("entity_type") or "OTHER_PII").strip()

    if anchor_is_reserved(anchor):
        LOGGER.warning("Candidate %r REJECTED: anchor collides with a "
            "hand-written pattern", anchor)
        return None

    if entity_type not in ENTITY_TAGS:
        entity_type = "OTHER_PII"

    pattern = build_pattern(anchor, shape)
    if pattern is None:
        LOGGER.warning("Candidate %r: could not build a pattern", anchor)
        return None

    passed, reason = gate(pattern)
    if not passed:
        LOGGER.warning("Candidate %r REJECTED by gate: %s", anchor, reason)
        return None

    return PatternSpec(
        entity_type=entity_type,
        regex=re.compile(pattern, re.IGNORECASE),
        confidence=LEARNED_CONFIDENCE,
        validator=None,
        locale="global",
        learned=True,
    )


def load_approved(candidates: list[dict]) -> list[PatternSpec]:
    """Synthesise every approved candidate that clears its threshold."""
    specs: list[PatternSpec] = []
    for row in candidates:
        if row.get("support", 0) < required_support(row.get("shape", "")):
            continue
        spec = synthesize(row)
        if spec is not None:
            specs.append(spec)
    LOGGER.info("Installed %d learned pattern(s)", len(specs))
    return specs