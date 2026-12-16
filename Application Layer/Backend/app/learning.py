"""
learning.py
-----------
Turns a missed detection into a (anchor, shape) skeleton.

The raw value enters this module and never leaves it. Nothing here
returns, logs, or stores the value itself — only its character shape
and the label word that preceded it.
"""

from __future__ import annotations

import re

MAX_VALUE_CHARS = 64
MAX_ANCHOR_CHARS = 40
ANCHOR_LOOKBACK = 60

# Filler that sits between a label and its value.
_FILLER = frozenset(
    "my our the a an is are was were his her their this that of for to and".split()
)

# A capitalised label is allowed only if it ends in one of these.
# "Member ID" passes; "Ravi Kumar" does not.
_LABEL_TAIL = frozenset(
    """
    id no nos num number code codes ref reference key account acct
    policy claim member membership employee patient customer client
    invoice order ticket case record licence license permit token
    registration roll enrolment enrollment passport visa uan pf tin
    gst gstin pan aadhaar mrn abha
    """.split()
)

# Tokens that mean "this isn't a label" — reused from the redactor's
# own vocabulary so the two stay consistent.
_ANCHOR_MIN_LEN = 2

_CLASSES = (
    (re.compile(r"[A-Z]"), "[A-Z]"),
    (re.compile(r"[a-z]"), "[a-z]"),
    (re.compile(r"[0-9]"), r"\d"),
    (re.compile(r"\s"), r"\s"),
)


def _class_of(ch: str) -> str:
    for pattern, token in _CLASSES:
        if pattern.match(ch):
            return token
    return re.escape(ch)      # literal separator: - / . @ etc.


def shape_of(value: str) -> str | None:
    """'LIC-4471028' -> '[A-Z]{3}\\-\\d{7}'. None if unusable."""
    if not value or len(value) > MAX_VALUE_CHARS:
        return None

    parts: list[str] = []
    current = _class_of(value[0])
    count = 1

    for ch in value[1:]:
        token = _class_of(ch)
        if token == current:
            count += 1
        else:
            parts.append(current if count == 1 else f"{current}{{{count}}}")
            current, count = token, 1
    parts.append(current if count == 1 else f"{current}{{{count}}}")

    shape = "".join(parts)
    # A shape that's one unbounded class is too generic to be a rule.
    if re.fullmatch(r"(?:\[A-Za-z\]|\[a-z\]|\[A-Z\]|\\d)\{\d+\}", shape):
        if not re.search(r"\\d", shape):
            return None
    return shape

def anchor_before(text: str, start: int, taken: list[tuple[int, int]]) -> str | None:
    """
    The label word(s) immediately before a value, on the same line.
    Returns None when no safe anchor exists — that's the common case
    and it's the correct outcome.
    """
    base = max(0, start - ANCHOR_LOOKBACK)
    left = text[base:start]

    newline = left.rfind("\n")                       # same line only
    if newline != -1:
        base += newline + 1
        left = left[newline + 1:]

    left = re.sub(r"[\s:=\-]+$", "", left)           # drop the connector

    # Keep absolute offsets so RULE 4 can be trusted.
    toks = [
        (m.group(), base + m.start(), base + m.end())
        for m in re.finditer(r"[A-Za-z][A-Za-z.]*", left)
    ][-3:]
    if not toks:
        return None

    # RULE 1: strip filler from both ends.
    while toks and toks[0][0].lower() in _FILLER:
        toks.pop(0)
    while toks and toks[-1][0].lower() in _FILLER:
        toks.pop()
    if not toks:
        return None

    # RULE 2: a capitalised label must end in a field word. "Member ID"
    # is a label; "Ravi Kumar" is a person, and this is what separates
    # them without throwing away every sentence-initial label.
    if any(t[:1].isupper() for t, _, _ in toks):
        if toks[-1][0].rstrip(".").lower() not in _LABEL_TAIL:
            return None

    # RULE 3: an anchor is a word, never a value.
    if any(re.search(r"\d", t) for t, _, _ in toks):
        return None

    anchor = " ".join(t.rstrip(".").lower() for t, _, _ in toks)
    if not (_ANCHOR_MIN_LEN <= len(anchor) <= MAX_ANCHOR_CHARS):
        return None

    # RULE 4: the anchor must not overlap anything detected as sensitive.
    a_start, a_end = toks[0][1], toks[-1][2]
    if any(a_start < t_end and a_end > t_start for t_start, t_end in taken):
        return None

    return anchor

# Entry Point:
def skeletonize(text: str, findings: list[dict]) -> list[dict]:
    """LLM-only findings -> learnable skeletons. Raw values are discarded."""
    taken = [(f["start"], f["end"]) for f in findings]
    out: list[dict] = []
    seen: set[tuple[str, str, str]] = set()

    for finding in findings:
        sources = set(finding.get("source", "").split("+"))
        # Anything the deterministic layers already saw needs no new rule.
        if sources & {"regex", "presidio"}:
            continue
        if not sources & {"llm", "heuristic", "encoded"}:
            continue

        value = text[finding["start"]:finding["end"]]
        shape = shape_of(value)
        if shape is None:
            continue

        anchor = anchor_before(text, finding["start"], taken)
        if anchor is None:
            continue

        key = (anchor, shape, finding["entity_type"])
        if key in seen:
            continue
        seen.add(key)
        out.append({
            "anchor": anchor,
            "shape": shape,
            "entity_type": finding["entity_type"],
        })

    return out

if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

    # (text, findings) pairs shaped exactly like redact() returns.
    cases = [
        # SHOULD learn: label not in PATTERNS, LLM-only find.
        ("The claim reference is CLM-77device4210 for this ticket.",
         [{"start": 24, "end": 37, "entity_type": "OTHER_PII", "source": "llm"}]),
        # SHOULD NOT learn: anchor is a person's name.
        ("Contact Ravi Kumar 9876543210 for details.",
         [{"start": 19, "end": 29, "entity_type": "PHONE_NUMBER", "source": "llm"}]),
        # SHOULD NOT learn: regex already covers it.
        ("My policy no. is LIC-4471028.",
         [{"start": 17, "end": 28, "entity_type": "ACCOUNT_NUMBER", "source": "regex"}]),
    ]

    for text, findings in cases:
        print(repr(text))
        print("  ->", skeletonize(text, findings), "\n")