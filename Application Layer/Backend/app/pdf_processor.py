"""
pdf_processor.py
----------------

PDF sanitization pipeline:

PDF
  ↓
PyMuPDF
  ↓
Extract text + coordinates
  ↓
Presidio + Custom Regex
  ↓
Map findings → PDF coordinates
  ↓
Semantic replacement tags
  ↓
Apply PDF redactions
  ↓
Sanitized PDF

Phase 1:
    Native PDF text

Phase 2:
    Embedded/scanned images → OCR + Ollama Vision
"""

from __future__ import annotations

import re
import base64
import tempfile

from dataclasses import dataclass
from pathlib import Path

import fitz  # PyMuPDF
import requests
import hashlib

from app.ocr_processor import sanitize_image, analyzer, ENTITIES_TO_CATCH
from presidio_analyzer import BatchAnalyzerEngine
from concurrent.futures import ThreadPoolExecutor


batch_analyzer = BatchAnalyzerEngine(
    analyzer_engine=analyzer
)


# =====================================================================
# CONFIGURATION
# =====================================================================

MIN_TEXT_LENGTH = 1

# Extra room (in PDF points) added around a word's bounding box before
# drawing the redaction box, and the font size used for the replacement
# tag. Without this, a tag like "<CREDIT_CARD>" (13 characters) was
# being squeezed into a box only as wide as the original digits it's
# replacing, so PyMuPDF could clip or fail to render it.
REDACT_PAD_X = 1.0
REDACT_PAD_Y = 0.0
REDACT_FONT_SIZE = 6

# Non-fatal problems from the last sanitize_pdf() run.
PIPELINE_WARNINGS: list[str] = []


ENTITY_TAGS = {
    "PERSON": "<NAME>",
    "EMAIL_ADDRESS": "<EMAIL>",
    "PHONE_NUMBER": "<PHONE>",
    "CREDIT_CARD": "<CREDIT_CARD>",
    "US_SSN": "<SSN>",
    "LOCATION": "<LOCATION>",
    "DATE_TIME": "<DATE>",
    "DATE": "<DATE>",
    "ADDRESS": "<ADDRESS>",
    # Was missing — POSTAL_CODE is detected by CUSTOM_PATTERNS below but
    # had no tag here, so it silently fell back to the generic
    # "<SENSITIVE>" default instead of a proper label.
    "POSTAL_CODE": "<POSTAL_CODE>",
    # classify_ollama_phrase() returns "SENSITIVE" as its catch-all;
    # make that mapping explicit instead of relying on the .get default.
    "SENSITIVE": "<SENSITIVE>",
    "AWS_ACCESS_KEY": "<AWS_ACCESS_KEY>",
    "AWS_SECRET_KEY": "<AWS_SECRET_KEY>",
    "STRIPE_KEY": "<API_KEY>",
    "OPENAI_KEY": "<API_KEY>",
    "GITHUB_TOKEN": "<API_KEY>",
    "GOOGLE_API_KEY": "<API_KEY>",
    "SLACK_TOKEN": "<API_KEY>",
    "API_KEY": "<API_KEY>",
    "JWT": "<JWT>",
    "PRIVATE_KEY": "<PRIVATE_KEY>",
    "PASSWORD": "<PASSWORD>",
    "CVV": "<CVV>",
    "EXPIRY": "<EXPIRY>",
    "AADHAAR": "<AADHAAR>",
    "PAN": "<PAN>",
    "GSTIN": "<GSTIN>",
    "IFSC": "<IFSC>",
    "UPI_ID": "<UPI_ID>",
    "PASSPORT_NUMBER": "<PASSPORT>",
    "ACCOUNT_NUMBER": "<ACCOUNT>",
    "BEARER_TOKEN": "<TOKEN>",
    "WEBHOOK_SECRET": "<WEBHOOK_SECRET>",
    "VOTER_ID": "<VOTER_ID>",
    "USERNAME": "<USERNAME>",
    "IP_ADDRESS": "<IP>",
    "IPV6": "<IP>",
    "MAC_ADDRESS": "<MAC>",
    "DEVICE_ID": "<DEVICE_ID>",
    "DRIVING_LICENCE": "<DRIVING_LICENCE>",
}


# =====================================================================
# OLLAMA VISION CONFIGURATION
# =====================================================================

OLLAMA_URL = "http://localhost:11434/api/chat"

OLLAMA_VISION_MODEL = "qwen3-vl:8b"

OLLAMA_TIMEOUT = 120

# Keep the 8B weights resident between pages instead of paying a
# model load per call.
OLLAMA_KEEP_ALIVE = "15m"

# The model only ever outputs a short list of phrases. Without a cap
# it can ramble for thousands of tokens on a dense page.
OLLAMA_NUM_PREDICT = 512

# Page text + image tokens. Ollama's default (4096) silently truncates
# dense pages; anything much larger just slows prefill down.
OLLAMA_NUM_CTX = 8192

# Pages are independent, and each one is blocked on network I/O.
PAGE_WORKERS = 3

OLLAMA_PDF_PROMPT = """
You are the contextual privacy detector inside Prompt-Armour.

You are reviewing a PDF page that has already been processed by
Presidio and regular expressions.

Your job is to identify sensitive information that those systems may
have missed.

Look for things such as:

- person's names
- email addresses
- phone numbers
- addresses
- dates of birth
- government IDs
- passport numbers
- driver's license numbers
- medical record numbers
- patient information
- account numbers
- passwords and passphrases
- API keys, access tokens, bearer tokens
- AWS access key IDs and secret access keys
- credit/debit card numbers
- private keys and certificates
- employee IDs
- usernames
- sensitive handwritten information
- confidential document identifiers
- QR/barcode-related identifying information
- other personally identifiable information

IMPORTANT:

1. Return ONLY sensitive text that is visibly present.
2. Use the exact text as it appears.
3. Do not return explanations.
4. Do not return categories.
5. Do not invent information.
6. Do not return text that is already represented by a semantic tag
   such as <NAME>, <EMAIL>, etc.
7. Return one sensitive phrase per line.
8. If nothing additional is sensitive, return:

NONE

Existing findings already detected by Presidio/Regex:
{existing_findings}

Do not return these findings again.

Native PDF text extracted from this page:
{pdf_text}
"""

# =====================================================================
# RENDER PDF PAGE FOR VISION
# =====================================================================

def render_page_for_vision(
    page: fitz.Page,
    dpi: int = 130,
) -> tuple[bytes, int, int]:
    """
    Render a PDF page into PNG bytes for Ollama Vision.

    Returns:

        png_bytes
        width
        height
    """

    zoom = dpi / 72

    matrix = fitz.Matrix(
        zoom,
        zoom,
    )

    pixmap = page.get_pixmap(
        matrix=matrix,
        alpha=False,
    )

    png_bytes = pixmap.tobytes(
        "png"
    )

    return (
        png_bytes,
        pixmap.width,
        pixmap.height,
    )


# =====================================================================
# CREDENTIAL / SECRET PATTERNS
# =====================================================================
#
# Provider-prefixed formats are high confidence — a string starting
# AKIA or sk_live_ is a credential, full stop. Generic labelled
# patterns are lower confidence and require the label nearby.
# =====================================================================

SECRET_PATTERNS = {

    # AKIAIOSFODNN7EXAMPLE
    "AWS_ACCESS_KEY": re.compile(
        r"\b(?:A3T[A-Z0-9]|AKIA|ABIA|ACCA|ASIA)"
        r"[A-Z0-9]{16}\b"
    ),

    # 40-char base64-ish secret, label required (too generic alone)
    "AWS_SECRET_KEY": re.compile(
        r"(?i)aws[^\n]{0,24}?"
        r"(?:secret|private)[^\n]{0,24}?"
        r"[:=]\s*"
        r"([A-Za-z0-9/+=]{40})\b"
    ),

    # sk_test_51Nx..., pk_live_..., rk_test_...
    "STRIPE_KEY": re.compile(
        r"\b(?:sk|pk|rk)_(?:test|live)_"
        r"[A-Za-z0-9]{10,247}\b"
    ),

    # sk-..., sk-proj-...
    "OPENAI_KEY": re.compile(
        r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}\b"
    ),

    # ghp_, gho_, github_pat_
    "GITHUB_TOKEN": re.compile(
        r"\b(?:gh[pousr]|github_pat)_"
        r"[A-Za-z0-9_]{20,255}\b"
    ),

    "GOOGLE_API_KEY": re.compile(
        r"\bAIza[0-9A-Za-z\-_]{35}\b"
    ),

    "SLACK_TOKEN": re.compile(
        r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b"
    ),

    "JWT": re.compile(
        r"\beyJ[A-Za-z0-9_-]{8,}"
        r"\.[A-Za-z0-9_-]{2,}"
        r"\.[A-Za-z0-9_-]{2,}\b"
    ),

    "PRIVATE_KEY": re.compile(
        r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP )?"
        r"PRIVATE KEY-----"
    ),

    # Labelled, same line: "Password: hunter2"
    "PASSWORD": re.compile(
        r"(?i)\b(?:password|passwd|pwd|passphrase)\b"
        # Either an explicit colon/equals, OR whitespace where the value
        # contains a non-letter. "Password Data" is a heading, not a secret.
        r"(?:\s*[:=]\s*|\s+(?=\S*[^A-Za-z\s]))"
        r"(\S{4,128})"
    ),

    "API_KEY": re.compile(
        r"(?i)\b(?:api[\s_-]*key|api[\s_-]*token"
        r"|access[\s_-]*token|secret[\s_-]*key"
        r"|client[\s_-]*secret|auth[\s_-]*token)\b"
        r"\s*[:=]?\s*"
        r"([A-Za-z0-9_\-./+=]{12,256})"
    ),

    "BEARER_TOKEN": re.compile(
        r"(?i)\bbearer\s+([A-Za-z0-9._~+/=-]{8,})"
    ),

    "WEBHOOK_SECRET": re.compile(
        r"\bwhsec_[A-Za-z0-9_-]{8,}\b"
    ),
}


def _looks_like_secret(text: str) -> bool:
    """
    True if the line contains anything credential-shaped. Used to stop
    the address sweep from swallowing a key as address content.
    """

    if CUSTOM_PATTERNS["CREDIT_CARD"].search(text):
        return True

    return any(
        pattern.search(text)
        for pattern in SECRET_PATTERNS.values()
    )


# =====================================================================
# CUSTOM REGEX PATTERNS
# =====================================================================
#
# Presidio is good, but we don't want Prompt-Armour to depend entirely
# on Presidio's built-in recognizers.
#
# These patterns are intentionally conservative.
# =====================================================================

CUSTOM_PATTERNS = {

    # Examples:
    # 12/04/2003
    # 12-04-2003
    # 12.04.2003
    # 2003-04-12
    "DATE": re.compile(
        r"\b(?:"
        r"(?:0?[1-9]|[12]\d|3[01])"
        r"[-/.]"
        r"(?:0?[1-9]|1[0-2])"
        r"[-/.]"
        r"(?:19|20)\d{2}"
        r"|"
        r"(?:19|20)\d{2}"
        r"[-/.]"
        r"(?:0?[1-9]|1[0-2])"
        r"[-/.]"
        r"(?:0?[1-9]|[12]\d|3[01])"
        r")\b"
    ),

    # Indian / international-ish phone numbers
    #
    # Examples:
    # 9876543210
    # +91 9876543210
    # +91-9876543210
    # 09876543210
    "PHONE_NUMBER": re.compile(
        r"(?<!\d)"
        r"(?:\+?\d{1,3}[\s-]?)?"
        r"(?:\d{10})"
        r"(?!\d)"
    ),

    # Email
    "EMAIL_ADDRESS": re.compile(
        r"\b[A-Za-z0-9._%+-]+"
        r"@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
    ),

    # Credit/debit-card-like numbers.
    #
    # Was: (?:\d[ -]?){13,19} — this counted digit-repetitions, not
    # digit groups, so it would happily match straight through a
    # single space between two UNRELATED numbers. Concrete failure
    # case: "9876543210 12345" (a 10-digit phone number, a space,
    # then an unrelated 5-digit ID) totals 15 digit-repetitions,
    # which sat inside the old 13-19 range — the whole thing got
    # matched and tagged as one <CREDIT_CARD>, merging two unrelated
    # values into a false hit.
    #
    # Now it only matches either a properly grouped card number
    # (4-4-4-(1 to 4) digits, the standard real-world format) or an
    # unbroken run of 13-19 digits with no separators at all — a
    # single stray space between two shorter numbers satisfies
    # neither alternative.
    #
    # Examples still matched:
    # 4111 1111 1111 1111
    # 4111-1111-1111-1111
    # 4111111111111111
    "CREDIT_CARD": re.compile(
        r"(?<!\d)"
        r"(?:"
        r"\d{4}[ -]\d{4}[ -]\d{4}[ -]\d{1,4}"
        r"|"
        r"\d{13,19}"
        r")"
        r"(?!\d)"
    ),

    # US SSN
    "US_SSN": re.compile(
        r"\b\d{3}-\d{2}-\d{4}\b"
    ),

    # Indian PIN code.
    # Was a bare [1-9]\d{5}, which matched ANY six-digit number —
    # invoice numbers, amounts, order IDs. Now the label is required.
    # Unlabelled PINs inside an address block are still caught by the
    # address sweep, so this loses very little recall.
    "POSTAL_CODE": re.compile(
        r"(?i)"
        r"\b(?:pin|pin\s*code|postal\s*code|zip|zip\s*code)"
        r"\s*[:\-]?\s*"
        r"(?<!\d)([1-9]\d{5})(?!\d)"
    ),


    # Explicit address fields.
    #
    # Examples:
    # Address: New Delhi
    # Address: 42 MG Road, New Delhi
    # Home Address: New Delhi
    # Permanent Address: 42 MG Road, New Delhi
    # Residential Address: New Delhi
    #
    # Was: (.+?)\s*$ — anchored to the true end of the line text, so
    # a lazy quantifier still had no choice but to expand all the way
    # to the end of the string. On any line where something else
    # followed the address (e.g. "Permanent Address: New Delhi
    # Phone: 9876543210" grouped as one PDF text line), the capture
    # swallowed everything after the label, phone number included,
    # into a single oversized "address" redaction.
    #
    # Now the capture stops at either 2+ consecutive spaces (a
    # common visual gap between adjacent form fields extracted onto
    # one line) or true end-of-line — whichever comes first — and is
    # additionally capped at 120 characters as a hard ceiling so a
    # single very long unbroken line can't blow past both stopping
    # conditions and over-capture regardless.
    #
    # Residual limitation: two fields separated by only a single
    # space on the same extracted line still can't be perfectly
    # split by regex alone — that needs layout-aware extraction,
    # which is a bigger change than a regex tweak.
    "ADDRESS": re.compile(
        r"(?i)"
        r"(?:"
        r"\b(?:address|home\s+address|"
        r"permanent\s+address|"
        r"residential\s+address|"
        r"current\s+address|"
        r"present\s+address)"
        r"\s*[:\-]\s*"
        r")"
        r"(\S.{0,119}?)"
        r"(?:\s{2,}|\s*$)"
    ),

    "CVV": re.compile(
        r"(?i)\bc[vwu]{1,2}[vc]?\s*[:;\-\.]?\s*(\d{3,4})\b"
    ),
    "EXPIRY": re.compile(
        r"(?i)\bexp(?:iry|iration)?\s*(?:date)?\s*[:\-]?\s*(\d{1,2}\s*/\s*\d{2,4})"
    ),
    "AADHAAR": re.compile(r"(?<!\d)[2-9]\d{3}\s?\d{4}\s?\d{4}(?!\s?\d)(?!\d)"),
    "PAN": re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"),
    "GSTIN": re.compile(r"\b\d{2}[A-Z]{5}\d{4}[A-Z][A-Z0-9]Z[A-Z0-9]\b"),
    "IFSC": re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b"),
    "UPI_ID": re.compile(r"\b[\w.\-]{2,64}@(?:ok(?:axis|hdfcbank|icici|sbi)|paytm|ybl|upi|apl|axl|ibl)\b"),
    "PASSPORT_NUMBER": re.compile(r"\b[A-PR-WY][1-9]\d\s?\d{4}[1-9]\b"),
    "ACCOUNT_NUMBER": re.compile(r"(?i)\b(?:a/?c|account)\s*(?:no\.?|number)?\s*[:\-]?\s*(\d{9,18})(?!\d)"),
    "VOTER_ID": re.compile(r"\b[A-Z]{3}\d{7}\b"),
    "USERNAME": re.compile(
        r"(?i)\b(?:user\s*name|username|user\s*id|userid|login)\b"
        r"\s*[:=]\s*([A-Za-z0-9._-]{3,64})"
    ),
    "IP_ADDRESS": re.compile(r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?![\w.])"),
    "IPV6": re.compile(r"\b(?:[0-9A-Fa-f]{0,4}:){2,7}[0-9A-Fa-f]{0,4}\b"),
    "MAC_ADDRESS": re.compile(r"\b(?:[0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}\b"),
    "DEVICE_ID": re.compile(
        r"(?i)\b(?:device\s*id|imei)\b\s*[:=]\s*([A-Za-z0-9-]{6,})"
    ),
    "DRIVING_LICENCE": re.compile(
        r"(?i)\b(?:driving\s+licen[cs]e|dl)\b\s*[:=]?\s*([A-Z]{2}[- ]?\d{10,14})"
    ),
    "ACCOUNT_NUMBER": re.compile(
        r"(?i)\b(?:bank\s*account|a/?c|account)\s*(?:no\.?|number)?"
        r"\s*[:\-=]?\s*(\d{9,18})(?!\d)"
    ),
}

# Matches a line that's just the address LABEL with little/nothing
# after it — the real address text lives on the following line(s).
ADDRESS_LABEL_ONLY = re.compile(
    r"(?i)^\s*(?:address|home\s+address|permanent\s+address|"
    r"residential\s+address|current\s+address|present\s+address)"
    r"\s*[:\-]?\s*$"
)

# How many lines after a bare label to sweep up as address content.
#
# Was 8. On a two-column table that ran straight through the credit
# card, AWS key and API key rows and into the next section heading.
ADDRESS_BLOCK_LOOKAHEAD = 3

# A continuation line of the same address starts in the same column.
# Anything indented differently is a new field, not more address.
ADDRESS_COLUMN_TOLERANCE = 20.0

# Multiplier on line height; a bigger vertical gap means a new block.
ADDRESS_LINE_GAP_FACTOR = 1.6



# =====================================================================
# DATA MODEL
# =====================================================================

@dataclass
class SensitivePDFRegion:
    text: str
    entity_type: str
    tag: str

    x0: float
    y0: float
    x1: float
    y1: float

    page_number: int

@dataclass
class PageWorkItem:
    """
    Everything a worker thread needs, with no live fitz objects —
    PyMuPDF Documents are not thread-safe.
    """

    page_number: int
    words: list[dict]
    png_bytes: bytes


def prepare_page(
    page: fitz.Page,
    page_number: int,
) -> PageWorkItem | None:

    words = extract_page_words(page)

    if not words:

        PIPELINE_WARNINGS.append(
            f"page {page_number} has no native text — relying "
            "entirely on the image sanitizer"
        )
        return None

    png_bytes, _, _ = render_page_for_vision(page)

    return PageWorkItem(
        page_number=page_number,
        words=words,
        png_bytes=png_bytes,
    )


# =====================================================================
# PDF OPENING
# =====================================================================

def open_pdf(pdf_path: str) -> fitz.Document:
    """
    Open a PDF safely.
    """

    path = Path(pdf_path)

    if not path.exists():
        raise FileNotFoundError(
            f"No PDF found at: {pdf_path}"
        )

    if path.suffix.lower() != ".pdf":
        raise ValueError(
            f"Expected a PDF file, got: {path.suffix}"
        )

    try:
        return fitz.open(pdf_path)

    except Exception as exc:
        raise RuntimeError(
            f"Could not open PDF: {pdf_path}"
        ) from exc


# =====================================================================
# EMBEDDED IMAGE SANITIZATION
# =====================================================================

def sanitize_embedded_images(
    document: fitz.Document,
) -> int:
    """
    Extract every meaningful embedded image from the PDF,
    sanitize it using the existing image sanitizer, and replace
    the original image inside the PDF.

    Pipeline:

        PDF image
            ↓
        extract_image()
            ↓
        sanitize_image()
            ↓
        sanitized image bytes
            ↓
        replace_image()
            ↓
        sanitized PDF image

    Returns:
        Number of unique embedded images processed.
    """

    processed_xrefs = set()

    # Same logo/photo re-embedded under different xrefs would otherwise
    # go through OCR + vision once per copy.
    sanitized_by_hash: dict[str, bytes] = {}

    sanitized_count = 0


    # ---------------------------------------------------------------
    # Temporary workspace
    # ---------------------------------------------------------------

    with tempfile.TemporaryDirectory(
        prefix="prompt_armour_pdf_images_"
    ) as temp_dir:

        temp_dir = Path(temp_dir)

        # -----------------------------------------------------------
        # Walk through every page
        # -----------------------------------------------------------

        for page_number, page in enumerate(
            document,
            start=1,
        ):

            # -------------------------------------------------------
            # Extract image references
            # -------------------------------------------------------

            images = page.get_images(
                full=True
            )

            for image_index, image_info in enumerate(
                images
            ):

                xref = image_info[0]

                # ---------------------------------------------------
                # Some PDF image objects can be non-replaceable
                # inline / special objects.
                # ---------------------------------------------------

                if not xref:
                    continue

                # ---------------------------------------------------
                # Same image may be used on multiple pages.
                #
                # replace_image() is GLOBAL, so process each xref
                # only once.
                # ---------------------------------------------------

                if xref in processed_xrefs:
                    continue

                processed_xrefs.add(xref)

                # ---------------------------------------------------
                # Extract original image
                # ---------------------------------------------------

                image_data = document.extract_image(
                    xref
                )

                if not image_data:
                    continue

                image_bytes = image_data.get(
                    "image"
                )

                image_ext = image_data.get(
                    "ext",
                    "png"
                )

                image_width = image_data.get(
                    "width",
                    0
                )

                image_height = image_data.get(
                    "height",
                    0
                )

                if not image_bytes:
                    continue

                # ---------------------------------------------------
                # Ignore tiny decorative images.
                #
                # This prevents icons / bullets / tiny graphics from
                # unnecessarily going through OCR + Ollama.
                # ---------------------------------------------------

                # Was `width < 50 or height < 50`, which skipped an
                # 800x30 signature strip or letterhead. Area-based
                # instead, so only genuinely tiny icons are ignored.
                if image_width * image_height < 2500:
                    continue


                # ---------------------------------------------------
                # Temporary input/output paths
                # ---------------------------------------------------

                input_image_path = (
                    temp_dir
                    / f"page_{page_number}_"
                    f"image_{image_index}_"
                    f"{xref}.{image_ext}"
                )

                output_image_path = (
                    temp_dir
                    / f"page_{page_number}_"
                    f"image_{image_index}_"
                    f"{xref}_sanitized."
                    f"{image_ext}"
                )

                # ---------------------------------------------------
                # Write extracted image
                # ---------------------------------------------------

                image_hash = hashlib.sha256(
                    image_bytes
                ).hexdigest()

                cached = sanitized_by_hash.get(image_hash)

                if cached is not None:

                    page.replace_image(
                        xref,
                        stream=cached,
                    )
                    sanitized_count += 1
                    continue

                input_image_path.write_bytes(
                    image_bytes
                )


                # ---------------------------------------------------
                # Run YOUR EXISTING IMAGE SANITIZER
                # ---------------------------------------------------

                try:
                    sanitize_image(
                        str(input_image_path),
                        str(output_image_path),
                    )

                except Exception as exc:

                    # Fail closed, not open: one unreadable image must
                    # not abort the document, but it must never pass
                    # through unsanitized either.
                    PIPELINE_WARNINGS.append(
                        f"page {page_number}: image xref={xref} could "
                        f"not be sanitized ({exc}) — blanked instead"
                    )

                    blank = fitz.Pixmap(
                        fitz.csRGB,
                        fitz.IRect(
                            0,
                            0,
                            image_width,
                            image_height,
                        ),
                    )
                    blank.clear_with(0)

                    blank_bytes = blank.tobytes("png")
                    sanitized_by_hash[image_hash] = blank_bytes

                    page.replace_image(
                        xref,
                        stream=blank_bytes,
                    )

                    continue


                # ---------------------------------------------------
                # Read sanitized image
                # ---------------------------------------------------

                if not output_image_path.exists():

                    raise RuntimeError(
                        "Image sanitizer did not produce "
                        f"an output for xref={xref}."
                    )

                sanitized_bytes = (
                    output_image_path.read_bytes()
                )

                if not sanitized_bytes:

                    raise RuntimeError(
                        "Sanitized image is empty for "
                        f"xref={xref}."
                    )

                # ---------------------------------------------------
                # REPLACE ORIGINAL PDF IMAGE
                # ---------------------------------------------------

                page.replace_image(
                    xref,
                    stream=sanitized_bytes,
                )

                sanitized_count += 1

    return sanitized_count

# =====================================================================
# EXTRACT WORDS
# =====================================================================

def extract_page_words(page: fitz.Page) -> list[dict]:
    """
    Extract PDF words together with their exact coordinates.
    """

    words = page.get_text("words")

    extracted = []

    for item in words:

        (
            x0,
            y0,
            x1,
            y1,
            text,
            block_no,
            line_no,
            word_no,
        ) = item

        text = text.strip()

        if not text:
            continue

        extracted.append(
            {
                "text": text,
                "x0": float(x0),
                "y0": float(y0),
                "x1": float(x1),
                "y1": float(y1),
                "block": int(block_no),
                "line": int(line_no),
                "word": int(word_no),
            }
        )

    return extracted


# =====================================================================
# GROUP WORDS INTO LINES
# =====================================================================

def group_words_into_lines(
    words: list[dict],
) -> list[list[dict]]:
    """
    Group words according to PDF block + line.
    """

    lines = {}

    for word in words:

        key = (
            word["block"],
            word["line"],
        )

        lines.setdefault(key, []).append(word)

    grouped = []

    for line_words in lines.values():

        line_words.sort(
            key=lambda word: word["word"]
        )

        grouped.append(line_words)

    return grouped


# =====================================================================
# BUILD LINE TEXT + CHARACTER SPANS
# =====================================================================

def build_line_text(
    line_words: list[dict],
) -> tuple[str, list[tuple[int, int]]]:
    """
    Convert PDF words into a single line while remembering where
    each word exists inside the generated string.
    """

    pieces = []
    spans = []

    cursor = 0

    for index, word in enumerate(line_words):

        if index > 0:

            pieces.append(" ")
            cursor += 1

        start = cursor

        text = word["text"]

        pieces.append(text)

        cursor += len(text)

        end = cursor

        spans.append(
            (start, end)
        )

    return "".join(pieces), spans


# =====================================================================
# PRESIDIO
# =====================================================================

def detect_sensitive_text(text: str):
    """
    Run Prompt-Armour's existing Presidio analyzer.
    """

    if not text.strip():
        return []

    return analyzer.analyze(
        text=text,
        entities=ENTITIES_TO_CATCH,
        language="en",
    )

def detect_sensitive_text_batch(
    texts: list[str],
) -> list[list]:

    """
    Run Presidio over every line of a page in a single spaCy pass.

    Identical results to calling detect_sensitive_text() per line —
    the model sees the same text, just batched through nlp.pipe().
    """

    if not texts:
        return []

    return list(
        batch_analyzer.analyze_iterator(
            texts,
            language="en",
            entities=ENTITIES_TO_CATCH,
        )
    )


# =====================================================================
# CUSTOM REGEX DETECTION
# =====================================================================

def detect_custom_patterns(text: str) -> list[dict]:
    """
    Detect sensitive values using Prompt-Armour's custom regex layer.

    Returns:

        [
            {
                "start": 20,
                "end": 30,
                "entity_type": "DATE"
            }
        ]
    """

    findings = []

    for entity_type, pattern in {**CUSTOM_PATTERNS, **SECRET_PATTERNS}.items():

        for match in pattern.finditer(text):

            # Patterns with a capturing group redact the group only
            # (so the label itself isn't blacked out). Patterns using
            # only (?:...) have no groups and redact the full match.
            if match.groups():

                start = match.start(1)
                end = match.end(1)
            else:

                start = match.start()
                end = match.end()

            findings.append(
                {
                    "start": start,
                    "end": end,
                    "entity_type": entity_type,
                }
            )

    return findings


# =====================================================================
# COMBINE PRESIDIO + REGEX
# =====================================================================

# =====================================================================
# CLASSIFY OLLAMA FINDING
# =====================================================================

def classify_ollama_phrase(
    phrase: str,
) -> str:

    text = phrase.strip()

    # Email
    if re.fullmatch(
        r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
        text,
    ):
        return "EMAIL_ADDRESS"

    # Phone
    if re.fullmatch(
        r"(?:\+?\d{1,3}[\s-]?)?\d{10}",
        text,
    ):
        return "PHONE_NUMBER"

    # Date
    if re.fullmatch(
        r"\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}",
        text,
    ):
        return "DATE"

    # Indian PIN
    if re.fullmatch(
        r"[1-9]\d{5}",
        text,
    ):
        return "POSTAL_CODE"

    # Credentials
    for entity_type, pattern in SECRET_PATTERNS.items():

        if pattern.search(text):
            return entity_type

    if CUSTOM_PATTERNS["CREDIT_CARD"].fullmatch(text):
        return "CREDIT_CARD"

    # Otherwise contextual information
    return "SENSITIVE"



def combine_detection_results(
    presidio_results,
    regex_results,
):
    """
    Combine Presidio and regex findings.

    If both systems detect the same text region, keep one finding.
    """

    combined = []

    for finding in presidio_results:

        combined.append(
            {
                "start": finding.start,
                "end": finding.end,
                "entity_type": finding.entity_type,
            }
        )

    combined.extend(regex_results)

    unique = []

    for finding in combined:

        duplicate = False

        for existing in unique:

            same_range = (
                finding["start"] == existing["start"]
                and finding["end"] == existing["end"]
            )

            overlapping = (
                finding["start"] < existing["end"]
                and finding["end"] > existing["start"]
            )

            if same_range or overlapping:

                # Prefer the more specific result.
                #
                # For example, if Presidio detects DATE_TIME and
                # regex detects DATE over the same region, keep DATE.
                                # Presidio results are appended first, so first-wins
                # meant a short partial PERSON hit could suppress a
                # longer regex EMAIL_ADDRESS covering the same span.
                new_length = finding["end"] - finding["start"]
                old_length = existing["end"] - existing["start"]

                prefer_new = (
                    (
                        finding["entity_type"] == "DATE"
                        and existing["entity_type"] == "DATE_TIME"
                    )
                    or new_length > old_length
                )

                if prefer_new:
                    existing.update(finding)

                duplicate = True
                break

        if not duplicate:
            unique.append(finding)

    return unique


# =====================================================================
# MAP TEXT FINDING → PDF COORDINATES
# =====================================================================

def map_results_to_pdf_regions(
    page_number: int,
    line_words: list[dict],
    line_text: str,
    word_spans: list[tuple[int, int]],
    results,
) -> list[SensitivePDFRegion]:

    regions = []

    for finding in results:

        overlapping_words = []

        for word, (start, end) in zip(
            line_words,
            word_spans,
        ):

            overlaps = (
                start < finding["end"]
                and end > finding["start"]
            )

            if overlaps:

                overlapping_words.append(word)

        if not overlapping_words:
            continue

        x0 = min(
            word["x0"]
            for word in overlapping_words
        )

        y0 = min(
            word["y0"]
            for word in overlapping_words
        )

        x1 = max(
            word["x1"]
            for word in overlapping_words
        )

        y1 = max(
            word["y1"]
            for word in overlapping_words
        )

        detected_text = line_text[
            finding["start"]:finding["end"]
        ]

        entity_type = finding["entity_type"]

        tag = ENTITY_TAGS.get(
            entity_type,
            "<SENSITIVE>",
        )

        regions.append(
            SensitivePDFRegion(
                text=detected_text,
                entity_type=entity_type,
                tag=tag,
                x0=x0,
                y0=y0,
                x1=x1,
                y1=y1,
                page_number=page_number,
            )
        )

    return regions

# =====================================================================
# LABEL-ONLY FIELDS (label cell and value cell are separate lines)
# =====================================================================

LABEL_ONLY_FIELDS = [
    (
        re.compile(
            r"(?i)^\s*(?:aws[\s_-]*(?:access[\s_-]*)?"
            r"key(?:[\s_-]*id)?)"
            r"\s*(?:\([^)]*\))?\s*[:\-]?\s*$"
        ),
        "AWS_ACCESS_KEY",
    ),
    (
        re.compile(
            r"(?i)^\s*(?:api[\s_-]*key|api[\s_-]*token"
            r"|access[\s_-]*token|secret[\s_-]*key"
            r"|client[\s_-]*secret|auth[\s_-]*token|token)"
            r"\s*(?:\([^)]*\))?\s*[:\-]?\s*$"
        ),
        "API_KEY",
    ),
    (
        re.compile(
            r"(?i)^\s*(?:password|passwd|pwd|passphrase)"
            r"\s*(?:\([^)]*\))?\s*[:\-]?\s*$"
        ),
        "PASSWORD",
    ),
    (
        re.compile(
            r"(?i)^\s*(?:credit\s*card|debit\s*card|card\s*number)"
            r"\s*(?:\([^)]*\))?\s*[:\-]?\s*$"
        ),
        "CREDIT_CARD",
    ),
]


def match_label_only_field(text: str) -> str | None:

    for pattern, entity_type in LABEL_ONLY_FIELDS:

        if pattern.match(text):
            return entity_type

    return None


# =====================================================================
# PAGE DETECTION
# =====================================================================

def _sweep_address_block(
    lines: list[list[dict]],
    start_index: int,
    page_number: int,
) -> tuple[list[SensitivePDFRegion], int]:
    """
    Sweep following PDF lines as part of a multi-line address.

    Stops on ANY of:
        - another field label (colon now optional — table cells
          like "Credit Card (Test)" carry no punctuation)
        - a line that starts in a different column
        - a vertical gap larger than one line height
        - a line that looks like a secret/card/key value
        - maximum lookahead
    """

    regions: list[SensitivePDFRegion] = []

    index = start_index + 1
    swept = 0

    reference_x0: float | None = None
    previous_bottom: float | None = None

    # ---------------------------------------------------------------
    # Labels indicating the beginning of another field.
    #
    # The trailing [:\-] is now OPTIONAL — in a table layout the
    # label is its own cell and has no punctuation at all, which is
    # exactly why the old sweep never stopped.
    # ---------------------------------------------------------------

    NEXT_FIELD_LABEL = re.compile(
        r"(?i)^\s*(?:"
        r"name|email|e-mail|phone|mobile|telephone"
        r"|dob|date\s+of\s+birth|gender|age"
        r"|employee\s+id|patient\s+id|account\s+number|passport"
        r"|credit\s+card|debit\s+card|card\s+number"
        r"|aws[\s_-]*(?:access[\s_-]*)?key(?:[\s_-]*id)?"
        r"|api[\s_-]*key|api[\s_-]*token|access[\s_-]*token"
        r"|secret[\s_-]*key|client[\s_-]*secret|auth[\s_-]*token"
        r"|password|passwd|pwd|passphrase|token|username|user\s*id"
        r"|address"
        r")\b\s*(?:\([^)]*\))?\s*[:\-]?\s*$"
    )

    while (
        index < len(lines)
        and swept < ADDRESS_BLOCK_LOOKAHEAD
    ):

        line_words = lines[index]

        if not line_words:
            break

        line_text, _ = build_line_text(line_words)
        line_text = line_text.strip()

        if not line_text:
            break

        if NEXT_FIELD_LABEL.match(line_text):
            break

        # A card number or credential is never address content.
        if _looks_like_secret(line_text):
            break

        line_x0 = min(word["x0"] for word in line_words)
        line_y0 = min(word["y0"] for word in line_words)
        line_y1 = max(word["y1"] for word in line_words)

        if reference_x0 is None:
            reference_x0 = line_x0

        elif abs(line_x0 - reference_x0) > ADDRESS_COLUMN_TOLERANCE:
            # Different column — this belongs to another field.
            break

        if previous_bottom is not None:

            gap = line_y0 - previous_bottom
            height = max(line_y1 - line_y0, 1.0)

            if gap > height * ADDRESS_LINE_GAP_FACTOR:
                break

        previous_bottom = line_y1

        regions.append(
            SensitivePDFRegion(
                text=line_text,
                entity_type="ADDRESS",
                tag=ENTITY_TAGS["ADDRESS"],
                x0=line_x0,
                y0=line_y0,
                x1=max(
                    word["x1"]
                    for word in line_words
                ),
                y1=line_y1,
                page_number=page_number,
            )
        )

        index += 1
        swept += 1

    return regions, index

def detect_across_lines(
    words: list[dict],
    page_number: int,
) -> list[SensitivePDFRegion]:
    """
    Some values wrap mid-value across a line break ("Aadhaar: 4821 /
    7394 6158"), so no per-line pattern can ever see them whole.

    Run the detectors over the WHOLE page text, then split each match
    back into one rectangle per PDF line — a single union rect would
    swallow everything horizontally between the two lines.
    """
    if not words:
        return []

    pieces, spans, cursor = [], [], 0
    for index, word in enumerate(words):
        if index > 0:
            pieces.append(" ")
            cursor += 1
        start = cursor
        pieces.append(word["text"])
        cursor += len(word["text"])
        spans.append((start, cursor))

    page_text = "".join(pieces)
    regions: list[SensitivePDFRegion] = []

    for finding in detect_custom_patterns(page_text):
        hit_words = [
            word
            for word, (start, end) in zip(words, spans)
            if start < finding["end"] and end > finding["start"]
        ]
        if not hit_words:
            continue

        # Only interested in matches that actually straddle a line —
        # single-line ones are already handled by the per-line pass.
        line_keys = {(w["block"], w["line"]) for w in hit_words}
        if len(line_keys) < 2:
            continue

        by_line: dict = {}
        for word in hit_words:
            by_line.setdefault((word["block"], word["line"]), []).append(word)

        entity_type = finding["entity_type"]
        for line_group in by_line.values():
            regions.append(
                SensitivePDFRegion(
                    text=" ".join(w["text"] for w in line_group),
                    entity_type=entity_type,
                    tag=ENTITY_TAGS.get(entity_type, "<SENSITIVE>"),
                    x0=min(w["x0"] for w in line_group),
                    y0=min(w["y0"] for w in line_group),
                    x1=max(w["x1"] for w in line_group),
                    y1=max(w["y1"] for w in line_group),
                    page_number=page_number,
                )
            )

    return regions

def detect_sensitive_regions_on_page(
    item: PageWorkItem,
) -> list[SensitivePDFRegion]:

    page_number = item.page_number
    words = item.words

    if not words:
        # Scanned page: no native text means no coordinates to map to,
        # so the text layer cannot help here. Everything depends on
        # the embedded-image sanitizer — say so loudly.
        return []


    lines = group_words_into_lines(words)

    # One spaCy pass for the whole page instead of one per line.
    line_texts = [
        build_line_text(line)[0]
        for line in lines
    ]

    presidio_by_line = detect_sensitive_text_batch(
        line_texts
    )

    regions = []


    # ================================================================
    # LAYER 1
    # PRESIDIO + REGEX
    # ================================================================

    index = 0

    while index < len(lines):

        line_words = lines[index]

        line_text, word_spans = (
            build_line_text(line_words)
        )

        if len(line_text.strip()) < MIN_TEXT_LENGTH:

            index += 1
            continue

                # ------------------------------------------------------------
        # LABEL-ONLY SECRET FIELD
        #
        # In table layouts the label and its value are separate PDF
        # lines, so no same-line regex can connect them.
        # ------------------------------------------------------------

        field_entity = match_label_only_field(line_text)

        if (
            field_entity
            and index + 1 < len(lines)
        ):

            value_words = lines[index + 1]
            value_text, _ = build_line_text(value_words)
            value_text = value_text.strip()

            is_another_label = (
                match_label_only_field(value_text) is not None
                or ADDRESS_LABEL_ONLY.match(value_text) is not None
            )

            if value_text and not is_another_label:

                regions.append(
                    SensitivePDFRegion(
                        text=value_text,
                        entity_type=field_entity,
                        tag=ENTITY_TAGS.get(
                            field_entity,
                            "<SENSITIVE>",
                        ),
                        x0=min(
                            word["x0"]
                            for word in value_words
                        ),
                        y0=min(
                            word["y0"]
                            for word in value_words
                        ),
                        x1=max(
                            word["x1"]
                            for word in value_words
                        ),
                        y1=max(
                            word["y1"]
                            for word in value_words
                        ),
                        page_number=page_number,
                    )
                )

                index += 2
                continue

        # ------------------------------------------------------------
        # ADDRESS BLOCK
        # ------------------------------------------------------------

        if ADDRESS_LABEL_ONLY.match(line_text):

            swept_regions, next_index = (
                _sweep_address_block(
                    lines,
                    index,
                    page_number,
                )
            )

            regions.extend(
                swept_regions
            )

            index = next_index
            continue

        # ------------------------------------------------------------
        # PRESIDIO
        # ------------------------------------------------------------

        presidio_results = presidio_by_line[index]

        # ------------------------------------------------------------
        # REGEX
        # ------------------------------------------------------------

        regex_results = (
            detect_custom_patterns(
                line_text
            )
        )

        # ------------------------------------------------------------
        # COMBINE
        # ------------------------------------------------------------

        combined_results = (
            combine_detection_results(
                presidio_results,
                regex_results,
            )
        )

        # ------------------------------------------------------------
        # MAP TO PDF
        # ------------------------------------------------------------

        if combined_results:

            regions.extend(
                map_results_to_pdf_regions(
                    page_number=page_number,
                    line_words=line_words,
                    line_text=line_text,
                    word_spans=word_spans,
                    results=combined_results,
                )
            )

        index += 1

    regions.extend(detect_across_lines(words, page_number))

    # ================================================================
    # LAYER 2
    # OLLAMA VISION
    # ================================================================

    page_text = "\n".join(
        build_line_text(line)[0]
        for line in lines
    )

    ollama_regions = (
        detect_sensitive_regions_with_ollama(
            png_bytes=item.png_bytes,
            page_number=page_number,
            line_words=words,
            page_text=page_text,
            existing_regions=regions,
        )
    )


    regions.extend(
        ollama_regions
    )

    # ================================================================
    # FINAL DEDUPLICATION
    # ================================================================

    return combine_regions(regions)


# =====================================================================
# OLLAMA VISION DETECTION
# =====================================================================

def warm_up_vision_model() -> None:

    """
    Load the vision model before the first real request so the user
    never eats the cold-start on page 1. Call once at API startup.
    """

    try:

        requests.post(
            OLLAMA_URL,
            json={
                "model": OLLAMA_VISION_MODEL,
                "messages": [
                    {"role": "user", "content": "ready"}
                ],
                "stream": False,
                "think": False,
                "keep_alive": OLLAMA_KEEP_ALIVE,
                "options": {"num_predict": 1},
            },
            timeout=OLLAMA_TIMEOUT,
        )

    except requests.exceptions.RequestException:

        PIPELINE_WARNINGS.append(
            "vision model warm-up failed — first page will be slow"
        )



def detect_sensitive_regions_with_ollama(
    png_bytes: bytes,
    page_number: int,
    line_words: list[dict],
    page_text: str,
    existing_regions: list[SensitivePDFRegion] | None = None,
) -> list[SensitivePDFRegion]:

    """
    Use Ollama Vision as the contextual second detection layer.

    The model receives:

        1. Rendered PDF page
        2. Native PDF text

    Ollama returns exact sensitive phrases.

    Those phrases are then mapped back to PDF word coordinates.

    This intentionally does NOT replace Presidio/Regex.
    It acts as a second opinion.
    """

    if existing_regions is None:
        existing_regions = []

    if not page_text.strip() and not line_words:
        return []

    # ---------------------------------------------------------------
    # Render page
    # ---------------------------------------------------------------

    existing_findings = "\n".join(
        f"{region.entity_type}: {region.text}"
        for region in existing_regions
    )

    image_base64 = base64.b64encode(
        png_bytes
    ).decode("utf-8")

    # ---------------------------------------------------------------
    # Build prompt
    # ---------------------------------------------------------------

    prompt = OLLAMA_PDF_PROMPT.format(
        pdf_text=page_text,
        existing_findings=existing_findings,
    )

    payload = {
        "model": OLLAMA_VISION_MODEL,
        "messages": [
            {
                "role": "user",
                "content": prompt,
                "images": [
                    image_base64
                ],
            }
        ],
        "stream": False,
        # qwen3-vl reasons by default. We throw the <think> block away
        # anyway, so don't pay to generate it.
        "think": False,
        "keep_alive": OLLAMA_KEEP_ALIVE,
        "options": {
            "temperature": 0,
            "num_predict": OLLAMA_NUM_PREDICT,
            "num_ctx": OLLAMA_NUM_CTX,
        },
    }


    # ---------------------------------------------------------------
    # Call Ollama
    # ---------------------------------------------------------------

    try:

        response = requests.post(
            OLLAMA_URL,
            json=payload,
            timeout=OLLAMA_TIMEOUT,
        )

        response.raise_for_status()

    except requests.exceptions.RequestException as exc:

        # Layer 2 is a second opinion, not the primary detector.
        # If Ollama is down, degrade to Presidio + regex rather than
        # failing the whole document.
        PIPELINE_WARNINGS.append(
            f"page {page_number}: vision layer unavailable "
            f"({type(exc).__name__}) — Presidio + regex only"
        )
        return []


    # ---------------------------------------------------------------
    # Extract response
    # ---------------------------------------------------------------

    try:

        data = response.json()

        reply = (
            data
            .get("message", {})
            .get("content", "")
            .strip()
        )

    except (ValueError, AttributeError):

        PIPELINE_WARNINGS.append(
            f"page {page_number}: vision layer returned invalid JSON "
            "— Presidio + regex only"
        )
        return []


    # qwen3-vl emits <think> blocks; without this every reasoning line
    # is treated as a "sensitive phrase" and silently fails to match.
    reply = re.sub(
        r"(?s)<think>.*?</think>",
        "",
        reply,
    ).strip()

    if not reply:
        return []

    if reply.upper() == "NONE":
        return []


    # ---------------------------------------------------------------
    # Clean model output
    # ---------------------------------------------------------------

    phrases = []

    for line in reply.splitlines():

        line = line.strip()

        if not line:
            continue

        # Remove accidental bullet formatting
        line = re.sub(
            r"^[\-\*\•]\s*",
            "",
            line,
        )

        if line.upper() == "NONE":
            continue

        phrases.append(line)

    if not phrases:
        return []

    # ---------------------------------------------------------------
    # Map Ollama phrases to PDF coordinates
    # ---------------------------------------------------------------

    regions = []

    for phrase in phrases:

        for region in find_phrase_in_pdf_words(
            phrase=phrase,
            words=line_words,
            page_number=page_number,
        ):

            already_detected = any(
                region.page_number == existing.page_number
                and _intersection_ratio(region, existing) >= 0.70
                for existing in existing_regions
            )

            if not already_detected:
                regions.append(region)


    return regions

# =====================================================================
# MAP OLLAMA PHRASE → PDF COORDINATES
# =====================================================================

def find_phrase_in_pdf_words(
    phrase: str,
    words: list[dict],
    page_number: int,
) -> list[SensitivePDFRegion]:

    """
    Find EVERY occurrence of an Ollama-detected phrase inside the PDF
    words and convert each into a PDF bounding box.

    Previously returned on the first match, so a name appearing three
    times on a page had two copies survive redaction.
    """

    def normalize(value: str) -> str:

        return value.strip().lower().strip(
            ".,;:!?()[]\"'"
        )

    phrase_words = [
        normalize(word)
        for word in phrase.split()
    ]

    phrase_words = [
        word
        for word in phrase_words
        if word
    ]

    if not phrase_words:
        return []

    entity_type = classify_ollama_phrase(phrase)

    tag = ENTITY_TAGS.get(
        entity_type,
        "<SENSITIVE>",
    )

    regions: list[SensitivePDFRegion] = []

    span = len(phrase_words)

    for index in range(
        len(words) - span + 1
    ):

        candidate = words[index:index + span]

        # Never let a match straddle two lines — the union rectangle
        # would swallow everything horizontally between them.
        if any(
            word["block"] != candidate[0]["block"]
            or word["line"] != candidate[0]["line"]
            for word in candidate
        ):
            continue

        candidate_words = [
            normalize(word["text"])
            for word in candidate
        ]

        if candidate_words != phrase_words:
            continue

        regions.append(
            SensitivePDFRegion(
                text=phrase,
                entity_type=entity_type,
                tag=tag,
                x0=min(
                    word["x0"]
                    for word in candidate
                ),
                y0=min(
                    word["y0"]
                    for word in candidate
                ),
                x1=max(
                    word["x1"]
                    for word in candidate
                ),
                y1=max(
                    word["y1"]
                    for word in candidate
                ),
                page_number=page_number,
            )
        )

    return regions


# =====================================================================
# COMBINE REGIONS
# =====================================================================

def _intersection_ratio(
    a: SensitivePDFRegion,
    b: SensitivePDFRegion,
) -> float:

    rect_a = fitz.Rect(
        a.x0,
        a.y0,
        a.x1,
        a.y1,
    )

    rect_b = fitz.Rect(
        b.x0,
        b.y0,
        b.x1,
        b.y1,
    )

    intersection = rect_a & rect_b

    if intersection.is_empty:
        return 0.0

    intersection_area = (
        intersection.width
        * intersection.height
    )

    smaller_area = min(
        rect_a.width * rect_a.height,
        rect_b.width * rect_b.height,
    )

    if smaller_area <= 0:
        return 0.0

    return intersection_area / smaller_area


def combine_regions(
    regions: list[SensitivePDFRegion],
) -> list[SensitivePDFRegion]:

    unique = []

    for region in regions:

        duplicate = False

        for existing in unique:

            if (
                region.page_number
                == existing.page_number
                and _intersection_ratio(
                    region,
                    existing,
                ) >= 0.70
            ):

                duplicate = True
                break

        if not duplicate:

            unique.append(region)

    return unique

# =====================================================================
# SANITIZE PDF
# =====================================================================

# =====================================================================
# POST-SANITIZATION VERIFICATION
# =====================================================================

def verify_sanitized_pdf(
    output_path: str,
) -> list[tuple[int, str]]:

    """
    Re-open the SAVED PDF and re-run the detectors on it.

    Anything that still trips a detector is a leak that survived
    redaction. This is the check that proves the output is clean.
    """

    leaks: list[tuple[int, str]] = []

    document = open_pdf(output_path)

    try:

        for page_number, page in enumerate(
            document,
            start=1,
        ):

            words = extract_page_words(page)

            if not words:
                continue

            for line_words in group_words_into_lines(words):

                line_text, _ = build_line_text(line_words)

                line_text = re.sub(r"<[A-Z][A-Z0-9_]*>", " ", line_text)

                if not line_text.strip():
                    continue

                if (
                    detect_custom_patterns(line_text)
                    or detect_sensitive_text(line_text)
                ):
                    leaks.append(
                        (page_number, f"{len(line_text)} chars, starts {line_text[:12]!r}")
                    )

    finally:

        document.close()

    return leaks



def sanitize_pdf(
    input_path: str,
    output_path: str,
) -> str:

    """
    Complete Prompt-Armour PDF sanitization pipeline.

    TEXT LAYER:

        PDF
          ↓
        PyMuPDF
          ↓
        Presidio + Regex
          ↓
        Ollama Vision
          ↓
        Coordinate mapping
          ↓
        Semantic redaction

    IMAGE LAYER:

        Embedded PDF image
          ↓
        Extract image
          ↓
        Existing image sanitizer
          ↓
        OCR + Presidio + Regex + Ollama
          ↓
        Semantic replacement
          ↓
        Replace original embedded image

    FINAL:

        Text + Images
              ↓
        Sanitized PDF
    """

    PIPELINE_WARNINGS.clear()

    document = open_pdf(
        input_path
    )

    # ------------------------------------------------------------------
    # PHASE 0 — document-level data that NEVER appears in page text
    # and therefore was never being redacted:
    # metadata, XMP, bookmarks, attachments, form field values,
    # annotation contents, link targets (mailto: leaks emails).
    # ------------------------------------------------------------------

    document.set_metadata({})
    document.del_xml_metadata()

    toc = document.get_toc()

    if toc:
        document.set_toc([])

    for embedded_name in document.embfile_names():
        document.embfile_del(embedded_name)

    for page in document:
        for link in page.get_links():
            page.delete_link(link)

    # Flatten widgets/annots into page content so their values become
    # real text that detection and redaction can actually see.
    needs_bake = document.is_form_pdf or any(
        page.first_annot is not None
        for page in document
    )

    if needs_bake:

        if hasattr(document, "bake"):
            document.bake()
        else:
            PIPELINE_WARNINGS.append(
                "PyMuPDF is too old for Document.bake() — form field "
                "and annotation text is NOT being scanned"
            )

    all_regions = []


    try:

        # =============================================================
        # PHASE 1
        # NATIVE PDF TEXT DETECTION
        # =============================================================

                # Extract + render on the main thread (fitz is not thread-safe),
        # then run detection concurrently — each page is blocked on the
        # Ollama round-trip, not on CPU.
        work_items = []

        for page_number, page in enumerate(
            document,
            start=1,
        ):

            item = prepare_page(page, page_number)

            if item is not None:
                work_items.append(item)

        if work_items:

            with ThreadPoolExecutor(
                max_workers=min(
                    PAGE_WORKERS,
                    len(work_items),
                )
            ) as pool:

                for page_regions in pool.map(
                    detect_sensitive_regions_on_page,
                    work_items,
                ):
                    all_regions.extend(page_regions)


        all_regions = combine_regions(
            all_regions
        )

        # =============================================================
        # PHASE 2
        # EMBEDDED IMAGE SANITIZATION
        # =============================================================
        #
        # IMPORTANT:
        #
        # We sanitize embedded images BEFORE applying the native
        # text redactions.
        #
        # Otherwise PyMuPDF's redaction processing can also modify
        # image pixels that overlap a redaction rectangle.
        #
        # PyMuPDF's default apply_redactions() behavior can blank
        # overlapping image pixels.
        # =============================================================

        sanitize_embedded_images(
            document
        )


        # =============================================================
        # PHASE 3
        # APPLY NATIVE PDF TEXT REDACTIONS
        # =============================================================

        for region in all_regions:

            page = document[
                region.page_number - 1
            ]

            # Vertical padding removed: apply_redactions() deletes any
            # glyph whose box merely INTERSECTS the rect, so padding
            # the top/bottom ate characters on tightly-spaced lines.
            rect = fitz.Rect(
                region.x0 - REDACT_PAD_X,
                region.y0 - REDACT_PAD_Y,
                region.x1 + REDACT_PAD_X,
                region.y1 + REDACT_PAD_Y,
            )

            # Shrink the tag until it fits, otherwise PyMuPDF silently
            # drops it and you get a blank box with no label.
            fontsize = REDACT_FONT_SIZE

            while (
                fontsize > 3.0
                and fitz.get_text_length(
                    region.tag,
                    fontname="helv",
                    fontsize=fontsize,
                ) > rect.width
            ):
                fontsize -= 0.5

            page.add_redact_annot(
                rect,
                text=region.tag,
                fontsize=fontsize,
                align=fitz.TEXT_ALIGN_CENTER,
                fill=(1, 1, 1),
                text_color=(0, 0, 0),
            )


        # =============================================================
        # PHASE 4
        # APPLY REDACTIONS
        # =============================================================

        for page in document:

            # Images were already sanitized in Phase 2 — stop
            # apply_redactions() from blanking their pixels again.
            page.apply_redactions(
                images=fitz.PDF_REDACT_IMAGE_NONE,
            )

        # =============================================================
        # PHASE 5
        # SAVE FINAL SANITIZED PDF
        # =============================================================

        document.save(
            output_path,
            garbage=3,
            deflate=True,
        )

    finally:

        document.close()

    # ------------------------------------------------------------------
    # PHASE 6 — VERIFY
    # ------------------------------------------------------------------

    leaks = verify_sanitized_pdf(output_path)

    for page_number, line_text in leaks:
        PIPELINE_WARNINGS.append(
            f"LEAK page {page_number}: {line_text}"
        )

    for warning in PIPELINE_WARNINGS:
        print(f"[PromptArmour] {warning}")

    return output_path