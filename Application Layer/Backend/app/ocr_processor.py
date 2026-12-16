"""
ocr_processor.py
----------------
Turns an image into a sanitized image.

Pipeline:

Image
  ↓
EXIF orientation correction
  ↓
Tesseract OCR
  ↓
Presidio + regex
  ↓
Ollama Qwen3-VL contextual detection
  ↓
Combine findings
  ↓
Map findings to image coordinates
  ↓
Replace sensitive data with semantic tags
  ↓
FINAL SANITIZED IMAGE

Example:

John Smith
    ↓
<NAME>

john@example.com
    ↓
<EMAIL>

9876543210
    ↓
<PHONE>

15/08/2000
    ↓
<DOB>
"""

from __future__ import annotations

import re
import base64
from dataclasses import dataclass

import requests
import pytesseract

from PIL import Image, ImageDraw, ImageOps, ImageFont
from pytesseract import Output
from presidio_analyzer import AnalyzerEngine

# Non-fatal problems from the last sanitize_image() run.
PIPELINE_WARNINGS: list[str] = []

# =====================================================================
# CONFIGURATION
# =====================================================================

MIN_OCR_CONFIDENCE = 15.0

TESSERACT_CONFIG = "--psm 6"

OLLAMA_URL = "http://localhost:11434/api/chat"

# Your installed model
OLLAMA_VISION_MODEL = "qwen3-vl:8b"


# =====================================================================
# PRESIDIO ENTITIES
# =====================================================================

ENTITIES_TO_CATCH = [
    "PERSON",
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "CREDIT_CARD",
    "US_SSN",
    "LOCATION",
    "DATE_TIME",
]


analyzer = AnalyzerEngine()

_NEXT_LABEL = (
    r"(?:password|passwd|pwd|passphrase|passcode|api|aws|secret|access"
    r"|key|name|email|phone|mobile|dob|date|address|credit|card|expiry"
    r"|exp|cvv|cvc|username|user|login|token|account|pan|aadhaar|gstin|ifsc|upi|passport)"
)

CUSTOM_PATTERNS = {

    "PASSWORD": re.compile(
        r"(?i)"
        r"\b(?:password|passwd|pwd|passphrase|passcode)"
        r"\s*[:;\-]?\s*"
        r"((?!" + _NEXT_LABEL + r"\b)\S{4,64})"
    ),

    "CVV": re.compile(
        r"(?i)"
        r"\bc[vwu]{1,2}[vc]?"
        r"\s*[:;\-\.]?\s*"
        r"(\d{3,4})"
        r"\b"
    ),

    "ADDRESS": re.compile(
        r"(?i)"
        r"\baddress\s*[:\-]?\s*"
        r"((?:(?!credit|card|expiry|exp|cvv|cvc|aws|api|key|access|secret|phone|email|dob|name|date)"
        r"[A-Za-z0-9#,\-/]+\s*){1,20})"
    ),


    # ================================================================
    # AWS ACCESS KEY
    # ================================================================

    "AWS_ACCESS_KEY": re.compile(
        r"\bAKIA[0-9A-Z]{16}\b"
    ),

    # ================================================================
    # AWS SECRET ACCESS KEY
    # ================================================================

    "AWS_SECRET_KEY": re.compile(
        r"(?i)"
        r"\bsecret\s+access\s+key"
        r"\s*[:\-]?\s*"
        r"((?!" + _NEXT_LABEL + r"\b)[A-Za-z0-9/+=]{8,}"
        r"(?:\s+(?!" + _NEXT_LABEL + r"\b)[A-Za-z0-9/+=]{8,}){0,4})"
    ),

    "API_KEY": re.compile(
        r"(?i)"
        r"\bapi\s+key"
        r"\s*[:\-]?\s*"     # was [:\-]  — make it optional like AWS_SECRET_KEY
        r"((?!" + _NEXT_LABEL + r"\b)[A-Za-z0-9_\-/+=]{8,}"
        r"(?:\s+(?!" + _NEXT_LABEL + r"\b)[A-Za-z0-9_\-/+=]{8,}){0,4})"
    ),

    "EXPIRY": re.compile(
        r"(?i)"
        r"\bexp(?:iry|iration)?\s*(?:date)?"
        r"\s*[:\-]?\s*"
        r"(\d{1,2}\s*/\s*\d{2,4})"
    ),

    "AADHAAR": re.compile(r"(?<!\d)[2-9]\d{3}\s?\d{4}\s?\d{4}(?!\s?\d)(?!\d)"),
    "PAN": re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"),
    "GSTIN": re.compile(r"\b\d{2}[A-Z]{5}\d{4}[A-Z][A-Z0-9]Z[A-Z0-9]\b"),
    "IFSC": re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b"),
    "UPI_ID": re.compile(r"\b[\w.\-]{2,64}@(?:ok(?:axis|hdfcbank|icici|sbi)|paytm|ybl|upi|apl|axl|ibl)\b"),
    "PASSPORT_NUMBER": re.compile(r"\b[A-PR-WY][1-9]\d\s?\d{4}[1-9]\b"),
    "ACCOUNT_NUMBER": re.compile(r"(?i)\b(?:a/?c|account)\s*(?:no\.?|number)?\s*[:\-]?\s*(\d{9,18})(?!\d)"),
}

# =====================================================================
# DATA STRUCTURE
# =====================================================================

@dataclass
class SensitiveRegion:
    text: str

    x: int
    y: int
    width: int
    height: int

    source: str
    entity_type: str


# =====================================================================
# SEMANTIC TAG MAPPING
# =====================================================================

def get_privacy_tag(entity_type: str) -> str:

    tag_map = {

        "PERSON": "<NAME>",
        "EMAIL_ADDRESS": "<EMAIL>",
        "PHONE_NUMBER": "<PHONE>",
        "LOCATION": "<ADDRESS>",
        "DATE_TIME": "<DOB>",
        "CREDIT_CARD": "<CARD>",
        "US_SSN": "<SSN>",
        "ADDRESS": "<ADDRESS>",


        "CVV": "<CVV>",

        "AWS_ACCESS_KEY": "<AWS_KEY>",
        "AWS_SECRET_KEY": "<AWS_SECRET>",
        "PASSWORD": "<PASSWORD>",
        "API_KEY": "<API_KEY>",
        "EXPIRY": "<EXPIRY>",

        "GOVERNMENT_ID": "<GOV_ID>",
        "PASSPORT_NUMBER": "<PASSPORT>",
        "MEDICAL_RECORD_NUMBER": "<MEDICAL_ID>",
        "ACCOUNT_NUMBER": "<ACCOUNT>",
        "DATE_OF_BIRTH": "<DOB>",
        "OTHER_PII": "<PII>",
        "AADHAAR": "<AADHAAR>",
        "PAN": "<PAN>",
        "GSTIN": "<GSTIN>",
        "IFSC": "<IFSC>",
        "UPI_ID": "<UPI_ID>",
    }

    return tag_map.get(
        entity_type,
        "<PII>"
    )


# =====================================================================
# STEP 1 — OCR EXTRACTION
# =====================================================================

def extract_ocr_data(image_path: str) -> list[dict]:
    """
    Extract OCR words together with their bounding boxes.

    Returns:

    [
        {
            "text": "John",
            "x": 100,
            "y": 50,
            "width": 80,
            "height": 30,
            "confidence": 96.2
        }
    ]
    """

    try:

        image = Image.open(image_path)

        # IMPORTANT:
        # OCR must use the same orientation that we later use
        # for drawing redactions.
        image = ImageOps.exif_transpose(image)

    except FileNotFoundError:

        raise FileNotFoundError(
            f"No image found at: {image_path}"
        )

    try:

        data = pytesseract.image_to_data(
            image,
            output_type=Output.DICT,
            config=TESSERACT_CONFIG
        )

    except pytesseract.TesseractNotFoundError:

        raise RuntimeError(
            "Tesseract isn't installed or isn't on PATH.\n"
            "Install it with:\n"
            "brew install tesseract"
        )

    words = []

    for i in range(len(data["text"])):

        text = data["text"][i].strip()

        if not text:
            continue

        try:

            confidence = float(data["conf"][i])

        except (ValueError, TypeError):

            confidence = 0.0

        # Ignore unreliable OCR
        if confidence < MIN_OCR_CONFIDENCE:
            continue

        words.append({

            "text": text,

            "x": int(data["left"][i]),

            "y": int(data["top"][i]),

            "width": int(data["width"][i]),

            "height": int(data["height"][i]),

            "confidence": confidence,

            "line_id": (
                int(data["block_num"][i]),
                int(data["par_num"][i]),
                int(data["line_num"][i]),
            ),
        })

    return words


# =====================================================================
# BUILD OCR TEXT
# =====================================================================

def build_ocr_text(words: list[dict]) -> str:
    """
    Combine OCR words into a single text string.
    """

    return " ".join(
        word["text"]
        for word in words
    )


# =====================================================================
# STEP 2 — PRESIDIO
# =====================================================================

def detect_sensitive_text(text: str):
    """
    Run Presidio on OCR text.
    """

    if not text.strip():

        return []

    return analyzer.analyze(

        text=text,

        entities=ENTITIES_TO_CATCH,

        language="en",
    )

# Lines that are ONLY a field label — the value is on the next line.
LABEL_ONLY_FIELDS = [
    (re.compile(r"(?i)^\s*(?:password|passwd|pwd|passphrase|passcode)\s*[:\-]?\s*$"), "PASSWORD"),
    (re.compile(r"(?i)^\s*(?:api\s*key|api\s*token|access\s*token)\s*[:\-]?\s*$"), "API_KEY"),
    (re.compile(r"(?i)^\s*(?:secret\s+access\s+key)\s*[:\-]?\s*$"), "AWS_SECRET_KEY"),
    (re.compile(r"(?i)^\s*(?:aws\s+access\s+key(?:\s+id)?|access\s+key\s+id)\s*[:\-]?\s*$"), "AWS_ACCESS_KEY"),
    (re.compile(r"(?i)^\s*(?:account\s*(?:no\.?|number)?)\s*[:\-]?\s*$"), "ACCOUNT_NUMBER"),
    (re.compile(r"(?i)^\s*(?:credit\s*card|debit\s*card|card\s*number)\s*[:\-]?\s*$"), "CREDIT_CARD"),
]


def detect_label_only_fields(words: list[dict]) -> list[SensitiveRegion]:
    """
    Catch values whose label sits on its own OCR line — common in forms
    and tables, and invisible to every same-line pattern.
    """
    lines: dict = {}
    for word in words:
        lines.setdefault(word.get("line_id", (0, 0, 0)), []).append(word)

    ordered = sorted(lines.items())
    regions: list[SensitiveRegion] = []

    for index, (_, line_words) in enumerate(ordered):
        line_text = " ".join(w["text"] for w in line_words).strip()

        entity_type = None
        for pattern, candidate in LABEL_ONLY_FIELDS:
            if pattern.match(line_text):
                entity_type = candidate
                break

        if entity_type is None or index + 1 >= len(ordered):
            continue

        value_words = sorted(ordered[index + 1][1], key=lambda w: w["x"])
        value_text = " ".join(w["text"] for w in value_words).strip()

        # Don't redact a second label — that means the value is missing.
        if not value_text or any(p.match(value_text) for p, _ in LABEL_ONLY_FIELDS):
            continue

        regions.append(
            SensitiveRegion(
                text=value_text,
                x=min(w["x"] for w in value_words),
                y=min(w["y"] for w in value_words),
                width=max(w["x"] + w["width"] for w in value_words) - min(w["x"] for w in value_words),
                height=max(w["y"] + w["height"] for w in value_words) - min(w["y"] for w in value_words),
                source="label_only",
                entity_type=entity_type,
            )
        )

    return regions

# =====================================================================
# CUSTOM REGEX DETECTION
# =====================================================================

def detect_custom_patterns(text: str) -> list[dict]:

    findings = []

    for entity_type, pattern in CUSTOM_PATTERNS.items():

        for match in pattern.finditer(text):

            # --------------------------------------------------------
            # If regex contains a capture group, use the captured
            # sensitive value rather than the label.
            # --------------------------------------------------------

            if match.lastindex:

                start = match.start(
                    match.lastindex
                )

                end = match.end(
                    match.lastindex
                )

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
# WORD CHARACTER SPANS
# =====================================================================

def _word_char_spans(
    words: list[dict]
) -> list[tuple[int, int]]:
    """
    Map each OCR word to its character position inside
    build_ocr_text().
    """

    spans = []

    cursor = 0

    for word in words:

        start = cursor

        end = start + len(word["text"])

        spans.append(
            (start, end)
        )

        cursor = end + 1

    return spans


# =====================================================================
# MAP PRESIDIO RESULTS → IMAGE REGIONS
# =====================================================================

# =====================================================================
# MAP TEXT RESULTS → IMAGE REGIONS
# =====================================================================

def map_text_results_to_regions(
    results,
    words: list[dict],
    source: str,
) -> list[SensitiveRegion]:

    spans = _word_char_spans(words)

    regions = []

    for result in results:

        overlapping_words = []

        for word, (start, end) in zip(
            words,
            spans
        ):

            if (
                start < result["end"]
                and end > result["start"]
            ):

                overlapping_words.append(word)

        if not overlapping_words:
            continue

        # Group matched words by OCR line so a multi-line value
        # becomes several tight boxes, not one tall block.

        lines = {}

        for word in overlapping_words:

            lines.setdefault(
                word.get("line_id", (0, 0, 0)),
                []
            ).append(word)

        for _, line_words in sorted(lines.items()):

            x1 = min(
                word["x"]
                for word in line_words
            )

            y1 = min(
                word["y"]
                for word in line_words
            )

            x2 = max(
                word["x"] + word["width"]
                for word in line_words
            )

            y2 = max(
                word["y"] + word["height"]
                for word in line_words
            )

            detected_text = " ".join(
                word["text"]
                for word in line_words
            )

            regions.append(
                SensitiveRegion(
                    text=detected_text,

                    x=x1,
                    y=y1,

                    width=x2 - x1,
                    height=y2 - y1,

                    source=source,

                    entity_type=result["entity_type"],
                )
            )

    return regions

# =====================================================================
# IMAGE → BASE64
# =====================================================================

def _image_to_base64(
    image_path: str
) -> str:

    with open(
        image_path,
        "rb"
    ) as f:

        return base64.b64encode(
            f.read()
        ).decode("utf-8")


# =====================================================================
# NORMALIZE OCR / VISION TEXT
# =====================================================================

def normalize_detection_text(text: str) -> str:

    text = text.lower()

    text = re.sub(
        r"[^\w@.+\-/=]+",
        " ",
        text,
    )

    return " ".join(
        text.split()
    )

# =====================================================================
# STEP 3 — OLLAMA VISION
# =====================================================================

def detect_sensitive_regions_with_ollama(
    image_path: str,
    words: list[dict]
) -> list[SensitiveRegion]:

    if not words:

        return []

    ocr_text = build_ocr_text(words)


    # ---------------------------------------------------------------
    # Prompt
    # ---------------------------------------------------------------

    prompt = f"""
You are the contextual privacy detector inside Prompt-Armour.

The image has already gone through OCR.

Your job is to identify sensitive information that the OCR + Regex
layer may have missed or misunderstood.

Return ONLY sensitive information that is visibly present in the image.

For every finding use EXACTLY this format:

ENTITY_TYPE | EXACT_TEXT

Allowed ENTITY_TYPE values:

PERSON
EMAIL_ADDRESS
PHONE_NUMBER
LOCATION
DATE_OF_BIRTH
GOVERNMENT_ID
PASSPORT_NUMBER
MEDICAL_RECORD_NUMBER
ACCOUNT_NUMBER
CREDIT_CARD
API_KEY
AWS_ACCESS_KEY
AWS_SECRET_KEY
CVV
OTHER_PII

Examples:

PERSON | John Smith
EMAIL_ADDRESS | john.smith@example.com
PHONE_NUMBER | 9876543210
LOCATION | New Delhi
DATE_OF_BIRTH | 15/08/2000
GOVERNMENT_ID | ABC123456

Rules:

1. Return only sensitive information.
2. Do NOT return explanations.
3. Do NOT return markdown.
4. Do NOT return categories without text.
5. Use the exact text visible in the image.
6. Return one finding per line.
7. Do not invent information.
8. If nothing sensitive is found, return exactly: NONE
9. API keys are credentials, NOT locations.
10. AWS access keys are credentials, NOT locations.
11. AWS secret access keys are credentials, NOT locations.
12. CVV/CVC values are payment credentials.
13. If a value is preceded by "API Key", classify it as API_KEY.
14. If a value is preceded by "Secret Access Key", classify it as AWS_SECRET_KEY.
15. If a value begins with "AKIA", classify it as AWS_ACCESS_KEY.
16. Never classify credentials as LOCATION.
17. Values labelled "Password", "Passphrase" or "PIN" are PASSWORD, never OTHER_PII.

OCR text:
{ocr_text}
"""


    # ---------------------------------------------------------------
    # Ollama request
    # ---------------------------------------------------------------

    payload = {
        "model": OLLAMA_VISION_MODEL,

        "messages": [
            {
                "role": "user",
                "content": prompt,
                "images": [
                    _image_to_base64(image_path)
                ],
            }
        ],

        "stream": False,

        "options": {
            "temperature": 0,
            "num_predict": 128,
        },

        "keep_alive": "10m",
    }


    try:

        response = requests.post(

            OLLAMA_URL,

            json=payload,

            timeout=45
        )

        response.raise_for_status()


    except requests.exceptions.ConnectionError as exc:

        raise RuntimeError(

            "Couldn't reach Ollama at localhost:11434.\n"
            "Make sure `ollama serve` is running."

        ) from exc


    except requests.exceptions.Timeout as exc:

        raise RuntimeError(

            "Ollama took too long to respond."

        ) from exc


    # ---------------------------------------------------------------
    # Parse response
    # ---------------------------------------------------------------

    try:

        reply = (
            response
            .json()
            ["message"]
            ["content"]
            .strip()
        )

    except (KeyError, ValueError) as exc:

        raise RuntimeError(
            "Ollama returned an unexpected response."
        ) from exc


    if not reply:

        return []


    if reply.upper() == "NONE":

        return []


    # ---------------------------------------------------------------
    # Parse:
    #
    # PERSON | John Smith
    # EMAIL_ADDRESS | john@example.com
    # ---------------------------------------------------------------

    findings = []

    for line in reply.splitlines():

        line = line.strip()

        if not line:
            continue

        if "|" not in line:
            continue

        entity_type, phrase = line.split(
            "|",
            1
        )

        entity_type = entity_type.strip()

        phrase = phrase.strip()

        if not phrase:
            continue

        findings.append(
            (
                entity_type,
                phrase
            )
        )


    # ---------------------------------------------------------------
    # Map Ollama phrases → OCR bounding boxes
    # ---------------------------------------------------------------

    regions = []


    for entity_type, phrase in findings:

        phrase_normalized = normalize_detection_text(
            phrase
        )

        phrase_words = phrase_normalized.split()


        if not phrase_words:
            continue


        # -----------------------------------------------------------
        # Search consecutive OCR words
        # -----------------------------------------------------------

        for i in range(len(words)):

            candidate_words = words[
                i:
                i + len(phrase_words)
            ]


            if len(candidate_words) != len(
                phrase_words
            ):

                continue


            candidate_text = normalize_detection_text(
                " ".join(
                    word["text"]
                    for word in candidate_words
                )
            )

            if candidate_text != phrase_normalized:
                continue


            # -------------------------------------------------------
            # Create combined bounding box
            # -------------------------------------------------------

            x1 = min(

                word["x"]

                for word in candidate_words
            )


            y1 = min(

                word["y"]

                for word in candidate_words
            )


            x2 = max(

                word["x"] + word["width"]

                for word in candidate_words
            )


            y2 = max(

                word["y"] + word["height"]

                for word in candidate_words
            )


            regions.append(

                SensitiveRegion(

                    text=phrase,

                    x=x1,

                    y=y1,

                    width=x2 - x1,

                    height=y2 - y1,

                    source="ollama_vision",

                    entity_type=entity_type,
                )
            )


            break


    return regions


# =====================================================================
# STEP 4 — COMBINE FINDINGS
# =====================================================================

def _intersection_ratio(

    a: SensitiveRegion,

    b: SensitiveRegion,

) -> float:

    ax1 = a.x

    ay1 = a.y

    ax2 = a.x + a.width

    ay2 = a.y + a.height

    bx1 = b.x

    by1 = b.y

    bx2 = b.x + b.width

    by2 = b.y + b.height

    ix1 = max(ax1, bx1)

    iy1 = max(ay1, by1)

    ix2 = min(ax2, bx2)

    iy2 = min(ay2, by2)

    if ix2 <= ix1 or iy2 <= iy1:

        return 0.0

    intersection = (

        (ix2 - ix1)

        *

        (iy2 - iy1)

    )

    area_a = (

        a.width

        *

        a.height

    )

    area_b = (

        b.width

        *

        b.height

    )

    smaller = min(

        area_a,

        area_b

    )

    if smaller <= 0:

        return 0.0

    return intersection / smaller

def combine_findings(

    *region_groups

) -> list[SensitiveRegion]:

    combined = []

    for group in region_groups:

        combined.extend(group)

    unique = []

    for region in combined:

        duplicate = False

        for existing in unique:

            if _intersection_ratio(

                region,

                existing

            ) >= 0.70:

                duplicate = True

                # Prefer the more specific

                # semantic classification.

                if (

                    existing.entity_type == "OTHER_PII"

                    and

                    region.entity_type != "OTHER_PII"

                ):

                    existing.entity_type = (

                        region.entity_type

                    )

                break

        if not duplicate:

            unique.append(region)

    return unique

def detect_cvv_regions(
    words: list[dict]
) -> list[SensitiveRegion]:
    """
    Catch CVV by line shape rather than label text, so it
    survives OCR mangling the 'CVV' label itself.
    """

    lines = {}

    for word in words:

        lines.setdefault(
            word.get("line_id", (0, 0, 0)),
            []
        ).append(word)

    regions = []

    for _, line_words in sorted(lines.items()):

        line_words = sorted(
            line_words,
            key=lambda w: w["x"]
        )

        tokens = [
            w["text"].strip()
            for w in line_words
        ]

        if not tokens or len(tokens) > 2:
            continue

        value = tokens[-1].strip(":;.-")

        if not re.fullmatch(r"\d{3,4}", value):
            continue

        if len(tokens) == 2:

            head = re.sub(
                r"[^A-Za-z]",
                "",
                tokens[0]
            )

            if not (1 <= len(head) <= 4):
                continue

        target = line_words[-1]

        regions.append(
            SensitiveRegion(
                text=target["text"],

                x=target["x"],
                y=target["y"],

                width=target["width"],
                height=target["height"],

                source="cvv_shape",

                entity_type="CVV",
            )
        )

    return regions



# =====================================================================
# FONT
# =====================================================================

def get_font(
    size: int
):
    """
    Try to load a normal system font.
    Falls back to PIL's default font.
    """

    font_paths = [

        "/System/Library/Fonts/Supplemental/Arial.ttf",

        "/System/Library/Fonts/Supplemental/Helvetica.ttf",

        "/Library/Fonts/Arial.ttf",
    ]


    for path in font_paths:

        try:

            return ImageFont.truetype(
                path,
                size
            )

        except OSError:

            continue


    return ImageFont.load_default()

def get_background_color(image, region):
    padding = 5

    x1 = max(0, region.x - padding)
    y1 = max(0, region.y - padding)

    x2 = min(image.width, region.x + region.width + padding)
    y2 = min(image.height, region.y + region.height + padding)

    crop = image.crop((x1, y1, x2, y2)).convert("RGB")

    # Get the most common color around the region
    colors = crop.getcolors(maxcolors=1_000_000)

    if not colors:
        return (255, 255, 255)

    colors.sort(reverse=True)

    return colors[0][1]


# =====================================================================
# DRAW SEMANTIC TAG
# =====================================================================

def draw_privacy_tag(
    draw: ImageDraw.ImageDraw,
    region: SensitiveRegion,
    image: Image.Image
):
    """
    Replace sensitive content with a semantic tag.

    Example:

        John Smith

    becomes:

        <NAME>
    """

    tag = get_privacy_tag(
        region.entity_type
    )


    x1 = region.x
    y1 = region.y

    x2 = region.x + region.width
    y2 = region.y + region.height


    # ---------------------------------------------------------------
    # Determine a suitable font size
    # ---------------------------------------------------------------

    font_size = max(
        10,
        int(region.height * 0.75)
    )


    font = get_font(font_size)


    # ---------------------------------------------------------------
    # Shrink font until tag fits reasonably
    # ---------------------------------------------------------------

    while font_size > 8:

        bbox = draw.textbbox(
            (0, 0),
            tag,
            font=font
        )

        text_width = bbox[2] - bbox[0]

        text_height = bbox[3] - bbox[1]


        if (
            text_width <= region.width
            and
            text_height <= region.height
        ):
            break


        font_size -= 1

        font = get_font(
            font_size
        )


    # ---------------------------------------------------------------
    # Replacement rectangle
    # ---------------------------------------------------------------

    background_color = get_background_color(image, region)

    r, g, b = background_color
    luminance = 0.299 * r + 0.587 * g + 0.114 * b
    text_fill = "black" if luminance > 128 else "white"

    draw.rectangle(
        [x1, y1, x2, y2],
        fill=background_color
    )


    # ---------------------------------------------------------------
    # Center the tag inside the old sensitive region
    # ---------------------------------------------------------------

    bbox = draw.textbbox(
        (0, 0),
        tag,
        font=font
    )

    text_width = (
        bbox[2] - bbox[0]
    )

    text_height = (
        bbox[3] - bbox[1]
    )


    text_x = (
        x1
        +
        (region.width - text_width) / 2
    )


    text_y = (
        y1
        +
        (region.height - text_height) / 2
        -
        bbox[1]
    )


    draw.text(

        (
            text_x,
            text_y
        ),

        tag,

        fill=text_fill,

        font=font
    )


# =====================================================================
# STEP 5 — SANITIZE IMAGE
# =====================================================================

def verify_sanitized_image(output_path: str) -> list[str]:
    """
    Re-OCR the SAVED image and re-run the detectors on it. Anything that
    still trips a detector survived redaction — that's a leak, and we say
    so rather than quietly shipping a dirty file.
    """
    leaks: list[str] = []

    try:
        words = extract_ocr_data(output_path)
    except Exception as exc:
        return [f"could not verify output ({exc})"]

    text = build_ocr_text(words)
    # Our own placeholders are not leaks. Strip them before detecting,
    # or every clean run reports itself as dirty.
    text = re.sub(r"<[A-Z][A-Z0-9_]*>", " ", text)
    if not text.strip():
        return leaks

    for finding in detect_custom_patterns(text):
        leaks.append(
            f"{finding['entity_type']}: "
            f"{text[finding['start']:finding['end']][:60]}"
        )

    for result in detect_sensitive_text(text):
        leaks.append(
            f"{result.entity_type}: {text[result.start:result.end][:60]}"
        )

    return leaks

def sanitize_image(
    image_path: str,
    output_path: str
) -> str:

    """
    Complete image sanitization pipeline.
    """

    PIPELINE_WARNINGS.clear()

    # ---------------------------------------------------------------
    # OCR
    # ---------------------------------------------------------------

    words = extract_ocr_data(image_path)

    ocr_text = build_ocr_text(words)

    if not words:
        PIPELINE_WARNINGS.append(
            "no readable text found — image may be low-quality, rotated, "
            "or handwritten; NOTHING was redacted"
        )

    # ---------------------------------------------------------------
    # Custom Regex  (FIRST — highest precision, wins dedup)
    # ---------------------------------------------------------------

    custom_results = detect_custom_patterns(ocr_text)

    custom_regions = map_text_results_to_regions(
        custom_results,
        words,
        "custom_regex",
    )

    cvv_regions = detect_cvv_regions(words)
    label_regions = detect_label_only_fields(words)


    # ---------------------------------------------------------------
    # Ollama Vision
    # ---------------------------------------------------------------

    try:
        ollama_regions = detect_sensitive_regions_with_ollama(image_path, words)
    except Exception as exc:
        print(f"[PromptArmour] vision layer unavailable ({exc}) - OCR + regex only")
        ollama_regions = []

    # ---------------------------------------------------------------
    # Presidio  (LAST — fuzziest, loses dedup to the above)
    # ---------------------------------------------------------------

    presidio_results = detect_sensitive_text(ocr_text)

    presidio_dicts = [
        {
            "start": r.start,
            "end": r.end,
            "entity_type": r.entity_type,
        }
        for r in presidio_results
    ]

    presidio_regions = map_text_results_to_regions(
        presidio_dicts,
        words,
        "presidio",
    )

    # ---------------------------------------------------------------
    # Combine
    # ---------------------------------------------------------------

    regions = combine_findings(
        cvv_regions,
        label_regions,
        custom_regions,
        ollama_regions,
        presidio_regions,
    )

    # ---------------------------------------------------------------
    # Open image
    # ---------------------------------------------------------------

    image = Image.open(
        image_path
    )


    original_format = image.format


    # ---------------------------------------------------------------
    # Correct EXIF orientation
    # ---------------------------------------------------------------

    image = ImageOps.exif_transpose(
        image
    )


    # ---------------------------------------------------------------
    # JPEG doesn't support transparency
    # ---------------------------------------------------------------

    if original_format and original_format.upper() == "JPEG":
        image = image.convert("RGB")


    draw = ImageDraw.Draw(
        image
    )

    original_snapshot = image.copy()
    # ---------------------------------------------------------------
    # Replace sensitive regions
    # ---------------------------------------------------------------

    for region in regions:

        draw_privacy_tag(
            draw,
            region,
            original_snapshot
        )


    # ---------------------------------------------------------------
    # Save using original format
    # ---------------------------------------------------------------

    if original_format:

        image.save(
            output_path,
            format=original_format
        )

    else:

        image.save(
            output_path
        )

    for leak in verify_sanitized_image(output_path):
        PIPELINE_WARNINGS.append(f"LEAK {leak}")

    for warning in PIPELINE_WARNINGS:
        print(f"[PromptArmour] {warning}")

    return output_path