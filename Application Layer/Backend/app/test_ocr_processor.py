"""
Manual entry point for testing the OCR / PDF sanitizers.

Must be guarded by __main__ — pdf_processor.py used to import from
this module, which executed a full image sanitization on every import.
"""

import sys

from ocr_processor import sanitize_image
from pdf_processor import sanitize_pdf


def main() -> int:

    if len(sys.argv) != 3:
        print(
            "usage: python test_ocr_processor.py "
            "<input file> <output file>"
        )
        return 1

    input_path = sys.argv[1]
    output_path = sys.argv[2]

    if input_path.lower().endswith(".pdf"):
        result_path = sanitize_pdf(input_path, output_path)
    else:
        result_path = sanitize_image(input_path, output_path)

    print(f"Sanitized file created: {result_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
