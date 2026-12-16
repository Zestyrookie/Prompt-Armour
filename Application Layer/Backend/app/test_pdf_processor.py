from pdf_processor import sanitize_pdf


input_pdf = (
    "/Users/rohitahi25/My Area/Projects/"
    "Prompt-Armour/Application Layer/Backend/"
    "test_sensitive2.pdf"
)

output_pdf = (
    "/Users/rohitahi25/My Area/Projects/"
    "Prompt-Armour/Application Layer/Backend/"
    "test_sensitive_sanitized.pdf"
)


result = sanitize_pdf(
    input_pdf,
    output_pdf,
)

print(f"Sanitized PDF created: {result}")