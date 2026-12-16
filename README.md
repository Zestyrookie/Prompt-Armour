PromptArmor

**A privacy layer that sits between people and AI chatbots.** PromptArmor reads a prompt, finds anything sensitive, replaces it with a labelled placeholder, and hands back a masked version that is safe to paste into ChatGPT, Claude or Grok.

```
User types:    My name is Rohit Sharma, password is Str0ng!Pass
PromptArmor:   My name is <NAME_1>, password is <PASSWORD_1>
```

The label survives. The value does not.

## Why this exists

People paste customer names, ID numbers, API keys and medical records into AI chatbots every day. Once that data lands in a provider's logs, it is out of the organisation's control. PromptArmor removes the sensitive values *before* the prompt leaves the user's machine.

## Screenshots

### Mask a prompt in three steps
Paste a prompt, get a masked version with labelled placeholders (`<NAME_1>`, `<EMAIL_1>`, `<CREDIT_CARD_1>`…), then choose Claude, Grok or OpenAI GPT. The original prompt is never stored. *(All sample data shown is fictional.)*

![Masking flow](Images/EmptyDash.heic)

### Audit dashboard
Counts of masked items by category, detected categories and recent activity. Only entity counts are logged, never the prompt itself.

![Dashboard](Images/ActualWorking.heic)

## Two deliberate design choices

- **No LLM API keys on the server.** PromptArmor never calls Claude, GPT or Grok. It returns the masked text plus a redirect URL; the frontend copies the text and opens the provider in a new tab. There is no key to leak, no billing to abuse, and no second copy of the prompt in transit.
- **On-prem by default.** Detection runs entirely on the local machine using regex, a local spaCy model and a local Ollama model. Nothing leaves the machine during detection.

## Features

- **Layered detection** with about 70 validated patterns, Presidio NLP, entropy heuristics and a local LLM as a contextual second opinion.
- **Fail-closed verification:** the masked output is re-scanned, and if anything sensitive survives, the API returns `422` instead of passing the prompt on.
- **Image and PDF sanitising:** same format in, same format out (image to image, PDF to PDF).
- **Stable sessions and safe restore:** placeholder numbering stays consistent across turns, and identity values can be restored in the provider's answer. Credentials are never restored.
- **Audit dashboard** (React) with a privacy scan summary, detected categories, recent activity and per-category drill-down.
- **A learning loop** that notices new kinds of identifiers and proposes rules, without ever storing the sensitive values.
- **Honest degradation:** if a layer is down, the response says so through `degraded_layers` instead of looking clean when it isn't.

## The detection pipeline

Text passes through these stages in `redactor.py`:

| Layer | What it does |
|---|---|
| -1 Unicode normalisation | Strips zero-width characters and folds look-alike characters (e.g. Cyrillic `а` to `a`). Offsets are mapped back, so the original text is what gets replaced. |
| 0 Protected spans | Leaves existing placeholders alone. |
| 1 Deterministic patterns | About 70 regex patterns with validators: Luhn (cards), Verhoeff (Aadhaar), mod-97 (IBAN), GSTIN check character, SSN rules, IMEI, phone checks. |
| 2 Presidio NLP | Finds unlabelled names and locations in free text. |
| 3 Heuristics | Assignment patterns (`api_key: ...`) and high-entropy strings, guarded against git hashes, URLs and digests. |
| 3b Credential context | A keyword like "password" opens a 150-character window to catch passwords written far from their label. |
| 3c Encoded content | Decodes Base64 blobs, re-scans them, and masks the whole blob if it hides anything sensitive. |
| 4 Local LLM | Ollama (`qwen3:8b`) proposes extra spans. It never rewrites the prompt, and every proposed span must appear verbatim in the original text. |
| Merge | Overlapping spans are merged by union, never intersection (fail-closed). |
| 5 Verification | Re-scans the output. Any survivor means `verified: false`. |

**Protections around the LLM layer:** a randomised fence around user text, span verification, a 120-character span cap, and a circuit breaker that skips a dead Ollama for 60 seconds.

## Files and images

- **Images** (`ocr_processor.py`): Tesseract extracts words with positions, Presidio and regex find sensitive spans, `qwen3-vl:8b` adds a contextual pass, and sensitive regions are painted over with a semantic tag. An image that cannot be sanitised is blanked, never passed through.
- **PDFs** (`pdf_processor.py`): PyMuPDF extracts text with coordinates. Metadata, bookmarks, attachments and link targets are stripped (a `mailto:` link can leak an email that never appears in the page text), and embedded images are sanitised before text redactions are applied.
- Both re-scan their own output and report anything that survived.

## Privacy by design in the database

PostgreSQL (`pll_logger`) holds:

- `sanitization_logs`: one row per scan (title, input type, status, totals, timing).
- `masking_entries`: one row per entity type per scan, with a count.
- `learned_candidates`: field shapes learned by the learning loop.

**No table ever stores the prompt**, neither the raw nor the masked text. Only entity-type counts are saved. This is enforced by what the code writes, not by policy.

## The learning loop

Hand-written rules cannot cover every identifier (policy numbers, challan numbers, pension folios, and so on). PromptArmor learns the **shape** of a field, never the value:

```
User writes:      GR number 5521/A is on the transfer certificate
System stores:    anchor = "gr number"   shape = \d{4}/[A-Z]   type = GOVERNMENT_ID
```

1. The LLM finds something the regex layer missed.
2. `skeletonize()` keeps only the label and the character shape. The value is destroyed there.
3. Repeat sightings raise a support count in `learned_candidates`.
4. At the support threshold, `synthesize()` builds a candidate regex.
5. An automatic gate rejects any rule that would mask something a past bug taught us to keep.
6. **A human approves.** Nothing changes without that step.
7. The pattern joins Layer 1, so the field is caught deterministically, even with the LLM switched off.

A database constraint (`chk_anchor_no_digits`) is a second line of defence: a label containing a digit is rejected by the database itself.

## Tech stack

| Layer | Technology |
|---|---|
| API | FastAPI + Uvicorn (Python 3.12) |
| NLP | Microsoft Presidio Analyzer + spaCy English model |
| Local LLM | Ollama with `qwen3:8b` |
| Vision / OCR | Tesseract, `qwen3-vl:8b`, PyMuPDF |
| Database | PostgreSQL via psycopg3 |
| Frontend | React + Vite, vanilla CSS |

## Project structure

| Folder | Contents |
|---|---|
| `Application Layer/Backend` | FastAPI app, redaction engine, OCR/PDF processors, learning loop, tests |
| `Presentation Layer/Frontend` | React + Vite dashboard |
| `Data Layer/Database` | PostgreSQL tables and triggers (SQL) |
| `Architecture` | Technical manual and architecture diagram |

## Getting started

**Requirements:** Python 3.12 (3.14 fails to build the spaCy/Presidio dependencies), Node.js, PostgreSQL, [Tesseract](https://github.com/tesseract-ocr/tesseract) (`brew install tesseract` on macOS), and [Ollama](https://ollama.com).

**1. Database**

Create a database named `pll_logger` and run the SQL files in `Data Layer/Database` (tables first, then triggers):

```bash
createdb pll_logger
psql pll_logger -f "Data Layer/Database/<file>.sql"
```

**2. Local models**

```bash
ollama pull qwen3:8b
ollama pull qwen3-vl:8b
ollama serve
```

**3. Backend**

```bash
cd "Application Layer/Backend"
python3.12 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
export DATABASE_URL="postgresql://USER:PASSWORD@localhost:5432/pll_logger"
uvicorn app.main:app --reload
```

On startup you should see `Postgres pool opened`, `Presidio ready…`, `Redactor warm` and `Learned patterns active: 0` (`0` is correct on a clean database). Health check:

```bash
curl -s localhost:8000/
# {"status": "PromptArmor is running", "database": "up"}
```

**4. Frontend**

```bash
cd "Presentation Layer/Frontend"
npm install
npm run dev
```

> `numpy<2` is pinned in `requirements.txt` on purpose. With numpy 2.x, Presidio fails to import and name detection silently disappears.

## API

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/` | Health check |
| `POST` | `/v1/proxy/chat` | Mask a prompt (`{"prompt": "...", "provider": "claude"}`) |
| `GET` | `/v1/audit-log` | Scan history for the dashboard |
| `GET` | `/v1/learned-candidates` | Review queue of learned field shapes |
| `POST` | `/v1/learned-candidates/{id}/decision` | Approve, shadow or reject a candidate |

Example response from `/v1/proxy/chat`:

```json
{
  "masked_prompt": "My pension folio no <BANK_ACCOUNT_1> shows the wrong amount",
  "entities_found": {"BANK_ACCOUNT": 1},
  "degraded_layers": ["llm"],
  "sources": ["learned"]
}
```

## Testing

```bash
cd "Application Layer/Backend"
python -m app.redactor --selftest
```

The regression suite has 45 cases with three assertion types: `must_mask` (must not survive), `must_keep` (must survive, a guard against over-masking) and `expect` (entity types that must be detected). Restraint matters as much as coverage: a prompt full of commit hashes, version numbers and ports should produce **zero** masked entities.

Sample files named `test_sensitive*.pdf/png` are **AI-generated synthetic data** and contain no real personal information.

## Known limitations

- **Recall is bounded by the LLM.** The learning loop can only learn fields the model flags first.
- **Only labelled fields are learned** (`<label> <shape>` pairs).
- **Entity labels can drift.** The same field may be tagged differently across scans, splitting its support count. The value is still masked correctly.
- **The regression corpus is small** (about 40 strings), so a reserved-anchor list acts as a backstop.
- **One partial mask:** `Admission no 2019-BT-0043` masks `BT-0043` but leaves `2019-` visible.

## Roadmap

1. Shadow mode: rules log matches without masking, to measure false positives before going live
2. Review screen in the dashboard (approvals are currently done by API call)
3. Key learned candidates on `(anchor, shape)` and decide the entity type at approval
4. Keep growing the regression corpus
5. User feedback signals ("you missed this" / "you over-masked this")
6. Retire stale rules by tracking hit counts
7. Retrieval: feed approved skeletons back as examples

## License

MIT
