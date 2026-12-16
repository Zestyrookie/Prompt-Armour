# PromptArmor — Backend Skeleton

A working proxy: prompt in -> redacted -> sent to an LLM -> logged.
This is deliberately minimal. Get this running first, understand it,
then extend it.

## File map (read them in this order)

1. `app/redactor.py`   — the masking logic. No network calls. Run it directly to test.
2. `app/llm_client.py` — sends sanitized text to Groq.
3. `app/logger_db.py`  — SQLite audit log.
4. `app/main.py`       — wires the three above into one API endpoint.

## Setup (run these in order)

```bash
# 1. Create and activate a virtual environment (keeps this project's
#    packages separate from anything else on your machine)
python3 -m venv venv
source venv/bin/activate        # on Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download the spaCy language model Presidio needs.
#    THIS IS THE STEP MOST LIKELY TO EAT TIME - start it early,
#    it downloads ~500MB.
python -m spacy download en_core_web_lg

# 4. Set up your API key
cp .env.example .env
# now open .env and paste in a free Groq key from https://console.groq.com/keys
```

## Test the redactor alone first (no server needed)

```bash
python app/redactor.py
```

You should see masked text printed with the API key, email, and phone
number replaced by tokens. If this works, the hardest part is done.

## Run the actual server

```bash
uvicorn app.main:app --reload
```

Then open **http://127.0.0.1:8000/docs** in a browser — FastAPI
auto-generates an interactive test page. Try the `POST /v1/proxy/chat`
endpoint with a body like:

```json
{
  "prompt": "My email is john@acme.com and my key is sk-abcdefghijklmnopqrstuvwx123. Can you help me write a Python function to reverse a string?"
}
```

You should get back the masked prompt, what was found, and a real
LLM response — proving the LLM never saw the raw email or key.

## Check the audit log

```
GET http://127.0.0.1:8000/v1/audit-log
```

Shows recent redaction events — types and counts only, never raw values.

## Common errors and what they mean

- **"GROQ_API_KEY is not set"** — you forgot to fill in `.env`, or forgot `cp .env.example .env`.
- **`ModuleNotFoundError: spacy` or similar** — you're not inside the venv. Run `source venv/bin/activate` again.
- **Presidio complains about a missing model** — step 3 above didn't finish. Re-run the `spacy download` command.
- **CORS error in the browser console (once you build the React frontend)** — shouldn't happen, CORS is already open in `main.py`. If it does, double check the frontend is calling `http://127.0.0.1:8000`, not a typo'd port.

## Next steps once this works

- Point your React frontend's fetch/axios call at `POST /v1/proxy/chat`
- Add more regex patterns to `redactor.py` for anything the demo needs to catch
- Swap `logger_db.py`'s SQLite calls for Postgres later if you want — the function signatures (`log_redaction`, `get_recent_logs`) don't need to change, only what's inside them
