import "./YourPrompt.css";

import { useState, useRef } from "react";
import { FaShieldAlt, FaSync, FaFileCode, FaPlus, FaLock, FaRobot, FaHourglassHalf, FaCheckCircle } from "react-icons/fa";
import { SiAnthropic, SiX } from "react-icons/si";

const API_BASE = import.meta.env.VITE_API_BASE || "http://localhost:8000";
const CHAT_URL = `${API_BASE}/v1/proxy/chat`;
const SANITIZE_URL = `${API_BASE}/v1/proxy/sanitize-file`;

const MAX_CHARS = 4000;

const EXAMPLE = `Analyze the patient record for John Doe.

Email: john.doe@email.com
Phone: +1 (202) 555-0187
SSN: 123-45-6789
Address: 123 Main St, New York, NY 10001
Credit Card: 4111 1111 1111 1111

Summarize his medical history and suggest treatment.`;

const MODELS = [
  { id: "claude", name: "Claude", tag: "Careful & precise", Icon: SiAnthropic },
  { id: "grok", name: "Grok (xAI)", tag: "Built for truth", Icon: SiX },
  { id: "gpt", name: "OpenAI GPT", tag: "Versatile & reliable", Icon: FaRobot },
];

// Renders <TAGS> in the masked output as highlighted chips
function MaskedText({ text }) {
  const parts = text.split(/(<[A-Z_]+(?:_\d+)?>)/g);
  return (
    <>
      {parts.map((p, i) =>
        /^<[A-Z_]+(?:_\d+)?>$/.test(p) ? (
          <span key={i} className="pw-token">{p}</span>
        ) : (
          <span key={i}>{p}</span>
        )
      )}
    </>
  );
}

export default function YourPrompt({ onScan }) {
  const [prompt, setPrompt] = useState("");
  const [masked, setMasked] = useState("");
  const [maskCount, setMaskCount] = useState(0);
  const [model, setModel] = useState("claude");
  const [masking, setMasking] = useState(false);
  const [sending, setSending] = useState(false);
  const [reply, setReply] = useState("");
  const [error, setError] = useState("");
  const [copied, setCopied] = useState(false);
  const [justSent, setJustSent] = useState(false);

  // --- file sanitization ---
  const [sanitizing, setSanitizing] = useState(false);
  const [sanitizeError, setSanitizeError] = useState("");
  const [sanitizedFile, setSanitizedFile] = useState(null);
  const fileInputRef = useRef(null);

  const reset = () => {
    setPrompt(""); setMasked(""); setMaskCount(0);
    setReply(""); setError("");
    setSanitizedFile(null); setSanitizeError("");
  };

  const handleMask = async () => {
    if (!prompt.trim() || masking) return;
    setMasking(true); setError(""); setReply("");
    try {
      const res = await fetch(CHAT_URL, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt, provider: model }),
      });
      if (!res.ok) throw new Error(`Mask failed (${res.status})`);
      const data = await res.json();
      setMasked(data.masked_prompt ?? "");
      const total = Object.values(data.entities_found ?? {}).reduce((a, b) => a + b, 0);
      setMaskCount(total);
      onScan?.(data);
    } catch (e) {
      setError(e.message || "Could not reach the redaction service.");
    } finally {
      setMasking(false);
    }
  };

  const handleAttachClick = () => fileInputRef.current?.click();

  const handleFileChange = async (e) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;

    setSanitizing(true); setSanitizeError(""); setSanitizedFile(null);
    try {
      const formData = new FormData();
      formData.append("file", file);
      const res = await fetch(SANITIZE_URL, { method: "POST", body: formData });
      if (!res.ok) {
        let msg = `Sanitization failed (${res.status})`;
        try {
          const j = await res.json();
          if (j.detail) msg = j.detail;
        } catch { /* response wasn't JSON */ }
        throw new Error(msg);
      }
      const blob = await res.blob();
      setSanitizedFile({
        name: `sanitized_${file.name}`,
        url: URL.createObjectURL(blob),
      });
    } catch (err) {
      setSanitizeError(err.message || "Could not sanitize this file.");
    } finally {
      setSanitizing(false);
    }
  };

  const PROVIDER_URLS = {
    claude: "https://claude.ai/new",
    gpt: "https://chatgpt.com/",
    grok: "https://grok.com/",
  };

  const handleSend = async () => {
    if (!masked || sending) return;
    setSending(true); setError("");
    try {
      await navigator.clipboard.writeText(masked);
      setJustSent(true);
      setTimeout(() => setJustSent(false), 6000);
      const url = PROVIDER_URLS[model];
      if (!url) throw new Error(`Unknown provider: ${model}`);
      window.open(url, "_blank", "noopener,noreferrer");
    } catch (e) {
      setError(e.message || "Could not copy or open the provider.");
    } finally {
      setSending(false);
    }
  };

  const handleCopy = async () => {
    await navigator.clipboard.writeText(masked);
    setCopied(true);
    setTimeout(() => setCopied(false), 1600);
  };

  return (
    <section className="pw">
      {/* ---------- 1. Input ---------- */}
      <div className="pw-panel">
        <div className="pw-panel-head">
          <h3 className="pw-step"><span className="pw-num">1</span> Your Prompt</h3>
          <div className="pw-actions">
            <button className="pw-ghost" onClick={reset}><FaSync size={9}/> Clear</button>
            <button className="pw-ghost" onClick={() => setPrompt(EXAMPLE)}><FaFileCode size={9}/> Example</button>
          </div>
        </div>
        <p className="pw-sub">Enter your prompt below, or attach a PDF/image to get a sanitized copy back.</p>

        <div className="pw-field">
          <button
            type="button"
            className="pw-attach-fab"
            onClick={handleAttachClick}
            disabled={sanitizing}
            title="Attach a PDF or image to sanitize"
          >
            {sanitizing ? <span className="pw-spinner pw-spinner-sm" /> : <FaPlus size={12} />}
          </button>
          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf,image/png,image/jpeg,image/jpg,image/webp"
            style={{ display: "none" }}
            onChange={handleFileChange}
          />
          <textarea
            className="pw-textarea"
            value={prompt}
            maxLength={MAX_CHARS}
            spellCheck="false"
            placeholder="Paste or type your prompt here…"
            onChange={(e) => setPrompt(e.target.value)}
          />
          <span className="pw-count">{prompt.length} / {MAX_CHARS}</span>
        </div>

        <button
          className="pw-primary"
          onClick={handleMask}
          disabled={!prompt.trim() || masking}
        >
          {masking ? <span className="pw-spinner" /> : <span className="pw-shield"><FaShieldAlt size={18} style={{marginTop: '3px'}}/></span>}
          {masking ? "Scanning…" : "Mask & Protect Prompt"}
        </button>
      </div>

      {/* ---------- 1b. Sanitized file result ---------- */}
      {(sanitizing || sanitizedFile || sanitizeError) && (
        <div className="pw-panel">
          <div className="pw-panel-head">
            <h3 className="pw-step">
              <span className="pw-num"><FaLock size={11} /></span> Sanitized File
              {sanitizedFile && !sanitizing && <em className="pw-safe">(Safe to send to AI)</em>}
            </h3>
          </div>

          {sanitizing && (
            <p className="pw-attach-status">
              <FaHourglassHalf className="pw-hourglass-icon" size={12} />
              Sanitizing file… this can take a minute.
            </p>
          )}

          {sanitizedFile && !sanitizing && (
            <>
              <p className="pw-attach-status">
                <FaCheckCircle size={12} style={{ marginRight: 6, verticalAlign: -1 }} /> 
                <a href={sanitizedFile.url} download={sanitizedFile.name}>
                  Download {sanitizedFile.name}
                </a>
              </p>
              <div className="pw-masked-bar">
                <span className="pw-check">✓</span> File sanitized and ready to download
              </div>
            </>
          )}

          {sanitizeError && <p className="pw-attach-error">{sanitizeError}</p>}
        </div>
      )}

      {/* ---------- 2. Masked output ---------- */}
      {masked && (
        <div className="pw-panel">
          <div className="pw-panel-head">
            <h3 className="pw-step">
              <span className="pw-num">2</span> Protected Prompt
              <em className="pw-safe">(Safe to send to AI)</em>
            </h3>
            <button className="pw-ghost" onClick={handleCopy}>
              {copied ? "✓ Copied" : "⧉ Copy"}
            </button>
          </div>

          <pre className="pw-output"><MaskedText text={masked} /></pre>
          <div className="pw-masked-bar">
            <span className="pw-check">✓</span> {maskCount} item{maskCount === 1 ? "" : "s"} masked
          </div>
        </div>
      )}

      {/* ---------- 3. Model + send ---------- */}
      {masked && (
        <div className="pw-panel" >
          <h3 className="pw-step"><span className="pw-num">3</span> Choose AI Model</h3>

          <div className="pw-models">
            {MODELS.map((m) => (
              <button
                key={m.id}
                className={`pw-model ${model === m.id ? "is-active" : ""}`}
                onClick={() => setModel(m.id)}
              >
                <span className="pw-model-glyph"><m.Icon size={16} /></span>
                <span className="pw-model-text">
                  <strong>{m.name}</strong>
                  <small>{m.tag}</small>
                </span>
                <span className="pw-radio" />
              </button>
            ))}
          </div>

          <button className="pw-primary pw-send" onClick={handleSend} disabled={sending}>
            {sending && <span className="pw-spinner" />}
            {sending ? "Sending…" : "Send to AI >"}
          </button>

          {justSent && (
            <p className="pw-toast">
              <FaCheckCircle size={12} style={{ marginRight: 6, verticalAlign: -1 }} />
              Copied! Switch to the new tab, press ⌘V (or Ctrl+V), then Enter.
            </p>
          )}

          <p className="pw-note">
            <FaLock size={11} style={{ marginRight: 6, verticalAlign: -1 }} />
            Your original prompt is never stored or shared.
          </p>
        </div>
      )}

      {error && <div className="pw-error">{error}</div>}

      {reply && (
        <div className="pw-panel">
          <h3 className="pw-step"><span className="pw-num">4</span> AI Response</h3>
          <pre className="pw-output pw-reply">{reply}</pre>
        </div>
      )}
    </section>
  );
}