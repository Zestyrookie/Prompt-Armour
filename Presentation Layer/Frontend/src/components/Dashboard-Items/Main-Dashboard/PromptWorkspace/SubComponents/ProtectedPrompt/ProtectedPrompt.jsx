import "./ProtectedPrompt.css";
import { useState } from "react";

/**
 * Props:
 *  maskedPrompt : string   - masked_prompt from POST /api/mask
 *  maskedCount  : number   - masked_count from the same response
 *  loading      : boolean  - true while /api/mask is in flight
 *  error        : string   - error message, if the mask call failed
 */
function ProtectedPrompt({ maskedPrompt = "", maskedCount = 0, loading = false, error = "" }) {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    if (!maskedPrompt) return;
    try {
      await navigator.clipboard.writeText(maskedPrompt);
      setCopied(true);
      setTimeout(() => setCopied(false), 1600);
    } catch {
      setCopied(false);
    }
  };

  // splits on <TAG> / <TAG_1> so placeholders can be highlighted
  const renderMasked = (text) =>
    text.split(/(<[A-Z][A-Z0-9_]*>)/g).map((part, i) =>
      /^<[A-Z][A-Z0-9_]*>$/.test(part)
        ? <span key={i} className="pp-token">{part}</span>
        : <span key={i}>{part}</span>
    );

  return (
    <section className="pp">
      <div className="pp-head">
        <h3 className="pp-title">
          <span className="pp-num">2</span>
          Protected Prompt
          <span className="pp-safe">(Safe to send to AI)</span>
        </h3>

        <button
          className="pp-copy"
          onClick={handleCopy}
          disabled={!maskedPrompt || loading}
        >
          <span className="pp-copy-icon">{copied ? "✓" : "⧉"}</span>
          {copied ? "Copied" : "Copy"}
        </button>
      </div>

      <div className="pp-body">
        {loading ? (
          <div className="pp-skeleton">
            <span /><span /><span /><span /><span />
          </div>
        ) : error ? (
          <p className="pp-error">{error}</p>
        ) : maskedPrompt ? (
          <pre className="pp-output">{renderMasked(maskedPrompt)}</pre>
        ) : (
          <p className="pp-empty">
            Your protected prompt will appear here once you run{" "} 
            <strong>Mask &amp; Protect Prompt</strong>.
          </p>
        )}

        <div className="pp-footer">
          <span className={`pp-badge ${maskedPrompt && !loading ? "is-on" : ""}`}>✓</span>
          <span className="pp-footer-text">
            {loading
              ? "Scanning for sensitive data…"
              : `${maskedCount} item${maskedCount === 1 ? "" : "s"} masked`}
          </span>
        </div>
      </div>
    </section>
  );
}

export default ProtectedPrompt;
