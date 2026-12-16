import "./ChooseAIModel.css";

const MODELS = [
  { id: "claude", name: "Google Gemini", tag: "Powerful & fast",     glyph: "✦" },
  { id: "grok",   name: "Grok (xAI)",    tag: "Built for truth",     glyph: "✕" },
  { id: "openai", name: "OpenAI GPT",    tag: "Versatile & reliable", glyph: "◍" },
];

/**
 * Props:
 *  selected  : string    - active model id
 *  onSelect  : (id) => void
 *  onSend    : () => void   - fires POST /api/send in PromptWorkspace
 *  sending   : boolean      - true while /api/send is in flight
 *  disabled  : boolean      - true until a masked prompt exists
 *  error     : string       - send-side error message
 */
function ChooseAIModel({
  selected = "gemini",
  onSelect,
  onSend,
  sending = false,
  disabled = false,
  error = "",
}) {
  return (
    <section className="cm">
      <h3 className="cm-title">
        <span className="cm-num">3</span>
        Choose AI Model
      </h3>

      <div className="cm-grid" role="radiogroup" aria-label="Choose AI model">
        {MODELS.map((m) => {
          const active = selected === m.id;
          return (
            <button
              key={m.id}
              type="button"
              role="radio"
              aria-checked={active}
              className={`cm-card ${active ? "is-active" : ""}`}
              onClick={() => onSelect?.(m.id)}
              disabled={sending}
            >
              <span className="cm-glyph">{m.glyph}</span>
              <span className="cm-text">
                <strong>{m.name}</strong>
                <small>{m.tag}</small>
              </span>
              <span className="cm-radio" aria-hidden="true" />
            </button>
          );
        })}
      </div>

      <button
        type="button"
        className="cm-send"
        onClick={onSend}
        disabled={disabled || sending}
      >
        {sending && <span className="cm-spinner" aria-hidden="true" />}
        {sending ? "Sending…" : "Send to AI"}
        {!sending && <span className="cm-plane" aria-hidden="true">➤</span>}
      </button>

      {error ? (
        <p className="cm-error">{error}</p>
      ) : (
        <p className="cm-note">
          <span className="cm-lock" aria-hidden="true">🔒</span>
          Your original prompt is never stored or shared.
        </p>
      )}
    </section>
  );
}

export default ChooseAIModel;
