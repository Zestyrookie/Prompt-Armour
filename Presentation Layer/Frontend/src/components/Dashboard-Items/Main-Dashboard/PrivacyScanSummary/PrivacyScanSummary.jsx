import { Shield } from "lucide-react";
import "./PrivacyScanSummary.css";

const SEGMENTS = [
  { key: "email",   label: "Email",        color: "#b07cff" },
  { key: "phone",   label: "Phone Number", color: "#5b8cff" },
  { key: "ssn",     label: "SSN",          color: "#2fd0e8" },
  { key: "address", label: "Address",      color: "#2fe08a" },
  { key: "card",    label: "Credit Card",  color: "#f2c236" },
  { key: "other",   label: "Other",        color: "#f0904a" },
];

const R = 52;                       // radius
const C = 2 * Math.PI * R;          // circumference
const GAP = 3;                      // px gap between segments

export default function PrivacyScanSummary({ counts = {} }) {
  const data = SEGMENTS.map((s) => ({ ...s, value: counts[s.key] ?? 0 }));
  const total = data.reduce((sum, d) => sum + d.value, 0);

  let offset = 0;
  const arcs = data
    .filter((d) => d.value > 0)
    .map((d) => {
      const len = (d.value / total) * C;
      const arc = {
        ...d,
        dash: `${Math.max(len - GAP, 0.6)} ${C - Math.max(len - GAP, 0.6)}`,
        offset: -offset,
      };
      offset += len;
      return arc;
    });

  return (
    <section className="pss-card">
      <header className="pss-header">
        <span className="pss-shield">
          <Shield size={18} strokeWidth={2.2} />
        </span>
        <h3 className="pss-title">Privacy Scan Summary</h3>
      </header>

      <div className="pss-body">
        <div className="pss-chart">
          <svg viewBox="0 0 130 130" className="pss-svg">
            <circle
              className="pss-track"
              cx="65" cy="65" r={R}
              fill="none" strokeWidth="13"
            />
            {arcs.map((a) => (
              <circle
                key={a.key}
                cx="65" cy="65" r={R}
                fill="none"
                stroke={a.color}
                strokeWidth="13"
                strokeLinecap="round"
                strokeDasharray={a.dash}
                strokeDashoffset={a.offset}
                className="pss-arc"
              />
            ))}
          </svg>

          <div className="pss-center">
            <span className="pss-total">{total}</span>
            <span className="pss-caption">Items Masked</span>
          </div>
        </div>

        <ul className="pss-legend">
          {data.map((d) => (
            <li key={d.key} className="pss-legend-row">
              <span className="pss-dot" style={{ background: d.color }} />
              <span className="pss-legend-label">{d.label}</span>
              <span className="pss-legend-value">{d.value}</span>
            </li>
          ))}
        </ul>
      </div>
    </section>
  );
}
