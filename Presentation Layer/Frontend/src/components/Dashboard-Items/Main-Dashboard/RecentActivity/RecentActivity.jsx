import { FileText } from "lucide-react";
import "./RecentActivity.css";

const DEFAULT_ITEMS = [
  { id: 1, title: "Patient data analysis",    time: "2m ago", masked: 6 },
  { id: 2, title: "Financial report summary", time: "1h ago", masked: 4 },
  { id: 3, title: "User research interview",  time: "3h ago", masked: 3 },
  { id: 4, title: "API key configuration",    time: "5h ago", masked: 2 },
];

export default function RecentActivity({ items = [], onViewAll }) {
  return (
    <section className="ra-card">
      <div className="ra-header">
        <h3 className="ra-title">Recent Activity</h3>
        <button type="button" className="ra-viewall" onClick={onViewAll}>
          View all
        </button>
      </div>

      <ul className="ra-list">
        {items.map(({ id, title, time, masked }) => (
          <li key={id} className="ra-row">
            <span className="ra-icon">
              <FileText size={18} strokeWidth={2} />
            </span>

            <div className="ra-meta">
              <span className="ra-name">{title}</span>
              <span className="ra-time">{time}</span>
            </div>

            <span className="ra-masked">{masked} masked</span>
          </li>
        ))}
      </ul>

      {items.length === 0 && (
        <p className="ra-empty">No activity yet.</p>
      )}
    </section>
  );
}
