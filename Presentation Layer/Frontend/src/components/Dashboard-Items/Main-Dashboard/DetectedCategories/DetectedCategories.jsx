import {
  Mail,
  Phone,
  IdCard,
  MapPin,
  CreditCard,
  ShieldAlert,
} from "lucide-react";
import "./DetectedCategories.css";

const CATEGORIES = [
  { key: "email",   label: "Email Addresses",     Icon: Mail,        tone: "violet" },
  { key: "phone",   label: "Phone Numbers",       Icon: Phone,       tone: "blue"   },
  { key: "ssn",     label: "SSN / ID Numbers",    Icon: IdCard,      tone: "cyan"   },
  { key: "address", label: "Physical Addresses",  Icon: MapPin,      tone: "green"  },
  { key: "card",    label: "Credit Card Numbers", Icon: CreditCard,  tone: "yellow" },
  { key: "other",   label: "Other Sensitive Data",Icon: ShieldAlert, tone: "magenta"},
];

export default function DetectedCategories({ counts = {} }) {
  return (
    <section className="dc-card">
      <h3 className="dc-title">Detected Categories</h3>

      <ul className="dc-list">
        {CATEGORIES.map(({ key, label, Icon, tone }) => (
          <li key={key} className="dc-row">
            <span className={`dc-icon dc-icon--${tone}`}>
              <Icon size={18} strokeWidth={2} />
            </span>
            <span className="dc-label">{label}</span>
            <span className="dc-count">{counts[key] ?? 0}</span>
          </li>
        ))}
      </ul>
    </section>
  );
}
