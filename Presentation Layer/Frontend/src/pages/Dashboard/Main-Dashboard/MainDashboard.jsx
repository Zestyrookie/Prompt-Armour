import "./MainDashboard.css";
import { useState, useEffect } from "react";
import TopNavbar from "../../../components/Dashboard-Items/Main-Dashboard/TopNavbar/TopNavbar";
import Sidebar from "../../../components/Dashboard-Items/Main-Dashboard/Sidebar/Sidebar";
import PromptWorkspace from "../../../components/Dashboard-Items/Main-Dashboard/PromptWorkspace/PromptWorkspace";
import PrivacyScanSummary from "../../../components/Dashboard-Items/Main-Dashboard/PrivacyScanSummary/PrivacyScanSummary";
import DetectedCategories from "../../../components/Dashboard-Items/Main-Dashboard/DetectedCategories/DetectedCategories";
import RecentActivity from "../../../components/Dashboard-Items/Main-Dashboard/RecentActivity/RecentActivity";

const KEY_MAP = {
  // canonical DB entity_type values (from /v1/audit-log)
  EMAIL: "email",
  PHONE: "phone",
  SSN: "ssn",
  ADDRESS: "address",
  CREDIT_CARD: "card",
  // raw Presidio labels (from /v1/proxy/chat, live scan)
  EMAIL_ADDRESS: "email",
  PHONE_NUMBER: "phone",
  US_SSN: "ssn",
  LOCATION: "address",
};

const EMPTY = { email: 0, phone: 0, ssn: 0, address: 0, card: 0, other: 0 };
const STORAGE_KEY = "pss_counts_v1";
const TTL_MS = 24 * 60 * 60 * 1000;

function loadPersistedCounts() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return EMPTY;
    const { counts, savedAt } = JSON.parse(raw);
    if (Date.now() - savedAt > TTL_MS) return EMPTY;
    return { ...EMPTY, ...counts };
  } catch {
    return EMPTY;
  }
}

function persistCounts(counts) {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify({ counts, savedAt: Date.now() }));
  } catch {}
}

const ACTIVITY_KEY = "pss_activity_v1";

function loadPersistedActivity() {
  try {
    const raw = localStorage.getItem(ACTIVITY_KEY);
    if (!raw) return [];
    const list = JSON.parse(raw);
    return list.filter((item) => Date.now() - item.savedAt <= TTL_MS);
  } catch {
    return [];
  }
}

function persistActivity(list) {
  try {
    localStorage.setItem(ACTIVITY_KEY, JSON.stringify(list));
  } catch {}
}

const toCounts = (entitiesFound = {}) =>
  Object.entries(entitiesFound).reduce((acc, [type, count]) => {
    const k = KEY_MAP[type] ?? "other";
    return { ...acc, [k]: (acc[k] ?? 0) + count };
  }, { ...EMPTY });


const relTime = (iso) => {
  const mins = Math.floor((Date.now() - new Date(iso).getTime()) / 60000);
  if (mins < 1) return "just now";
  if (mins < 60) return `${mins}m ago`;
  const hrs = Math.floor(mins / 60);
  return hrs < 24 ? `${hrs}h ago` : `${Math.floor(hrs / 24)}d ago`;
};

function MainDashboard() {
  const [counts, setCounts] = useState(loadPersistedCounts);
  const [activity, setActivity] = useState(loadPersistedActivity);

  // PromptWorkspace calls this after /mask returns
  const handleScanResult = (res) => {
  const entitiesFound = res?.entities_found ?? {};
  const total = Object.values(entitiesFound).reduce((a, b) => a + b, 0);
  setCounts(toCounts(entitiesFound));
  persistCounts(toCounts(entitiesFound));
  const nextActivity = [
    { id: Date.now(), savedAt: Date.now(), title: "Prompt masked", time: relTime(new Date().toISOString()), masked: total },
   ...activity,
  ];
  setActivity(nextActivity);
  persistActivity(nextActivity);

};

useEffect(() => {
  const ctrl = new AbortController();
  (async () => {
    try {
      const res = await fetch(`${import.meta.env.VITE_API_BASE || "http://localhost:8000"}/v1/audit-log?limit=50`, { signal: ctrl.signal });
      if (!res.ok) return;
      const logs = await res.json();

      // Sum every scan's entities into the donut
      const totals = logs.reduce((acc, log) => {
        Object.entries(log.entities_found ?? {}).forEach(([type, n]) => {
          const k = KEY_MAP[type] ?? "other";
          acc[k] = (acc[k] ?? 0) + n;
        });
        return acc;
      }, { ...EMPTY });
      setCounts(totals);

      setActivity(logs.map((log) => ({
        id: log.log_id,
        title: log.activity_title,
        time: relTime(log.created_at),
        masked: log.total_masked,
      })));
    } catch { /* offline backend - keep whatever localStorage gave us */ }
  })();
  return () => ctrl.abort();
}, []);


  return (
    <div className="main-dashboard">
      <Sidebar />

      <div className="main-dashboard-content">
        <TopNavbar />

        <div className="dashboard-content">
          <PromptWorkspace onScan={handleScanResult} />

          <aside className="right-panel">
            <PrivacyScanSummary counts={counts} />
            <DetectedCategories counts={counts} />
            <RecentActivity items={activity} />
          </aside>
        </div>
      </div>
    </div>
  );
}

export default MainDashboard;
