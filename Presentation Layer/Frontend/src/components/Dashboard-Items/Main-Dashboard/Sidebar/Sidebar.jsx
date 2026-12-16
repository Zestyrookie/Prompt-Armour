import "./Sidebar.css";
import logo from "../../../../assets/logo.png";
import userImg from "../../../../assets/user.png";
import { useState, useEffect } from "react";
import {
  LayoutDashboard,
  SquarePen,
  History,
  SlidersHorizontal,
  Settings,
  BarChart3,
  KeyRound,
  FileText,
  LogOut,
  ChevronDown,
} from "lucide-react";

const MENU_ITEMS = [
  { key: "dashboard", icon: LayoutDashboard, label: "Dashboard" },
  { key: "new-prompt", icon: SquarePen, label: "New Prompt" },
  { key: "history", icon: History, label: "History" },
  { key: "presets", icon: SlidersHorizontal, label: "Presets" },
  { key: "rules", icon: Settings, label: "Rules & Settings" },
  { key: "usage", icon: BarChart3, label: "Usage Analytics" },
  { key: "api-keys", icon: KeyRound, label: "API Keys" },
  { key: "docs", icon: FileText, label: "Documentation" },
];

const STORAGE_KEY = "pa-sidebar-collapsed";

function Sidebar() {
  const [collapsed, setCollapsed] = useState(() => {
    const savedState = localStorage.getItem(STORAGE_KEY);
    return savedState ? JSON.parse(savedState) : false;
  });

  const [activeKey, setActiveKey] = useState("dashboard");

  useEffect(() => {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(collapsed));
  }, [collapsed]);

  const expandOnly = () => {
    if (collapsed) setCollapsed(false);
  };

  const handleAsideClick = (e) => {
    if (e.target === e.currentTarget) setCollapsed((prev) => !prev);
  };

  const handleKeyDown = (e, action) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      action();
    }
  };

  return (
    <aside
      className={`sidebar-main ${collapsed ? "collapsed" : ""}`}
      onClick={handleAsideClick}
    >
      <div
        className="sidebar-logo-adm"
        onClick={() => setCollapsed(!collapsed)}
        role="button"
        tabIndex={0}
        onKeyDown={(e) => handleKeyDown(e, () => setCollapsed(!collapsed))}
      >
        <img src={logo} alt="Prompt Armor" className="sidebar-logo-img-adm" />
        {!collapsed && (
          <div className="sidebar-logo-text-adm">
            <h2>
              Prompt <span className="logo-accent-adm">Armor</span>
            </h2>
            <p>AI Privacy Shield</p>
          </div>
        )}
      </div>

      <div className="sidebar-divider-adm" />

      <nav className="sidebar-menu-adm">
        {MENU_ITEMS.map(({ key, icon: Icon, label }) => {
          const select = () => {
            setActiveKey(key);
            expandOnly();
          };

          return (
            <div
              key={key}
              className={`menu-item-adm ${
                activeKey === key ? "active-adm" : ""
              }`}
              role="button"
              tabIndex={0}
              onClick={select}
              onKeyDown={(e) => handleKeyDown(e, select)}
            >
              <span className="menu-icon-adm">
                <Icon size={20} />
              </span>
              {!collapsed && <span className="menu-label-adm">{label}</span>}
            </div>
          );
        })}
      </nav>

      <div className="sidebar-footer-adm">
        <div
          className="logout-btn-adm"
          role="button"
          tabIndex={0}
          onClick={expandOnly}
          onKeyDown={(e) => handleKeyDown(e, expandOnly)}
        >
          <span className="menu-icon-adm">
            <LogOut size={20} />
          </span>
          {!collapsed && <span>Logout</span>}
        </div>

        <div
          className="admin-profile-card-adm"
          role="button"
          tabIndex={0}
          onClick={expandOnly}
          onKeyDown={(e) => handleKeyDown(e, expandOnly)}
        >
          <div className="profile-image-wrapper-adm">
            <img src={userImg} alt="user" className="profile-image-adm" />
            <span className="online-dot-adm" />
          </div>

          {!collapsed && (
            <div className="profile-info-adm">
              <h4>User</h4>
              <p>Premium</p>
            </div>
          )}

          {!collapsed && (
            <span className="profile-arrow-wrap-adm">
              <ChevronDown className="profile-arrow-adm" size={16} />
            </span>
          )}
        </div>
      </div>
    </aside>
  );
}

export default Sidebar;