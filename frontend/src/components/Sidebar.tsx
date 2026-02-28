import { NavLink } from "react-router-dom";

const links = [
  { to: "/", label: "Home" },
  { to: "/market", label: "Marketplace" },
  { to: "/history", label: "History" },
  { to: "/about", label: "About" },
  { to: "/contact", label: "Contact" }
];

interface SidebarProps {
  collapsed: boolean;
  isMobile: boolean;
  isOpen: boolean;
  onClose: () => void;
}

export default function Sidebar({ collapsed, isMobile, isOpen, onClose }: SidebarProps) {
  const sizeClass = "w-64";
  const visibilityClass = isOpen ? "translate-x-0" : "-translate-x-[120%]";
  const positionClass = isMobile ? "fixed left-4 top-4 bottom-4 z-40" : "fixed left-4 top-4 bottom-4 z-30";

  return (
    <aside
      className={`card h-full ${sizeClass} ${positionClass} ${visibilityClass} transition-all duration-300`}
      onMouseLeave={() => {
        if (!isMobile) {
          onClose();
        }
      }}
      aria-hidden={!isOpen}
    >
      <div className="flex items-center justify-between px-4 py-5">
        <div className="font-display text-lg">{collapsed && !isMobile ? "TC" : "TechCore"}</div>
        <button
          onClick={onClose}
          className="rounded-full border border-slate-200 px-2 py-1 text-xs text-slate-500 hover:text-slate-800"
          aria-label="Close sidebar"
        >
          ?
        </button>
      </div>
      <nav className="flex flex-col gap-2 px-3">
        {links.map((link) => (
          <NavLink
            key={link.to}
            to={link.to}
            className={({ isActive }) =>
              `rounded-xl px-3 py-2 text-sm font-medium transition ${
                isActive
                  ? "bg-slate-900 text-white"
                  : "text-slate-600 hover:bg-slate-100"
              }`
            }
          >
            {collapsed && !isMobile ? link.label[0] : link.label}
          </NavLink>
        ))}
        <NavLink
          to="/cart"
          className={({ isActive }) =>
            `rounded-xl px-3 py-2 text-sm font-medium transition ${
              isActive ? "bg-slate-900 text-white" : "text-slate-600 hover:bg-slate-100"
            }`
          }
        >
          {collapsed && !isMobile ? "C" : "Cart"}
        </NavLink>
        <NavLink
          to="/logout"
          className="rounded-xl px-3 py-2 text-sm font-medium text-rose-500 hover:bg-rose-50"
        >
          {collapsed && !isMobile ? "L" : "Logout"}
        </NavLink>
      </nav>
    </aside>
  );
}
