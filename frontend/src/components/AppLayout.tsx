import { useEffect, useState } from "react";
import Sidebar from "./Sidebar";
import SidebarToggle from "./SidebarToggle";

interface AppLayoutProps {
  children: React.ReactNode;
}

export default function AppLayout({ children }: AppLayoutProps) {
  const [collapsed, setCollapsed] = useState(true);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [isMobile, setIsMobile] = useState(false);
  const [theme, setTheme] = useState(localStorage.getItem("theme") || "light");

  const openSidebar = () => {
    setCollapsed(false);
    setSidebarOpen(true);
  };

  const closeSidebar = () => {
    setSidebarOpen(false);
    setCollapsed(true);
  };

  useEffect(() => {
    const media = window.matchMedia("(max-width: 1024px)");
    const apply = () => {
      const mobile = media.matches;
      setIsMobile(mobile);
      setSidebarOpen(false);
      setCollapsed(true);
    };

    apply();
    media.addEventListener("change", apply);
    return () => media.removeEventListener("change", apply);
  }, []);

  useEffect(() => {
    const root = document.documentElement;
    if (theme === "dark") {
      root.setAttribute("data-theme", "dark");
    } else {
      root.removeAttribute("data-theme");
    }
    localStorage.setItem("theme", theme);
  }, [theme]);

  const handleToggleClick = () => {
    if (isMobile) {
      setSidebarOpen((prev) => !prev);
      if (!sidebarOpen) {
        setCollapsed(false);
      }
    } else {
      openSidebar();
    }
  };

  return (
    <div className="page-shell">
      <div className="flex min-h-screen gap-4 p-4">
        {isMobile && sidebarOpen && (
          <button
            type="button"
            aria-label="Close sidebar"
            className="fixed inset-0 z-30 bg-black/40"
            onClick={closeSidebar}
          />
        )}
        <Sidebar
          collapsed={collapsed}
          isMobile={isMobile}
          isOpen={sidebarOpen}
          onClose={closeSidebar}
        />
        <div className="flex flex-1 flex-col gap-4">
          <div className="fixed left-4 top-4 z-50">
            <SidebarToggle
              onClick={handleToggleClick}
              onHover={() => {
                if (!isMobile) {
                  openSidebar();
                }
              }}
            />
          </div>
          <header className="card flex items-center justify-between px-6 py-4">
            <div>
              <p className="text-xs uppercase text-slate-400">TechCore Technologies</p>
              <p className="font-display text-lg">Marketplace</p>
            </div>
            <button
              onClick={() => setTheme((prev) => (prev === "dark" ? "light" : "dark"))}
              className="rounded-full border border-slate-200 px-4 py-2 text-sm"
            >
              {theme === "dark" ? "Light Mode" : "Ultra Dark"}
            </button>
          </header>
          <main className="flex-1">{children}</main>
        </div>
      </div>
    </div>
  );
}
