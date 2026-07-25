"use client";

import { useState } from "react";
import { useRouter } from "next/navigation";
import { BookOpen, Focus, LogOut, Search, User } from "lucide-react";
import { useAuth } from "@/lib/auth-context";
import { useUi } from "@/lib/ui-store";
import { cn } from "@/lib/utils";

export function TopBar({ threadTitle }: { threadTitle?: string }) {
  const { readingMode, setReadingMode, focusMode, setFocusMode, setCommandPaletteOpen } = useUi();
  const { email, logout } = useAuth();
  const router = useRouter();
  const [menuOpen, setMenuOpen] = useState(false);

  if (focusMode) return null;

  return (
    <div className="flex h-14 shrink-0 items-center gap-3 border-b border-border-hairline bg-surface-raised px-4">
      <span className="truncate font-sans text-body-sm text-text-secondary">
        {threadTitle || "New research"}
      </span>

      <button
        onClick={() => setCommandPaletteOpen(true)}
        className="ml-4 flex items-center gap-2 rounded-sm border border-border-hairline bg-surface-card px-2.5 py-1.5 font-sans text-body-sm text-text-tertiary transition-all duration-standard ease-standard hover:border-white/[0.14] hover:text-text-primary"
      >
        <Search size={13} />
        <span className="hidden sm:inline">Search threads &amp; commands</span>
        <kbd className="ml-1 rounded border border-border-hairline px-1.5 py-0.5 font-mono text-mono-sm text-text-tertiary">
          ⌘K
        </kbd>
      </button>

      <div className="ml-auto flex items-center gap-1">
        <button
          onClick={() => setReadingMode(!readingMode)}
          aria-pressed={readingMode}
          title="Toggle Reading Mode (⌘R)"
          className={cn(
            "rounded-sm p-2 transition-colors duration-standard ease-standard",
            readingMode
              ? "bg-accent-violet/10 text-accent-violet"
              : "text-text-tertiary hover:bg-white/[0.05] hover:text-text-primary"
          )}
        >
          <BookOpen size={16} strokeWidth={1.75} />
        </button>
        <button
          onClick={() => setFocusMode(!focusMode)}
          title="Toggle Focus Mode (⌘.)"
          className="rounded-sm p-2 text-text-tertiary transition-colors duration-standard ease-standard hover:bg-white/[0.05] hover:text-text-primary"
        >
          <Focus size={16} strokeWidth={1.75} />
        </button>

        <div className="relative ml-1">
          <button
            onClick={() => setMenuOpen((v) => !v)}
            className={cn(
              "flex h-8 w-8 items-center justify-center rounded-full border border-border-hairline bg-surface-card text-text-secondary transition-all duration-standard ease-standard hover:border-accent-violet/30 hover:text-text-primary",
              menuOpen && "border-accent-violet/40 text-text-primary"
            )}
            aria-label="Account menu"
          >
            <User size={15} strokeWidth={1.75} />
          </button>
          {menuOpen ? (
            <div
              onMouseLeave={() => setMenuOpen(false)}
              className="animate-scale-fade-in edge-highlight absolute right-0 top-10 z-40 w-56 origin-top-right rounded-md border border-border-hairline bg-surface-card p-1.5 shadow-elevation-2"
            >
              <p className="truncate px-2.5 py-2 font-mono text-mono-sm text-text-tertiary">
                {email}
              </p>
              <div className="my-1 border-t border-border-hairline" />
              <button
                onClick={() => {
                  setMenuOpen(false);
                  router.push("/settings");
                }}
                className="block w-full rounded-sm px-2.5 py-2 text-left font-sans text-body-sm text-text-secondary transition-colors duration-standard ease-standard hover:bg-white/[0.05] hover:text-text-primary"
              >
                Settings
              </button>
              <button
                onClick={logout}
                className="flex w-full items-center gap-2 rounded-sm px-2.5 py-2 text-left font-sans text-body-sm text-state-danger transition-colors duration-standard ease-standard hover:bg-state-danger/10"
              >
                <LogOut size={14} /> Log out
              </button>
            </div>
          ) : null}
        </div>
      </div>
    </div>
  );
}
