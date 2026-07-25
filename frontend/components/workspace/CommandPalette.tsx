"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { useRouter } from "next/navigation";
import {
  BookMarked,
  Compass,
  Gauge,
  History as HistoryIcon,
  LogOut,
  Moon,
  Plus,
  Sun,
} from "lucide-react";
import { useUi } from "@/lib/ui-store";
import { useAuth } from "@/lib/auth-context";
import { api, ApiError } from "@/lib/api";
import type { ConversationOut } from "@/lib/types";
import { cn } from "@/lib/utils";

interface Command {
  id: string;
  label: string;
  icon: typeof Plus;
  action: () => void;
  group: "commands" | "threads";
}

export function CommandPalette() {
  const { commandPaletteOpen, setCommandPaletteOpen, theme, toggleTheme, setReadingMode, setFocusMode } =
    useUi();
  const { token, logout, handleUnauthorized } = useAuth();
  const router = useRouter();
  const [query, setQuery] = useState("");
  const [conversations, setConversations] = useState<ConversationOut[]>([]);
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (!commandPaletteOpen || !token) return;
    api.chat
      .listConversations(token)
      .then(setConversations)
      .catch((err) => {
        if (err instanceof ApiError && err.status === 401) handleUnauthorized();
      });
  }, [commandPaletteOpen, token, handleUnauthorized]);

  useEffect(() => {
    if (commandPaletteOpen) {
      setQuery("");
      requestAnimationFrame(() => inputRef.current?.focus());
    }
  }, [commandPaletteOpen]);

  useEffect(() => {
    function onKeyDown(e: KeyboardEvent) {
      if (e.key === "Escape" && commandPaletteOpen) setCommandPaletteOpen(false);
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [commandPaletteOpen, setCommandPaletteOpen]);

  const commands: Command[] = useMemo(
    () => [
      {
        id: "new-thread",
        label: "New research",
        icon: Plus,
        group: "commands",
        action: () => router.push("/research"),
      },
      {
        id: "toggle-theme",
        label: theme === "dark" ? "Switch to light theme" : "Switch to dark theme",
        icon: theme === "dark" ? Sun : Moon,
        group: "commands",
        action: toggleTheme,
      },
      {
        id: "reading-mode",
        label: "Toggle Reading Mode",
        icon: Compass,
        group: "commands",
        action: () => setReadingMode(true),
      },
      {
        id: "focus-mode",
        label: "Toggle Focus Mode",
        icon: Compass,
        group: "commands",
        action: () => setFocusMode(true),
      },
      {
        id: "collections",
        label: "Go to Collections",
        icon: BookMarked,
        group: "commands",
        action: () => router.push("/collections"),
      },
      {
        id: "usage",
        label: "Go to Usage",
        icon: Gauge,
        group: "commands",
        action: () => router.push("/usage"),
      },
      {
        id: "history",
        label: "Go to History",
        icon: HistoryIcon,
        group: "commands",
        action: () => router.push("/history"),
      },
      {
        id: "logout",
        label: "Log out",
        icon: LogOut,
        group: "commands",
        action: logout,
      },
    ],
    [theme, toggleTheme, setReadingMode, setFocusMode, router, logout]
  );

  if (!commandPaletteOpen) return null;

  const q = query.trim().toLowerCase();
  const filteredCommands = commands.filter((c) => c.label.toLowerCase().includes(q));
  const filteredThreads = conversations.filter((c) =>
    (c.title || "untitled thread").toLowerCase().includes(q)
  );

  function run(action: () => void) {
    action();
    setCommandPaletteOpen(false);
  }

  return (
    <div
      className="animate-overlay-in fixed inset-0 z-[95] flex items-start justify-center bg-black/55 px-6 pt-[13vh] backdrop-blur-[2px]"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) setCommandPaletteOpen(false);
      }}
    >
      <div className="animate-scale-fade-in edge-highlight w-full max-w-lg overflow-hidden rounded-lg border border-border-hairline bg-surface-overlay shadow-elevation-2 backdrop-blur-2xl">
        <input
          ref={inputRef}
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Search your threads and commands…"
          className="w-full border-b border-border-hairline bg-transparent px-4 py-4 font-sans text-body-md text-text-primary placeholder:text-text-tertiary focus:outline-none"
        />
        <div className="max-h-80 overflow-y-auto p-2">
          {filteredThreads.length > 0 ? (
            <div className="mb-1.5">
              <p className="px-2.5 pb-1.5 pt-2 text-eyebrow">Threads</p>
              {filteredThreads.slice(0, 6).map((c) => (
                <button
                  key={c.id}
                  onClick={() => run(() => router.push(`/research/${c.id}`))}
                  className="flex w-full items-center gap-2.5 rounded-sm px-2.5 py-2.5 text-left font-sans text-body-sm text-text-secondary transition-colors duration-micro hover:bg-white/[0.05] hover:text-text-primary"
                >
                  <HistoryIcon size={14} className="shrink-0 text-text-tertiary" />
                  <span className="truncate">{c.title || "Untitled thread"}</span>
                </button>
              ))}
            </div>
          ) : null}

          <p className="px-2.5 pb-1.5 pt-2 text-eyebrow">Commands</p>
          {filteredCommands.length === 0 ? (
            <p className="px-2.5 py-4 text-body-sm text-text-tertiary">No matches.</p>
          ) : (
            filteredCommands.map((c) => (
              <button
                key={c.id}
                onClick={() => run(c.action)}
                className={cn(
                  "flex w-full items-center gap-2.5 rounded-sm px-2.5 py-2.5 text-left font-sans text-body-sm text-text-secondary transition-colors duration-micro hover:bg-white/[0.05] hover:text-text-primary"
                )}
              >
                <c.icon size={14} className="shrink-0 text-text-tertiary" />
                {c.label}
              </button>
            ))
          )}
        </div>
        <div className="flex items-center gap-3 border-t border-border-hairline px-4 py-2.5">
          <span className="flex items-center gap-1 font-mono text-mono-sm text-text-tertiary">
            <kbd className="rounded border border-border-hairline px-1.5 py-0.5">esc</kbd> to close
          </span>
        </div>
      </div>
    </div>
  );
}
