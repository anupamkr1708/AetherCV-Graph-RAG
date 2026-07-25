"use client";

import { Moon, Sun } from "lucide-react";
import { useAuth } from "@/lib/auth-context";
import { useUi } from "@/lib/ui-store";
import { Button } from "@/components/ui/Button";

const SHORTCUTS: [string, string][] = [
  ["Cmd/Ctrl + K", "Command palette"],
  ["Cmd/Ctrl + N", "New thread"],
  ["Enter / Shift+Enter", "Submit / newline"],
  ["Esc", "Stop generation, or close the topmost overlay"],
  ["Cmd/Ctrl + C (answer focused)", "Copy full answer"],
  ["[ / ]", "Collapse/expand left / right panel"],
  ["Cmd/Ctrl + .", "Toggle Focus Mode"],
  ["Cmd/Ctrl + R", "Toggle Reading Mode"],
];

export default function SettingsPage() {
  const { email, logout } = useAuth();
  const { theme, toggleTheme } = useUi();

  return (
    <div className="animate-fade-in-up mx-auto max-w-2xl space-y-10 px-6 py-10 sm:px-10">
      <div>
        <h1 className="font-serif text-display-md text-text-primary">Settings</h1>
      </div>

      <section>
        <h2 className="font-serif text-body-lg text-text-primary">Appearance</h2>
        <div className="mt-3 flex items-center justify-between rounded-md border border-border-hairline bg-surface-card p-4 shadow-elevation-1 edge-highlight">
          <div>
            <p className="font-sans text-body-sm text-text-primary">Theme</p>
            <p className="mt-0.5 text-body-sm text-text-tertiary">
              Dark is the primary canvas; light is also supported.
            </p>
          </div>
          <Button variant="secondary" size="sm" onClick={toggleTheme}>
            {theme === "dark" ? <Moon size={14} /> : <Sun size={14} />}
            {theme === "dark" ? "Dark" : "Light"}
          </Button>
        </div>
        <p className="mt-2.5 text-body-sm leading-relaxed text-text-tertiary">
          Motion throughout AetherCV automatically respects your system&rsquo;s reduced-motion
          preference.
        </p>
      </section>

      <section>
        <h2 className="font-serif text-body-lg text-text-primary">Keyboard shortcuts</h2>
        <div className="mt-3 divide-y divide-border-hairline rounded-md border border-border-hairline bg-surface-card shadow-elevation-1 edge-highlight">
          {SHORTCUTS.map(([keys, label]) => (
            <div key={keys} className="flex items-center justify-between gap-4 px-4 py-3">
              <span className="text-body-sm text-text-secondary">{label}</span>
              <kbd className="shrink-0 rounded border border-border-hairline bg-surface-raised px-2 py-1 font-mono text-mono-sm text-text-tertiary">
                {keys}
              </kbd>
            </div>
          ))}
        </div>
      </section>

      <section>
        <h2 className="font-serif text-body-lg text-text-primary">Account</h2>
        <div className="mt-3 flex items-center justify-between rounded-md border border-border-hairline bg-surface-card p-4 shadow-elevation-1 edge-highlight">
          <p className="font-mono text-mono-sm text-text-secondary">{email}</p>
          <Button variant="danger-ghost" size="sm" onClick={logout}>
            Log out
          </Button>
        </div>
      </section>

      <section className="border-t border-border-hairline pt-6">
        <p className="text-body-sm leading-relaxed text-text-tertiary">
          AetherCV — an autonomous, evidence-grounded research workspace. Built by Anupam Kumar.
        </p>
      </section>
    </div>
  );
}
