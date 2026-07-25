"use client";

import { useEffect, useState } from "react";
import { useRouter, usePathname } from "next/navigation";
import { PanelLeftClose, Plus, Trash2 } from "lucide-react";
import { api, ApiError } from "@/lib/api";
import { useAuth } from "@/lib/auth-context";
import { useUi } from "@/lib/ui-store";
import { useToast } from "@/components/ui/Toast";
import type { ConversationOut } from "@/lib/types";
import { relativeTime, cn } from "@/lib/utils";

export function ThreadRail() {
  const { token, handleUnauthorized } = useAuth();
  const { panels, togglePanel } = useUi();
  const router = useRouter();
  const pathname = usePathname();
  const toast = useToast();
  const [conversations, setConversations] = useState<ConversationOut[] | null>(null);
  const [deletingId, setDeletingId] = useState<string | null>(null);

  useEffect(() => {
    if (!token) return;
    let cancelled = false;
    api.chat
      .listConversations(token)
      .then((data) => {
        if (!cancelled) setConversations(data);
      })
      .catch((err) => {
        if (err instanceof ApiError && err.status === 401) handleUnauthorized();
      });
    return () => {
      cancelled = true;
    };
  }, [token, pathname, handleUnauthorized]);

  async function handleDelete(id: string) {
    if (!token) return;
    setDeletingId(id);
    try {
      await api.chat.deleteConversation(token, id);
      setConversations((prev) => (prev ? prev.filter((c) => c.id !== id) : prev));
      toast.push({ title: "Thread deleted", tone: "success" });
      if (pathname === `/research/${id}`) router.push("/research");
    } catch (err) {
      if (err instanceof ApiError && err.status === 401) handleUnauthorized();
      else toast.push({ title: "Couldn't delete thread", tone: "error" });
    } finally {
      setDeletingId(null);
    }
  }

  if (!panels.left) {
    return (
      <div className="flex w-12 flex-col items-center border-r border-border-hairline bg-surface-raised py-4">
        <button
          onClick={() => togglePanel("left")}
          aria-label="Expand threads panel"
          className="rounded-sm p-2 text-text-tertiary transition-colors duration-standard ease-standard hover:bg-white/[0.05] hover:text-text-primary"
        >
          <PanelLeftClose size={16} className="rotate-180" />
        </button>
      </div>
    );
  }

  return (
    <aside className="flex w-[260px] shrink-0 flex-col border-r border-border-hairline bg-surface-raised transition-all duration-panel ease-standard">
      <div className="flex items-center justify-between gap-2 px-3 pb-3 pt-4">
        <button
          onClick={() => router.push("/research")}
          className="flex flex-1 items-center gap-2 rounded-md border border-border-hairline bg-surface-card px-3 py-2 font-sans text-body-sm text-text-primary shadow-elevation-1 transition-all duration-standard ease-standard hover:border-white/[0.14] hover:bg-surface-card-hover"
        >
          <Plus size={15} className="text-text-tertiary" />
          New research
        </button>
        <button
          onClick={() => togglePanel("left")}
          aria-label="Collapse threads panel"
          className="shrink-0 rounded-sm p-2 text-text-tertiary transition-colors duration-standard ease-standard hover:bg-white/[0.05] hover:text-text-primary"
        >
          <PanelLeftClose size={16} />
        </button>
      </div>

      <div className="px-3 pb-2 pt-1 text-eyebrow">Recent</div>

      <nav className="flex-1 overflow-y-auto px-2 pb-4" aria-label="Research threads">
        {conversations === null ? (
          <div className="space-y-2 px-1 pt-1">
            {[0, 1, 2].map((i) => (
              <div key={i} className="shimmer-bg animate-shimmer h-12 rounded-sm" style={{ opacity: 1 - i * 0.18 }} />
            ))}
          </div>
        ) : conversations.length === 0 ? (
          <p className="px-2 pt-6 text-body-sm leading-relaxed text-text-tertiary">
            No research yet. Ask a question to start your first thread.
          </p>
        ) : (
          <ul className="space-y-0.5">
            {conversations.map((c) => {
              const active = pathname === `/research/${c.id}`;
              return (
                <li key={c.id} className="group relative">
                  {active ? (
                    <span
                      aria-hidden="true"
                      className="absolute left-0 top-1/2 h-5 w-[2px] -translate-y-1/2 rounded-full bg-accent-violet"
                    />
                  ) : null}
                  <button
                    onClick={() => router.push(`/research/${c.id}`)}
                    className={cn(
                      "block w-full truncate rounded-sm py-2.5 pl-3.5 pr-8 text-left font-sans text-body-sm transition-colors duration-standard ease-standard",
                      active
                        ? "bg-white/[0.06] text-text-primary"
                        : "text-text-secondary hover:bg-white/[0.04] hover:text-text-primary"
                    )}
                  >
                    <span className="block truncate">{c.title || "Untitled thread"}</span>
                    <span className="block text-body-sm text-text-tertiary">
                      {relativeTime(c.created_at)}
                    </span>
                  </button>
                  <button
                    onClick={() => handleDelete(c.id)}
                    disabled={deletingId === c.id}
                    aria-label="Delete thread"
                    className="absolute right-1.5 top-1/2 -translate-y-1/2 rounded-sm p-1.5 text-text-tertiary opacity-0 transition-all duration-standard ease-standard hover:bg-state-danger/10 hover:text-state-danger group-hover:opacity-100 disabled:opacity-30"
                  >
                    <Trash2 size={14} />
                  </button>
                </li>
              );
            })}
          </ul>
        )}
      </nav>
    </aside>
  );
}
