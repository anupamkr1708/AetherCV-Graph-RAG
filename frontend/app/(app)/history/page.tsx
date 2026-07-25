"use client";

import { useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import { Search, Trash2 } from "lucide-react";
import { api, ApiError } from "@/lib/api";
import { useAuth } from "@/lib/auth-context";
import { useToast } from "@/components/ui/Toast";
import { CardSkeleton } from "@/components/ui/Skeleton";
import type { ConversationOut } from "@/lib/types";
import { relativeTime } from "@/lib/utils";

export default function HistoryPage() {
  const { token, handleUnauthorized } = useAuth();
  const router = useRouter();
  const toast = useToast();
  const [conversations, setConversations] = useState<ConversationOut[] | null>(null);
  const [filter, setFilter] = useState("");

  useEffect(() => {
    if (!token) return;
    api.chat
      .listConversations(token)
      .then(setConversations)
      .catch((err) => {
        if (err instanceof ApiError && err.status === 401) handleUnauthorized();
      });
  }, [token, handleUnauthorized]);

  async function handleDelete(id: string) {
    if (!token) return;
    try {
      await api.chat.deleteConversation(token, id);
      setConversations((prev) => (prev ? prev.filter((c) => c.id !== id) : prev));
      toast.push({ title: "Thread deleted", tone: "success" });
    } catch (err) {
      if (err instanceof ApiError && err.status === 401) handleUnauthorized();
      else toast.push({ title: "Couldn't delete thread", tone: "error" });
    }
  }

  const filtered = (conversations || []).filter((c) =>
    (c.title || "untitled thread").toLowerCase().includes(filter.trim().toLowerCase())
  );

  return (
    <div className="animate-fade-in-up mx-auto max-w-3xl px-6 py-10 sm:px-10">
      <h1 className="font-serif text-display-md text-text-primary">History</h1>
      <p className="mt-1.5 text-body-sm text-text-secondary">
        Every research thread on your account, most recent first.
      </p>

      <div className="mt-7 flex items-center gap-2.5 rounded-md border border-border-hairline bg-surface-card px-3.5 py-2.5 shadow-elevation-1 transition-all duration-standard ease-standard focus-within:border-accent-violet/35 focus-within:shadow-glow-violet-sm">
        <Search size={15} className="shrink-0 text-text-tertiary" />
        <input
          value={filter}
          onChange={(e) => setFilter(e.target.value)}
          placeholder="Filter by thread title…"
          className="w-full bg-transparent font-sans text-body-sm text-text-primary placeholder:text-text-tertiary focus:outline-none"
        />
      </div>

      <div className="mt-6 space-y-2">
        {conversations === null ? (
          <>
            <CardSkeleton />
            <CardSkeleton />
            <CardSkeleton />
          </>
        ) : filtered.length === 0 ? (
          <p className="py-14 text-center text-body-sm leading-relaxed text-text-tertiary">
            {conversations.length === 0
              ? "No research yet — start your first thread."
              : "No threads match that filter."}
          </p>
        ) : (
          filtered.map((c) => (
            <div
              key={c.id}
              className="group flex items-center justify-between gap-3 rounded-md border border-border-hairline bg-surface-card px-4 py-3.5 shadow-elevation-1 edge-highlight transition-all duration-standard ease-standard hover:border-white/[0.12] hover:bg-surface-card-hover"
            >
              <button
                onClick={() => router.push(`/research/${c.id}`)}
                className="min-w-0 flex-1 text-left"
              >
                <p className="truncate font-serif text-body-lg text-text-primary">
                  {c.title || "Untitled thread"}
                </p>
                <p className="text-body-sm text-text-tertiary">{relativeTime(c.created_at)}</p>
              </button>
              <button
                onClick={() => handleDelete(c.id)}
                aria-label="Delete thread"
                className="rounded-sm p-2 text-text-tertiary opacity-0 transition-all duration-standard ease-standard hover:bg-state-danger/10 hover:text-state-danger group-hover:opacity-100"
              >
                <Trash2 size={15} />
              </button>
            </div>
          ))
        )}
      </div>
    </div>
  );
}
