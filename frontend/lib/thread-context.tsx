"use client";

import {
  createContext,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { useParams, useRouter } from "next/navigation";
import { useAuth } from "./auth-context";
import { api, ApiError } from "./api";
import { useResearchThread } from "./useResearchThread";
import type { MessageOut, ThreadTurn } from "./types";

interface ThreadContextValue {
  turns: ThreadTurn[];
  submit: (query: string) => void;
  stop: () => void;
  retry: (turnId: string) => void;
  isStreaming: boolean;
  conversationId: string | null;
  threadTitle: string;
  isLoadingHistory: boolean;
}

const ThreadContext = createContext<ThreadContextValue | null>(null);

/**
 * Message history from GET /chat/conversation only carries role + content —
 * it does not include citations, confidence, or insights (those only ever
 * arrive live from /chat/ or /chat/stream). Reconstructed historical turns
 * are honestly "settled" with empty evidence arrays rather than inventing
 * data the API never returned for them.
 */
function messagesToTurns(messages: MessageOut[]): ThreadTurn[] {
  const turns: ThreadTurn[] = [];
  let i = 0;
  while (i < messages.length) {
    const userMsg = messages[i];
    if (userMsg.role !== "user") {
      i += 1;
      continue;
    }
    const next = messages[i + 1];
    const assistantMsg = next && next.role !== "user" ? next : undefined;
    turns.push({
      id: userMsg.id,
      query: userMsg.content,
      createdAt: userMsg.created_at,
      status: "settled",
      answer: assistantMsg?.content ?? "",
      insights: [],
      recommendedPapers: [],
      citations: [],
      followUps: [],
    });
    i += assistantMsg ? 2 : 1;
  }
  return turns;
}

export function ThreadProvider({ children }: { children: React.ReactNode }) {
  const params = useParams<{ threadId?: string | string[] }>();
  const threadIdParam = Array.isArray(params?.threadId)
    ? params.threadId[0]
    : params?.threadId;
  const { token, handleUnauthorized } = useAuth();
  const router = useRouter();
  const hook = useResearchThread(token);
  const [isLoadingHistory, setIsLoadingHistory] = useState(false);
  const navigatedForRef = useRef<string | null>(null);
  // Set right before a same-provider-instance navigation we already have
  // rich in-memory state for, so the history-hydration effect below doesn't
  // immediately overwrite that state with the "dumb" role/content-only
  // reconstruction from GET /chat/conversation.
  const skipNextHistoryLoadRef = useRef(false);
  // Guards the conversation_id reconciliation fetch below from firing more
  // than once per thread, and from retrying in a tight loop on failure.
  const reconcilingRef = useRef(false);

  useEffect(() => {
    if (!token) return;

    if (!threadIdParam) {
      hook.setTurns([]);
      hook.setConversationId(null);
      navigatedForRef.current = null;
      reconcilingRef.current = false;
      return;
    }

    if (skipNextHistoryLoadRef.current) {
      skipNextHistoryLoadRef.current = false;
      hook.setConversationId(threadIdParam);
      return;
    }

    let cancelled = false;
    setIsLoadingHistory(true);
    hook.setConversationId(threadIdParam);
    api.chat
      .getConversation(token, threadIdParam)
      .then((messages) => {
        if (cancelled) return;
        hook.setTurns(messagesToTurns(messages));
      })
      .catch((err) => {
        if (err instanceof ApiError && err.status === 401) handleUnauthorized();
      })
      .finally(() => {
        if (!cancelled) setIsLoadingHistory(false);
      });

    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [threadIdParam, token]);

  function navigateToNewThread(id: string) {
    navigatedForRef.current = id;
    skipNextHistoryLoadRef.current = true;
    hook.setConversationId(id);
    router.replace(`/research/${id}`);
  }

  // If a future backend revision starts emitting `conversation_id` on the
  // stream itself, this still works unchanged — it just won't need the
  // fallback below.
  useEffect(() => {
    if (
      !threadIdParam &&
      hook.conversationId &&
      navigatedForRef.current !== hook.conversationId
    ) {
      navigateToNewThread(hook.conversationId);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [threadIdParam, hook.conversationId]);

  // chat/stream.py never sends a conversation_id on any SSE event — it
  // creates the conversation and saves messages server-side but doesn't
  // report the id back over the stream. Without this, a brand-new thread's
  // second message would have no id to attach to and would silently start
  // a second, separate conversation server-side, and refreshing the page
  // would lose the thread entirely. As a best-effort recovery, once the
  // first turn of a brand-new thread finishes, look up the conversation
  // GET /chat/conversations just created (matched by title, which the
  // backend sets to the query text truncated to 60 chars) and adopt its id.
  useEffect(() => {
    if (!token || threadIdParam || hook.conversationId) return;
    const firstTurn = hook.turns[0];
    if (!firstTurn || firstTurn.status === "streaming") return;
    if (reconcilingRef.current) return;
    reconcilingRef.current = true;

    const expectedTitle = firstTurn.query.slice(0, 60);
    api.chat
      .listConversations(token)
      .then((conversations) => {
        if (conversations.length === 0) return;
        const sorted = [...conversations].sort((a, b) =>
          a.created_at < b.created_at ? 1 : -1
        );
        const match = sorted.find((c) => c.title === expectedTitle) ?? sorted[0];
        navigateToNewThread(match.id);
      })
      .catch((err) => {
        if (err instanceof ApiError && err.status === 401) handleUnauthorized();
        reconcilingRef.current = false;
      });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [token, threadIdParam, hook.conversationId, hook.turns, handleUnauthorized]);

  const threadTitle = useMemo(() => {
    if (hook.turns.length === 0) return "New research";
    const first = hook.turns[0].query;
    return first.length > 64 ? `${first.slice(0, 64)}…` : first;
  }, [hook.turns]);

  const value = useMemo<ThreadContextValue>(
    () => ({
      turns: hook.turns,
      submit: hook.submit,
      stop: hook.stop,
      retry: hook.retry,
      isStreaming: hook.isStreaming,
      conversationId: hook.conversationId,
      threadTitle,
      isLoadingHistory,
    }),
    [hook.turns, hook.submit, hook.stop, hook.retry, hook.isStreaming, hook.conversationId, threadTitle, isLoadingHistory]
  );

  return <ThreadContext.Provider value={value}>{children}</ThreadContext.Provider>;
}

export function useThread() {
  const ctx = useContext(ThreadContext);
  if (!ctx) throw new Error("useThread must be used within a ThreadProvider");
  return ctx;
}
