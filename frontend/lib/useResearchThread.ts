"use client";

import { useCallback, useRef, useState } from "react";
import { api } from "./api";
import type { EvidenceRecord, ThreadTurn } from "./types";

/**
 * chat/stream.py's real SSE contract (confirmed against backend source and
 * production logs) is a `data: {...}\n\n` stream of envelopes shaped like
 * `{ "type": "<name>", ...payload }`. The nine event types it emits:
 *
 *   thinking   { stage }                       — pre-generation status, no state change
 *   heartbeat  { stage, elapsed_s }             — keep-alive while the agent runs, no state change
 *   metadata   { mode, confidence, is_grounded }— sent once, before token streaming starts
 *   token      { text }                         — one word (with trailing space) to append
 *   insights   { data: string[] }
 *   papers     { data: EvidenceRecord[] }       — maps to ThreadTurn.recommendedPapers
 *   followups  { data: string[] }               — maps to ThreadTurn.followUps
 *   citations  { data: EvidenceRecord[] }
 *   done       { latency }                      — final event; stream closes right after
 *   error      { message }                      — auth/quota/pipeline failure; no `done` follows
 *
 * IMPORTANT: the backend never emits a `conversation_id` field on any event
 * (confirmed by reading chat/stream.py — it creates the conversation and
 * saves messages server-side but does not report the id back to the
 * client). Recovering the id for a brand-new thread is handled separately
 * in thread-context.tsx via a GET /chat/conversations reconciliation step,
 * not here.
 *
 * The parser still fails safe: an unrecognized `type` is ignored rather
 * than thrown away silently-and-confusingly, and a line that isn't valid
 * JSON at all is treated as a literal text token rather than dropped, in
 * case a future backend revision streams plain text for some event.
 */

interface SettledFields {
  confidence?: number;
  is_grounded?: boolean;
  mode?: string;
  latency?: number;
  insights?: string[];
  citations?: EvidenceRecord[];
  recommended_papers?: EvidenceRecord[];
  follow_ups?: string[];
  errorMessage?: string;
}

function isStringArray(v: unknown): v is string[] {
  return Array.isArray(v) && v.every((item) => typeof item === "string");
}

function isRecordArray(v: unknown): v is EvidenceRecord[] {
  return Array.isArray(v) && v.every((item) => item && typeof item === "object");
}

function parseChunk(chunk: string, onToken: (text: string) => void, settled: SettledFields) {
  let parsed: unknown = null;
  try {
    parsed = JSON.parse(chunk);
  } catch {
    parsed = null;
  }

  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    // Not a JSON envelope — the safest interpretation is a literal text token.
    if (chunk.length) onToken(chunk);
    return;
  }

  const obj = parsed as Record<string, unknown>;
  const type = typeof obj.type === "string" ? obj.type : null;

  switch (type) {
    case "token": {
      if (typeof obj.text === "string" && obj.text.length > 0) onToken(obj.text);
      break;
    }
    case "metadata": {
      if (typeof obj.mode === "string") settled.mode = obj.mode;
      if (typeof obj.confidence === "number") settled.confidence = obj.confidence;
      if (typeof obj.is_grounded === "boolean") settled.is_grounded = obj.is_grounded;
      break;
    }
    case "insights": {
      if (isStringArray(obj.data)) settled.insights = obj.data;
      break;
    }
    case "papers": {
      if (isRecordArray(obj.data)) settled.recommended_papers = obj.data;
      break;
    }
    case "followups": {
      if (isStringArray(obj.data)) settled.follow_ups = obj.data;
      break;
    }
    case "citations": {
      if (isRecordArray(obj.data)) settled.citations = obj.data;
      break;
    }
    case "done": {
      if (typeof obj.latency === "number") settled.latency = obj.latency;
      break;
    }
    case "error": {
      settled.errorMessage =
        typeof obj.message === "string" ? obj.message : "This answer couldn't be completed.";
      break;
    }
    case "thinking":
    case "heartbeat":
      // Status-only events; no ThreadTurn state to update.
      break;
    default:
      // Unknown/future event type — ignore rather than guess.
      break;
  }
}

function emptyTurn(id: string, query: string): ThreadTurn {
  return {
    id,
    query,
    createdAt: new Date().toISOString(),
    status: "streaming",
    answer: "",
    insights: [],
    recommendedPapers: [],
    citations: [],
    followUps: [],
  };
}

export function useResearchThread(token: string | null) {
  const [turns, setTurns] = useState<ThreadTurn[]>([]);
  const [conversationId, setConversationId] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const rafRef = useRef<number | null>(null);
  const pendingRef = useRef<Map<string, string>>(new Map());

  const scheduleFlush = useCallback((turnId: string) => {
    if (rafRef.current !== null) return;
    rafRef.current = requestAnimationFrame(() => {
      rafRef.current = null;
      const pendingText = pendingRef.current.get(turnId);
      if (pendingText === undefined) return;
      pendingRef.current.delete(turnId);
      setTurns((prev) =>
        prev.map((t) => (t.id === turnId ? { ...t, answer: t.answer + pendingText } : t))
      );
    });
  }, []);

  const stop = useCallback(() => {
    abortRef.current?.abort();
  }, []);

  const runStream = useCallback(
    async (turnId: string, query: string, convId: string | null) => {
      if (!token) return;
      const controller = new AbortController();
      abortRef.current = controller;
      const settled: SettledFields = {};

      try {
        const url = api.chat.streamUrl(token, query, convId ?? undefined);
        const res = await fetch(url, { signal: controller.signal });
        if (!res.ok || !res.body) {
          throw new Error(`Stream request failed (${res.status})`);
        }
        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";

        const onToken = (text: string) => {
          const existing = pendingRef.current.get(turnId) ?? "";
          pendingRef.current.set(turnId, existing + text);
          scheduleFlush(turnId);
        };

        // eslint-disable-next-line no-constant-condition
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });

          let newlineIdx: number;
          while ((newlineIdx = buffer.indexOf("\n")) !== -1) {
            const rawLine = buffer.slice(0, newlineIdx);
            buffer = buffer.slice(newlineIdx + 1);
            const line = rawLine.startsWith("data:") ? rawLine.slice(5).trim() : rawLine.trim();
            if (!line) continue;
            parseChunk(line, onToken, settled);
          }
        }
        const tail = buffer.trim();
        if (tail) parseChunk(tail, onToken, settled);

        // The backend's `error` event has no following `done` — treat it as
        // a failed turn rather than a quietly-empty "settled" one.
        if (settled.errorMessage) {
          setTurns((prev) =>
            prev.map((t) =>
              t.id === turnId ? { ...t, status: "error", errorMessage: settled.errorMessage } : t
            )
          );
          return;
        }

        setTurns((prev) =>
          prev.map((t) =>
            t.id === turnId
              ? {
                  ...t,
                  status: "settled",
                  confidence: settled.confidence,
                  mode: settled.mode,
                  isGrounded: settled.is_grounded,
                  latency: settled.latency,
                  insights: settled.insights ?? t.insights,
                  citations: settled.citations ?? t.citations,
                  recommendedPapers: settled.recommended_papers ?? t.recommendedPapers,
                  followUps: settled.follow_ups ?? t.followUps,
                }
              : t
          )
        );
      } catch (err) {
        if (controller.signal.aborted) {
          setTurns((prev) =>
            prev.map((t) => (t.id === turnId ? { ...t, status: "partial" } : t))
          );
        } else {
          setTurns((prev) =>
            prev.map((t) =>
              t.id === turnId
                ? {
                    ...t,
                    status: "error",
                    errorMessage:
                      err instanceof Error ? err.message : "The connection was lost.",
                  }
                : t
            )
          );
        }
      } finally {
        if (abortRef.current === controller) abortRef.current = null;
      }
    },
    [token, scheduleFlush]
  );

  const submit = useCallback(
    (query: string) => {
      const turnId = crypto.randomUUID();
      setTurns((prev) => [...prev, emptyTurn(turnId, query)]);
      void runStream(turnId, query, conversationId);
    },
    [runStream, conversationId]
  );

  const retry = useCallback(
    (turnId: string) => {
      const turn = turns.find((t) => t.id === turnId);
      if (!turn) return;
      setTurns((prev) =>
        prev.map((t) =>
          t.id === turnId
            ? { ...emptyTurn(turnId, t.query), createdAt: t.createdAt }
            : t
        )
      );
      void runStream(turnId, turn.query, conversationId);
    },
    [turns, runStream, conversationId]
  );

  const isStreaming = turns.some((t) => t.status === "streaming");

  return { turns, submit, stop, retry, isStreaming, conversationId, setConversationId, setTurns };
}
