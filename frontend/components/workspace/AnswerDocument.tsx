"use client";

import { useState } from "react";
import { Check, Copy, Download, RotateCcw } from "lucide-react";
import type { ThreadTurn } from "@/lib/types";
import { Badge } from "@/components/ui/Badge";
import { AnswerSkeleton } from "@/components/ui/Skeleton";
import { relativeTime, formatLatency } from "@/lib/utils";
import { renderAnswerText, stableStreamText } from "@/lib/inline-markdown";

const MODE_LABELS: Record<string, string> = {
  direct: "Direct lookup",
  simple: "Direct lookup",
  lookup: "Direct lookup",
  simple_rag: "Direct lookup",
  multi_hop: "Multi-paper reasoning",
  multi_paper: "Multi-paper reasoning",
  multi_hop_rag: "Multi-paper reasoning",
  reasoning: "Multi-paper reasoning",
  synthesis: "Multi-paper reasoning",
  graph_rag: "Multi-paper reasoning",
  comparison: "Comparative analysis",
  compare: "Comparative analysis",
};

function modeLabel(mode?: string): string {
  if (!mode) return "Research answer";
  const key = mode.toLowerCase().replace(/[\s-]+/g, "_");
  if (MODE_LABELS[key]) return MODE_LABELS[key];
  return mode
    .replace(/_/g, " ")
    .replace(/\b\w/g, (c) => c.toUpperCase());
}

export function AnswerDocument({
  turn,
  onFollowUp,
  onRetry,
}: {
  turn: ThreadTurn;
  onFollowUp: (text: string) => void;
  onRetry: (turnId: string) => void;
}) {
  const [copied, setCopied] = useState(false);
  const isStreaming = turn.status === "streaming";
  const showSkeleton = isStreaming && turn.answer.length === 0;

  const paragraphs = stableStreamText(turn.answer, isStreaming)
    .split(/\n{2,}/)
    .filter((p) => p.trim().length > 0);

  const topInsights = turn.insights.slice(0, 2);

  async function handleCopy() {
    try {
      await navigator.clipboard.writeText(turn.answer);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      // Clipboard access denied — silently no-op rather than interrupt reading.
    }
  }

  function handleExport() {
    const blob = new Blob(
      [`# ${turn.query}\n\n${turn.answer}\n`],
      { type: "text/markdown" }
    );
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `aethercv-answer-${turn.id.slice(0, 8)}.md`;
    a.click();
    URL.revokeObjectURL(url);
  }

  const actionButtonClass =
    "inline-flex items-center gap-1.5 rounded-sm px-2.5 py-1.5 transition-colors duration-standard ease-standard hover:bg-white/[0.05] hover:text-text-primary";

  return (
    <section className="animate-fade-in-up py-10 first:pt-3">
      <div className="flex flex-wrap items-center gap-x-2 gap-y-1 text-eyebrow">
        <span>{modeLabel(turn.mode)}</span>
        <span aria-hidden="true" className="text-text-tertiary/50">·</span>
        <time dateTime={turn.createdAt} className="normal-case tracking-normal text-text-tertiary">
          {relativeTime(turn.createdAt)}
        </time>
        {turn.status === "partial" ? (
          <>
            <span aria-hidden="true" className="text-text-tertiary/50">·</span>
            <span className="normal-case tracking-normal text-state-caution">
              Stopped early — partial answer
            </span>
          </>
        ) : null}
      </div>

      <h2 className="mt-2.5 font-serif text-display-lg text-text-primary text-balance">
        {turn.query}
      </h2>

      <div className="mt-5 space-y-6 font-serif text-body-lg text-text-primary">
        {showSkeleton ? (
          <AnswerSkeleton />
        ) : turn.status === "error" ? (
          <p className="rounded-md border border-state-danger/20 bg-state-danger/[0.06] px-4 py-3 font-sans text-body-md text-state-danger">
            {turn.errorMessage || "This answer couldn't be completed. Try again."}
          </p>
        ) : (
          <>
            {paragraphs.map((para, i) => (
              <p key={`${turn.id}-p-${i}`} className="leading-[1.7]">
                {renderAnswerText(para, turn.citations, turn.id, i)}
                {isStreaming && i === paragraphs.length - 1 ? (
                  <span
                    className="ml-0.5 inline-block h-[1.05em] w-[2px] translate-y-[3px] animate-caret-blink bg-accent-violet align-middle"
                    aria-hidden="true"
                  />
                ) : null}
              </p>
            ))}
          </>
        )}

        {!isStreaming && topInsights.length > 0 ? (
          <div className="not-prose space-y-3 py-1">
            {topInsights.map((insight, i) => (
              <blockquote
                key={`${turn.id}-insight-${i}`}
                className="rounded-r-sm border-l-2 border-accent-violet bg-accent-violet/[0.06] py-3 pl-4 pr-4 font-serif text-body-lg italic leading-[1.55] text-text-primary/90"
              >
                {insight}
              </blockquote>
            ))}
          </div>
        ) : null}
      </div>

      {!isStreaming && turn.status !== "error" && turn.followUps.length > 0 ? (
        <div className="mt-7 flex flex-wrap gap-2">
          {turn.followUps.map((followUp, i) => (
            <button
              key={`${turn.id}-followup-${i}`}
              onClick={() => onFollowUp(followUp)}
              className="rounded-full border border-border-hairline bg-transparent px-3.5 py-1.5 font-sans text-body-sm text-text-secondary transition-all duration-standard ease-standard hover:-translate-y-0.5 hover:border-accent-violet/45 hover:bg-accent-violet/[0.05] hover:text-text-primary"
            >
              {followUp}
            </button>
          ))}
        </div>
      ) : null}

      {!isStreaming && turn.status !== "error" ? (
        <footer className="mt-7 flex flex-wrap items-center gap-3 border-t border-border-hairline pt-5 font-sans text-body-sm text-text-tertiary">
          {turn.isGrounded !== undefined ? (
            <Badge tone={turn.isGrounded ? "grounded" : "caution"}>
              {turn.isGrounded ? "Grounded" : "Low confidence"}
            </Badge>
          ) : null}
          {turn.confidence !== undefined ? (
            <span className="font-mono text-mono-sm text-text-tertiary">
              confidence {Math.round(turn.confidence <= 1 ? turn.confidence * 100 : turn.confidence)}
              {turn.confidence <= 1 ? "%" : ""}
            </span>
          ) : null}
          {turn.latency !== undefined ? (
            <span className="font-mono text-mono-sm text-text-tertiary">
              {formatLatency(turn.latency)}
            </span>
          ) : null}

          <span className="ml-auto flex items-center gap-0.5">
            <button onClick={handleCopy} className={actionButtonClass}>
              {copied ? (
                <Check size={13.5} className="text-state-grounded" />
              ) : (
                <Copy size={13.5} />
              )}
              {copied ? "Copied" : "Copy"}
            </button>
            <button onClick={() => onRetry(turn.id)} className={actionButtonClass}>
              <RotateCcw size={13.5} />
              Retry
            </button>
            <button onClick={handleExport} className={actionButtonClass}>
              <Download size={13.5} />
              <span className="hidden sm:inline">Export as Markdown</span>
              <span className="sm:hidden">Export</span>
            </button>
          </span>
        </footer>
      ) : null}
    </section>
  );
}
