"use client";

import { useEffect, useRef } from "react";
import { ArrowUpRight, ChevronDown } from "lucide-react";
import { useState } from "react";
import { useThread } from "@/lib/thread-context";
import { AnswerDocument } from "@/components/workspace/AnswerDocument";
import { Composer } from "@/components/workspace/Composer";

const EXAMPLE_QUERIES = [
  "How does DINOv2 differ from the original DINO in its training objective?",
  "Which papers benchmark against ImageNet-21k for vision transformer pretraining?",
  "Compare CLIP and BLIP on zero-shot image-text retrieval.",
];

export function ThreadView() {
  const { turns, submit, stop, retry, isStreaming, isLoadingHistory } = useThread();
  const scrollRef = useRef<HTMLDivElement>(null);
  const [autoScroll, setAutoScroll] = useState(true);

  useEffect(() => {
    if (!autoScroll) return;
    const el = scrollRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [turns, autoScroll]);

  function handleScroll() {
    const el = scrollRef.current;
    if (!el) return;
    const distanceFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
    setAutoScroll(distanceFromBottom < 80);
  }

  function jumpToLatest() {
    const el = scrollRef.current;
    if (el) el.scrollTo({ top: el.scrollHeight, behavior: "smooth" });
    setAutoScroll(true);
  }

  if (isLoadingHistory) {
    return (
      <div className="flex h-full items-center justify-center">
        <div className="h-5 w-5 animate-spin rounded-full border-2 border-border-hairline border-t-accent-violet" />
      </div>
    );
  }

  return (
    <div className="flex h-full flex-col">
      <div
        ref={scrollRef}
        onScroll={handleScroll}
        className="relative flex-1 overflow-y-auto px-6 sm:px-10"
      >
        <div className="mx-auto max-w-[74ch] divide-y divide-border-hairline">
          {turns.length === 0 ? (
            <div className="animate-fade-in-up relative pt-20">
              <div
                aria-hidden="true"
                className="pointer-events-none absolute -left-16 -top-20 h-72 w-72 rounded-full opacity-[0.14] blur-3xl"
                style={{
                  background:
                    "radial-gradient(circle, rgba(74,63,207,0.6) 0%, rgba(139,111,240,0.2) 45%, rgba(10,11,16,0) 72%)",
                }}
              />
              <p className="text-eyebrow relative">Start a new thread</p>
              <h1 className="relative mt-2.5 font-serif text-display-lg text-text-primary text-balance">
                What are you researching today?
              </h1>
              <p className="relative mt-3 max-w-md text-body-md leading-relaxed text-text-secondary">
                Ask a question about an architecture, a benchmark, or a comparison across
                computer vision literature — AetherCV follows the evidence and shows its work.
              </p>
              <div className="relative mt-7 flex flex-col gap-2">
                {EXAMPLE_QUERIES.map((q) => (
                  <button
                    key={q}
                    onClick={() => submit(q)}
                    className="group flex w-fit max-w-full items-center gap-2.5 rounded-md border border-border-hairline bg-surface-card px-4 py-2.5 text-left font-sans text-body-sm text-text-secondary shadow-elevation-1 transition-all duration-standard ease-standard hover:-translate-y-0.5 hover:border-accent-violet/40 hover:text-text-primary hover:shadow-elevation-2"
                  >
                    <span className="truncate">{q}</span>
                    <ArrowUpRight
                      size={13}
                      className="shrink-0 text-text-tertiary opacity-0 transition-opacity duration-standard ease-standard group-hover:opacity-100"
                    />
                  </button>
                ))}
              </div>
            </div>
          ) : (
            turns.map((turn) => (
              <AnswerDocument key={turn.id} turn={turn} onFollowUp={submit} onRetry={retry} />
            ))
          )}
        </div>

        {!autoScroll ? (
          <button
            onClick={jumpToLatest}
            className="animate-fade-in-up sticky bottom-4 left-1/2 mx-auto flex -translate-x-1/2 items-center gap-1.5 rounded-full border border-border-hairline bg-surface-overlay px-3.5 py-1.5 font-sans text-body-sm text-text-secondary shadow-elevation-2 backdrop-blur-lg transition-colors duration-standard ease-standard hover:text-text-primary"
          >
            Jump to latest <ChevronDown size={13} />
          </button>
        ) : null}
      </div>

      <Composer onSubmit={submit} onStop={stop} isStreaming={isStreaming} autoFocus />
    </div>
  );
}
