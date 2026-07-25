"use client";

import { useRef, useState } from "react";
import { ArrowUp, Square } from "lucide-react";
import { cn } from "@/lib/utils";

export function Composer({
  onSubmit,
  onStop,
  isStreaming,
  autoFocus = false,
}: {
  onSubmit: (query: string) => void;
  onStop: () => void;
  isStreaming: boolean;
  autoFocus?: boolean;
}) {
  const [value, setValue] = useState("");
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  function grow() {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 240)}px`;
  }

  function handleSubmit() {
    const trimmed = value.trim();
    if (!trimmed || isStreaming) return;
    onSubmit(trimmed);
    setValue("");
    requestAnimationFrame(grow);
  }

  return (
    <div className="border-t border-border-hairline bg-surface-raised px-4 py-5 sm:px-8">
      <div className="mx-auto flex max-w-[72ch] items-end gap-3 rounded-lg border border-border-hairline bg-surface-base/40 px-4 py-3.5 shadow-elevation-1 transition-all duration-standard ease-standard focus-within:border-accent-violet/35 focus-within:shadow-glow-violet-sm">
        <textarea
          ref={textareaRef}
          autoFocus={autoFocus}
          rows={1}
          value={value}
          placeholder="Ask about an architecture, a benchmark, a comparison…"
          onChange={(e) => {
            setValue(e.target.value);
            grow();
          }}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              handleSubmit();
            }
          }}
          className="max-h-60 flex-1 resize-none bg-transparent font-sans text-body-md leading-[1.55] text-text-primary placeholder:text-text-tertiary focus:outline-none"
        />
        <button
          onClick={isStreaming ? onStop : handleSubmit}
          disabled={!isStreaming && !value.trim()}
          aria-label={isStreaming ? "Stop generating" : "Send question"}
          className="mb-0.5 flex h-9 w-9 shrink-0 items-center justify-center rounded-full bg-accent-signal text-white shadow-elevation-1 transition-all duration-standard ease-standard hover:brightness-[1.08] active:scale-90 active:duration-micro disabled:opacity-30 disabled:shadow-none"
        >
          <span className="relative flex h-[17px] w-[17px] items-center justify-center">
            <ArrowUp
              size={17}
              className={cn(
                "absolute transition-all duration-standard ease-standard",
                isStreaming ? "scale-50 rotate-45 opacity-0" : "scale-100 rotate-0 opacity-100"
              )}
            />
            <Square
              size={13}
              fill="currentColor"
              className={cn(
                "absolute transition-all duration-standard ease-standard",
                isStreaming ? "scale-100 rotate-0 opacity-100" : "scale-50 -rotate-45 opacity-0"
              )}
            />
          </span>
        </button>
      </div>
      <p className="mx-auto mt-2.5 max-w-[72ch] font-sans text-body-sm text-text-tertiary">
        Enter to ask · Shift+Enter for a new line
      </p>
    </div>
  );
}
