"use client";

import {
  createContext,
  useCallback,
  useContext,
  useMemo,
  useRef,
  useState,
} from "react";
import { useUi } from "./ui-store";

interface Line {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

interface CitationRevealContextValue {
  pulseKey: string | null;
  reveal: (key: string, markerEl: HTMLElement) => void;
}

const CitationRevealContext = createContext<CitationRevealContextValue | null>(null);

function prefersReducedMotion() {
  if (typeof window === "undefined") return false;
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

export function CitationRevealProvider({ children }: { children: React.ReactNode }) {
  const { setActiveContextTab } = useUi();
  const [pulseKey, setPulseKey] = useState<string | null>(null);
  const [line, setLine] = useState<Line | null>(null);
  const timers = useRef<ReturnType<typeof setTimeout>[]>([]);

  const clearTimers = useCallback(() => {
    timers.current.forEach(clearTimeout);
    timers.current = [];
  }, []);

  const reveal = useCallback(
    (key: string, markerEl: HTMLElement) => {
      clearTimers();
      setActiveContextTab("citations");
      const markerRect = markerEl.getBoundingClientRect();
      const reduced = prefersReducedMotion();

      const settleDelay = reduced ? 0 : 260;
      const t1 = setTimeout(() => {
        const target = document.querySelector<HTMLElement>(
          `[data-citation-card="${CSS.escape(key)}"]`
        );
        if (!target) return;
        target.scrollIntoView({
          behavior: reduced ? "auto" : "smooth",
          block: "center",
        });

        const t2 = setTimeout(() => {
          const targetRect = target.getBoundingClientRect();
          if (!reduced) {
            setLine({
              x1: markerRect.left + markerRect.width / 2,
              y1: markerRect.top + markerRect.height / 2,
              x2: targetRect.left + 12,
              y2: targetRect.top + 12,
            });
          }
          setPulseKey(key);

          const t3 = setTimeout(() => setLine(null), reduced ? 0 : 500);
          const t4 = setTimeout(() => setPulseKey(null), reduced ? 900 : 1200);
          timers.current.push(t3, t4);
        }, reduced ? 0 : 220);
        timers.current.push(t2);
      }, settleDelay);
      timers.current.push(t1);
    },
    [clearTimers, setActiveContextTab]
  );

  const value = useMemo(() => ({ pulseKey, reveal }), [pulseKey, reveal]);

  return (
    <CitationRevealContext.Provider value={value}>
      {children}
      {line ? (
        <svg
          className="pointer-events-none fixed inset-0 z-[80] h-full w-full"
          aria-hidden="true"
        >
          <line
            x1={line.x1}
            y1={line.y1}
            x2={line.x2}
            y2={line.y2}
            stroke="url(#citation-thread-gradient)"
            strokeWidth={1.5}
            strokeDasharray={6}
            className="animate-fade-in"
          />
          <defs>
            <linearGradient id="citation-thread-gradient" x1="0" y1="0" x2="1" y2="1">
              <stop offset="0%" stopColor="#5E86D6" />
              <stop offset="100%" stopColor="#8B6FF0" />
            </linearGradient>
          </defs>
        </svg>
      ) : null}
    </CitationRevealContext.Provider>
  );
}

export function useCitationReveal() {
  const ctx = useContext(CitationRevealContext);
  if (!ctx) throw new Error("useCitationReveal must be used within a CitationRevealProvider");
  return ctx;
}
