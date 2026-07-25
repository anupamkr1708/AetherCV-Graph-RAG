"use client";

import { useState } from "react";
import { ChevronDown } from "lucide-react";
import { cn } from "@/lib/utils";

const FAQS = [
  {
    q: "What corpus is this grounded in?",
    a: "AetherCV grounds its answers in computer vision literature, following both semantic relevance and structural relationships between papers — what cites what, what extends what, and what shares a benchmark. We don't publish a running count of indexed papers here, since that figure changes continuously as the corpus is maintained.",
  },
  {
    q: "How are hallucinations prevented?",
    a: "Every answer is checked against the evidence it retrieved before being shown to you, and carries a grounded/low-confidence indicator plus a confidence figure so you can see at a glance how well-supported it is. When the evidence is thin, AetherCV says so rather than filling the gap with a plausible-sounding guess.",
  },
  {
    q: "What happens when there isn't enough evidence?",
    a: "AetherCV marks the answer as low-confidence rather than presenting it with the same certainty as a well-supported one. You can still read what it found, but the badge tells you to verify further before relying on it.",
  },
  {
    q: "Is my research private?",
    a: "Your threads, messages, and usage are your own account's data. Locally-saved features like Collections live only on your device and are never synced anywhere.",
  },
];

export function Faq() {
  const [open, setOpen] = useState<number | null>(0);

  return (
    <section className="border-t border-border-hairline py-20 sm:py-28">
      <div className="animate-fade-in-up mx-auto max-w-2xl px-6">
        <p className="text-eyebrow text-center">Questions</p>
        <h2 className="mt-3 text-center font-serif text-display-md text-text-primary text-balance">
          Frequently asked
        </h2>

        <div className="mt-10 divide-y divide-border-hairline">
          {FAQS.map((item, i) => {
            const isOpen = open === i;
            return (
              <div key={item.q}>
                <button
                  onClick={() => setOpen(isOpen ? null : i)}
                  className="group flex w-full items-center justify-between gap-4 py-5 text-left"
                  aria-expanded={isOpen}
                >
                  <span
                    className={cn(
                      "font-serif text-body-lg transition-colors duration-standard ease-standard",
                      isOpen ? "text-text-primary" : "text-text-primary/90 group-hover:text-text-primary"
                    )}
                  >
                    {item.q}
                  </span>
                  <ChevronDown
                    size={16}
                    className={cn(
                      "shrink-0 text-text-tertiary transition-transform duration-standard ease-standard",
                      isOpen && "rotate-180 text-accent-violet"
                    )}
                  />
                </button>
                <div
                  className="grid overflow-hidden transition-[grid-template-rows] duration-panel ease-standard"
                  style={{ gridTemplateRows: isOpen ? "1fr" : "0fr" }}
                >
                  <div className="min-h-0">
                    <p className="pb-5 text-body-md leading-relaxed text-text-secondary">{item.a}</p>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </section>
  );
}
