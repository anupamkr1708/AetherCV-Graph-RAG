"use client";

import { useState } from "react";
import { Badge } from "@/components/ui/Badge";

const EXAMPLE_CITATIONS = [
  {
    title: "DINOv2: Learning Robust Visual Features without Supervision",
    meta: "Oquab et al. · 2023",
    excerpt: "Introduces a self-distillation recipe trained on a large curated image dataset without labels.",
  },
  {
    title: "Emerging Properties in Self-Supervised Vision Transformers",
    meta: "Caron et al. · 2021",
    excerpt: "The original DINO framework, showing attention maps that emerge without explicit supervision.",
  },
];

function ExampleCitation({ index }: { index: number }) {
  const [hovered, setHovered] = useState(false);
  const citation = EXAMPLE_CITATIONS[index - 1];
  return (
    <span className="relative inline-block">
      <button
        onMouseEnter={() => setHovered(true)}
        onMouseLeave={() => setHovered(false)}
        onFocus={() => setHovered(true)}
        onBlur={() => setHovered(false)}
        className="rounded-sm px-[3px] align-super font-mono text-mono-sm text-accent-blue transition-colors duration-standard ease-standard hover:bg-accent-blue/10 hover:text-accent-violet"
      >
        [{index}]
      </button>
      {hovered ? (
        <span className="animate-scale-fade-in edge-highlight absolute bottom-full left-1/2 z-20 mb-2.5 w-64 origin-bottom -translate-x-1/2 rounded-md border border-border-hairline bg-surface-overlay p-3.5 text-left shadow-elevation-2 backdrop-blur-xl">
          <span className="block font-serif text-body-sm leading-snug text-text-primary">
            {citation.title}
          </span>
          <span className="mt-1 block font-mono text-mono-sm text-text-tertiary">{citation.meta}</span>
          <span className="mt-1.5 block text-body-sm leading-relaxed text-text-tertiary">{citation.excerpt}</span>
        </span>
      ) : null}
    </span>
  );
}

export function ExampleAnswer() {
  return (
    <div className="edge-highlight rounded-lg border border-border-hairline bg-surface-card/85 p-6 shadow-elevation-2 backdrop-blur-sm sm:p-8">
      <div className="text-eyebrow">Multi-paper reasoning · just now</div>
      <h3 className="mt-2.5 font-serif text-display-md text-text-primary text-balance">
        How does DINOv2 differ from the original DINO in its training objective?
      </h3>
      <div className="mt-4 font-serif text-body-lg leading-[1.7] text-text-primary">
        <p>
          Both methods rely on self-distillation between a student and a slowly-updated teacher
          network, but DINOv2 <ExampleCitation index={1} /> extends the original recipe
          <ExampleCitation index={2} /> with a larger, automatically curated pretraining corpus and
          added regularization terms that stabilize training at scale, rather than changing the
          core distillation loss itself.
        </p>
      </div>
      <footer className="mt-5 flex flex-wrap items-center gap-3 border-t border-border-hairline pt-4 font-sans text-body-sm text-text-tertiary">
        <Badge tone="grounded">Grounded</Badge>
        <span className="font-mono text-mono-sm">confidence 92%</span>
        <span className="font-mono text-mono-sm">0.8s</span>
      </footer>
    </div>
  );
}
