"use client";

import { useRef, useState } from "react";
import type { EvidenceRecord } from "@/lib/types";
import { useCitationReveal } from "@/lib/citation-reveal-context";

export function CitationMarker({
  index,
  record,
  citationKey,
}: {
  index: number;
  record?: EvidenceRecord;
  citationKey: string;
}) {
  const ref = useRef<HTMLButtonElement>(null);
  const [hovered, setHovered] = useState(false);
  const { reveal } = useCitationReveal();

  const title = record?.title || record?.paper_id || record?.arxiv_id || "Reference";
  const excerpt = record?.excerpt || record?.abstract || record?.snippet;

  return (
    <span className="relative inline-block">
      <button
        ref={ref}
        onClick={() => ref.current && reveal(citationKey, ref.current)}
        onMouseEnter={() => setHovered(true)}
        onMouseLeave={() => setHovered(false)}
        onFocus={() => setHovered(true)}
        onBlur={() => setHovered(false)}
        className="rounded-sm px-[3px] align-super font-mono text-mono-sm text-accent-blue transition-colors duration-standard ease-standard hover:bg-accent-blue/10 hover:text-accent-violet"
        aria-label={`View citation ${index}: ${title}`}
      >
        [{index}]
      </button>
      {hovered ? (
        <span
          role="tooltip"
          className="animate-scale-fade-in edge-highlight absolute bottom-full left-1/2 z-[70] mb-2.5 w-64 origin-bottom -translate-x-1/2 rounded-md border border-border-hairline bg-surface-overlay p-3.5 text-left shadow-elevation-2 backdrop-blur-xl"
        >
          <span className="block font-serif text-body-sm leading-snug text-text-primary">
            {title}
          </span>
          {excerpt ? (
            <span className="mt-1.5 block line-clamp-3 text-body-sm leading-relaxed text-text-tertiary">
              {excerpt}
            </span>
          ) : null}
        </span>
      ) : null}
    </span>
  );
}
