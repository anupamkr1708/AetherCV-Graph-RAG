"use client";

import { Bookmark, BookmarkCheck, ExternalLink, Maximize2 } from "lucide-react";
import type { EvidenceRecord } from "@/lib/types";
import { useCollections } from "@/lib/collections";
import { cn } from "@/lib/utils";

function authorsLine(record: EvidenceRecord): string | null {
  if (Array.isArray(record.authors)) {
    if (!record.authors.length) return null;
    return record.authors.length > 3
      ? `${record.authors.slice(0, 3).join(", ")} et al.`
      : record.authors.join(", ");
  }
  if (typeof record.authors === "string" && record.authors.trim()) return record.authors;
  return null;
}

function excerptText(record: EvidenceRecord): string | null {
  // `context` is what chat/stream.py's `citations` event actually sends —
  // the supporting passage for that citation.
  const candidate = record.excerpt || record.abstract || record.snippet || record.context;
  return typeof candidate === "string" && candidate.trim() ? candidate : null;
}

function relevanceScore(record: EvidenceRecord): number | null {
  // `relevance_score` is what chat/stream.py's `papers` event actually sends.
  const candidate = record.score ?? record.relevance ?? record.relevance_score ?? record.confidence;
  return typeof candidate === "number" ? candidate : null;
}

export type EvidenceRole = "citation" | "recommendation" | "comparison";

export function EvidenceCard({
  record,
  role,
  highlighted = false,
  onExpand,
  className,
  id,
}: {
  record: EvidenceRecord;
  role: EvidenceRole;
  highlighted?: boolean;
  onExpand?: () => void;
  className?: string;
  id?: string;
}) {
  const { isSaved, save, remove, items } = useCollections();
  const saved = isSaved(record);
  const authors = authorsLine(record);
  const excerpt = excerptText(record);
  const relevance = relevanceScore(record);
  const paperId = record.paper_id || record.arxiv_id || record.id;
  const title = record.title || paperId || "Untitled reference";
  // Citation records (paper_id + context, no title) would otherwise show
  // the same paper_id as both the heading and the metadata line below it.
  const usedPaperIdAsTitle = !record.title && Boolean(paperId);

  function toggleSave() {
    if (saved) {
      const match = items.find(
        (item) => item.record === record || item.record.paper_id === record.paper_id
      );
      if (match) remove(match.key);
    } else {
      save(record);
    }
  }

  return (
    <article
      id={id}
      className={cn(
        "group rounded-md border border-border-hairline bg-surface-card p-4 shadow-elevation-1 edge-highlight transition-all duration-standard ease-standard hover:-translate-y-0.5 hover:border-accent-violet/30 hover:shadow-elevation-2",
        highlighted && "ring-2 ring-accent-violet/55 ring-offset-2 ring-offset-surface-base animate-pulse-ring",
        className
      )}
    >
      <header className="flex items-start justify-between gap-3">
        <h3 className="line-clamp-2 font-serif text-body-lg leading-snug text-text-primary">
          {title}
        </h3>
        {record.url ? (
          <a
            href={record.url as string}
            target="_blank"
            rel="noreferrer"
            className="shrink-0 rounded-sm p-1 text-text-tertiary transition-colors duration-standard ease-standard hover:bg-white/[0.05] hover:text-accent-violet"
            aria-label="Open source"
          >
            <ExternalLink size={14} />
          </a>
        ) : null}
      </header>

      <p className="mt-2 truncate font-mono text-mono-sm tracking-[0.01em] text-text-secondary">
        {[usedPaperIdAsTitle ? null : paperId, authors, record.year].filter(Boolean).join(" · ") ||
          "Details unavailable"}
      </p>

      {excerpt ? (
        <p className="mt-3 line-clamp-3 rounded-sm border-l-2 border-accent-violet/40 bg-accent-violet/[0.07] px-3 py-2 text-body-sm leading-relaxed text-text-secondary">
          {excerpt}
        </p>
      ) : null}

      <footer className="mt-3.5 flex items-center justify-between gap-3 border-t border-border-hairline pt-3">
        <div className="flex min-w-0 items-center gap-2">
          <span className="min-w-0 truncate text-body-sm text-text-tertiary">
            {role === "citation" && record.claim ? <>Supports: {record.claim as string}</> : null}
            {role === "recommendation" ? (
              <>{(record.rationale as string) || (record.reason as string) || "Surfaced as related evidence in this thread"}</>
            ) : null}
          </span>
          {relevance !== null ? (
            <span className="shrink-0 rounded-full border border-border-hairline bg-white/[0.03] px-2 py-0.5 font-mono text-mono-sm text-text-tertiary">
              {Math.round(relevance <= 1 ? relevance * 100 : relevance)}
              {relevance <= 1 ? "%" : ""} match
            </span>
          ) : null}
        </div>
        <div className="flex shrink-0 items-center gap-0.5">
          <button
            onClick={toggleSave}
            aria-label={saved ? "Remove from Collections" : "Save to Collections"}
            className={cn(
              "rounded-sm p-1.5 transition-colors duration-standard ease-standard hover:bg-white/[0.05]",
              saved ? "text-accent-violet" : "text-text-tertiary hover:text-accent-violet"
            )}
            title={saved ? "Saved to Collections" : "Save to Collections"}
          >
            {saved ? <BookmarkCheck size={15} /> : <Bookmark size={15} />}
          </button>
          {onExpand ? (
            <button
              onClick={onExpand}
              aria-label="Expand paper details"
              className="rounded-sm p-1.5 text-text-tertiary transition-colors duration-standard ease-standard hover:bg-white/[0.05] hover:text-text-primary"
              title="Expand"
            >
              <Maximize2 size={14} />
            </button>
          ) : null}
        </div>
      </footer>
    </article>
  );
}
