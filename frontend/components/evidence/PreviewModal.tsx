"use client";

import { ExternalLink, Bookmark, BookmarkCheck } from "lucide-react";
import { Dialog } from "@/components/ui/Dialog";
import { useCollections } from "@/lib/collections";
import type { EvidenceRecord } from "@/lib/types";
import { cn, displayOr } from "@/lib/utils";

const LABELS: Record<string, string> = {
  paper_id: "Paper ID",
  arxiv_id: "arXiv ID",
  authors: "Authors",
  year: "Year",
  venue: "Venue",
  date: "Date",
  score: "Relevance",
  relevance: "Relevance",
  relevance_score: "Relevance",
  confidence: "Confidence",
};

function fieldsToShow(record: EvidenceRecord): [string, unknown][] {
  // `context` and `reason` are surfaced specially (as the excerpt block and
  // the rationale row respectively), so they're excluded from the raw grid
  // to avoid showing the same content twice.
  const skip = new Set([
    "title",
    "abstract",
    "excerpt",
    "snippet",
    "context",
    "url",
    "claim",
    "rationale",
    "reason",
  ]);
  return Object.entries(record).filter(([key, value]) => !skip.has(key) && value !== undefined && value !== null);
}

export function PreviewModal({
  record,
  open,
  onClose,
}: {
  record: EvidenceRecord | null;
  open: boolean;
  onClose: () => void;
}) {
  const { isSaved, save, remove, items } = useCollections();
  if (!record) return null;
  const saved = isSaved(record);
  // `context` is what chat/stream.py's `citations` event actually sends.
  const excerpt = record.excerpt || record.abstract || record.snippet || record.context;
  const rationale = record.rationale || record.reason;

  return (
    <Dialog open={open} onClose={onClose} title={record.title || "Paper details"}>
      <div className="space-y-5">
        {excerpt ? (
          <p className="rounded-sm border-l-2 border-accent-violet/40 bg-accent-violet/[0.07] px-3.5 py-2.5 text-body-md leading-relaxed text-text-secondary">
            {excerpt as string}
          </p>
        ) : (
          <p className="text-body-sm text-text-tertiary">No excerpt was returned for this reference.</p>
        )}

        {rationale ? (
          <p className="text-body-sm leading-relaxed text-text-tertiary">
            <span className="text-text-secondary">Why it&rsquo;s relevant: </span>
            {rationale as string}
          </p>
        ) : null}

        <dl className="grid grid-cols-2 gap-x-5 gap-y-3 text-body-sm">
          {fieldsToShow(record).map(([key, value]) => (
            <div key={key} className="min-w-0">
              <dt className="text-eyebrow mb-0.5">{LABELS[key] || key}</dt>
              <dd className="truncate font-mono text-mono-sm text-text-primary">
                {displayOr(Array.isArray(value) ? value.join(", ") : String(value))}
              </dd>
            </div>
          ))}
        </dl>

        <div className="flex items-center gap-2 border-t border-border-hairline pt-4">
          <button
            onClick={() => {
              if (saved) {
                const match = items.find((item) => item.record === record);
                if (match) remove(match.key);
              } else {
                save(record);
              }
            }}
            className={cn(
              "inline-flex items-center gap-1.5 rounded-sm px-2 py-1.5 text-body-sm transition-colors duration-standard ease-standard hover:bg-white/[0.05]",
              saved ? "text-accent-violet" : "text-text-secondary hover:text-accent-violet"
            )}
          >
            {saved ? <BookmarkCheck size={15} /> : <Bookmark size={15} />}
            {saved ? "Saved to Collections" : "Save to Collections"}
          </button>
          {record.url ? (
            <a
              href={record.url as string}
              target="_blank"
              rel="noreferrer"
              className="ml-auto inline-flex items-center gap-1.5 rounded-sm px-2 py-1.5 text-body-sm text-text-secondary transition-colors duration-standard ease-standard hover:bg-white/[0.05] hover:text-text-primary"
            >
              <ExternalLink size={14} /> Open source
            </a>
          ) : null}
        </div>
      </div>
    </Dialog>
  );
}
