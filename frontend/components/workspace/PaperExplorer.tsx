"use client";

import { useMemo, useState } from "react";
import { LayoutGrid, Share2 } from "lucide-react";
import { useThread } from "@/lib/thread-context";
import { EvidenceCard } from "@/components/evidence/EvidenceCard";
import { PreviewModal } from "@/components/evidence/PreviewModal";
import type { EvidenceRecord } from "@/lib/types";
import { cn } from "@/lib/utils";

function keyFor(record: EvidenceRecord): string {
  return (record.paper_id || record.arxiv_id || record.id || record.title || JSON.stringify(record)).toString();
}

export function PaperExplorer() {
  const { turns } = useThread();
  const [view, setView] = useState<"grid" | "relationship">("grid");
  const [preview, setPreview] = useState<EvidenceRecord | null>(null);

  const { papers, edges } = useMemo(() => {
    const byKey = new Map<string, EvidenceRecord>();
    const edgeSet = new Map<string, [string, string]>();

    for (const turn of turns) {
      const evidence = [...turn.citations, ...turn.recommendedPapers];
      const keys: string[] = [];
      for (const record of evidence) {
        const key = keyFor(record);
        if (!byKey.has(key)) byKey.set(key, record);
        keys.push(key);
      }
      for (let i = 0; i < keys.length; i += 1) {
        for (let j = i + 1; j < keys.length; j += 1) {
          const edgeKey = [keys[i], keys[j]].sort().join("::");
          edgeSet.set(edgeKey, [keys[i], keys[j]]);
        }
      }
    }
    return { papers: Array.from(byKey.entries()), edges: Array.from(edgeSet.values()) };
  }, [turns]);

  return (
    <div className="animate-fade-in-up mx-auto max-w-5xl px-6 py-10 sm:px-10">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <p className="text-eyebrow">Evidence overview</p>
          <h1 className="mt-1.5 font-serif text-display-md text-text-primary">Paper Explorer</h1>
          <p className="mt-1.5 text-body-sm text-text-secondary">
            Every paper that has surfaced as evidence in this thread so far.
          </p>
        </div>
        <div className="flex items-center gap-1 rounded-md border border-border-hairline bg-surface-card p-1 shadow-elevation-1">
          <button
            onClick={() => setView("grid")}
            className={cn(
              "flex items-center gap-1.5 rounded-sm px-2.5 py-1.5 text-body-sm transition-colors duration-standard ease-standard",
              view === "grid"
                ? "bg-white/[0.07] text-text-primary"
                : "text-text-tertiary hover:text-text-secondary"
            )}
          >
            <LayoutGrid size={14} /> Grid
          </button>
          <button
            onClick={() => setView("relationship")}
            className={cn(
              "flex items-center gap-1.5 rounded-sm px-2.5 py-1.5 text-body-sm transition-colors duration-standard ease-standard",
              view === "relationship"
                ? "bg-white/[0.07] text-text-primary"
                : "text-text-tertiary hover:text-text-secondary"
            )}
          >
            <Share2 size={14} /> Relationship
          </button>
        </div>
      </div>

      {papers.length === 0 ? (
        <div className="mt-12 rounded-md border border-dashed border-border-hairline bg-surface-card/40 py-16 text-center">
          <p className="text-body-md text-text-tertiary">
            No evidence has surfaced yet in this thread — ask a question to populate the explorer.
          </p>
        </div>
      ) : view === "grid" ? (
        <div className="mt-8 grid grid-cols-1 gap-4 sm:grid-cols-2">
          {papers.map(([key, record]) => (
            <EvidenceCard
              key={key}
              record={record}
              role="recommendation"
              onExpand={() => setPreview(record)}
            />
          ))}
        </div>
      ) : (
        <RelationshipView
          papers={papers}
          edges={edges}
          onSelect={(key) => {
            const match = papers.find(([k]) => k === key);
            if (match) setPreview(match[1]);
          }}
        />
      )}

      {papers.length > 0 ? (
        <p className="mt-6 text-body-sm leading-relaxed text-text-tertiary">
          Papers that appeared together in this research — an on-device grouping, not a rendering
          of server-side retrieval internals.
        </p>
      ) : null}

      <PreviewModal record={preview} open={preview !== null} onClose={() => setPreview(null)} />
    </div>
  );
}

function RelationshipView({
  papers,
  edges,
  onSelect,
}: {
  papers: [string, EvidenceRecord][];
  edges: [string, string][];
  onSelect: (key: string) => void;
}) {
  const size = 560;
  const center = size / 2;
  const radius = size / 2 - 70;

  const positions = useMemo(() => {
    const map = new Map<string, { x: number; y: number }>();
    papers.forEach(([key], i) => {
      const angle = (2 * Math.PI * i) / Math.max(papers.length, 1) - Math.PI / 2;
      map.set(key, {
        x: center + radius * Math.cos(angle),
        y: center + radius * Math.sin(angle),
      });
    });
    return map;
  }, [papers, center, radius]);

  return (
    <div className="edge-highlight mt-8 flex justify-center rounded-lg border border-border-hairline bg-surface-raised p-6 shadow-elevation-1">
      <svg viewBox={`0 0 ${size} ${size}`} className="h-[480px] w-full max-w-[560px]" aria-hidden="true">
        <defs>
          <radialGradient id="explorer-glow" cx="50%" cy="50%" r="60%">
            <stop offset="0%" stopColor="#4A3FCF" stopOpacity="0.12" />
            <stop offset="100%" stopColor="#4A3FCF" stopOpacity="0" />
          </radialGradient>
        </defs>
        <circle cx={center} cy={center} r={radius + 60} fill="url(#explorer-glow)" />
        {edges.map(([a, b], i) => {
          const pa = positions.get(a);
          const pb = positions.get(b);
          if (!pa || !pb) return null;
          return (
            <line
              key={i}
              x1={pa.x}
              y1={pa.y}
              x2={pb.x}
              y2={pb.y}
              stroke="#8B6FF0"
              strokeOpacity={0.22}
              strokeWidth={1}
            />
          );
        })}
        {papers.map(([key, record]) => {
          const p = positions.get(key);
          if (!p) return null;
          const title = (record.title || record.paper_id || "Untitled") as string;
          return (
            <g
              key={key}
              className="cursor-pointer transition-opacity duration-standard ease-standard hover:opacity-80"
              onClick={() => onSelect(key)}
              tabIndex={0}
              role="button"
              aria-label={title}
            >
              <circle cx={p.x} cy={p.y} r={13} fill="#8B6FF0" fillOpacity={0.12} />
              <circle cx={p.x} cy={p.y} r={7} fill="#8B6FF0" fillOpacity={0.92} />
              <title>{title}</title>
            </g>
          );
        })}
      </svg>
    </div>
  );
}
