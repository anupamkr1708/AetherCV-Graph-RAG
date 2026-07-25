"use client";

import { useState } from "react";
import { PanelRightClose, Quote, Sparkles, Waypoints } from "lucide-react";
import type { ThreadTurn, EvidenceRecord } from "@/lib/types";
import { useUi, type ContextTab } from "@/lib/ui-store";
import { useCitationReveal } from "@/lib/citation-reveal-context";
import { EvidenceCard } from "@/components/evidence/EvidenceCard";
import { PreviewModal } from "@/components/evidence/PreviewModal";
import { CardSkeleton } from "@/components/ui/Skeleton";
import { cn } from "@/lib/utils";

const TABS: { id: ContextTab; label: string; icon: typeof Quote }[] = [
  { id: "citations", label: "Citations", icon: Quote },
  { id: "recommended", label: "Recommended", icon: Waypoints },
  { id: "insights", label: "Insights", icon: Sparkles },
];

function EmptyPanelState({ icon: Icon, children }: { icon: typeof Quote; children: React.ReactNode }) {
  return (
    <div className="flex flex-col items-center gap-2.5 px-4 pt-12 text-center">
      <Icon size={18} className="text-text-tertiary/70" strokeWidth={1.5} />
      <p className="text-body-sm leading-relaxed text-text-tertiary">{children}</p>
    </div>
  );
}

export function ContextPanel({ turn }: { turn: ThreadTurn | null }) {
  const { panels, togglePanel, activeContextTab, setActiveContextTab } = useUi();
  const { pulseKey } = useCitationReveal();
  const [previewRecord, setPreviewRecord] = useState<EvidenceRecord | null>(null);

  if (!panels.right) {
    return (
      <div className="flex w-12 flex-col items-center border-l border-border-hairline bg-surface-raised py-4">
        <button
          onClick={() => togglePanel("right")}
          aria-label="Expand context panel"
          className="rounded-sm p-2 text-text-tertiary transition-colors duration-standard ease-standard hover:bg-white/[0.05] hover:text-text-primary"
        >
          <PanelRightClose size={16} className="rotate-180" />
        </button>
      </div>
    );
  }

  const isLoading = turn?.status === "streaming";
  const activeIndex = TABS.findIndex((t) => t.id === activeContextTab);

  return (
    <aside className="flex w-[320px] shrink-0 flex-col border-l border-border-hairline bg-surface-raised transition-all duration-panel ease-standard">
      <div className="flex items-center border-b border-border-hairline pl-1 pr-2">
        <div className="relative flex flex-1">
          {TABS.map((tab) => (
            <button
              key={tab.id}
              onClick={() => setActiveContextTab(tab.id)}
              className={cn(
                "flex flex-1 items-center justify-center gap-1.5 px-2 py-3 font-sans text-body-sm transition-colors duration-standard ease-standard",
                activeContextTab === tab.id
                  ? "text-text-primary"
                  : "text-text-tertiary hover:text-text-secondary"
              )}
            >
              <tab.icon size={13} strokeWidth={1.75} className="shrink-0" />
              <span className="hidden sm:inline">{tab.label}</span>
            </button>
          ))}
          <span
            aria-hidden="true"
            className="absolute bottom-0 h-[2px] w-1/3 rounded-full bg-accent-violet transition-transform duration-standard ease-standard"
            style={{ transform: `translateX(${activeIndex * 100}%)` }}
          />
        </div>
        <button
          onClick={() => togglePanel("right")}
          aria-label="Collapse context panel"
          className="ml-1 shrink-0 rounded-sm p-2 text-text-tertiary transition-colors duration-standard ease-standard hover:bg-white/[0.05] hover:text-text-primary"
        >
          <PanelRightClose size={16} />
        </button>
      </div>

      <div className="flex-1 overflow-y-auto p-3">
        {!turn ? (
          <EmptyPanelState icon={Sparkles}>
            Ask a question to see grounded citations, related papers, and pulled-out insights
            here.
          </EmptyPanelState>
        ) : isLoading ? (
          <div className="space-y-3">
            <CardSkeleton />
            <CardSkeleton />
          </div>
        ) : activeContextTab === "citations" ? (
          turn.citations.length === 0 ? (
            <EmptyPanelState icon={Quote}>
              No citations were returned for this answer.
            </EmptyPanelState>
          ) : (
            <div className="space-y-3">
              {turn.citations.map((record, i) => (
                <div key={`${turn.id}-citation-${i}`} data-citation-card={`${turn.id}-${i + 1}`}>
                  <EvidenceCard
                    record={record}
                    role="citation"
                    highlighted={pulseKey === `${turn.id}-${i + 1}`}
                    onExpand={() => setPreviewRecord(record)}
                  />
                </div>
              ))}
            </div>
          )
        ) : activeContextTab === "recommended" ? (
          turn.recommendedPapers.length === 0 ? (
            <EmptyPanelState icon={Waypoints}>
              No related papers were recommended for this answer.
            </EmptyPanelState>
          ) : (
            <div className="space-y-3">
              {turn.recommendedPapers.map((record, i) => (
                <EvidenceCard
                  key={`${turn.id}-rec-${i}`}
                  record={record}
                  role="recommendation"
                  onExpand={() => setPreviewRecord(record)}
                />
              ))}
            </div>
          )
        ) : turn.insights.length === 0 ? (
          <EmptyPanelState icon={Sparkles}>
            No standalone insights were pulled out for this answer.
          </EmptyPanelState>
        ) : (
          <ul className="space-y-3">
            {turn.insights.map((insight, i) => (
              <li
                key={`${turn.id}-insight-${i}`}
                className="rounded-md border border-border-hairline bg-surface-card p-4 font-serif text-body-md italic leading-[1.55] text-text-primary/90 shadow-elevation-1"
              >
                {insight}
              </li>
            ))}
          </ul>
        )}
      </div>

      <PreviewModal
        record={previewRecord}
        open={previewRecord !== null}
        onClose={() => setPreviewRecord(null)}
      />
    </aside>
  );
}
