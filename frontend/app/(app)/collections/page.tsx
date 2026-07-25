"use client";

import { useState } from "react";
import { BookmarkX } from "lucide-react";
import { useCollections } from "@/lib/collections";
import { EvidenceCard } from "@/components/evidence/EvidenceCard";
import { PreviewModal } from "@/components/evidence/PreviewModal";
import type { EvidenceRecord } from "@/lib/types";

export default function CollectionsPage() {
  const { items } = useCollections();
  const [preview, setPreview] = useState<EvidenceRecord | null>(null);

  return (
    <div className="animate-fade-in-up mx-auto max-w-3xl px-6 py-10 sm:px-10">
      <h1 className="font-serif text-display-md text-text-primary">Collections</h1>
      <p className="mt-1.5 text-body-sm leading-relaxed text-text-secondary">
        Papers you&rsquo;ve saved while reading answers. Saved here on this device only — nothing
        is synced to your account.
      </p>

      {items.length === 0 ? (
        <div className="mt-10 flex flex-col items-center gap-3 rounded-md border border-dashed border-border-hairline bg-surface-card/40 py-16 text-center">
          <BookmarkX size={20} className="text-text-tertiary/70" strokeWidth={1.5} />
          <p className="max-w-xs text-body-md leading-relaxed text-text-tertiary">
            Nothing saved yet. Look for the bookmark icon on any citation or recommended paper.
          </p>
        </div>
      ) : (
        <div className="mt-8 grid grid-cols-1 gap-4 sm:grid-cols-2">
          {items.map((item) => (
            <EvidenceCard
              key={item.key}
              record={item.record}
              role="recommendation"
              onExpand={() => setPreview(item.record)}
            />
          ))}
        </div>
      )}

      <PreviewModal record={preview} open={preview !== null} onClose={() => setPreview(null)} />
    </div>
  );
}
