import { Badge } from "@/components/ui/Badge";

export function EvidenceVerification() {
  return (
    <section className="border-t border-border-hairline py-20 sm:py-28">
      <div className="mx-auto max-w-landing px-6">
        <div className="animate-fade-in-up mx-auto max-w-2xl text-center">
          <p className="text-eyebrow">How evidence is verified</p>
          <h2 className="mt-3 font-serif text-display-md text-text-primary text-balance">
            Every answer tells you how well-supported it is.
          </h2>
          <p className="mt-4 text-body-md leading-relaxed text-text-secondary">
            Each answer carries a grounded/low-confidence indicator and a confidence figure,
            calculated from how directly the retrieved evidence supports the claims made. Color
            never carries that meaning alone — the badge always pairs an icon with plain text, so
            you can tell at a glance whether to trust an answer outright or dig into its sources
            first.
          </p>
        </div>
        <div className="edge-highlight mx-auto mt-9 flex max-w-md flex-wrap items-center justify-center gap-3 rounded-md border border-border-hairline bg-surface-card p-5 shadow-elevation-1">
          <Badge tone="grounded">Grounded</Badge>
          <span className="font-mono text-mono-sm text-text-tertiary">confidence 92%</span>
          <span className="font-mono text-mono-sm text-text-tertiary">0.8s</span>
          <Badge tone="caution">Low confidence</Badge>
        </div>
      </div>
    </section>
  );
}
