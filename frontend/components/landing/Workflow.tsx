import { Badge } from "@/components/ui/Badge";
import { Bookmark, ExternalLink } from "lucide-react";

const BEATS = [
  {
    title: "Ask",
    copy: "Type a real question about an architecture, a benchmark, or a comparison.",
  },
  {
    title: "Read a grounded answer",
    copy: "The answer streams in as typeset prose, with a confidence and grounding indicator.",
  },
  {
    title: "Follow the citations",
    copy: "Click any citation marker to see exactly which paper and passage support that claim.",
  },
  {
    title: "Save what matters",
    copy: "Keep papers in a local collection you can return to, device-side.",
  },
];

export function Workflow() {
  return (
    <section id="how-it-works" className="border-t border-border-hairline py-20 sm:py-28">
      <div className="mx-auto max-w-landing px-6">
        <div className="animate-fade-in-up mx-auto max-w-xl text-center">
          <p className="text-eyebrow">From question to research</p>
          <h2 className="mt-3 font-serif text-display-md text-text-primary text-balance">
            One flow, four beats.
          </h2>
        </div>

        <div className="mt-12 grid gap-5 sm:grid-cols-2 lg:grid-cols-4">
          {BEATS.map((beat, i) => (
            <div
              key={beat.title}
              className="flex flex-col rounded-md border border-border-hairline bg-surface-card p-5 shadow-elevation-1 edge-highlight transition-all duration-standard ease-standard hover:-translate-y-0.5 hover:border-accent-violet/25 hover:shadow-elevation-2"
            >
              <span className="flex h-7 w-7 items-center justify-center rounded-full bg-accent-violet/10 font-mono text-mono-sm text-accent-violet">
                {i + 1}
              </span>
              <h3 className="mt-3.5 font-serif text-body-lg text-text-primary">{beat.title}</h3>
              <p className="mt-2 flex-1 text-body-sm leading-relaxed text-text-secondary">{beat.copy}</p>
              <div className="mt-4 border-t border-border-hairline pt-3.5">
                {i === 1 ? (
                  <div className="flex items-center gap-2">
                    <Badge tone="grounded">Grounded</Badge>
                    <span className="font-mono text-mono-sm text-text-tertiary">92%</span>
                  </div>
                ) : i === 2 ? (
                  <span className="font-mono text-mono-sm text-accent-blue">[1] [2]</span>
                ) : i === 3 ? (
                  <Bookmark size={15} className="text-text-tertiary" strokeWidth={1.75} />
                ) : (
                  <ExternalLink size={15} className="text-text-tertiary" strokeWidth={1.75} />
                )}
              </div>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}
