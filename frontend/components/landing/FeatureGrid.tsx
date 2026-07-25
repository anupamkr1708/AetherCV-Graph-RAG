import { BookMarked, GitCompare, Keyboard, Network, Sparkles, Waypoints } from "lucide-react";

const FEATURES = [
  {
    icon: Sparkles,
    title: "Streamed, grounded answers",
    copy: "Answers stream in as typeset prose with a live grounded/confidence indicator, not a wall of text you have to fact-check yourself.",
  },
  {
    icon: Waypoints,
    title: "Citation exploration",
    copy: "Click any citation to trace it back to the paper and passage it comes from, with a satisfying visual thread from claim to source.",
  },
  {
    icon: Network,
    title: "Paper relationship view",
    copy: "See which papers surfaced together as evidence across a thread, laid out as an explorable graph.",
  },
  {
    icon: GitCompare,
    title: "Side-by-side comparison",
    copy: "Select two or three papers from an answer's evidence and compare them attribute by attribute.",
  },
  {
    icon: Keyboard,
    title: "Keyboard-first workflow",
    copy: "A command palette and a full shortcut set make AetherCV fast to drive without ever touching the mouse.",
  },
  {
    icon: BookMarked,
    title: "Local research collections",
    copy: "Save papers to a collection that lives on your device, ready whenever you come back to a thread.",
  },
];

export function FeatureGrid() {
  return (
    <section className="border-t border-border-hairline py-20 sm:py-28">
      <div className="mx-auto max-w-landing px-6">
        <div className="animate-fade-in-up mx-auto max-w-xl text-center">
          <p className="text-eyebrow">What's built in</p>
          <h2 className="mt-3 font-serif text-display-md text-text-primary text-balance">
            Everything a literature review actually needs.
          </h2>
        </div>
        <div className="mt-12 grid gap-5 sm:grid-cols-2 lg:grid-cols-3">
          {FEATURES.map((f) => (
            <div
              key={f.title}
              className="rounded-md border border-border-hairline bg-surface-card p-5 shadow-elevation-1 edge-highlight transition-all duration-standard ease-standard hover:-translate-y-0.5 hover:border-accent-violet/25 hover:shadow-elevation-2"
            >
              <div className="flex h-9 w-9 items-center justify-center rounded-md bg-accent-violet/10">
                <f.icon size={17} className="text-accent-violet" strokeWidth={1.6} />
              </div>
              <h3 className="mt-3.5 font-serif text-body-lg text-text-primary">{f.title}</h3>
              <p className="mt-2 text-body-sm leading-relaxed text-text-secondary">{f.copy}</p>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}
