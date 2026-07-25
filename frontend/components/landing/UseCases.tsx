const USE_CASES = [
  {
    role: "CV / ML researcher",
    query: '"Which papers actually support each side of the CLIP vs. BLIP comparison?"',
    copy: "Get an answer with distinct, checkable citations per claim — not one blended paragraph.",
  },
  {
    role: "Grad student, new to a subfield",
    query: '"What is a vision transformer, and what work did it build on?"',
    copy: "A clear explanation alongside a visible lineage of the related and prior work it came from.",
  },
  {
    role: "Engineer doing a lit review",
    query: '"What are the tradeoffs across everything benchmarked on ImageNet-21k?"',
    copy: "A synthesized comparison you can save to a collection and return to later.",
  },
];

export function UseCases() {
  return (
    <section className="border-t border-border-hairline py-20 sm:py-28">
      <div className="mx-auto max-w-landing px-6">
        <div className="animate-fade-in-up mx-auto max-w-xl text-center">
          <p className="text-eyebrow">Built for how research actually happens</p>
        </div>
        <div className="mt-12 grid gap-5 sm:grid-cols-3">
          {USE_CASES.map((uc) => (
            <div
              key={uc.role}
              className="rounded-md border border-border-hairline bg-surface-card p-5 shadow-elevation-1 edge-highlight transition-all duration-standard ease-standard hover:-translate-y-0.5 hover:border-accent-violet/25 hover:shadow-elevation-2"
            >
              <p className="font-sans text-body-sm font-medium text-accent-violet">{uc.role}</p>
              <p className="mt-3 font-serif text-body-md italic leading-[1.5] text-text-primary/90">
                {uc.query}
              </p>
              <p className="mt-3 text-body-sm leading-relaxed text-text-secondary">{uc.copy}</p>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}
