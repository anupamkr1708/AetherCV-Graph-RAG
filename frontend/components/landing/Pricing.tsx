const TIERS = ["Individual", "Team", "Institution"];

export function Pricing() {
  return (
    <section id="pricing" className="border-t border-border-hairline py-20 sm:py-28">
      <div className="animate-fade-in-up mx-auto max-w-landing px-6 text-center">
        <p className="text-eyebrow">Pricing</p>
        <h2 className="mt-3 font-serif text-display-md text-text-primary text-balance">
          Coming soon
        </h2>
        <p className="mx-auto mt-3 max-w-md text-body-md leading-relaxed text-text-secondary">
          Plans and pricing aren&rsquo;t finalized yet. Sign up to be notified when they are.
        </p>
        <div className="mt-10 grid gap-5 sm:grid-cols-3">
          {TIERS.map((tier) => (
            <div
              key={tier}
              className="rounded-md border border-dashed border-border-hairline bg-surface-card/40 p-6 transition-colors duration-standard ease-standard hover:border-border-hairline"
            >
              <h3 className="font-serif text-body-lg text-text-primary">{tier}</h3>
              <p className="mt-2 font-mono text-mono-md text-text-tertiary">Pricing — coming soon</p>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}
