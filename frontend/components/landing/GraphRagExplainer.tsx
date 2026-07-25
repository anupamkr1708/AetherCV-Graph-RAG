export function GraphRagExplainer() {
  return (
    <section className="border-t border-border-hairline py-20 sm:py-28">
      <div className="mx-auto grid max-w-landing gap-12 px-6 md:grid-cols-2 md:items-center">
        <div className="animate-fade-in-up">
          <p className="text-eyebrow">Why it's structural, not just similar</p>
          <h2 className="mt-3 font-serif text-display-md text-text-primary text-balance">
            Dense search finds similar wording. AetherCV also follows structure.
          </h2>
          <p className="mt-4 text-body-md leading-relaxed text-text-secondary">
            A plain semantic search matches phrasing — it can miss the paper that matters simply
            because it doesn&rsquo;t use the words you did. AetherCV also follows the
            relationships between papers: what cites what, what extends what, and what shares a
            benchmark. That structural layer is what lets an answer surface the right prior work
            even when the wording doesn&rsquo;t line up.
          </p>
        </div>
        <div className="edge-highlight relative rounded-lg border border-border-hairline bg-surface-raised p-8 shadow-elevation-1">
          <div
            aria-hidden="true"
            className="pointer-events-none absolute inset-0 rounded-lg opacity-40"
            style={{
              background:
                "radial-gradient(circle at 50% 30%, rgba(74,63,207,0.14) 0%, rgba(74,63,207,0) 60%)",
            }}
          />
          <svg viewBox="0 0 320 240" className="relative mx-auto h-auto w-full max-w-sm" aria-hidden="true">
            <defs>
              <linearGradient id="graphrag-edge" x1="0" y1="0" x2="1" y2="1">
                <stop offset="0%" stopColor="#4A3FCF" />
                <stop offset="100%" stopColor="#5E86D6" />
              </linearGradient>
            </defs>
            {[
              [60, 40, 160, 100],
              [160, 100, 260, 50],
              [160, 100, 120, 190],
              [160, 100, 240, 190],
              [60, 40, 120, 190],
            ].map(([x1, y1, x2, y2], i) => (
              <line key={i} x1={x1} y1={y1} x2={x2} y2={y2} stroke="url(#graphrag-edge)" strokeWidth={1.2} opacity={0.55} />
            ))}
            {[
              [60, 40, 5, "#5E86D6"],
              [160, 100, 8, "#8B6FF0"],
              [260, 50, 5, "#5E86D6"],
              [120, 190, 5, "#5E86D6"],
              [240, 190, 5, "#5E86D6"],
            ].map(([cx, cy, r, fill], i) => (
              <circle key={i} cx={cx as number} cy={cy as number} r={r as number} fill={fill as string} />
            ))}
          </svg>
          <p className="relative mt-4 text-center text-body-sm leading-relaxed text-text-tertiary">
            An illustrative view of how a question connects to related work — not a rendering of
            the retrieval system itself.
          </p>
        </div>
      </div>
    </section>
  );
}
