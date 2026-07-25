import { Quote } from "lucide-react";

export function Testimonials() {
  /*
   * placeholder: replace with real testimonials once available.
   * No names or quotes are fabricated here — these three slots are
   * structural only, ready to be filled in when real feedback exists.
   */
  const placeholders = [1, 2, 3];

  return (
    <section className="border-t border-border-hairline py-20 sm:py-28">
      <div className="mx-auto max-w-landing px-6">
        <div className="animate-fade-in-up mx-auto max-w-xl text-center">
          <p className="text-eyebrow">From researchers using AetherCV</p>
        </div>
        <div className="mt-12 grid gap-5 sm:grid-cols-3">
          {placeholders.map((i) => (
            <div
              key={i}
              className="flex h-40 flex-col items-center justify-center gap-2.5 rounded-md border border-dashed border-border-hairline bg-surface-card/40 p-5 text-center"
            >
              <Quote size={16} className="text-text-tertiary/60" strokeWidth={1.5} />
              <p className="text-body-sm leading-relaxed text-text-tertiary">
                Testimonial coming soon — reserved for a researcher&rsquo;s real feedback.
              </p>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}
