import Link from "next/link";

export function FinalCta() {
  return (
    <section className="relative overflow-hidden bg-accent-signal py-20 text-center sm:py-24">
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 opacity-40"
        style={{
          background:
            "radial-gradient(circle at 50% 0%, rgba(255,255,255,0.18) 0%, rgba(255,255,255,0) 55%)",
        }}
      />
      <div className="relative mx-auto max-w-xl px-6">
        <h2 className="font-serif text-display-lg text-white text-balance">
          Ask your next question with the evidence attached.
        </h2>
        <Link
          href="/signup"
          className="mt-8 inline-block rounded-md bg-white px-7 py-3.5 font-sans text-body-md font-medium text-[#1a1730] shadow-elevation-1 transition-all duration-standard ease-standard hover:-translate-y-0.5 hover:shadow-elevation-2 active:scale-[0.97] active:duration-micro"
        >
          Sign up
        </Link>
      </div>
    </section>
  );
}
