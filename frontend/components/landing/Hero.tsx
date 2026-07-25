import Link from "next/link";
import { ConstellationBackground } from "./ConstellationBackground";
import { ExampleAnswer } from "./ExampleAnswer";

export function Hero() {
  return (
    <section className="relative overflow-hidden pb-20 pt-40 sm:pb-28 sm:pt-48">
      <ConstellationBackground />
      <div className="relative mx-auto max-w-landing px-6">
        <div className="mx-auto max-w-3xl text-center">
          <h1 className="animate-fade-in-up font-serif text-display-xl text-text-primary text-balance">
            A research partner that shows its evidence, not just an answer.
          </h1>
          <p
            className="animate-fade-in-up mx-auto mt-5 max-w-xl text-body-lg text-text-secondary [animation-delay:80ms] [animation-fill-mode:backwards]"
          >
            AetherCV reads computer vision literature the way a careful colleague would —
            following what cites what, what extends what, and what actually supports each claim.
          </p>
          <div
            className="animate-fade-in-up mt-8 flex flex-wrap items-center justify-center gap-3 [animation-delay:160ms] [animation-fill-mode:backwards]"
          >
            <Link
              href="/signup"
              className="rounded-md bg-accent-signal px-6 py-3 font-sans text-body-md font-medium text-white shadow-elevation-1 transition-all duration-standard ease-standard active:scale-[0.97] hover:shadow-glow-violet hover:brightness-[1.06]"
            >
              Start researching
            </Link>
            <Link
              href="/login"
              className="rounded-md border border-border-hairline bg-surface-card px-6 py-3 font-sans text-body-md text-text-primary transition-all duration-standard ease-standard active:scale-[0.97] hover:border-white/[0.14] hover:bg-surface-card-hover"
            >
              Log in
            </Link>
          </div>
        </div>

        <div className="animate-fade-in-up mx-auto mt-16 max-w-2xl [animation-delay:260ms] [animation-fill-mode:backwards]">
          <ExampleAnswer />
        </div>
      </div>
    </section>
  );
}
