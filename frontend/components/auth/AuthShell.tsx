import { ConstellationMark } from "@/components/landing/ConstellationMark";
import Link from "next/link";

export function AuthShell({
  title,
  subtitle,
  children,
  footer,
}: {
  title: string;
  subtitle: string;
  children: React.ReactNode;
  footer: React.ReactNode;
}) {
  return (
    <div className="relative flex min-h-dvh items-center justify-center overflow-hidden bg-surface-base px-6">
      <div
        className="pointer-events-none absolute left-1/2 top-[-20%] h-[600px] w-[600px] -translate-x-1/2 rounded-full opacity-20 blur-3xl"
        style={{
          background:
            "radial-gradient(circle, rgba(74,63,207,0.35) 0%, rgba(139,111,240,0.1) 45%, rgba(10,11,16,0) 70%)",
        }}
      />
      <div className="relative w-full max-w-sm animate-fade-in-up">
        <Link
          href="/"
          className="mb-8 flex items-center justify-center gap-2 transition-opacity duration-standard hover:opacity-80"
        >
          <ConstellationMark size={22} />
          <span className="font-serif text-body-lg text-text-primary">AetherCV</span>
        </Link>
        <div className="edge-highlight rounded-lg border border-border-hairline bg-surface-raised p-7 shadow-elevation-2">
          <h1 className="font-serif text-display-md text-text-primary">{title}</h1>
          <p className="mt-1.5 text-body-sm text-text-secondary">{subtitle}</p>
          <div className="mt-6">{children}</div>
        </div>
        <p className="mt-5 text-center text-body-sm text-text-tertiary">{footer}</p>
      </div>
    </div>
  );
}
