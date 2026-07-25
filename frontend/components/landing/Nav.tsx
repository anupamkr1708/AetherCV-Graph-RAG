"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { cn } from "@/lib/utils";
import { ConstellationMark } from "./ConstellationMark";

const LINKS = [
  { href: "#product", label: "Product" },
  { href: "#how-it-works", label: "How it works" },
  { href: "#pricing", label: "Pricing" },
];

export function Nav() {
  const [solid, setSolid] = useState(false);

  useEffect(() => {
    function onScroll() {
      setSolid(window.scrollY > 24);
    }
    onScroll();
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  }, []);

  return (
    <header
      className={cn(
        "fixed inset-x-0 top-0 z-50 transition-all duration-panel ease-standard",
        solid
          ? "border-b border-border-hairline bg-surface-raised/85 shadow-[0_1px_0_rgba(255,255,255,0.04)] backdrop-blur-lg"
          : "border-b border-transparent bg-transparent"
      )}
    >
      <div className="mx-auto flex h-16 max-w-landing items-center gap-8 px-6">
        <Link href="/" className="flex items-center gap-2.5 transition-opacity duration-standard hover:opacity-80">
          <ConstellationMark size={22} />
          <span className="font-serif text-body-lg text-text-primary">AetherCV</span>
        </Link>
        <nav className="hidden items-center gap-1 md:flex">
          {LINKS.map((link) => (
            <a
              key={link.href}
              href={link.href}
              className="group relative rounded-sm px-3 py-2 font-sans text-body-sm text-text-secondary transition-colors duration-standard ease-standard hover:text-text-primary"
            >
              {link.label}
              <span className="absolute inset-x-3 bottom-1 h-px origin-left scale-x-0 bg-accent-violet/60 transition-transform duration-standard ease-standard group-hover:scale-x-100" />
            </a>
          ))}
        </nav>
        <div className="ml-auto flex items-center gap-1.5">
          <Link
            href="/login"
            className="rounded-sm px-3.5 py-2 font-sans text-body-sm text-text-secondary transition-colors duration-standard ease-standard hover:text-text-primary"
          >
            Log in
          </Link>
          <Link
            href="/signup"
            className="rounded-md bg-accent-signal px-4 py-2 font-sans text-body-sm font-medium text-white shadow-elevation-1 transition-all duration-standard ease-standard hover:shadow-glow-violet-sm hover:brightness-[1.06]"
          >
            Sign up
          </Link>
        </div>
      </div>
    </header>
  );
}
