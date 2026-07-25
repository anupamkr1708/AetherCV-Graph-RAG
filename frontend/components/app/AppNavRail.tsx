"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { BookMarked, Gauge, History, Plus, Settings } from "lucide-react";
import { cn } from "@/lib/utils";
import { ConstellationMark } from "@/components/landing/ConstellationMark";

const ITEMS = [
  { href: "/research", label: "New research", icon: Plus },
  { href: "/history", label: "History", icon: History },
  { href: "/collections", label: "Collections", icon: BookMarked },
  { href: "/usage", label: "Usage", icon: Gauge },
  { href: "/settings", label: "Settings", icon: Settings },
];

export function AppNavRail() {
  const pathname = usePathname();

  return (
    <nav
      aria-label="Main navigation"
      className="flex w-14 shrink-0 flex-col items-center gap-1.5 border-r border-border-hairline bg-surface-raised py-4"
    >
      <Link
        href="/"
        className="mb-4 flex items-center justify-center transition-transform duration-standard ease-standard hover:scale-105"
        aria-label="AetherCV home"
      >
        <ConstellationMark size={20} />
      </Link>
      {ITEMS.map((item) => {
        const active =
          item.href === "/research"
            ? pathname === "/research" || pathname.startsWith("/research/")
            : pathname === item.href;
        return (
          <Link
            key={item.href}
            href={item.href}
            title={item.label}
            aria-label={item.label}
            className={cn(
              "relative flex h-10 w-10 items-center justify-center rounded-sm transition-colors duration-standard ease-standard",
              active
                ? "bg-accent-violet/10 text-accent-violet"
                : "text-text-tertiary hover:bg-white/[0.05] hover:text-text-primary"
            )}
          >
            <span
              aria-hidden="true"
              className={cn(
                "absolute left-0 top-1/2 w-[2px] -translate-y-1/2 rounded-full bg-accent-violet transition-all duration-standard ease-standard",
                active ? "h-5 opacity-100" : "h-0 opacity-0"
              )}
            />
            <item.icon size={17} strokeWidth={1.6} />
          </Link>
        );
      })}
    </nav>
  );
}
