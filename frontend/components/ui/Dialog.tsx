"use client";

import { useEffect, useRef } from "react";
import { X } from "lucide-react";
import { cn } from "@/lib/utils";

export function Dialog({
  open,
  onClose,
  title,
  children,
  className,
}: {
  open: boolean;
  onClose: () => void;
  title?: string;
  children: React.ReactNode;
  className?: string;
}) {
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return;
    function onKeyDown(e: KeyboardEvent) {
      if (e.key === "Escape") onClose();
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, onClose]);

  if (!open) return null;

  return (
    <div
      className="animate-overlay-in fixed inset-0 z-[90] flex items-center justify-center bg-black/55 p-6 backdrop-blur-[2px]"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        ref={ref}
        role="dialog"
        aria-modal="true"
        aria-label={title}
        className={cn(
          "animate-scale-fade-in edge-highlight w-full max-w-lg rounded-lg border border-border-hairline bg-surface-overlay p-6 shadow-elevation-2 backdrop-blur-2xl",
          className
        )}
      >
        {title ? (
          <div className="mb-5 flex items-center justify-between gap-3">
            <h2 className="font-serif text-display-md text-text-primary text-balance">{title}</h2>
            <button
              onClick={onClose}
              aria-label="Close dialog"
              className="shrink-0 rounded-sm p-1.5 text-text-tertiary transition-colors duration-standard ease-standard hover:bg-white/[0.06] hover:text-text-primary"
            >
              <X size={17} />
            </button>
          </div>
        ) : null}
        {children}
      </div>
    </div>
  );
}
