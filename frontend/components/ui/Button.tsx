"use client";

import { forwardRef } from "react";
import { cn } from "@/lib/utils";

type Variant = "primary" | "secondary" | "ghost" | "danger-ghost";
type Size = "sm" | "md" | "lg";

interface ButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: Variant;
  size?: Size;
}

const base =
  "inline-flex items-center justify-center gap-2 font-sans font-medium tracking-[0.01em] transition-[background-color,box-shadow,color,filter,transform] duration-standard ease-standard active:scale-[0.97] active:duration-micro disabled:opacity-45 disabled:pointer-events-none whitespace-nowrap select-none";

const variants: Record<Variant, string> = {
  primary:
    "bg-accent-signal text-white shadow-elevation-1 hover:shadow-glow-violet hover:brightness-[1.06]",
  secondary:
    "bg-surface-card border border-border-hairline text-text-primary hover:bg-surface-card-hover hover:border-white/[0.14]",
  ghost:
    "bg-transparent text-text-secondary hover:text-text-primary hover:bg-white/[0.05]",
  "danger-ghost": "bg-transparent text-state-danger hover:bg-state-danger/[0.08]",
};

const sizes: Record<Size, string> = {
  sm: "text-body-sm px-3 py-1.5 rounded-sm",
  md: "text-body-md px-4 py-2.5 rounded-md",
  lg: "text-body-lg px-6 py-3 rounded-md",
};

export const Button = forwardRef<HTMLButtonElement, ButtonProps>(
  ({ className, variant = "secondary", size = "md", ...props }, ref) => {
    return (
      <button
        ref={ref}
        className={cn(base, variants[variant], sizes[size], className)}
        {...props}
      />
    );
  }
);
Button.displayName = "Button";
