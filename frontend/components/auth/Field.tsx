"use client";

import { forwardRef } from "react";
import { cn } from "@/lib/utils";

interface FieldProps extends React.InputHTMLAttributes<HTMLInputElement> {
  label: string;
  error?: string;
}

export const Field = forwardRef<HTMLInputElement, FieldProps>(
  ({ label, error, className, id, ...props }, ref) => {
    return (
      <div className="space-y-1.5">
        <label htmlFor={id} className="block font-sans text-body-sm text-text-secondary">
          {label}
        </label>
        <input
          ref={ref}
          id={id}
          className={cn(
            "w-full rounded-sm border border-border-hairline bg-surface-raised px-3.5 py-2.5 font-sans text-body-md text-text-primary placeholder:text-text-tertiary transition-all duration-standard ease-standard focus:border-accent-violet/35 focus:shadow-glow-violet-sm focus:outline-none",
            error && "border-state-danger/50",
            className
          )}
          {...props}
        />
        {error ? <p className="text-body-sm text-state-danger">{error}</p> : null}
      </div>
    );
  }
);
Field.displayName = "Field";
