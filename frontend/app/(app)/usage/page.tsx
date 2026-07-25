"use client";

import { useEffect, useState } from "react";
import { api, ApiError } from "@/lib/api";
import { useAuth } from "@/lib/auth-context";
import { CardSkeleton } from "@/components/ui/Skeleton";
import { displayOr } from "@/lib/utils";

function humanizeKey(key: string): string {
  return key
    .replace(/_/g, " ")
    .replace(/\b\w/g, (c) => c.toUpperCase());
}

export default function UsagePage() {
  const { token, handleUnauthorized } = useAuth();
  const [usage, setUsage] = useState<Record<string, unknown> | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!token) return;
    api.usage
      .me(token)
      .then(setUsage)
      .catch((err) => {
        if (err instanceof ApiError && err.status === 401) handleUnauthorized();
        else setError("Usage couldn't be loaded right now.");
      });
  }, [token, handleUnauthorized]);

  const entries = usage ? Object.entries(usage) : [];
  const simpleEntries = entries.filter(
    ([, v]) => typeof v === "string" || typeof v === "number" || typeof v === "boolean"
  );
  const complexEntries = entries.filter(
    ([, v]) => typeof v !== "string" && typeof v !== "number" && typeof v !== "boolean"
  );

  return (
    <div className="animate-fade-in-up mx-auto max-w-3xl px-6 py-10 sm:px-10">
      <h1 className="font-serif text-display-md text-text-primary">Usage</h1>
      <p className="mt-1.5 text-body-sm leading-relaxed text-text-secondary">
        Your own account activity — nothing about the platform, other users, or infrastructure
        appears here.
      </p>

      {error ? (
        <p className="mt-8 text-body-sm text-state-danger">{error}</p>
      ) : usage === null ? (
        <div className="mt-8 grid gap-4 sm:grid-cols-2">
          <CardSkeleton />
          <CardSkeleton />
        </div>
      ) : entries.length === 0 ? (
        <p className="mt-10 text-body-sm text-text-tertiary">No usage data is available yet.</p>
      ) : (
        <>
          {simpleEntries.length > 0 ? (
            <div className="mt-8 grid gap-4 sm:grid-cols-2">
              {simpleEntries.map(([key, value]) => (
                <div
                  key={key}
                  className="rounded-md border border-border-hairline bg-surface-card p-4 shadow-elevation-1 edge-highlight transition-all duration-standard ease-standard hover:-translate-y-0.5 hover:shadow-elevation-2"
                >
                  <p className="text-eyebrow">{humanizeKey(key)}</p>
                  <p className="mt-1.5 font-mono text-display-md text-text-primary">
                    {displayOr(value)}
                  </p>
                </div>
              ))}
            </div>
          ) : null}

          {complexEntries.length > 0 ? (
            <div className="mt-6 space-y-3">
              {complexEntries.map(([key, value]) => (
                <div key={key} className="rounded-md border border-border-hairline bg-surface-card p-4 shadow-elevation-1">
                  <p className="text-eyebrow">{humanizeKey(key)}</p>
                  <pre className="mt-2.5 overflow-x-auto font-mono text-mono-sm leading-relaxed text-text-secondary">
                    {JSON.stringify(value, null, 2)}
                  </pre>
                </div>
              ))}
            </div>
          ) : null}
        </>
      )}
    </div>
  );
}
