"use client";

import { RequireAuth } from "@/components/app/RequireAuth";
import { AppNavRail } from "@/components/app/AppNavRail";
import { CommandPalette } from "@/components/workspace/CommandPalette";

export default function AppGroupLayout({ children }: { children: React.ReactNode }) {
  return (
    <RequireAuth>
      <div className="flex h-dvh w-full overflow-hidden bg-surface-base">
        <AppNavRail />
        <main className="flex-1 overflow-y-auto">{children}</main>
        <CommandPalette />
      </div>
    </RequireAuth>
  );
}
