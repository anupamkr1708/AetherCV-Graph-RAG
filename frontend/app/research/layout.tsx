"use client";

import { useAuth } from "@/lib/auth-context";
import { useUi } from "@/lib/ui-store";
import { ThreadProvider } from "@/lib/thread-context";
import { CitationRevealProvider } from "@/lib/citation-reveal-context";
import { ThreadRail } from "@/components/workspace/ThreadRail";
import { ContextPanel } from "@/components/workspace/ContextPanel";
import { TopBar } from "@/components/workspace/TopBar";
import { CommandPalette } from "@/components/workspace/CommandPalette";
import { AppNavRail } from "@/components/app/AppNavRail";
import { RequireAuth } from "@/components/app/RequireAuth";
import { useThread } from "@/lib/thread-context";
import { cn } from "@/lib/utils";

function WorkspaceChrome({ children }: { children: React.ReactNode }) {
  const { readingMode, focusMode } = useUi();
  const { turns, threadTitle } = useThread();
  const lastTurn = turns.length > 0 ? turns[turns.length - 1] : null;
  const dimSidePanels = readingMode || focusMode;

  return (
    <div className="flex h-dvh w-full overflow-hidden bg-surface-base">
      {!focusMode ? <AppNavRail /> : null}
      {!dimSidePanels ? <ThreadRail /> : null}
      <div className="flex min-w-0 flex-1 flex-col">
        <TopBar threadTitle={threadTitle} />
        <main
          className={cn(
            "flex-1 overflow-y-auto transition-all duration-panel ease-standard",
            readingMode && "mx-auto w-full max-w-[74ch]"
          )}
        >
          {children}
        </main>
      </div>
      {!dimSidePanels ? <ContextPanel turn={lastTurn} /> : null}
      <CommandPalette />
    </div>
  );
}

export default function ResearchLayout({ children }: { children: React.ReactNode }) {
  return (
    <RequireAuth>
      <ThreadProvider>
        <CitationRevealProvider>
          <WorkspaceChrome>{children}</WorkspaceChrome>
        </CitationRevealProvider>
      </ThreadProvider>
    </RequireAuth>
  );
}
