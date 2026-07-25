import { cn } from "@/lib/utils";

export function Skeleton({ className }: { className?: string }) {
  return <div className={cn("shimmer-bg animate-shimmer rounded-sm", className)} />;
}

export function AnswerSkeleton() {
  return (
    <div className="space-y-4 py-2">
      <Skeleton className="h-3 w-24" />
      <Skeleton className="h-7 w-3/4" />
      <div className="space-y-2 pt-2">
        <Skeleton className="h-4 w-full" />
        <Skeleton className="h-4 w-full" />
        <Skeleton className="h-4 w-5/6" />
        <Skeleton className="h-4 w-2/3" />
      </div>
    </div>
  );
}

export function CardSkeleton() {
  return (
    <div className="rounded-md border border-border-hairline bg-surface-card p-4 space-y-3">
      <Skeleton className="h-4 w-2/3" />
      <Skeleton className="h-3 w-1/2" />
      <Skeleton className="h-3 w-full" />
    </div>
  );
}
