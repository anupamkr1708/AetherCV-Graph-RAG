import { CheckCircle2, AlertTriangle, XCircle } from "lucide-react";
import { cn } from "@/lib/utils";

type Tone = "grounded" | "caution" | "danger" | "neutral";

const toneStyles: Record<Tone, string> = {
  grounded: "text-state-grounded bg-state-grounded/10 border-state-grounded/25",
  caution: "text-state-caution bg-state-caution/10 border-state-caution/25",
  danger: "text-state-danger bg-state-danger/10 border-state-danger/25",
  neutral: "text-text-secondary bg-white/[0.04] border-border-hairline",
};

const toneIcons: Record<Tone, typeof CheckCircle2 | null> = {
  grounded: CheckCircle2,
  caution: AlertTriangle,
  danger: XCircle,
  neutral: null,
};

export function Badge({
  tone = "neutral",
  children,
  className,
}: {
  tone?: Tone;
  children: React.ReactNode;
  className?: string;
}) {
  const Icon = toneIcons[tone];
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1.5 rounded-full border px-2.5 py-[3px] font-sans text-body-sm leading-5 shadow-[inset_0_1px_0_rgba(255,255,255,0.05)]",
        toneStyles[tone],
        className
      )}
    >
      {Icon ? <Icon size={12.5} strokeWidth={2} className="shrink-0" /> : null}
      {children}
    </span>
  );
}
