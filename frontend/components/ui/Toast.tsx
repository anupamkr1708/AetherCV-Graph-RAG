"use client";

import {
  createContext,
  useCallback,
  useContext,
  useMemo,
  useRef,
  useState,
} from "react";
import { CheckCircle2, Info, XCircle, X } from "lucide-react";
import { cn } from "@/lib/utils";

type ToastTone = "success" | "info" | "error";

interface ToastItem {
  id: string;
  title: string;
  description?: string;
  tone: ToastTone;
}

interface ToastContextValue {
  push: (toast: Omit<ToastItem, "id">) => void;
}

const ToastContext = createContext<ToastContextValue | null>(null);

const toneIcon: Record<ToastTone, typeof CheckCircle2> = {
  success: CheckCircle2,
  info: Info,
  error: XCircle,
};

const toneColor: Record<ToastTone, string> = {
  success: "text-state-grounded",
  info: "text-accent-blue",
  error: "text-state-danger",
};

export function ToastProvider({ children }: { children: React.ReactNode }) {
  const [toasts, setToasts] = useState<ToastItem[]>([]);
  const timers = useRef<Map<string, ReturnType<typeof setTimeout>>>(new Map());

  const dismiss = useCallback((id: string) => {
    setToasts((prev) => prev.filter((t) => t.id !== id));
    const timer = timers.current.get(id);
    if (timer) clearTimeout(timer);
    timers.current.delete(id);
  }, []);

  const push = useCallback(
    (toast: Omit<ToastItem, "id">) => {
      const id = crypto.randomUUID();
      setToasts((prev) => [...prev, { ...toast, id }]);
      const timer = setTimeout(() => dismiss(id), 4000);
      timers.current.set(id, timer);
    },
    [dismiss]
  );

  const value = useMemo(() => ({ push }), [push]);

  return (
    <ToastContext.Provider value={value}>
      {children}
      <div className="fixed bottom-6 right-6 z-[100] flex w-[336px] flex-col gap-2.5">
        {toasts.map((toast) => {
          const Icon = toneIcon[toast.tone];
          return (
            <div
              key={toast.id}
              onMouseEnter={() => {
                const timer = timers.current.get(toast.id);
                if (timer) clearTimeout(timer);
              }}
              onMouseLeave={() => {
                const timer = setTimeout(() => dismiss(toast.id), 2000);
                timers.current.set(toast.id, timer);
              }}
              className="animate-toast-in flex items-start gap-3 rounded-md border border-border-hairline bg-surface-card px-4 py-3.5 shadow-elevation-2 edge-highlight"
            >
              <Icon size={16} className={cn("mt-0.5 shrink-0", toneColor[toast.tone])} />
              <div className="min-w-0 flex-1">
                <p className="font-sans text-body-sm text-text-primary">{toast.title}</p>
                {toast.description ? (
                  <p className="mt-0.5 text-body-sm text-text-tertiary">{toast.description}</p>
                ) : null}
              </div>
              <button
                onClick={() => dismiss(toast.id)}
                className="rounded-sm p-0.5 text-text-tertiary transition-colors duration-standard ease-standard hover:text-text-primary"
                aria-label="Dismiss notification"
              >
                <X size={14} />
              </button>
            </div>
          );
        })}
      </div>
    </ToastContext.Provider>
  );
}

export function useToast() {
  const ctx = useContext(ToastContext);
  if (!ctx) throw new Error("useToast must be used within a ToastProvider");
  return ctx;
}
