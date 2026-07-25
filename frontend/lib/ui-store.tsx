"use client";

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
} from "react";

type Theme = "dark" | "light";
export type ContextTab = "citations" | "recommended" | "insights";

interface PanelState {
  left: boolean; // true = expanded
  right: boolean;
}

interface UiContextValue {
  theme: Theme;
  toggleTheme: () => void;
  panels: PanelState;
  togglePanel: (side: "left" | "right") => void;
  readingMode: boolean;
  setReadingMode: (value: boolean) => void;
  focusMode: boolean;
  setFocusMode: (value: boolean) => void;
  commandPaletteOpen: boolean;
  setCommandPaletteOpen: (value: boolean) => void;
  activeContextTab: ContextTab;
  setActiveContextTab: (tab: ContextTab) => void;
}

const UiContext = createContext<UiContextValue | null>(null);

const STORAGE_KEY = "aethercv.ui-prefs";

interface StoredPrefs {
  theme: Theme;
  panels: PanelState;
}

function loadPrefs(): StoredPrefs {
  if (typeof window === "undefined") {
    return { theme: "dark", panels: { left: true, right: true } };
  }
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return { theme: "dark", panels: { left: true, right: true } };
    const parsed = JSON.parse(raw) as StoredPrefs;
    return {
      theme: parsed.theme === "light" ? "light" : "dark",
      panels: {
        left: parsed.panels?.left ?? true,
        right: parsed.panels?.right ?? true,
      },
    };
  } catch {
    return { theme: "dark", panels: { left: true, right: true } };
  }
}

export function UiProvider({ children }: { children: React.ReactNode }) {
  const [theme, setTheme] = useState<Theme>("dark");
  const [panels, setPanels] = useState<PanelState>({ left: true, right: true });
  const [readingMode, setReadingMode] = useState(false);
  const [focusMode, setFocusMode] = useState(false);
  const [commandPaletteOpen, setCommandPaletteOpen] = useState(false);
  const [priorPanels, setPriorPanels] = useState<PanelState | null>(null);
  const [activeContextTab, setActiveContextTab] = useState<ContextTab>("citations");

  useEffect(() => {
    const prefs = loadPrefs();
    setTheme(prefs.theme);
    setPanels(prefs.panels);
  }, []);

  useEffect(() => {
    document.documentElement.classList.remove("dark", "light");
    document.documentElement.classList.add(theme);
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify({ theme, panels }));
  }, [theme, panels]);

  const toggleTheme = useCallback(() => {
    setTheme((t) => (t === "dark" ? "light" : "dark"));
  }, []);

  const togglePanel = useCallback((side: "left" | "right") => {
    setPanels((p) => ({ ...p, [side]: !p[side] }));
  }, []);

  const handleSetFocusMode = useCallback(
    (value: boolean) => {
      if (value) {
        setPriorPanels(panels);
        setPanels({ left: false, right: false });
      } else if (priorPanels) {
        setPanels(priorPanels);
      }
      setFocusMode(value);
    },
    [panels, priorPanels]
  );

  // Global keyboard shortcuts that affect UI-only state live here so every
  // screen inside the shell gets them for free.
  useEffect(() => {
    function onKeyDown(e: KeyboardEvent) {
      const isMeta = e.metaKey || e.ctrlKey;
      if (isMeta && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setCommandPaletteOpen((v) => !v);
      } else if (isMeta && e.key === ".") {
        e.preventDefault();
        handleSetFocusMode(!focusMode);
      } else if (isMeta && e.key.toLowerCase() === "r") {
        e.preventDefault();
        setReadingMode((v) => !v);
      } else if (!isMeta && e.key === "[") {
        togglePanel("left");
      } else if (!isMeta && e.key === "]") {
        togglePanel("right");
      }
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [focusMode, handleSetFocusMode, togglePanel]);

  const value = useMemo<UiContextValue>(
    () => ({
      theme,
      toggleTheme,
      panels,
      togglePanel,
      readingMode,
      setReadingMode,
      focusMode,
      setFocusMode: handleSetFocusMode,
      commandPaletteOpen,
      setCommandPaletteOpen,
      activeContextTab,
      setActiveContextTab,
    }),
    [
      theme,
      toggleTheme,
      panels,
      togglePanel,
      readingMode,
      focusMode,
      handleSetFocusMode,
      commandPaletteOpen,
      activeContextTab,
    ]
  );

  return <UiContext.Provider value={value}>{children}</UiContext.Provider>;
}

export function useUi() {
  const ctx = useContext(UiContext);
  if (!ctx) throw new Error("useUi must be used within a UiProvider");
  return ctx;
}
