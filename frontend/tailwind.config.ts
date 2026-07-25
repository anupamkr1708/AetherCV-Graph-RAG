import type { Config } from "tailwindcss";

const config: Config = {
  darkMode: "class",
  content: [
    "./app/**/*.{ts,tsx}",
    "./components/**/*.{ts,tsx}",
    "./lib/**/*.{ts,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        surface: {
          base: "var(--surface-base)",
          raised: "var(--surface-raised)",
          card: "var(--surface-card)",
          "card-hover": "var(--surface-card-hover)",
          overlay: "var(--surface-overlay)",
        },
        border: {
          hairline: "var(--border-hairline)",
        },
        text: {
          primary: "var(--text-primary)",
          secondary: "var(--text-secondary)",
          tertiary: "var(--text-tertiary)",
        },
        accent: {
          indigo: "var(--accent-indigo)",
          violet: "var(--accent-violet)",
          blue: "var(--accent-blue)",
        },
        state: {
          grounded: "var(--state-grounded)",
          caution: "var(--state-caution)",
          danger: "var(--state-danger)",
        },
      },
      fontFamily: {
        serif: ["var(--font-newsreader)", "Georgia", "serif"],
        sans: ["var(--font-plex-sans)", "system-ui", "sans-serif"],
        mono: ["var(--font-plex-mono)", "ui-monospace", "monospace"],
      },
      fontSize: {
        "display-xl": ["2.75rem", { lineHeight: "1.15" }],
        "display-lg": ["2.125rem", { lineHeight: "1.2" }],
        "display-md": ["1.625rem", { lineHeight: "1.3" }],
        "body-lg": ["1.125rem", { lineHeight: "1.65" }],
        "body-md": ["1rem", { lineHeight: "1.6" }],
        "body-sm": ["0.875rem", { lineHeight: "1.5" }],
        "mono-md": ["0.9375rem", { lineHeight: "1.5" }],
        "mono-sm": ["0.8125rem", { lineHeight: "1.4" }],
      },
      spacing: {
        "1.5x": "4px",
        "3x": "12px",
      },
      borderRadius: {
        sm: "6px",
        md: "10px",
        lg: "16px",
      },
      backgroundImage: {
        "accent-signal":
          "linear-gradient(135deg, #4A3FCF 0%, #8B6FF0 55%, #5E86D6 100%)",
      },
      transitionTimingFunction: {
        standard: "cubic-bezier(0.2, 0.8, 0.2, 1)",
        orchestrated: "cubic-bezier(0.16, 1, 0.3, 1)",
      },
      transitionDuration: {
        micro: "100ms",
        standard: "180ms",
        panel: "240ms",
        orchestrated: "420ms",
      },
      boxShadow: {
        "elevation-1":
          "inset 0 1px 0 rgba(255,255,255,0.06), 0 4px 12px rgba(0,0,0,0.28)",
        "elevation-2":
          "inset 0 1px 0 rgba(255,255,255,0.06), 0 12px 32px rgba(0,0,0,0.4)",
        "elevation-0": "none",
        "glow-violet":
          "0 1px 1px rgba(0,0,0,0.2), 0 10px 30px -8px rgba(139,111,240,0.45)",
        "glow-violet-sm":
          "0 1px 1px rgba(0,0,0,0.18), 0 6px 18px -6px rgba(139,111,240,0.4)",
      },
      maxWidth: {
        landing: "1200px",
      },
      keyframes: {
        shimmer: {
          "0%": { backgroundPosition: "-200% 0" },
          "100%": { backgroundPosition: "200% 0" },
        },
        "caret-blink": {
          "0%, 45%": { opacity: "1" },
          "50%, 95%": { opacity: "0" },
          "100%": { opacity: "1" },
        },
        drift: {
          "0%, 100%": { transform: "translate(0px, 0px)" },
          "50%": { transform: "translate(14px, -10px)" },
        },
        "fade-in": {
          from: { opacity: "0" },
          to: { opacity: "1" },
        },
        "fade-in-up": {
          from: { opacity: "0", transform: "translateY(6px)" },
          to: { opacity: "1", transform: "translateY(0)" },
        },
        "scale-fade-in": {
          from: { opacity: "0", transform: "scale(0.96)" },
          to: { opacity: "1", transform: "scale(1)" },
        },
        "overlay-in": {
          from: { opacity: "0" },
          to: { opacity: "1" },
        },
        "toast-in": {
          "0%": { opacity: "0", transform: "translateY(14px) scale(0.98)" },
          "60%": { opacity: "1", transform: "translateY(-2px) scale(1.005)" },
          "100%": { opacity: "1", transform: "translateY(0) scale(1)" },
        },
        "pulse-ring": {
          "0%": { boxShadow: "0 0 0 0 rgba(139,111,240,0.45)" },
          "70%": { boxShadow: "0 0 0 8px rgba(139,111,240,0)" },
          "100%": { boxShadow: "0 0 0 0 rgba(139,111,240,0)" },
        },
      },
      animation: {
        shimmer: "shimmer 2.8s ease-in-out infinite",
        "caret-blink": "caret-blink 1.06s step-end infinite",
        drift: "drift 14s ease-in-out infinite",
        "fade-in": "fade-in 0.4s ease-out",
        "fade-in-up": "fade-in-up 0.36s cubic-bezier(0.16, 1, 0.3, 1)",
        "scale-fade-in": "scale-fade-in 0.18s cubic-bezier(0.2, 0.8, 0.2, 1)",
        "overlay-in": "overlay-in 0.18s ease-out",
        "toast-in": "toast-in 0.42s cubic-bezier(0.16, 1, 0.3, 1)",
        "pulse-ring": "pulse-ring 1.1s cubic-bezier(0.16, 1, 0.3, 1)",
      },
    },
  },
  plugins: [],
};

export default config;
