import type { Config } from "tailwindcss";

const config: Config = {
  content: [
    "./src/pages/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/components/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/app/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  theme: {
    extend: {
      fontFamily: {
        display: ["var(--font-display)", "system-ui", "sans-serif"],
        sans: ["var(--font-sans)", "system-ui", "sans-serif"],
        devanagari: ["var(--font-devanagari)", "var(--font-sans)", "sans-serif"],
        mono: ["var(--font-mono)", "ui-monospace", "monospace"],
      },
      colors: {
        paper: "var(--bg-paper)",
        card: "var(--surface-card)",
        well: "var(--surface-well)",
        ink: "var(--ink-primary)",
        muted: "var(--ink-muted)",
        stage: "var(--stage-dark)",
        "stage-elevated": "var(--stage-elevated)",
        rec: "var(--accent-rec)",
        ready: "var(--accent-ready)",
        amber: "var(--accent-amber)",
      },
      boxShadow: {
        clay: "0 14px 32px -12px rgba(24, 23, 21, 0.12), 0 3px 8px -2px rgba(24, 23, 21, 0.06), inset 0 2px 3px rgba(255, 255, 255, 0.88), inset 0 -2px 5px rgba(24, 23, 21, 0.06)",
        "clay-sm": "0 8px 18px -8px rgba(24, 23, 21, 0.12), 0 2px 5px rgba(24, 23, 21, 0.05), inset 0 1.5px 2px rgba(255, 255, 255, 0.85), inset 0 -1.5px 3px rgba(24, 23, 21, 0.06)",
        glass: "0 12px 32px -10px rgba(24, 23, 21, 0.16), 0 2px 6px rgba(24, 23, 21, 0.06)",
      },
    },
  },
  plugins: [],
};

export default config;
