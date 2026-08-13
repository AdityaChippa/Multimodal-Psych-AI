import type { Config } from "tailwindcss";

/**
 * Palette and type scale are fixed by the design brief (section 8.2):
 * stark black-on-white, oversized display type, generous negative space,
 * one accent used sparingly, and a desaturated clinical severity ramp that
 * reads as information rather than alarm.
 */
const config: Config = {
  content: ["./app/**/*.{ts,tsx}", "./components/**/*.{ts,tsx}", "./lib/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        canvas: "#FAFAF9",
        surface: "#FFFFFF",
        ink: "#0A0A0A",
        muted: "#6B6B6B",
        hairline: "#E5E4E0",
        accent: "#2F4FE0",
        severity: {
          healthy: "#4A7C59",
          mild: "#C9A227",
          moderate: "#C1642E",
          severe: "#A32E2E",
        },
      },
      fontFamily: {
        sans: ["var(--font-grotesk)", "Inter", "Helvetica Neue", "Arial", "sans-serif"],
        mono: ["var(--font-mono)", "ui-monospace", "SFMono-Regular", "Menlo", "monospace"],
      },
      fontSize: {
        display: ["clamp(3rem, 9vw, 7.5rem)", { lineHeight: "0.94", letterSpacing: "-0.04em" }],
        headline: ["clamp(2rem, 4.5vw, 3.5rem)", { lineHeight: "1.02", letterSpacing: "-0.03em" }],
        title: ["clamp(1.25rem, 2vw, 1.75rem)", { lineHeight: "1.15", letterSpacing: "-0.02em" }],
      },
      maxWidth: { readable: "68ch" },
      transitionTimingFunction: { precise: "cubic-bezier(0.22, 1, 0.36, 1)" },
    },
  },
  plugins: [],
};
export default config;
