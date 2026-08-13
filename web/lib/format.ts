import type { CIValue, StressClass } from "./types";

export const SEVERITY_ORDER: StressClass[] = ["Healthy", "Mild_Stress", "Moderate_Stress", "Severe_Stress"];

/** Desaturated clinical ramp — information, not alarm. */
export const SEVERITY_COLOR: Record<string, string> = {
  Healthy: "#4A7C59",
  Mild_Stress: "#C9A227",
  Moderate_Stress: "#C1642E",
  Severe_Stress: "#A32E2E",
};

export const severityColor = (label: string) => SEVERITY_COLOR[label] ?? "#6B6B6B";
export const prettyClass = (label: string) => label.replace(/_/g, " ");

export function fmt(value: number | null | undefined, decimals = 4): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return value.toFixed(decimals);
}

export function pct(value: number | null | undefined, decimals = 1): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return `${(value * 100).toFixed(decimals)}%`;
}

/** Render a bootstrap interval as `0.7123 [0.6890, 0.7355]`. */
export function fmtCI(ci: CIValue | undefined, decimals = 4): string {
  if (!ci || Number.isNaN(ci.point)) return "—";
  return `${fmt(ci.point, decimals)} [${fmt(ci.lower, decimals)}, ${fmt(ci.upper, decimals)}]`;
}

/**
 * Two intervals that overlap are not distinguishable at this sample size.
 * Used so the site never presents an unresolvable gap as an improvement.
 */
export function ciOverlap(a?: CIValue, b?: CIValue): boolean {
  if (!a || !b) return true;
  return !(a.upper < b.lower || b.upper < a.lower);
}

export const timeAgo = (timestamp: number): string => {
  const seconds = Math.max(0, Math.round((Date.now() - timestamp) / 1000));
  if (seconds < 60) return `${seconds}s ago`;
  if (seconds < 3600) return `${Math.round(seconds / 60)}m ago`;
  return `${Math.round(seconds / 3600)}h ago`;
};
