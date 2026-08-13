"use client";
/**
 * Demo-mode badge. The site must never break in front of a judge, so when the
 * backend is unreachable the affected pages fall back to precomputed results
 * and this states plainly that they are doing so.
 */
import { useEffect, useState } from "react";
import { backendConfigured, checkHealth, type BackendState } from "@/lib/api";

let cached: BackendState | null = null;

export function useBackend(): BackendState {
  const [state, setState] = useState<BackendState>(cached ?? "checking");
  useEffect(() => {
    if (cached) { setState(cached); return; }
    if (!backendConfigured()) { cached = "demo"; setState("demo"); return; }
    let alive = true;
    checkHealth().then((health) => {
      if (!alive) return;
      cached = health?.status === "ok" ? "live" : "demo";
      setState(cached);
    });
    return () => { alive = false; };
  }, []);
  return state;
}

export function BackendBadge({ state }: { state: BackendState }) {
  if (state === "checking") {
    return <span className="label">checking backend…</span>;
  }
  if (state === "live") {
    return (
      <span className="inline-flex items-center gap-2 label">
        <span className="h-1.5 w-1.5 bg-severity-healthy" aria-hidden /> live inference
      </span>
    );
  }
  return (
    <span
      className="inline-flex items-center gap-2 label"
      title="The inference backend is unreachable, so precomputed results from the test split are shown instead."
    >
      <span className="h-1.5 w-1.5 bg-severity-mild" aria-hidden /> demo mode — precomputed
    </span>
  );
}
