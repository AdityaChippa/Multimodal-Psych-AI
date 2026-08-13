"use client";
/**
 * Session run history, powering /history.
 *
 * Supabase is used when configured, otherwise runs are kept in memory for the
 * session. Both paths are behind the same interface, so the page never branches
 * on whether a database exists — an unset key degrades the feature, it does not
 * disable the page.
 */
import type { RunRecord } from "./types";

const url = process.env.NEXT_PUBLIC_SUPABASE_URL;
const key = process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY;

let memory: RunRecord[] = [];
const listeners = new Set<(runs: RunRecord[]) => void>();

export const supabaseEnabled = () => Boolean(url && key);

async function client() {
  if (!supabaseEnabled()) return null;
  const { createClient } = await import("@supabase/supabase-js");
  return createClient(url as string, key as string);
}

function emit() {
  const snapshot = [...memory];
  listeners.forEach((listener) => listener(snapshot));
}

export function subscribe(listener: (runs: RunRecord[]) => void): () => void {
  listeners.add(listener);
  listener([...memory]);
  return () => { listeners.delete(listener); };
}

export async function recordRun(run: Omit<RunRecord, "id" | "at">): Promise<RunRecord> {
  const record: RunRecord = { ...run, id: crypto.randomUUID(), at: Date.now() };
  memory = [record, ...memory].slice(0, 200);
  emit();

  const supabase = await client();
  if (supabase) {
    // A failed insert must not lose the run: it is already in memory and the
    // page has rendered it. The database is an enhancement, not the source.
    try { await supabase.from("predictions").insert(record); } catch { /* ignore */ }
  }
  return record;
}

export async function loadRuns(): Promise<RunRecord[]> {
  const supabase = await client();
  if (supabase) {
    try {
      const { data } = await supabase.from("predictions").select("*").order("at", { ascending: false }).limit(200);
      if (data?.length) { memory = data as RunRecord[]; emit(); }
    } catch { /* fall through to memory */ }
  }
  return [...memory];
}

/** Aggregate stats computed live across the session's runs. */
export function aggregate(runs: RunRecord[]) {
  if (!runs.length) return null;
  const distribution: Record<string, number> = {};
  let confidenceSum = 0;
  const weightSums: Record<string, number> = {};
  let weightCount = 0;
  let agreements = 0;
  let agreementPairs = 0;

  for (const run of runs) {
    distribution[run.predicted] = (distribution[run.predicted] ?? 0) + 1;
    confidenceSum += run.confidence;
    if (run.modalityWeights) {
      weightCount += 1;
      for (const [name, value] of Object.entries(run.modalityWeights)) {
        weightSums[name] = (weightSums[name] ?? 0) + value;
      }
    }
  }

  // Branch agreement: how often two consecutive runs on different pages landed
  // on the same class. A rough signal, and labelled as such on the page.
  for (let i = 1; i < runs.length; i += 1) {
    if (runs[i].page !== runs[i - 1].page) {
      agreementPairs += 1;
      if (runs[i].predicted === runs[i - 1].predicted) agreements += 1;
    }
  }

  return {
    total: runs.length,
    distribution,
    meanConfidence: confidenceSum / runs.length,
    meanWeights: weightCount
      ? Object.fromEntries(Object.entries(weightSums).map(([k, v]) => [k, v / weightCount]))
      : null,
    agreementRate: agreementPairs ? agreements / agreementPairs : null,
    liveShare: runs.filter((r) => r.live).length / runs.length,
  };
}
