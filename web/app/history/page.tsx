"use client";
/**
 * /history — every run in this session, with live aggregate statistics.
 *
 * Aggregates are computed from the runs themselves, not read from an artifact,
 * so the page genuinely reflects what was tested rather than what was trained.
 */
import { useEffect, useState } from "react";
import { aggregate, loadRuns, subscribe, supabaseEnabled } from "@/lib/history";
import { pct, prettyClass, severityColor, timeAgo } from "@/lib/format";
import { Empty, Reveal, Stat } from "@/components/ui";
import type { RunRecord } from "@/lib/types";

export default function HistoryPage() {
  const [runs, setRuns] = useState<RunRecord[]>([]);
  useEffect(() => {
    void loadRuns();
    return subscribe(setRuns);
  }, []);

  const stats = aggregate(runs);

  return (
    <div className="mx-auto max-w-[1200px] px-6 py-12">
      <Reveal>
        <p className="label">Session</p>
        <h1 className="text-headline mt-3">Run history</h1>
        <p className="mt-4 max-w-readable text-sm leading-relaxed text-muted">
          Every test performed in this session, with statistics computed live across them.
          {supabaseEnabled()
            ? " Runs are persisted to Supabase."
            : " Supabase is not configured, so runs are kept for this session only."}
        </p>
      </Reveal>

      {!stats ? (
        <div className="mt-10">
          <Empty title="No runs yet" hint="try the Facial, Speech, Numeric or Fusion pages" />
        </div>
      ) : (
        <>
          <div className="mt-10 grid gap-6 sm:grid-cols-2 lg:grid-cols-4">
            <Stat label="Total runs" value={stats.total} />
            <Stat label="Mean confidence" value={pct(stats.meanConfidence)} />
            <Stat label="Live inference" value={pct(stats.liveShare)}
              sub="the rest used precomputed results" />
            <Stat label="Branch agreement"
              value={stats.agreementRate === null ? "—" : pct(stats.agreementRate)}
              sub="consecutive runs on different pages agreeing" />
          </div>

          <div className="mt-10 grid gap-8 lg:grid-cols-2">
            <div className="panel p-6">
              <p className="label mb-4">Predicted class distribution</p>
              <div className="space-y-2">
                {Object.entries(stats.distribution).map(([label, count]) => (
                  <div key={label} className="grid grid-cols-[8rem_1fr_2.5rem] items-center gap-3">
                    <span className="font-mono text-[11px]">{prettyClass(label)}</span>
                    <div className="h-2 bg-hairline">
                      <div className="h-full" style={{
                        width: `${(count / stats.total) * 100}%`, background: severityColor(label),
                      }} />
                    </div>
                    <span className="num text-right text-xs">{count}</span>
                  </div>
                ))}
              </div>
            </div>

            {stats.meanWeights && (
              <div className="panel p-6">
                <p className="label mb-4">Mean modality attention across fusion runs</p>
                <div className="space-y-2">
                  {Object.entries(stats.meanWeights).map(([name, value]) => (
                    <div key={name} className="grid grid-cols-[6rem_1fr_3rem] items-center gap-3">
                      <span className="font-mono text-[11px]">{name}</span>
                      <div className="h-2 bg-hairline">
                        <div className="h-full bg-ink" style={{ width: `${value * 100}%` }} />
                      </div>
                      <span className="num text-right text-xs">{(value * 100).toFixed(1)}%</span>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>

          <div className="panel mt-8 overflow-x-auto">
            <table className="w-full min-w-[640px] text-left">
              <thead>
                <tr className="border-b border-hairline">
                  {["When", "Page", "Predicted", "Confidence", "Detail", "Mode"].map((h) => (
                    <th key={h} className="label px-4 py-3">{h}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {runs.map((run) => (
                  <tr key={run.id} className="border-b border-hairline last:border-0">
                    <td className="num px-4 py-2.5 text-xs text-muted">{timeAgo(run.at)}</td>
                    <td className="px-4 py-2.5 font-mono text-xs">{run.page}</td>
                    <td className="px-4 py-2.5">
                      <span className="font-mono text-xs" style={{ color: severityColor(run.predicted) }}>
                        {prettyClass(run.predicted)}
                      </span>
                    </td>
                    <td className="num px-4 py-2.5 text-xs">{pct(run.confidence)}</td>
                    <td className="px-4 py-2.5 font-mono text-xs text-muted">{run.detail ?? "—"}</td>
                    <td className="px-4 py-2.5 label">{run.live ? "live" : "demo"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </div>
  );
}
