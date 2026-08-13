"use client";
/**
 * /fusion — one input from each modality, combined.
 *
 * The modality donut shows the attention weights the model actually used. They
 * are not a post-hoc attribution: the same numbers performed the fusion. Omit a
 * modality and the weights redistribute to sum to 1 over what remains.
 */
import { useCallback, useEffect, useState } from "react";
import { getGallery } from "@/lib/artifacts";
import { predictFusion } from "@/lib/api";
import { getPreprocessing } from "@/lib/onnx";
import { recordRun } from "@/lib/history";
import { severityColor } from "@/lib/format";
import { BackendBadge, useBackend } from "@/components/BackendStatus";
import { Empty, Gauge, ProbabilityBars, Reveal, Spinner, StressBadge } from "@/components/ui";
import type { SampleGallery } from "@/lib/types";

const MODALITY_COLOR: Record<string, string> = {
  numeric: "#0A0A0A", speech: "#2F4FE0", facial: "#6B6B6B",
};

export default function FusionPage() {
  const backend = useBackend();
  const [gallery, setGallery] = useState<SampleGallery | null>(null);
  const [config, setConfig] = useState<any>(null);
  const [numericRow, setNumericRow] = useState<number | null>(null);
  const [facialIndex, setFacialIndex] = useState<number | null>(null);
  const [speechIndex, setSpeechIndex] = useState<number | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<any>(null);

  useEffect(() => {
    getGallery().then((g) => {
      setGallery(g);
      if (g?.numeric.length) setNumericRow(0);
      if (g?.facial.length) setFacialIndex(g.facial[0].index);
      if (g?.speech.length) setSpeechIndex(g.speech[0].index);
    });
    getPreprocessing().then((p) => setConfig(p.numeric)).catch(() => {});
  }, []);

  const run = useCallback(async () => {
    if (!gallery) return;
    setBusy(true); setError(null);
    try {
      const payload: any = {};
      if (numericRow !== null && gallery.numeric[numericRow]) {
        payload.features = gallery.numeric[numericRow].features;
      }
      if (facialIndex !== null) payload.facial_sample_index = facialIndex;
      if (speechIndex !== null) payload.speech_sample_index = speechIndex;

      const response = await predictFusion(payload);
      setResult(response);
      await recordRun({
        page: "fusion", predicted: response.predicted_class, confidence: response.confidence,
        scores: Object.fromEntries(Object.entries(response.scores ?? {}).map(
          ([k, v]: [string, any]) => [k, v.display])),
        modalityWeights: response.modality_weights, live: true,
      });
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }, [gallery, numericRow, facialIndex, speechIndex]);

  const truth = numericRow !== null ? gallery?.numeric[numericRow] : null;

  return (
    <div className="mx-auto max-w-[1200px] px-6 py-12">
      <Reveal>
        <p className="label">All three objectives</p>
        <h1 className="text-headline mt-3">Multimodal fusion</h1>
        <p className="mt-4 max-w-readable text-sm leading-relaxed text-muted">
          Gated cross-modal attention over the three frozen branch embeddings. The weights
          below are the fusion mechanism and the explanation at once — the same numbers that
          produced the prediction.
        </p>
        <div className="mt-4"><BackendBadge state={backend} /></div>
      </Reveal>

      {backend === "demo" && (
        <div className="panel mt-8 p-5 text-sm leading-relaxed">
          Fusion inference requires the PyTorch backend, which is not reachable. Set{" "}
          <code className="font-mono text-xs">NEXT_PUBLIC_BACKEND_URL</code> and start it with{" "}
          <code className="font-mono text-xs">uvicorn backend.main:app --port 7860</code>.
          The ablation table on the Results page shows fused performance from the training run.
        </div>
      )}

      <div className="mt-10 grid gap-8 lg:grid-cols-[1fr_1.2fr]">
        <div className="panel space-y-5 p-5">
          <p className="label">Compose a participant</p>

          <div>
            <label className="label mb-1 block">Numeric row</label>
            <select className="w-full border border-hairline bg-surface px-2 py-1.5 font-mono text-xs"
              value={numericRow ?? ""} onChange={(e) => setNumericRow(e.target.value === "" ? null : Number(e.target.value))}>
              <option value="">— omit —</option>
              {gallery?.numeric.map((row, i) => (
                <option key={row.index} value={i}>row {row.index} · {row.true_class.replace(/_/g, " ")}</option>
              ))}
            </select>
          </div>

          <div>
            <label className="label mb-1 block">Facial sample</label>
            <select className="w-full border border-hairline bg-surface px-2 py-1.5 font-mono text-xs"
              value={facialIndex ?? ""} onChange={(e) => setFacialIndex(e.target.value === "" ? null : Number(e.target.value))}>
              <option value="">— omit —</option>
              {gallery?.facial.map((item) => (
                <option key={item.index} value={item.index}>{item.emotion} · #{item.index}</option>
              ))}
            </select>
            {facialIndex !== null && gallery && (
              // eslint-disable-next-line @next/next/no-img-element
              <img alt="selected face" className="mt-2 h-20 w-20 border border-hairline object-cover"
                src={`/artifacts/${gallery.facial.find((f) => f.index === facialIndex)?.file ?? ""}`} />
            )}
          </div>

          <div>
            <label className="label mb-1 block">Speech clip</label>
            <select className="w-full border border-hairline bg-surface px-2 py-1.5 font-mono text-xs"
              value={speechIndex ?? ""} onChange={(e) => setSpeechIndex(e.target.value === "" ? null : Number(e.target.value))}>
              <option value="">— omit —</option>
              {gallery?.speech.map((item) => (
                <option key={item.index} value={item.index}>{item.emotion} · actor {item.actor}</option>
              ))}
            </select>
          </div>

          <button onClick={run} disabled={busy || backend !== "live"}
            className="w-full border border-ink px-4 py-2.5 font-mono text-xs uppercase tracking-wider hover:bg-ink hover:text-canvas disabled:opacity-40">
            {busy ? "fusing…" : "Run fusion"}
          </button>

          <p className="text-xs leading-relaxed text-muted">
            Omitting a modality masks it out of the attention softmax, so the remaining
            weights still sum to 1 and describe only what was used.
          </p>
        </div>

        <div className="space-y-6">
          {busy && <div className="panel p-6"><Spinner label="fusing modalities" /></div>}
          {error && <div className="panel border-severity-severe p-5 text-sm">{error}</div>}
          {!busy && !result && !error && <Empty title="No fused prediction yet" hint="choose inputs and run" />}

          {result && !busy && (
            <>
              <div className="panel p-6">
                <div className="flex items-start justify-between gap-4">
                  <div>
                    <p className="label">Fused classification</p>
                    <p className="mt-2 text-title">{result.predicted_class.replace(/_/g, " ")}</p>
                    {truth && (
                      <p className="mt-1 font-mono text-[10px] uppercase tracking-wider text-muted">
                        numeric row&apos;s true class: {truth.true_class.replace(/_/g, " ")}
                      </p>
                    )}
                  </div>
                  <StressBadge label={result.predicted_class} confidence={result.confidence} />
                </div>
                <div className="mt-6">
                  <ProbabilityBars names={result.class_names} values={result.probabilities}
                    mapping={Object.fromEntries(result.class_names.map((c: string) => [c, c]))} />
                </div>
                <p className="mt-4 font-mono text-[10px] uppercase tracking-wider text-muted">
                  calibrated · temperature {Number(result.temperature).toFixed(3)}
                </p>
              </div>

              <div className="panel p-6">
                <p className="label mb-4">Modality attention (Objective 3)</p>
                <div className="flex flex-wrap items-center gap-8">
                  <Donut weights={result.modality_weights} used={result.modalities_used} />
                  <div className="space-y-2">
                    {Object.entries(result.modality_weights as Record<string, number>).map(([name, value]) => (
                      <div key={name} className="flex items-center gap-2">
                        <span className="h-2.5 w-2.5" style={{ background: MODALITY_COLOR[name] }} />
                        <span className="font-mono text-xs">{name}</span>
                        <span className="num ml-auto text-xs">{(value * 100).toFixed(1)}%</span>
                        {!result.modalities_used[name] && (
                          <span className="label ml-1">omitted</span>
                        )}
                      </div>
                    ))}
                  </div>
                </div>
                <p className="mt-5 max-w-readable text-xs leading-relaxed text-muted">
                  {result.note}
                </p>
              </div>

              {result.scores && config && (
                <div className="panel space-y-5 p-6">
                  <p className="label">Severity scores</p>
                  {Object.entries(result.scores as Record<string, any>).map(([name, entry]) => (
                    <Gauge key={name} label={name} value={entry.display}
                      min={entry.range[0]} max={entry.range[1]} />
                  ))}
                  {truth && (
                    <p className="font-mono text-[10px] uppercase tracking-wider text-muted">
                      true: {Object.entries(truth.true_scores).map(([k, v]) => `${k.split("_")[0]} ${v.toFixed(0)}`).join(" · ")}
                    </p>
                  )}
                </div>
              )}

              {result.branches && Object.keys(result.branches).length > 0 && (
                <div className="panel p-6">
                  <p className="label mb-3">Per-branch outputs</p>
                  <div className="space-y-3">
                    {Object.entries(result.branches as Record<string, any>).map(([name, branch]) => (
                      <div key={name} className="border-t border-hairline pt-2">
                        <p className="font-mono text-xs">{name}</p>
                        <p className="mt-1 font-mono text-[11px] text-muted">
                          {branch.predicted_emotion
                            ? `${branch.predicted_emotion} → ${branch.stress_level} (${(branch.confidence * 100).toFixed(1)}%)`
                            : `${branch.class_names?.[branch.probabilities.indexOf(Math.max(...branch.probabilities))] ?? "—"}`}
                        </p>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  );
}

/** Modality weight donut, drawn as SVG arcs from the raw alpha values. */
function Donut({ weights, used }: { weights: Record<string, number>; used: Record<string, boolean> }) {
  const entries = Object.entries(weights);
  const radius = 52, stroke = 18, circumference = 2 * Math.PI * radius;
  let offset = 0;
  return (
    <svg viewBox="0 0 140 140" className="h-36 w-36" role="img" aria-label="modality attention weights">
      <g transform="translate(70,70) rotate(-90)">
        {entries.map(([name, value]) => {
          const length = value * circumference;
          const element = (
            <circle key={name} r={radius} fill="none" strokeWidth={stroke}
              stroke={used[name] === false ? "#E5E4E0" : MODALITY_COLOR[name]}
              strokeDasharray={`${length} ${circumference - length}`}
              strokeDashoffset={-offset} />
          );
          offset += length;
          return element;
        })}
      </g>
      <text x="70" y="74" textAnchor="middle"
        className="fill-ink font-mono text-[10px] uppercase tracking-wider">alpha</text>
    </svg>
  );
}
