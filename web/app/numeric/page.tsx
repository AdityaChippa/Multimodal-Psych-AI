"use client";
/**
 * /numeric — 18 sliders, prefilled from a selectable test-split row.
 *
 * Classification and regression run client-side via ONNX. The SHAP waterfall
 * needs TreeSHAP on LightGBM and therefore the backend; without it the
 * prediction still renders and the explanation panel says why it is absent.
 */
import { useCallback, useEffect, useMemo, useState } from "react";
import { getGallery, getShapGlobal } from "@/lib/artifacts";
import { predictNumeric } from "@/lib/api";
import { getPreprocessing, numericToTensor, runNumeric, softmaxArgmax } from "@/lib/onnx";
import { recordRun } from "@/lib/history";
import { BackendBadge, useBackend } from "@/components/BackendStatus";
import { Empty, Gauge, ProbabilityBars, Reveal, Spinner, StressBadge } from "@/components/ui";
import type { GalleryNumeric, ShapGlobal, Waterfall } from "@/lib/types";

export default function NumericPage() {
  const backend = useBackend();
  const [gallery, setGallery] = useState<GalleryNumeric[]>([]);
  const [config, setConfig] = useState<any>(null);
  const [shapGlobal, setShapGlobal] = useState<ShapGlobal | null>(null);
  const [values, setValues] = useState<Record<string, number>>({});
  const [ranges, setRanges] = useState<Record<string, [number, number]>>({});
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<any>(null);
  const [waterfall, setWaterfall] = useState<Waterfall | null>(null);

  useEffect(() => {
    getPreprocessing().then((p) => {
      setConfig(p.numeric);
      setValues(Object.fromEntries((p.numeric.base_features as string[]).map((f) => [f, p.numeric.medians[f]])));
    }).catch((e) => setError(String(e)));
    getGallery().then((g) => {
      const rows = g?.numeric ?? [];
      setGallery(rows);
      if (rows.length) {
        // Slider bounds come from the observed spread of the test rows, so the
        // controls cover the data's actual range rather than an invented one.
        const bounds: Record<string, [number, number]> = {};
        for (const feature of Object.keys(rows[0].features)) {
          const column = rows.map((r) => r.features[feature]);
          const lo = Math.min(...column), hi = Math.max(...column);
          const pad = (hi - lo) * 0.15 || 1;
          bounds[feature] = [lo - pad, hi + pad];
        }
        setRanges(bounds);
      }
    });
    getShapGlobal().then(setShapGlobal);
  }, []);

  const run = useCallback(async () => {
    if (!config) return;
    setBusy(true); setError(null);
    try {
      if (backend === "live") {
        const response = await predictNumeric(values);
        setResult({
          classNames: response.class_names, probabilities: response.probabilities,
          predicted: response.predicted_class, confidence: response.confidence,
          scores: Object.fromEntries(Object.entries(response.scores ?? {}).map(
            ([k, v]: [string, any]) => [k, v.display])),
          live: true,
        });
        setWaterfall(response.waterfall);
      } else {
        const { probabilities, scores } = await runNumeric(await numericToTensor(values));
        const list = Array.from(probabilities);
        const index = softmaxArgmax(list);
        const targets = config.regression_targets as string[];
        setResult({
          classNames: config.class_names, probabilities: list,
          predicted: config.class_names[index], confidence: list[index],
          scores: Object.fromEntries(targets.map((t, i) => {
            const [lo, hi] = config.regression_ranges[t];
            return [t, Math.min(hi, Math.max(lo, scores[i]))];
          })),
          live: false,
        });
        setWaterfall(null);
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }, [backend, config, values]);

  // Re-run automatically as sliders move — the page's claim is live inference.
  useEffect(() => {
    if (!config || !Object.keys(values).length) return;
    const timer = setTimeout(() => { void run(); }, 260);
    return () => clearTimeout(timer);
  }, [values, config, run]);

  useEffect(() => {
    if (result) {
      void recordRun({
        page: "numeric", predicted: result.predicted, confidence: result.confidence,
        scores: result.scores, live: result.live,
      });
    }
    // Only record when the prediction itself changes, not on every re-render.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [result?.predicted, result?.confidence]);

  const importance = useMemo(() => {
    if (!shapGlobal) return {};
    const map: Record<string, number> = {};
    shapGlobal.global.feature_names.forEach((n, i) => { map[n] = shapGlobal.global.mean_abs_shap[i]; });
    return map;
  }, [shapGlobal]);

  if (!config) {
    return (
      <div className="mx-auto max-w-[1200px] px-6 py-12">
        <Empty title="Preprocessing manifest not found"
          hint="run scripts/09_export_web_artifacts.py to generate models/preprocessing.json" />
      </div>
    );
  }

  const features = config.base_features as string[];

  return (
    <div className="mx-auto max-w-[1200px] px-6 py-12">
      <Reveal>
        <p className="label">Objectives 1 &amp; 2 · behavioural, acoustic, physiological</p>
        <h1 className="text-headline mt-3">Numeric indicators</h1>
        <p className="mt-4 max-w-readable text-sm leading-relaxed text-muted">
          Eighteen behavioural, facial-proxy, acoustic and physiological features. The three
          severity scores are the regression targets — they are never inputs to the
          classifier, because the label is recoverable from them.
        </p>
        <div className="mt-4"><BackendBadge state={backend} /></div>
      </Reveal>

      <div className="mt-10 grid gap-8 lg:grid-cols-[1.1fr_1fr]">
        <div className="panel p-5">
          <div className="mb-4 flex flex-wrap items-center gap-2">
            <p className="label mr-auto">Inputs</p>
            <select
              className="border border-hairline bg-surface px-2 py-1 font-mono text-xs"
              onChange={(e) => {
                const row = gallery[Number(e.target.value)];
                if (row) setValues({ ...row.features });
              }}
              defaultValue=""
            >
              <option value="" disabled>prefill from a test row…</option>
              {gallery.map((row, i) => (
                <option key={row.index} value={i}>
                  row {row.index} · {row.true_class.replace(/_/g, " ")}
                </option>
              ))}
            </select>
          </div>

          <div className="max-h-[32rem] space-y-3 overflow-auto pr-2">
            {features.map((feature) => {
              const [lo, hi] = ranges[feature] ?? [0, 100];
              const weight = importance[feature] ?? 0;
              const maxWeight = Math.max(...Object.values(importance), 1e-9);
              return (
                <div key={feature}>
                  <div className="flex items-baseline justify-between">
                    <span className="font-mono text-[11px]">{feature}</span>
                    <span className="num text-xs">{(values[feature] ?? 0).toFixed(2)}</span>
                  </div>
                  <input type="range" min={lo} max={hi} step={(hi - lo) / 200}
                    value={values[feature] ?? 0}
                    onChange={(e) => setValues((v) => ({ ...v, [feature]: Number(e.target.value) }))}
                    className="mt-1 w-full accent-ink" />
                  {weight > 0 && (
                    <div className="mt-0.5 h-px bg-hairline">
                      <div className="h-px bg-accent" style={{ width: `${(weight / maxWeight) * 100}%` }} />
                    </div>
                  )}
                </div>
              );
            })}
          </div>
          <p className="mt-3 font-mono text-[10px] uppercase tracking-wider text-muted">
            thin accent rule = global SHAP importance of that feature
          </p>
        </div>

        <div className="space-y-6">
          {busy && <div className="panel p-6"><Spinner /></div>}
          {error && <div className="panel border-severity-severe p-5 text-sm">{error}</div>}

          {result && (
            <>
              <div className="panel p-6">
                <div className="flex items-start justify-between gap-4">
                  <div>
                    <p className="label">Predicted status</p>
                    <p className="mt-2 text-title">{result.predicted.replace(/_/g, " ")}</p>
                  </div>
                  <StressBadge label={result.predicted} confidence={result.confidence} />
                </div>
                <div className="mt-6">
                  <ProbabilityBars names={result.classNames} values={result.probabilities}
                    mapping={Object.fromEntries(result.classNames.map((c: string) => [c, c]))} />
                </div>
              </div>

              <div className="panel space-y-5 p-6">
                <p className="label">Severity scores (Objective 2)</p>
                {Object.entries(result.scores as Record<string, number>).map(([name, value]) => {
                  const [lo, hi] = config.regression_ranges[name];
                  return <Gauge key={name} label={name} value={value} min={lo} max={hi} />;
                })}
              </div>

              <div className="panel p-6">
                <p className="label mb-3">SHAP waterfall (Objective 3)</p>
                {waterfall ? <WaterfallChart data={waterfall} /> : (
                  <p className="text-xs leading-relaxed text-muted">
                    Exact TreeSHAP runs on the LightGBM model in the backend, which is not
                    reachable. The prediction above is real and was computed in your browser.
                    Global SHAP importance is shown beside the sliders, and 50 precomputed
                    waterfalls are on the Results page.
                  </p>
                )}
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}

function WaterfallChart({ data }: { data: Waterfall }) {
  const max = Math.max(...data.items.map((i) => Math.abs(i.shap)), 1e-9);
  return (
    <div>
      <p className="mb-3 font-mono text-[10px] uppercase tracking-wider text-muted">
        base {data.base_value.toFixed(3)} → output {data.output.toFixed(3)} · class {data.class_name.replace(/_/g, " ")}
      </p>
      <div className="space-y-1.5">
        {data.items.map((item) => {
          const width = (Math.abs(item.shap) / max) * 50;
          const positive = item.shap >= 0;
          return (
            <div key={item.feature} className="grid grid-cols-[9rem_1fr_3.5rem] items-center gap-2">
              <span className="truncate font-mono text-[10px] text-muted" title={item.feature}>
                {item.feature}
              </span>
              <div className="relative h-3">
                <span className="absolute left-1/2 top-0 h-3 w-px bg-hairline" />
                <span
                  className="absolute top-0 h-3"
                  style={{
                    background: positive ? "#A32E2E" : "#4A7C59",
                    left: positive ? "50%" : `${50 - width}%`,
                    width: `${width}%`,
                  }}
                />
              </div>
              <span className="num text-right text-[10px]">{item.shap >= 0 ? "+" : ""}{item.shap.toFixed(3)}</span>
            </div>
          );
        })}
      </div>
      <p className="mt-3 font-mono text-[10px] uppercase tracking-wider text-muted">
        red pushes toward the predicted class · green pushes away · computed live
      </p>
    </div>
  );
}
