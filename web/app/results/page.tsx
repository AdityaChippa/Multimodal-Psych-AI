"use client";
/**
 * /results — the full metrics dashboard.
 *
 * Every figure is read from the artifact bundle. Each section carries a short
 * note on what the metric means and why it matters, because a table of numbers
 * a judge cannot interpret is not evidence.
 */
import { useEffect, useState } from "react";
import {
  getCalibration, getConfusion, getMetrics, getPr, getRoc, getShapGlobal, getTrainingCurves,
} from "@/lib/artifacts";
import { ciOverlap, fmt, fmtCI, pct, prettyClass, severityColor } from "@/lib/format";
import { Empty, Reveal, Section, Stat } from "@/components/ui";
import type {
  CalibrationPayload, ConfusionPayload, CurvePayload, Metrics, ShapGlobal, TrainingCurves,
} from "@/lib/types";

export default function ResultsPage() {
  const [metrics, setMetrics] = useState<Metrics | null>(null);
  const [confusion, setConfusion] = useState<Record<string, ConfusionPayload> | null>(null);
  const [roc, setRoc] = useState<CurvePayload | null>(null);
  const [pr, setPr] = useState<CurvePayload | null>(null);
  const [calibration, setCalibration] = useState<CalibrationPayload | null>(null);
  const [curves, setCurves] = useState<TrainingCurves | null>(null);
  const [shap, setShap] = useState<ShapGlobal | null>(null);

  useEffect(() => {
    getMetrics().then(setMetrics); getConfusion().then(setConfusion);
    getRoc().then(setRoc); getPr().then(setPr);
    getCalibration().then(setCalibration); getTrainingCurves().then(setCurves);
    getShapGlobal().then(setShap);
  }, []);

  const ci = metrics?.confidence_intervals ?? {};
  const rows = metrics?.ablation?.rows ?? [];
  const highlight = metrics?.ablation?.highlight_row ?? "shuffled_control";
  const control = metrics?.control_experiment ?? metrics?.ablation?.control_experiment ?? null;
  const missing = metrics?.missing_modality ?? metrics?.ablation?.missing_modality ?? {};
  const classes = metrics?.classes ?? [];

  return (
    <div>
      <section className="mx-auto max-w-[1200px] px-6 pb-12 pt-16">
        <Reveal>
          <p className="label">Full evaluation</p>
          <h1 className="text-headline mt-4">Results</h1>
          <p className="mt-5 max-w-readable text-sm leading-relaxed text-muted">
            {metrics?.headline_rationale ??
              "Macro-F1 is the headline metric everywhere. Accuracy is reported but never used to select a model."}
          </p>
          {metrics?._meta && (
            <p className="mt-4 label">
              generated {metrics._meta.generated_at} · profile {metrics._meta.profile}
              {metrics._meta.demo_mode && " · PLACEHOLDER DATA"}
            </p>
          )}
        </Reveal>
      </section>

      <Section label="Headline" title="Fused model, with 95% bootstrap intervals.">
        <div className="grid gap-6 sm:grid-cols-2 lg:grid-cols-4">
          <Stat label="Macro-F1" value={fmtCI(ci.macro_f1, 3)} />
          <Stat label="Weighted F1" value={fmtCI(ci.weighted_f1, 3)} />
          <Stat label="Accuracy" value={fmtCI(ci.accuracy, 3)} />
          <Stat label="ROC-AUC (OvR macro)" value={fmtCI(ci.roc_auc_ovr_macro, 3)} />
        </div>
        <p className="mt-6 max-w-readable text-xs leading-relaxed text-muted">
          Intervals come from 1000 stratified bootstrap resamples of the test set. Two rows
          whose intervals overlap are not distinguishable at this sample size, and no such
          difference is presented as an improvement.
        </p>
      </Section>

      {control && (
        <Section label="Control experiment" title="How much came from the pairing rule?">
          <div className="grid gap-8 lg:grid-cols-[1fr_1.1fr]">
            <div className="panel p-6">
              <div className="space-y-4">
                <div className="flex items-baseline justify-between border-b border-hairline pb-3">
                  <span className="text-sm">Label-conditioned pairing</span>
                  <span className="num text-xl">{fmt(control.macro_f1_conditioned, 4)}</span>
                </div>
                <div className="flex items-baseline justify-between border-b border-hairline pb-3">
                  <span className="text-sm">Label-shuffled pairing</span>
                  <span className="num text-xl">{fmt(control.macro_f1_shuffled, 4)}</span>
                </div>
                <div className="flex items-baseline justify-between">
                  <span className="text-sm font-medium">Drop</span>
                  <span className="num text-xl" style={{ color: severityColor("Moderate_Stress") }}>
                    {control.absolute_drop >= 0 ? "−" : "+"}{Math.abs(control.absolute_drop).toFixed(4)}
                    <span className="ml-2 text-xs text-muted">({pct(Math.abs(control.relative_drop))})</span>
                  </span>
                </div>
              </div>
            </div>
            <p className="max-w-readable text-sm leading-relaxed text-muted">
              {control.interpretation ??
                "The two rows use the same trained model and differ only in the pairing rule of the test set. The drop measures how much of the fused result depended on modalities agreeing by construction rather than on evidence. Read it alongside the numeric-only ablation row: if numeric alone is already strong, fusion was adding little regardless."}
            </p>
          </div>
        </Section>
      )}

      <Section label="Ablation" title="Every configuration, on the identical test set.">
        {rows.length === 0 ? (
          <Empty title="No ablation results yet" hint="run scripts/07_evaluate_all.py" />
        ) : (
          <div className="panel overflow-x-auto">
            <table className="w-full min-w-[820px] text-left">
              <thead>
                <tr className="border-b border-hairline">
                  {["Configuration", "Macro-F1", "Accuracy", "ROC-AUC", "MAE avg", "R² avg", "α (n/s/f)"].map((h) => (
                    <th key={h} className="label px-4 py-3">{h}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {rows.map((row) => {
                  const isControl = row.id === highlight;
                  return (
                    <tr key={row.id}
                      className={`border-b border-hairline last:border-0 ${isControl ? "bg-canvas" : ""}`}
                      style={isControl ? { boxShadow: "inset 3px 0 0 #C1642E" } : undefined}>
                      <td className="px-4 py-3">
                        <span className="font-mono text-xs">{row.id.replace(/_/g, " ")}</span>
                        {isControl && <span className="ml-2 label" style={{ color: "#C1642E" }}>control</span>}
                      </td>
                      <td className="num px-4 py-3 text-sm font-medium">{fmt(row.macro_f1, 4)}</td>
                      <td className="num px-4 py-3 text-sm">{fmt(row.accuracy, 4)}</td>
                      <td className="num px-4 py-3 text-sm">{fmt(row.roc_auc, 4)}</td>
                      <td className="num px-4 py-3 text-sm">{fmt(row.regression_averaged?.mae, 3)}</td>
                      <td className="num px-4 py-3 text-sm">{fmt(row.regression_averaged?.r2, 3)}</td>
                      <td className="num px-4 py-3 text-xs text-muted">
                        {["numeric", "speech", "facial"]
                          .map((m) => row.mean_alpha?.[m] !== undefined ? row.mean_alpha[m].toFixed(2) : "—")
                          .join(" / ")}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
        <p className="mt-5 max-w-readable text-xs leading-relaxed text-muted">
          Single-modality rows go through the same fusion trunk and heads as the multimodal
          rows, so the only thing that differs between rows is the ablated component. The
          highlighted control row is the same model as <span className="font-mono">all attention mdrop</span>,
          evaluated on the label-shuffled test set.
        </p>
      </Section>

      {Object.keys(missing).length > 0 && (
        <Section label="Robustness" title="Performance with a modality withheld at inference.">
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            {Object.entries(missing).filter(([k]) => k === "all_present" || k.startsWith("without_"))
              .map(([key, value]: [string, any]) => (
                <Stat key={key} label={key.replace(/_/g, " ")}
                  value={fmt(value.macro_f1, 4)}
                  sub={value.delta_macro_f1 !== undefined
                    ? `${value.delta_macro_f1 >= 0 ? "+" : ""}${value.delta_macro_f1.toFixed(4)} vs full`
                    : "baseline"} />
              ))}
          </div>
          <p className="mt-5 max-w-readable text-xs leading-relaxed text-muted">
            The model was trained with all three modalities plus modality dropout, then
            evaluated with one branch masked out of the attention softmax. This measures
            graceful degradation of the deployed system — a different question from training
            without a modality, which the single-modality ablation rows answer.
          </p>
        </Section>
      )}

      <Section label="Per class" title="Confusion matrix.">
        {!confusion?.fused ? (
          <Empty title="Not available yet" hint="run scripts/07_evaluate_all.py" />
        ) : (
          <div className="grid gap-8 lg:grid-cols-2">
            <ConfusionGrid payload={confusion.fused} title="Label-conditioned test set" />
            {confusion.fused_shuffled_control && (
              <ConfusionGrid payload={confusion.fused_shuffled_control} title="Label-shuffled control" />
            )}
          </div>
        )}
        <p className="mt-5 max-w-readable text-xs leading-relaxed text-muted">
          Rows are true classes, columns predicted. Off-diagonal mass adjacent to the
          diagonal is a mild ordinal error; mass far from it is a substantive one, and the
          two should not be read as equally bad.
        </p>
      </Section>

      <Section label="Discrimination" title="ROC and precision–recall, one-vs-rest.">
        <div className="grid gap-8 lg:grid-cols-2">
          <CurvePanel title="ROC" payload={roc} xKey="fpr" yKey="tpr" diagonal
            note="Area under the curve summarises separability across every threshold." />
          <CurvePanel title="Precision–recall" payload={pr} xKey="recall" yKey="precision"
            note="More informative than ROC for the rare classes: with a class at a few percent of the data, ROC can look respectable while precision is poor." />
        </div>
      </Section>

      {calibration && (
        <Section label="Calibration" title="Does the confidence mean anything?">
          <div className="grid gap-8 lg:grid-cols-[1.2fr_1fr]">
            <div className="panel p-6"><CalibrationPlot payload={calibration} /></div>
            <div className="space-y-4">
              <Stat label="Expected calibration error" value={fmt(calibration.ece, 4)} />
              <Stat label="Mean confidence" value={pct(calibration.mean_confidence)} />
              <Stat label="Accuracy" value={pct(calibration.accuracy)} />
              <p className="max-w-readable text-xs leading-relaxed text-muted">
                A perfectly calibrated model sits on the diagonal: among predictions made with
                70% confidence, 70% are correct. Temperature scaling fitted on the validation
                split brings the curve toward it. Because temperature is monotone, it cannot
                change the predicted class — accuracy and macro-F1 are identical before and
                after.
              </p>
            </div>
          </div>
        </Section>
      )}

      {shap && shap.global.feature_names.length > 0 && (
        <Section label="Explainability" title="Which indicators carry the numeric decision.">
          <div className="grid gap-8 lg:grid-cols-[1.3fr_1fr]">
            <div className="panel p-6">
              <p className="label mb-4">Global SHAP importance</p>
              <div className="space-y-1.5">
                {shap.global.feature_names.slice(0, 14).map((name, i) => {
                  const value = shap.global.mean_abs_shap[i];
                  const max = shap.global.mean_abs_shap[0] || 1;
                  return (
                    <div key={name} className="grid grid-cols-[10rem_1fr_3rem] items-center gap-3">
                      <span className="truncate font-mono text-[11px]" title={name}>{name}</span>
                      <div className="h-2 bg-hairline">
                        <div className="h-full bg-ink" style={{ width: `${(value / max) * 100}%` }} />
                      </div>
                      <span className="num text-right text-[11px]">{value.toFixed(3)}</span>
                    </div>
                  );
                })}
              </div>
            </div>
            <div className="panel p-6">
              <p className="label mb-4">By indicator group</p>
              <div className="space-y-2">
                {Object.entries(shap.groups.share ?? {}).map(([group, share]) => (
                  <div key={group} className="grid grid-cols-[8rem_1fr_3rem] items-center gap-3">
                    <span className="font-mono text-[11px]">{group.replace(/_/g, " ")}</span>
                    <div className="h-2 bg-hairline">
                      <div className="h-full bg-accent" style={{ width: `${share * 100}%` }} />
                    </div>
                    <span className="num text-right text-[11px]">{pct(share, 0)}</span>
                  </div>
                ))}
              </div>
              <p className="mt-5 text-xs leading-relaxed text-muted">
                Objective 3 asks for the contribution of behavioural, acoustic, facial and
                physiological indicators. These are per-feature SHAP magnitudes summed within
                each group.
              </p>
            </div>
          </div>
        </Section>
      )}

      {curves && Object.keys(curves.models).length > 0 && (
        <Section label="Training" title="Learning curves.">
          <div className="grid gap-6 md:grid-cols-2">
            {Object.entries(curves.models).map(([name, model]) => (
              <div key={name} className="panel p-6">
                <p className="label mb-3">{name.replace(/_/g, " ")}</p>
                <TrainingCurve history={model.history} />
                <p className="mt-3 font-mono text-[10px] uppercase tracking-wider text-muted">
                  best epoch {model.best_epoch} · macro-F1 {fmt(model.best_metric, 4)}
                  {model.stopped_early && " · stopped early"}
                </p>
              </div>
            ))}
          </div>
        </Section>
      )}
    </div>
  );
}

function ConfusionGrid({ payload, title }: { payload: ConfusionPayload; title: string }) {
  const names = payload.class_names;
  return (
    <div className="panel p-6">
      <p className="label mb-4">{title}</p>
      <div className="overflow-x-auto">
        <table className="w-full text-center">
          <thead>
            <tr>
              <th />
              {names.map((n) => (
                <th key={n} className="label px-1 py-2">{n.slice(0, 4)}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {payload.counts.map((row, i) => (
              <tr key={names[i]}>
                <th className="label pr-2 text-right">{names[i].slice(0, 4)}</th>
                {row.map((count, j) => {
                  const rate = payload.normalised[i][j];
                  return (
                    <td key={j} className="p-0.5">
                      <div className="num flex aspect-square items-center justify-center text-[11px]"
                        style={{
                          background: `rgba(10,10,10,${(rate * 0.85).toFixed(3)})`,
                          color: rate > 0.5 ? "#FAFAF9" : "#0A0A0A",
                        }}
                        title={`true ${names[i]} → predicted ${names[j]}: ${count} (${(rate * 100).toFixed(1)}%)`}>
                        {count}
                      </div>
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function CurvePanel({ title, payload, xKey, yKey, diagonal, note }: {
  title: string; payload: CurvePayload | null;
  xKey: "fpr" | "recall"; yKey: "tpr" | "precision"; diagonal?: boolean; note: string;
}) {
  if (!payload || Object.keys(payload.per_class).length === 0) {
    return <Empty title={`${title} not available`} hint="run scripts/07_evaluate_all.py" />;
  }
  const size = 260;
  return (
    <div className="panel p-6">
      <p className="label mb-4">{title}</p>
      <svg viewBox={`0 0 ${size} ${size}`} className="w-full max-w-sm" role="img" aria-label={title}>
        <rect width={size} height={size} fill="none" stroke="#E5E4E0" />
        {diagonal && <line x1="0" y1={size} x2={size} y2="0" stroke="#E5E4E0" strokeDasharray="3 3" />}
        {Object.entries(payload.per_class).map(([name, curve]) => {
          const xs = (curve as any)[xKey] as number[] | undefined;
          const ys = (curve as any)[yKey] as number[] | undefined;
          if (!xs || !ys) return null;
          const d = xs.map((x, i) => `${i === 0 ? "M" : "L"}${x * size},${size - ys[i] * size}`).join(" ");
          return <path key={name} d={d} fill="none" stroke={severityColor(name)} strokeWidth="1.6" />;
        })}
      </svg>
      <div className="mt-3 flex flex-wrap gap-x-4 gap-y-1">
        {Object.entries(payload.per_class).map(([name, curve]) => (
          <span key={name} className="label">
            <span className="mr-1.5 inline-block h-px w-4 align-middle" style={{ background: severityColor(name) }} />
            {prettyClass(name)}{(curve as any).auc !== undefined && ` ${(curve as any).auc.toFixed(3)}`}
          </span>
        ))}
      </div>
      <p className="mt-4 text-xs leading-relaxed text-muted">{note}</p>
    </div>
  );
}

function CalibrationPlot({ payload }: { payload: CalibrationPayload }) {
  const size = 260;
  const points = payload.bins.filter((b) => b.count > 0 && b.confidence !== null);
  return (
    <>
      <svg viewBox={`0 0 ${size} ${size}`} className="w-full max-w-sm" role="img" aria-label="reliability diagram">
        <rect width={size} height={size} fill="none" stroke="#E5E4E0" />
        <line x1="0" y1={size} x2={size} y2="0" stroke="#E5E4E0" strokeDasharray="3 3" />
        <path
          d={points.map((b, i) => `${i === 0 ? "M" : "L"}${(b.confidence as number) * size},${size - (b.accuracy as number) * size}`).join(" ")}
          fill="none" stroke="#0A0A0A" strokeWidth="1.8" />
        {points.map((b, i) => (
          <circle key={i} cx={(b.confidence as number) * size} cy={size - (b.accuracy as number) * size} r="2.5" fill="#0A0A0A" />
        ))}
      </svg>
      <p className="mt-3 label">x: mean confidence · y: observed accuracy · dashed = perfect</p>
    </>
  );
}

function TrainingCurve({ history }: { history: Record<string, number>[] }) {
  if (!history?.length) return <p className="text-xs text-muted">No history recorded.</p>;
  const width = 320, height = 110;
  const series = (key: string) => history.map((h) => h[key]).filter((v) => v !== undefined);
  const f1 = series("val_macro_f1");
  const loss = series("train_loss");
  const path = (values: number[], invert = false) => {
    if (!values.length) return "";
    const max = Math.max(...values), min = Math.min(...values);
    const span = max - min || 1;
    return values.map((v, i) => {
      const y = invert ? (v - min) / span : 1 - (v - min) / span;
      return `${i === 0 ? "M" : "L"}${(i / Math.max(values.length - 1, 1)) * width},${y * height}`;
    }).join(" ");
  };
  return (
    <>
      <svg viewBox={`0 0 ${width} ${height}`} className="w-full">
        <path d={path(loss, true)} fill="none" stroke="#C1642E" strokeWidth="1.4" opacity="0.7" />
        <path d={path(f1)} fill="none" stroke="#0A0A0A" strokeWidth="1.8" />
      </svg>
      <div className="mt-2 flex gap-4">
        <span className="label"><span className="mr-1.5 inline-block h-px w-4 bg-ink align-middle" />val macro-F1</span>
        <span className="label"><span className="mr-1.5 inline-block h-px w-4 bg-severity-moderate align-middle" />train loss</span>
      </div>
    </>
  );
}
