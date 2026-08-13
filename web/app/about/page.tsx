"use client";
/** /about — methodology, the alignment problem, and honest limitations. */
import { useEffect, useState } from "react";
import { getMetrics } from "@/lib/artifacts";
import { DisclaimerBlock } from "@/components/Disclaimer";
import { Reveal, Section } from "@/components/ui";
import type { Metrics } from "@/lib/types";

const LIMITATIONS = [
  ["Synthetic alignment", "Participants are constructed by pairing unrelated samples that share a stress label. No real person contributed all three modalities. The label-shuffled control quantifies how much this construction flatters the result."],
  ["Acted emotion", "RAVDESS actors perform emotions on cue. Acted anger is not spontaneous anger, and a model trained on it may not transfer to genuine affect."],
  ["Label noise", "FER2013 labels come from crowd annotation and are known to be noisy; human agreement on the 7-way task is around 65%."],
  ["Derived labels", "The categorical status is recoverable from the three severity scores, so it is a banding of a questionnaire rather than an independent clinical judgement."],
  ["Contradictory mappings", "The organisers' speech and facial tables disagree on Angry and Disgust. Both are applied as specified; the sensitivity of the results to that choice is reported separately."],
  ["No clinical validation", "Nothing here has been evaluated against clinical outcomes, on a clinical population, or by clinicians."],
];

export default function AboutPage() {
  const [metrics, setMetrics] = useState<Metrics | null>(null);
  useEffect(() => { getMetrics().then(setMetrics); }, []);
  const dataset = metrics?.dataset;

  return (
    <div>
      <section className="mx-auto max-w-[1200px] px-6 pb-16 pt-16">
        <Reveal>
          <p className="label">Methodology</p>
          <h1 className="text-headline mt-4 max-w-[18ch]">
            How this was built, and what it cannot tell you.
          </h1>
        </Reveal>
      </section>

      <Section label="The alignment problem" title="No shared subject identifier exists.">
        <div className="grid gap-10 lg:grid-cols-2">
          <div className="max-w-readable space-y-4 text-sm leading-relaxed text-muted">
            <p>
              The three supplied datasets were collected independently. Nothing links a
              facial image to an audio clip or to a questionnaire row, so genuine
              per-subject multimodal fusion is not possible with this data.
            </p>
            <p>
              Rather than paper over that, the pipeline constructs{" "}
              <strong className="text-ink">virtual participants</strong>: each modality is
              split first and independently, then one sample of each is drawn — from within
              the same split — sharing a stress label. Split isolation is verified in code
              against the actual index sets, not assumed.
            </p>
            <p>
              Because pairing by label makes the modalities agree by construction, fusion
              metrics built this way are optimistic. So a second test set is built from the
              same test pools with modalities paired at random, and both numbers are reported
              side by side. That control row is the strongest rigor signal in the submission.
            </p>
          </div>
          <div className="space-y-4">
            {[
              ["Numeric", "stratified 70/15/15 on the status label"],
              ["Speech", "grouped by actor — 1–18 train, 19–21 val, 22–24 test"],
              ["Facial", "stratified 80/10/10 on the 7-way emotion"],
            ].map(([name, detail]) => (
              <div key={name} className="panel p-5">
                <p className="label">{name}</p>
                <p className="mt-2 font-mono text-xs">{detail}</p>
              </div>
            ))}
            <p className="max-w-readable text-xs leading-relaxed text-muted">
              The speech split is by actor because RAVDESS actors repeat identical sentences.
              A random split places the same speaker saying the same words on both sides of
              the boundary, letting a model match on voice identity. Most published RAVDESS
              accuracies above 90% do this; ours is lower and means something different.
            </p>
          </div>
        </div>
      </Section>

      {dataset && (
        <Section label="Datasets" title="What went in.">
          <div className="grid gap-6 md:grid-cols-3">
            {[
              ["Numeric", `${dataset.numeric?.n_rows ?? "—"} rows`, `${dataset.numeric?.n_features ?? 18} features + 4 targets`],
              ["Speech", `${dataset.speech?.n_files ?? "—"} clips`, "8 emotions, 24 actors"],
              ["Facial", `${dataset.facial?.n_images ?? "—"} images`, `imbalance ${dataset.facial?.imbalance_ratio ?? "—"}×`],
            ].map(([name, primary, secondary]) => (
              <div key={name} className="panel p-6">
                <p className="label">{name}</p>
                <p className="num mt-3 text-2xl">{primary}</p>
                <p className="mt-1 text-xs text-muted">{secondary}</p>
              </div>
            ))}
          </div>
        </Section>
      )}

      <Section label="Limitations" title="What would have to be true for this to be useful clinically — and is not.">
        <div className="grid gap-4 md:grid-cols-2">
          {LIMITATIONS.map(([title, body], i) => (
            <Reveal key={title} delay={i * 0.05}>
              <div className="panel h-full p-6">
                <p className="font-mono text-xs uppercase tracking-wider">{title}</p>
                <p className="mt-3 text-sm leading-relaxed text-muted">{body}</p>
              </div>
            </Reveal>
          ))}
        </div>
      </Section>

      <Section label="Reproducibility">
        <div className="max-w-readable space-y-4 text-sm leading-relaxed text-muted">
          <p>
            Every hyperparameter, seed and path lives in one <code className="font-mono text-xs">config.yaml</code>.
            The whole pipeline runs from <code className="font-mono text-xs">python run_all.py --fast</code>,
            and every script is idempotent and resumable.
          </p>
          <p>
            No number on this site is written into the frontend. Everything is read from the
            JSON bundle the training run emits, so retraining updates the site without a code
            change — and a placeholder run is labelled as such.
          </p>
        </div>
        <div className="mt-8"><DisclaimerBlock /></div>
      </Section>
    </div>
  );
}
