"use client";
/** Home — the argument of the submission, in the order a judge should meet it. */
import Link from "next/link";
import { useEffect, useState } from "react";
import { getMetrics, isPlaceholder } from "@/lib/artifacts";
import { fmtCI, pct, prettyClass, severityColor } from "@/lib/format";
import { EmbeddingScatter } from "@/components/EmbeddingScatter";
import { DisclaimerBlock } from "@/components/Disclaimer";
import { Reveal, Section, Stat } from "@/components/ui";
import type { Metrics } from "@/lib/types";

export default function HomePage() {
  const [metrics, setMetrics] = useState<Metrics | null>(null);
  useEffect(() => { getMetrics().then(setMetrics); }, []);

  const placeholder = isPlaceholder(metrics);
  const ci = metrics?.confidence_intervals ?? {};
  const control = metrics?.control_experiment ?? metrics?.ablation?.control_experiment ?? null;

  return (
    <div>
      <section className="mx-auto max-w-[1200px] px-6 pb-20 pt-16 md:pt-24">
        <Reveal>
          <p className="label">Explainable multimodal AI</p>
          <h1 className="text-display mt-6 max-w-[16ch]">
            Psychiatric evaluation from evidence you can inspect.
          </h1>
        </Reveal>
        <Reveal delay={0.1}>
          <p className="mt-8 max-w-readable text-base leading-relaxed text-muted">
            Facial expression, speech emotion, and behavioural, acoustic and physiological
            indicators are fused by a gated cross-modal attention network. The attention
            weights that perform the fusion are the same numbers that explain it — so the
            interpretability is structural, not bolted on.
          </p>
        </Reveal>
        <Reveal delay={0.2}>
          <div className="mt-10 flex flex-wrap gap-3">
            <Link href="/fusion" className="border border-ink px-5 py-2.5 font-mono text-xs uppercase tracking-wider hover:bg-ink hover:text-canvas">
              Try the fusion model
            </Link>
            <Link href="/results" className="border border-hairline px-5 py-2.5 font-mono text-xs uppercase tracking-wider hover:border-ink">
              Full results
            </Link>
          </div>
        </Reveal>

        {placeholder && (
          <div className="panel mt-10 max-w-readable p-5">
            <p className="label mb-2">Placeholder data</p>
            <p className="text-sm leading-relaxed">
              No training run has been exported yet, so every figure on this site is a
              placeholder of the correct shape. Run{" "}
              <code className="font-mono text-xs">python run_all.py --fast</code>, then{" "}
              <code className="font-mono text-xs">python scripts/09_export_web_artifacts.py</code>,
              and refresh.
            </p>
          </div>
        )}
      </section>

      <Section label="The problem" title="Three datasets, no shared participant.">
        <div className="grid gap-10 lg:grid-cols-2">
          <p className="max-w-readable text-sm leading-relaxed text-muted">
            A face in FER2013 has no relationship to a voice in RAVDESS or to a row in the
            questionnaire table. There is no subject identifier linking them, so genuine
            per-subject fusion is impossible with this data. Any pipeline that concatenates
            the three sources row by row is reporting a number about nothing.
          </p>
          <p className="max-w-readable text-sm leading-relaxed text-muted">
            This project builds <strong className="text-ink">label-conditioned virtual
            participants</strong> — splitting each modality first and pairing only within a
            split — and then evaluates the identical model on a second test set whose
            modalities are paired at random. The gap between them is how much of the result
            came from the pairing rule rather than from evidence.
          </p>
        </div>

        <div className="mt-12 grid gap-6 sm:grid-cols-2 lg:grid-cols-4">
          <Stat label="Headline macro-F1" value={fmtCI(ci.macro_f1, 3)} sub="95% bootstrap CI" />
          <Stat label="Accuracy" value={fmtCI(ci.accuracy, 3)} />
          <Stat label="ROC-AUC (OvR)" value={fmtCI(ci.roc_auc_ovr_macro, 3)} />
          <Stat
            label="Control-set drop"
            value={control ? control.absolute_drop.toFixed(3) : "—"}
            sub="label-shuffled pairing"
          />
        </div>
        <p className="mt-6 max-w-readable text-xs leading-relaxed text-muted">
          Macro-F1 is the headline metric everywhere, never accuracy: the facial set is
          imbalanced 16.5:1, so a model that ignores the rare classes still scores well on
          accuracy.
        </p>
      </Section>

      <Section label="Architecture" title="Three branches, one gate, two heads.">
        <div className="grid gap-4 md:grid-cols-3">
          {[
            { name: "Numeric", detail: "LightGBM + CatBoost + MLP · 64-d embedding", note: "18 behavioural, acoustic, facial-proxy and physiological features" },
            { name: "Speech", detail: "CNN → BiGRU → attention · 128-d embedding", note: "8-way emotion, speaker-independent split by actor" },
            { name: "Facial", detail: "ResNet18 → 128-d embedding", note: "7-way emotion, weighted sampling + class-balanced focal loss" },
          ].map((branch, i) => (
            <Reveal key={branch.name} delay={i * 0.08}>
              <div className="panel h-full p-6">
                <p className="label">{branch.name}</p>
                <p className="mt-3 font-mono text-xs">{branch.detail}</p>
                <p className="mt-4 text-xs leading-relaxed text-muted">{branch.note}</p>
              </div>
            </Reveal>
          ))}
        </div>
        <Reveal delay={0.2}>
          <div className="panel mt-4 p-6">
            <p className="label">Fusion</p>
            <p className="mt-3 font-mono text-xs">
              gated cross-modal attention → α<sub>numeric</sub> + α<sub>speech</sub> + α<sub>facial</sub> = 1
              → trunk → 4-class softmax + 3-dim regression
            </p>
            <p className="mt-4 max-w-readable text-xs leading-relaxed text-muted">
              Modality dropout (p=0.15) during training means the model degrades gracefully
              when a modality is missing. Temperature scaling on a held-out split makes the
              displayed confidence mean something.
            </p>
          </div>
        </Reveal>
      </Section>

      <Section label="Fused representation" title="What the model learned, in three dimensions.">
        <p className="mb-8 max-w-readable text-sm leading-relaxed text-muted">
          Each point is one test participant&apos;s fused trunk embedding, projected to 3-D and
          coloured by predicted class. Point size is calibrated confidence. Separation here
          is the model organising the space; overlap is where it is uncertain.
        </p>
        <EmbeddingScatter />
      </Section>

      <Section label="Scope">
        <DisclaimerBlock />
      </Section>
    </div>
  );
}
