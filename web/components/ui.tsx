"use client";
/** Shared primitives. Restraint is the design: hairlines, mono numbers, space. */
import { motion, useInView } from "framer-motion";
import { useRef, type ReactNode } from "react";
import { prettyClass, severityColor } from "@/lib/format";

export function Reveal({ children, delay = 0 }: { children: ReactNode; delay?: number }) {
  const ref = useRef<HTMLDivElement>(null);
  const inView = useInView(ref, { once: true, margin: "-10%" });
  return (
    <motion.div
      ref={ref}
      initial={{ opacity: 0, y: 18 }}
      animate={inView ? { opacity: 1, y: 0 } : {}}
      transition={{ duration: 0.5, delay, ease: [0.22, 1, 0.36, 1] }}
    >
      {children}
    </motion.div>
  );
}

export function Section({ id, label, title, children }: {
  id?: string; label?: string; title?: string; children: ReactNode;
}) {
  return (
    <section id={id} className="border-t border-hairline py-16 md:py-24">
      <div className="mx-auto w-full max-w-[1200px] px-6">
        {label && <p className="label mb-3">{label}</p>}
        {title && <h2 className="text-headline mb-8 max-w-readable">{title}</h2>}
        {children}
      </div>
    </section>
  );
}

export function Stat({ label, value, sub }: { label: string; value: ReactNode; sub?: string }) {
  return (
    <div className="border-t border-hairline pt-4">
      <p className="label">{label}</p>
      <p className="num mt-2 text-3xl">{value}</p>
      {sub && <p className="mt-1 text-xs text-muted">{sub}</p>}
    </div>
  );
}

export function StressBadge({ label, confidence }: { label: string; confidence?: number }) {
  const color = severityColor(label);
  return (
    <span
      className="inline-flex items-center gap-2 border px-3 py-1.5"
      style={{ borderColor: color, color }}
    >
      <span className="h-2 w-2" style={{ background: color }} aria-hidden />
      <span className="font-mono text-xs uppercase tracking-[0.12em]">{prettyClass(label)}</span>
      {confidence !== undefined && (
        <span className="num text-xs opacity-70">{(confidence * 100).toFixed(1)}%</span>
      )}
    </span>
  );
}

export function ProbabilityBars({ names, values, mapping }: {
  names: string[]; values: number[]; mapping?: Record<string, string>;
}) {
  const max = Math.max(...values, 1e-9);
  return (
    <div className="space-y-2">
      {names.map((name, i) => (
        <div key={name} className="grid grid-cols-[7rem_1fr_3.5rem] items-center gap-3">
          <span className="truncate font-mono text-[11px] uppercase tracking-wider text-muted">{name}</span>
          <div className="h-2 bg-hairline">
            <motion.div
              className="h-full"
              style={{ background: mapping ? severityColor(mapping[name]) : "#0A0A0A" }}
              initial={{ width: 0 }}
              animate={{ width: `${(values[i] / max) * 100}%` }}
              transition={{ duration: 0.45, ease: [0.22, 1, 0.36, 1] }}
            />
          </div>
          <span className="num text-right text-xs">{(values[i] * 100).toFixed(1)}</span>
        </div>
      ))}
    </div>
  );
}

export function Gauge({ label, value, min, max }: { label: string; value: number; min: number; max: number }) {
  const fraction = Math.min(1, Math.max(0, (value - min) / (max - min)));
  return (
    <div>
      <div className="flex items-baseline justify-between">
        <span className="label">{label.replace(/_/g, " ")}</span>
        <span className="num text-lg">
          {value.toFixed(1)}
          <span className="text-muted text-xs"> / {max}</span>
        </span>
      </div>
      <div className="mt-2 h-1.5 bg-hairline">
        <motion.div
          className="h-full bg-ink"
          initial={{ width: 0 }}
          animate={{ width: `${fraction * 100}%` }}
          transition={{ duration: 0.5, ease: [0.22, 1, 0.36, 1] }}
        />
      </div>
    </div>
  );
}

export function Empty({ title, hint }: { title: string; hint?: string }) {
  return (
    <div className="panel p-10 text-center">
      <p className="text-sm">{title}</p>
      {hint && <p className="mt-2 font-mono text-xs text-muted">{hint}</p>}
    </div>
  );
}

export function Spinner({ label = "computing" }: { label?: string }) {
  return (
    <div className="flex items-center gap-3 font-mono text-xs uppercase tracking-[0.14em] text-muted">
      <span className="h-3 w-3 animate-spin border border-ink border-t-transparent" aria-hidden />
      {label}
    </div>
  );
}
