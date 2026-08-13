"use client";
/**
 * The disclaimer is designed in, not bolted on: a permanent hairline strip in
 * the page furniture rather than a dismissible warning box. It is present on
 * every page, above the fold, and cannot be closed.
 */
export function DisclaimerBar() {
  return (
    <div className="sticky top-0 z-50 border-b border-hairline bg-canvas/90 backdrop-blur">
      <div className="mx-auto flex max-w-[1200px] items-center gap-3 px-6 py-2">
        <span className="h-1.5 w-1.5 shrink-0 bg-severity-moderate" aria-hidden />
        <p className="font-mono text-[10px] uppercase leading-relaxed tracking-[0.12em] text-muted">
          Research decision-support prototype — not a diagnostic tool, and not a substitute
          for professional mental-health assessment
        </p>
      </div>
    </div>
  );
}

export function DisclaimerBlock() {
  return (
    <div className="panel max-w-readable p-6">
      <p className="label mb-3">Scope and limits</p>
      <p className="text-sm leading-relaxed">
        This system has had <strong>no clinical validation</strong>. It is trained on acted
        emotional speech, crowd-labelled facial images, and a tabular dataset whose
        participants are unrelated to either. Its outputs describe patterns in that data —
        they are not assessments of any person, and must not be used to diagnose, screen or
        treat anyone.
      </p>
      <p className="mt-3 text-sm leading-relaxed text-muted">
        If you are struggling with your mental health, please speak to a qualified
        professional.
      </p>
    </div>
  );
}
