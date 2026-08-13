#!/usr/bin/env python
"""Inject real result tables into the report and README.

    python scripts/build_report_tables.py

Reads `artifacts/metrics/` and rewrites the regions marked
`<!-- AUTO:results:start -->` … `<!-- AUTO:results:end -->` in
`reports/TECHNICAL_REPORT.md` and `README.md`.

This exists so no metric is ever typed by hand into a document. Retrain, re-run
this, and every table updates — the same guarantee the website has. Run
automatically at the end of `run_all.py`.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import get_logger, load_config  # noqa: E402
from src.data.cache import load_json  # noqa: E402

logger = get_logger("report")

START = "<!-- AUTO:results:start -->"
END = "<!-- AUTO:results:end -->"


def fmt(value, decimals: int = 4) -> str:
    if value is None or (isinstance(value, float) and value != value):
        return "—"
    try:
        return f"{float(value):.{decimals}f}"
    except (TypeError, ValueError):
        return str(value)


def fmt_ci(entry: dict | None, decimals: int = 4) -> str:
    if not entry or entry.get("point") is None:
        return "—"
    return f"{fmt(entry['point'], decimals)} [{fmt(entry['lower'], decimals)}, {fmt(entry['upper'], decimals)}]"


def build(cfg) -> tuple[str, str]:
    """Return (full report section, short README table)."""
    metrics_dir = Path(cfg.paths.metrics)

    def _load(name: str) -> dict:
        path = metrics_dir / name
        return load_json(path) if path.exists() else {}

    ablation = _load("ablation.json")
    evaluation = _load("evaluation.json")
    fusion = _load("fusion.json")
    branches = {b: _load(f"{b}_branch.json") for b in ("numeric", "speech", "facial")}
    leakage = _load("leakage_analysis.json")

    if not ablation and not evaluation:
        return (
            "_No metrics found in `artifacts/metrics/`. Run `python run_all.py --fast` first._",
            "_No metrics yet — run `python run_all.py --fast`._",
        )

    ci = evaluation.get("classification_ci", {})
    reg_ci = evaluation.get("regression_ci", {})
    rows = ablation.get("rows", [])
    highlight = ablation.get("highlight_row", "shuffled_control")
    control = ablation.get("control_experiment") or fusion.get("control_experiment")
    missing = ablation.get("missing_modality", {})

    lines: list[str] = []

    # --- headline ---
    lines += [
        "### 6.0 Headline (fused model, test split)",
        "",
        "| Metric | Value [95% CI] |",
        "|---|---|",
        f"| **Macro-F1** (headline) | **{fmt_ci(ci.get('macro_f1'))}** |",
        f"| Weighted F1 | {fmt_ci(ci.get('weighted_f1'))} |",
        f"| Accuracy | {fmt_ci(ci.get('accuracy'))} |",
        f"| ROC-AUC (OvR macro) | {fmt_ci(ci.get('roc_auc_ovr_macro'))} |",
        "",
    ]
    boot = evaluation.get("bootstrap", {})
    if boot:
        lines.append(
            f"Intervals: {boot.get('n_resamples', '?')} stratified bootstrap resamples, "
            f"seed {boot.get('seed', '?')}, n_test = {evaluation.get('n_test', '?')}."
        )
        lines.append("")

    # --- control experiment ---
    if control:
        drop = control.get("absolute_drop", 0.0)
        lines += [
            "### 6.1 Control experiment — label-shuffled pairing",
            "",
            "| Test set | Macro-F1 |",
            "|---|---|",
            f"| Label-conditioned pairing | {fmt(control.get('macro_f1_conditioned'))} |",
            f"| Label-shuffled pairing (control) | {fmt(control.get('macro_f1_shuffled'))} |",
            f"| **Drop** | **{drop:+.4f}** ({control.get('relative_drop', 0) * 100:+.1f}%) |",
            "",
        ]
        width = None
        if ci.get("macro_f1"):
            width = ci["macro_f1"]["upper"] - ci["macro_f1"]["lower"]
        if width is not None:
            resolvable = abs(drop) > width
            lines.append(
                f"The bootstrap interval on macro-F1 spans {width:.4f}. The observed drop of "
                f"{abs(drop):.4f} is therefore **{'larger' if resolvable else 'smaller'} than the "
                f"interval width**, so it {'is' if resolvable else 'is not'} resolvable at this "
                "test-set size."
            )
            if not resolvable:
                lines.append(
                    "It is reported as such and is **not** claimed as evidence either way."
                )
            lines.append("")

    # --- ablation ---
    if rows:
        lines += [
            "### 6.2 Ablation — all rows on the identical test set",
            "",
            "| Config | Macro-F1 | Accuracy | ROC-AUC | MAE avg | R² avg | α n/s/f |",
            "|---|---|---|---|---|---|---|",
        ]
        for row in rows:
            reg = row.get("regression_averaged", {})
            alpha = row.get("mean_alpha", {})
            name = row["id"].replace("_", " ")
            if row["id"] == highlight:
                name = f"**{name}** ⟵ control"
            alphas = " / ".join(
                fmt(alpha[m], 2) if m in alpha else "—" for m in ("numeric", "speech", "facial")
            )
            lines.append(
                f"| {name} | {fmt(row.get('macro_f1'))} | {fmt(row.get('accuracy'))} | "
                f"{fmt(row.get('roc_auc'))} | {fmt(reg.get('mae'), 3)} | {fmt(reg.get('r2'), 3)} | {alphas} |"
            )
        lines.append("")

    # --- regression ---
    if reg_ci:
        lines += [
            "### 6.3 Regression (Objective 2), original units",
            "",
            "| Target | MAE [95% CI] | R² [95% CI] |",
            "|---|---|---|",
        ]
        for target, entries in reg_ci.items():
            lines.append(
                f"| {target} | {fmt_ci(entries.get('mae'), 3)} | {fmt_ci(entries.get('r2'), 3)} |"
            )
        lines.append("")

    # --- branches ---
    branch_rows = []
    if branches["numeric"].get("ensemble"):
        e = branches["numeric"]["ensemble"]
        branch_rows.append(("Numeric (soft-vote ensemble)", e.get("macro_f1"), e.get("accuracy"), "4-class"))
    if branches["speech"].get("emotion_8class"):
        e = branches["speech"]["emotion_8class"]
        branch_rows.append(("Speech (speaker-independent)", e.get("macro_f1"), e.get("accuracy"), "8-class emotion"))
    if branches["facial"].get("emotion_7class"):
        e = branches["facial"]["emotion_7class"]
        branch_rows.append(("Facial (flip TTA)", e.get("macro_f1"), e.get("accuracy"), "7-class emotion"))
    if branch_rows:
        lines += [
            "### 6.4 Individual branches",
            "",
            "| Branch | Macro-F1 | Accuracy | Task |",
            "|---|---|---|---|",
        ]
        for name, f1, accuracy, task in branch_rows:
            lines.append(f"| {name} | {fmt(f1)} | {fmt(accuracy)} | {task} |")
        lines.append("")
        if branches["speech"].get("gbm_baseline"):
            base = branches["speech"]["gbm_baseline"]
            lines.append(
                f"Speech classical-feature GBM baseline: macro-F1 {fmt(base.get('macro_f1'))}. "
                "Reported so that any gain from the deep model is a measured delta."
            )
            lines.append("")
        if branches["facial"].get("pretrained_loaded") is False:
            lines.append(
                "> **Note:** ImageNet weights were unavailable during this run, so the facial "
                "branch started from random initialisation. Its numbers are several points "
                "below what a normal run produces."
            )
            lines.append("")

    # --- robustness ---
    if missing:
        lines += [
            "### 6.5 Missing-modality robustness",
            "",
            "| Condition | Macro-F1 | Δ vs full |",
            "|---|---|---|",
        ]
        baseline = missing.get("all_present", {}).get("macro_f1")
        lines.append(f"| all present | {fmt(baseline)} | — |")
        for key, value in missing.items():
            if not key.startswith("without_"):
                continue
            lines.append(
                f"| {key.replace('_', ' ')} | {fmt(value.get('macro_f1'))} | "
                f"{value.get('delta_macro_f1', 0):+.4f} |"
            )
        lines.append("")

    # --- calibration + leakage ---
    if fusion.get("calibration"):
        cal = fusion["calibration"]
        lines += [
            "### 6.6 Calibration",
            "",
            f"Temperature **{fmt(cal.get('temperature'), 4)}** fitted on the validation split. "
            f"NLL {fmt(cal.get('nll_before'))} → {fmt(cal.get('nll_after'))}; "
            f"ECE {fmt(cal.get('ece_before'))} → {fmt(cal.get('ece_after'))}. "
            "Temperature scaling is monotone, so accuracy and macro-F1 are unchanged.",
            "",
        ]
    if leakage:
        lines += [
            "### 6.7 Leakage verdict",
            "",
            f"Best probe `{leakage.get('best_probe')}` reached "
            f"**{fmt(leakage.get('best_accuracy'))}** against a threshold of "
            f"{leakage.get('threshold')} — the label "
            f"**{'is' if leakage.get('is_derived') else 'is not'}** treated as derived from the "
            "three severity scores. Those scores are excluded from all classifier inputs "
            "either way. See `leakage_analysis.md`.",
            "",
        ]

    # --- short README version ---
    short = [
        "| Metric | Value [95% CI] |",
        "|---|---|",
        f"| **Macro-F1** (fused, headline) | **{fmt_ci(ci.get('macro_f1'))}** |",
        f"| Accuracy | {fmt_ci(ci.get('accuracy'))} |",
        f"| ROC-AUC (OvR macro) | {fmt_ci(ci.get('roc_auc_ovr_macro'))} |",
    ]
    if control:
        short.append(
            f"| Control-set drop (label-shuffled pairing) | {control.get('absolute_drop', 0):+.4f} |"
        )
    short += ["", "Full tables: [`reports/TECHNICAL_REPORT.md`](reports/TECHNICAL_REPORT.md)."]

    return "\n".join(lines).strip(), "\n".join(short).strip()


def inject(path: Path, block: str) -> bool:
    if not path.exists():
        logger.warning("%s not found; skipping.", path)
        return False
    text = path.read_text(encoding="utf-8")
    if START not in text or END not in text:
        logger.warning("%s has no AUTO:results markers; skipping.", path.name)
        return False
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    path.write_text(f"{head}{START}\n{block}\n{END}{tail}", encoding="utf-8")
    logger.info("updated %s", path.name)
    return True


def main() -> int:
    cfg = load_config(profile="fast")
    full, short = build(cfg)
    root = Path(cfg.paths.root)
    updated = sum([
        inject(Path(cfg.paths.reports) / "TECHNICAL_REPORT.md", full),
        inject(root / "README.md", short),
    ])
    print(f"Injected result tables into {updated} document(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
