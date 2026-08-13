#!/usr/bin/env python
"""One command runs the entire ML pipeline.

    python run_all.py --fast     # CPU, reduced epochs, ~20 min — run this first
    python run_all.py --full     # full training, auto-detects CUDA
    python run_all.py --smoke    # ~2 min, verifies the pipeline end to end

Runs the nine numbered scripts in order, each in its own subprocess so a failure
in one stage cannot leave a half-initialised module state behind, and prints a
summary table at the end.

Every stage is idempotent and resumes from cached intermediates, so an
interrupted run can simply be started again. ``--from`` and ``--only`` restrict
which stages execute when iterating on one part of the pipeline.

Before anything trains, the raw data layout is validated. Failing there takes
two seconds; failing fifteen minutes into facial training because a folder was
misnamed does not.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.config import get_logger, load_config  # noqa: E402

logger = get_logger("run_all")

BANNER = "=" * 78

STAGES: list[tuple[str, str, str]] = [
    ("01", "01_preprocess.py", "validate data, build caches, splits, leakage test"),
    ("02", "02_train_numeric.py", "numeric branch: LightGBM, CatBoost, MLP"),
    ("03", "03_train_speech.py", "speech branch: CNN + BiGRU + attention"),
    ("04", "04_train_facial.py", "facial branch: pretrained backbone"),
    ("05", "05_build_virtual_participants.py", "virtual participants + shuffled control"),
    ("06", "06_train_fusion.py", "fusion: gated cross-modal attention, dual heads"),
    ("07", "07_evaluate_all.py", "metrics, 10 ablation rows, bootstrap CIs, curves"),
    ("08", "08_explainability.py", "SHAP, Grad-CAM++, audio saliency, modality alphas"),
    ("09", "09_export_web_artifacts.py", "ONNX export + website JSON bundle"),
]

# Not a numbered pipeline stage: it only rewrites the marked result tables in
# README.md and TECHNICAL_REPORT.md from artifacts/metrics/, so that no metric is
# ever typed by hand into a document.
REPORT_SCRIPT = "build_report_tables.py"


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the complete multimodal pipeline.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    profile = parser.add_mutually_exclusive_group()
    profile.add_argument("--fast", action="store_true",
                         help="CPU profile: reduced epochs, subsampled facial train split")
    profile.add_argument("--full", action="store_true",
                         help="full training, GPU-aware (auto-detects CUDA)")
    parser.add_argument("--smoke", action="store_true",
                        help="2 epochs over a few batches per stage — verifies the whole "
                             "pipeline runs without training anything useful")
    parser.add_argument("--force", action="store_true",
                        help="retrain every stage, ignoring existing checkpoints")
    parser.add_argument("--device", default=None, choices=["cpu", "cuda", "mps"])
    parser.add_argument("--use-wav2vec2", action="store_true",
                        help="fine-tune wav2vec2 for speech (needs a GPU; skipped on CPU)")
    parser.add_argument("--from", dest="from_stage", default=None, metavar="NN",
                        help="start at this stage number (e.g. --from 06)")
    parser.add_argument("--only", default=None, metavar="NN[,NN]",
                        help="run only these stage numbers (e.g. --only 07,08)")
    parser.add_argument("--stop-on-error", action="store_true", default=True,
                        help="abort the run when a stage fails (default)")
    parser.add_argument("--continue-on-error", dest="stop_on_error", action="store_false",
                        help="keep going after a failed stage")
    return parser.parse_args(argv)


def selected_stages(args) -> list[tuple[str, str, str]]:
    stages = STAGES
    if args.only:
        wanted = {s.strip().zfill(2) for s in args.only.split(",")}
        unknown = wanted - {s[0] for s in STAGES}
        if unknown:
            raise SystemExit(f"Unknown stage number(s): {sorted(unknown)}. "
                             f"Valid: {[s[0] for s in STAGES]}")
        return [s for s in stages if s[0] in wanted]
    if args.from_stage:
        start = args.from_stage.zfill(2)
        if start not in {s[0] for s in STAGES}:
            raise SystemExit(f"Unknown stage {start}. Valid: {[s[0] for s in STAGES]}")
        index = next(i for i, s in enumerate(STAGES) if s[0] == start)
        return stages[index:]
    return stages


# Stages 01 and 05 do not train anything, so they have no --smoke or --device
# flags. Passing those to them is an error, not a no-op.
TRAINING_SCRIPTS = {
    "02_train_numeric.py", "03_train_speech.py", "04_train_facial.py",
    "06_train_fusion.py", "07_evaluate_all.py", "08_explainability.py",
    "09_export_web_artifacts.py",
}


def build_command(script: str, args, profile: str) -> list[str]:
    command = [sys.executable, str(ROOT / "scripts" / script), "--profile", profile]
    if args.force:
        command.append("--force")
    if script in TRAINING_SCRIPTS:
        if args.smoke:
            command.append("--smoke")
        if args.device:
            command += ["--device", args.device]
    if args.use_wav2vec2 and script == "03_train_speech.py":
        command.append("--use-wav2vec2")
    return command


def main(argv=None) -> int:
    args = parse_args(argv)
    profile = "full" if args.full else "fast"
    started = time.time()

    cfg = load_config(profile=profile)

    print(BANNER)
    print("MULTIMODAL PSYCHIATRIC ASSESSMENT — FULL PIPELINE")
    print(BANNER)
    print(f"profile        {profile}" + ("  (smoke: 2 epochs, few batches)" if args.smoke else ""))
    print(f"seed           {int(cfg.seed.global_)}")
    print(f"headline       {cfg.evaluation.headline_metric} "
          "(never accuracy — see reports/LIMITATIONS.md)")
    print(f"repository     {ROOT}")

    stages = selected_stages(args)
    if len(stages) != len(STAGES):
        print(f"stages         {[s[0] for s in stages]} (subset)")

    # ---- validate the raw data before anything expensive runs -------------
    if stages and stages[0][0] == "01":
        print("\n-- pre-flight: raw data layout " + "-" * 46)
        check = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "01_preprocess.py"),
             "--profile", profile, "--validate-only"],
            cwd=ROOT,
        )
        if check.returncode != 0:
            print("\nRaw data validation failed. Nothing was trained.")
            print("See data/raw/README.md for the expected layout.")
            return 1

    # ---- run ---------------------------------------------------------------
    results: list[dict] = []
    for number, script, description in stages:
        print("\n" + BANNER)
        print(f"STAGE {number} — {description}")
        print(BANNER, flush=True)

        stage_started = time.time()
        completed = subprocess.run(build_command(script, args, profile), cwd=ROOT)
        elapsed = time.time() - stage_started

        results.append({
            "stage": number, "script": script, "description": description,
            "returncode": completed.returncode, "seconds": elapsed,
        })

        if completed.returncode != 0:
            print(f"\nSTAGE {number} FAILED (exit {completed.returncode}) after {elapsed:.1f}s")
            if args.stop_on_error:
                _summary(results, time.time() - started, profile, aborted=True)
                print("\nFix the error above and re-run. Completed stages are cached, so")
                print(f"you can resume with:  python run_all.py --{profile} --from {number}")
                return completed.returncode
            print("Continuing (--continue-on-error).")

    # Refresh the documents' result tables from whatever metrics now exist.
    if any(r["stage"] in ("07", "09") and r["returncode"] == 0 for r in results):
        print("\n" + BANNER)
        print("Updating result tables in README.md and reports/TECHNICAL_REPORT.md")
        print(BANNER, flush=True)
        subprocess.run([sys.executable, str(ROOT / "scripts" / REPORT_SCRIPT)], cwd=ROOT)

    _summary(results, time.time() - started, profile, aborted=False)

    if all(r["returncode"] == 0 for r in results):
        print("\nNext steps:")
        print("  1. cd web && npm install && npm run dev        # the site, on real artifacts")
        print("  2. uvicorn backend.main:app --port 7860        # live inference backend")
        print("  3. see DEPLOY.md for Vercel + Hugging Face Spaces")
        print("\nResults: reports/TECHNICAL_REPORT.md, artifacts/metrics/, artifacts/figures/")
    return 0 if all(r["returncode"] == 0 for r in results) else 1


def _summary(results: list[dict], total: float, profile: str, aborted: bool) -> None:
    print("\n" + BANNER)
    print("PIPELINE SUMMARY" + ("  (ABORTED)" if aborted else ""))
    print(BANNER)
    print(f"{'stage':<7s}{'status':<10s}{'time':>9s}   description")
    print("-" * 78)
    for entry in results:
        status = "ok" if entry["returncode"] == 0 else f"FAIL {entry['returncode']}"
        print(f"{entry['stage']:<7s}{status:<10s}{entry['seconds']:>8.1f}s   {entry['description']}")
    print("-" * 78)
    ran = len(results)
    ok = sum(1 for r in results if r["returncode"] == 0)
    print(f"{ok}/{ran} stage(s) succeeded in {total / 60:.1f} min (profile={profile})")
    print(BANNER)


if __name__ == "__main__":
    raise SystemExit(main())
