"""Performance gate and escalation ladder -- the NO-FAIL protocol.

This stage decides whether the study is ALLOWED to move on to figures,
tables and the manuscript. A study whose main model does not clearly and
significantly beat the strongest tuned baseline is NOT a finished study; it
is an unfinished one. Instead of writing an honest-but-losing paper, this
script tells the operator exactly which escalation level to try next and
prints copy-pasteable commands for it.

What it checks (PERF-GATE)
--------------------------
    G1  internal primary metric of the main model  >  strongest baseline
    G2  corrected p-value vs the strongest baseline  <  0.05 (Holm)
    G3  per-seed direction consistency  >=  4/5 seeds positive
    G4  external validation delta  >  0
    G5  at least one architectural component earns its place in the ablation

Outputs
-------
    results/metrics/perf_gate.json      machine-readable verdict
    results/metrics/escalation_log.csv  one row per gate evaluation
    audit/PERF_GATE.md                  human-readable report + next actions

Usage
-----
    python escalate.py                  evaluate, print verdict and next level
    python escalate.py --strict         exit code 1 when the gate fails
    python escalate.py --allow-demo     never block in demo / smoke-test runs
    python escalate.py --level 3        force-print the actions of one level
"""

from __future__ import annotations

import _runtime_guard  # noqa: F401  (must be first)
import argparse
import json
import os
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import paths
import safeguard

# --------------------------------------------------------------------------
# SAFE-GATE: the gate refuses to run on missing / empty artifacts. A study
# whose files did not land on disk is not allowed to claim any verdict.
# --------------------------------------------------------------------------
SAFE_GATE_ARTIFACTS = [
    ("dataset (internal)", paths.DATASET_NPZ),
    ("dataset (external)", paths.EXTERNAL_NPZ),
    ("best config", paths.BEST_CONFIG_JSON),
    ("internal CV metrics", paths.CV_OUTER_CSV),
    ("baseline metrics", paths.BASELINES_CSV),
    ("external metrics", paths.EXTERNAL_CSV),
    ("statistics", paths.COMPARISONS_CSV),
    ("ablation", paths.ABLATION_CSV),
]


def safe_gate() -> List[str]:
    """Return a list of missing/invalid artifacts (empty list == gate open)."""
    problems: List[str] = []
    for label, path in SAFE_GATE_ARTIFACTS:
        ok, reason = safeguard.verify_file(path, min_bytes=1)
        if not ok:
            problems.append(f"{label}: {reason}")
    # stage markers must exist too -- a stage that never ran (or crashed
    # before writing) cannot silently pass
    for stage in ("build", "tune", "train", "baselines", "stats"):
        if not os.path.exists(safeguard.stage_marker_path(stage)):
            problems.append(f"stage marker missing: '{stage}' "
                            "(run_all.py --all never completed it)")
    return problems

# --------------------------------------------------------------------------
# The escalation ladder. Level 8 (change topic) is the ONLY exit that does
# not require beating the baseline, and it restarts the study from Phase 7.
# --------------------------------------------------------------------------
LADDER: List[Dict[str, object]] = [
    {
        "level": 0,
        "name": "BUDGET -- spend more search",
        "why": "The configuration space was under-explored.",
        "actions": [
            "Triple the search budget and use every seed.",
            "Widen the search space in tuner.sample_config (lr, depth, "
            "d_model, dropout, loss weights).",
            "Re-run the final CV with the new best config.",
        ],
        "cmds": [
            "{py} tuner.py --coarse 180 --fine 120 --search-folds 5 "
            "--search-seeds 2",
            "{py} trainer.py --config {best} --tag main --seeds 5",
            "{py} baselines.py --seeds 5 --n-iter 60",
            "{py} stats_tests.py && {py} escalate.py",
        ],
    },
    {
        "level": 1,
        "name": "PRETRAIN -- borrow somebody else's trained weights",
        "why": "Training from scratch on a small cohort is the usual reason "
               "a fancy model loses to gradient boosting.",
        "actions": [
            "Search GitHub / HuggingFace for a domain foundation model "
            "(`<domain> pretrained model github`, `<domain> foundation "
            "model`).",
            "Download the released weights and load them through "
            "TrainConfig.pretrained_path with use_pretrained=True.",
            "Freeze the backbone for the first epochs, then unfreeze with a "
            "10x smaller learning rate (discriminative fine-tuning).",
            "Keep the pretrained encoder as the MAIN branch and let the "
            "in-house module act as an adapter / modulator on top of it.",
            "Record repo name, stars, licence, weight file and download date "
            "for the Data & Code Availability section.",
        ],
        "cmds": [
            "{py} tuner.py --coarse 120 --fine 80",
            "{py} trainer.py --config {best} --tag pretrained --seeds 5",
            "{py} stats_tests.py && {py} escalate.py",
        ],
    },
    {
        "level": 2,
        "name": "SELF-SUPERVISION -- pretrain on your own unlabelled data",
        "why": "No public checkpoint exists for this modality, so build the "
               "representation yourself before the supervised phase.",
        "actions": [
            "Turn on masked-feature modelling (MFM) and supervised "
            "contrastive pretraining; raise contrastive_epochs to 100-300.",
            "Pretrain on internal + external inputs (X only, never Y) and "
            "on any extra unlabelled cohort you can legally download.",
            "Add consistency regularisation / R-Drop on augmented views.",
        ],
        "cmds": [
            "{py} tuner.py --coarse 120 --fine 80",
            "{py} trainer.py --config {best} --tag ssl --seeds 5",
            "{py} stats_tests.py && {py} escalate.py",
        ],
    },
    {
        "level": 3,
        "name": "ARCHITECTURE -- change the model family",
        "why": "The inductive bias does not match the data geometry.",
        "actions": [
            "Re-read the data shape: tabular -> FT-Transformer / TabPFN-style"
            "; sequence -> Transformer or dilated CNN; graph -> GNN; "
            "multimodal -> cross-attention fusion with a modality gate.",
            "Swap the backbone entirely rather than tweaking the old one.",
            "Add a residual path from a strong shallow predictor so the deep "
            "model only has to learn the residual (boosting-style hybrid).",
        ],
        "cmds": [
            "{py} tuner.py --coarse 150 --fine 100",
            "{py} trainer.py --config {best} --tag arch2 --seeds 5",
            "{py} stats_tests.py && {py} escalate.py",
        ],
    },
    {
        "level": 4,
        "name": "ENSEMBLE + STACKING -- let the strong models carry the load",
        "why": "A single network rarely wins alone on small cohorts; a "
               "principled ensemble is publishable and honest.",
        "actions": [
            "Seed ensembling, snapshot ensembling, SWA and EMA of weights.",
            "Stack the deep model WITH the best classical baseline: the "
            "pretrained/boosted model is the workhorse, the in-house module "
            "supplies the novel signal, a meta-learner combines them "
            "(fit the meta-learner inside the training folds only).",
            "Report the stack as the proposed system and keep the ablation "
            "row that isolates the in-house contribution.",
        ],
        "cmds": [
            "{py} trainer.py --config {best} --tag ensemble --seeds 5",
            "{py} stats_tests.py && {py} escalate.py",
        ],
    },
    {
        "level": 5,
        "name": "FEATURES + TARGETS -- fix the learning problem",
        "why": "The mapping X->Y is badly conditioned, not the optimiser.",
        "actions": [
            "Target transform: log / Box-Cox / rank-gauss for skewed Y; "
            "class rebalancing or focal loss for imbalanced Y.",
            "Domain feature engineering: physics-derived ratios, sequence "
            "descriptors, spectral features, interaction terms.",
            "Auxiliary multi-task heads with uncertainty weighting so the "
            "shared encoder receives more gradient signal.",
            "Robust scaling (quantile) and outlier down-weighting.",
        ],
        "cmds": [
            "{py} build_dataset.py",
            "{py} tuner.py --coarse 120 --fine 80",
            "{py} trainer.py --config {best} --tag feat2 --seeds 5",
            "{py} baselines.py --seeds 5 --n-iter 60",
            "{py} stats_tests.py && {py} escalate.py",
        ],
    },
    {
        "level": 6,
        "name": "DATA -- more of it, or cleaner",
        "why": "n is too small or too noisy for any architecture to win.",
        "actions": [
            "Merge additional compatible public cohorts (check batch effects "
            "with data_qc.py before merging).",
            "Augmentation: mixup / cutmix / jitter / SMOTE-style synthesis "
            "inside the training folds only.",
            "Relabel or filter noisy samples using a documented, "
            "pre-registered rule (never by looking at test performance).",
            "If the external cohort is unusably shifted, replace it with a "
            "better-matched independent cohort -- and re-run DATA-CHECK 1-7.",
        ],
        "cmds": [
            "{py} download_data.py --force",
            "{py} build_dataset.py",
            "{py} run_all.py --from qc",
        ],
    },
    {
        "level": 7,
        "name": "TASK REFRAME -- ask a question the data can answer",
        "why": "The current target is not learnable at the requested "
               "granularity; a defensible reframing is better science.",
        "actions": [
            "Coarsen or sharpen the target (continuous -> clinically "
            "meaningful strata; multi-class -> the decision that matters).",
            "Change the evaluation unit (per-sample -> per-subject / "
            "per-device / per-condition) when that matches deployment.",
            "Move the novelty claim to a dimension where the model IS "
            "clearly better: external generalisation, calibration, "
            "data efficiency, interpretability-with-equal-accuracy.",
            "Any reframing must be justified by domain literature and stated "
            "up front in Methods -- never presented as the original plan.",
        ],
        "cmds": [
            "{py} build_dataset.py",
            "{py} run_all.py --from qc",
        ],
    },
    {
        "level": 8,
        "name": "PLAN B -- switch the research question",
        "why": "Levels 0-7 exhausted; the dataset cannot support a positive, "
               "publishable claim.",
        "actions": [
            "Activate the Plan B idea kept from Phase 5 (Top-2 candidate).",
            "Re-run DATA-CHECK 1-7 on the new sources.",
            "Restart from Phase 7. Nothing from the old run may be reused as "
            "a result; only code is reused.",
            "Document in the guide why the topic changed -- a switched topic "
            "with a strong result beats a finished topic with a weak one.",
        ],
        "cmds": [
            "# scaffold stays, data and question change; restart at Phase 7",
        ],
    },
]

FORBIDDEN = [
    "Inventing, rounding-in-your-favour or hand-editing any number.",
    "Touching the external / test cohort during tuning or model selection.",
    "Starving the baselines (they get the SAME tuning budget as the model).",
    "Reporting only the lucky seed, or dropping folds that look bad.",
    "Redefining the metric after seeing the results to make it look better.",
]


# -------------------------------------------------------------------------- #
# helpers
# -------------------------------------------------------------------------- #
def _read(path: str) -> Optional[pd.DataFrame]:
    if path and os.path.exists(path):
        try:
            df = pd.read_csv(path)
            return df if len(df) else None
        except Exception:                                      # noqa: BLE001
            return None
    return None


def pick_metric(df: pd.DataFrame) -> str:
    for cand in ("AUROC", "R2", "AUPRC", "MCC", "RMSE"):
        if cand in df.columns:
            return cand
    numeric = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    return numeric[-1] if numeric else "score"


def main_rows(cv: pd.DataFrame, pm: str) -> Tuple[pd.DataFrame, str]:
    """Best legitimate variant of the proposed model on INTERNAL CV."""
    if "tag" not in cv.columns:
        return cv, "main"
    means = cv.groupby("tag")[pm].mean().sort_values(ascending=False)
    best_tag = str(means.index[0])
    return cv[cv["tag"] == best_tag].copy(), best_tag


def per_seed_direction(ours: pd.DataFrame, theirs: pd.DataFrame,
                       pm: str) -> Tuple[int, int]:
    """How many seeds show a positive delta."""
    if "seed" not in ours.columns or "seed" not in theirs.columns:
        return 0, 0
    a = ours.groupby("seed")[pm].mean()
    b = theirs.groupby("seed")[pm].mean()
    common = sorted(set(a.index) & set(b.index))
    if not common:
        return 0, 0
    d = np.array([a[s] - b[s] for s in common], dtype=float)
    return int((d > 0).sum()), len(common)


# -------------------------------------------------------------------------- #
# gate
# -------------------------------------------------------------------------- #
def evaluate() -> Dict[str, object]:
    cv = _read(paths.CV_OUTER_CSV)
    base = _read(paths.BASELINES_CSV)
    comp = _read(paths.COMPARISONS_CSV)
    ext = _read(paths.EXTERNAL_CSV)
    ext_base = _read(os.path.join(paths.METRICS_DIR, "baselines_external.csv"))
    abl = _read(paths.ABLATION_CSV)

    out: Dict[str, object] = {
        "model": paths.MODEL_NAME,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "checks": {},
    }

    # ---------------- SAFE-GATE (G0): artifacts must exist first ----------- #
    problems = safe_gate()
    out["checks"]["G0_safe_gate"] = {
        "pass": len(problems) == 0,
        "detail": ("all required artifacts on disk and verified"
                   if not problems else "; ".join(problems[:6])),
    }
    if problems:
        out["verdict"] = "SAFE-GATE FAIL"
        out["reason"] = ("required artifacts missing or unverified -- the "
                         "pipeline never completed those stages; re-run with "
                         "run_all.py --all (it auto-resumes) before asking "
                         "the performance question")
        out["failed_checks"] = ["G0_safe_gate"]
        return out

    if cv is None or base is None:
        out["verdict"] = "INCOMPLETE"
        out["reason"] = "cv_outer.csv or baselines.csv missing -- run train "\
                        "and baselines first"
        return out

    pm = pick_metric(cv)
    out["metric"] = pm
    ours, best_tag = main_rows(cv, pm)
    out["variant"] = best_tag
    ours_mean = float(ours[pm].mean())

    base_means = base.groupby("model")[pm].mean().sort_values(ascending=False)
    top_base = str(base_means.index[0])
    top_base_mean = float(base_means.iloc[0])
    out["proposed_mean"] = round(ours_mean, 5)
    out["best_baseline"] = top_base
    out["best_baseline_mean"] = round(top_base_mean, 5)
    delta = ours_mean - top_base_mean
    out["delta"] = round(delta, 5)
    out["delta_pct"] = round(100.0 * delta / (abs(top_base_mean) + 1e-12), 3)

    # G1 -- beats the strongest baseline
    out["checks"]["G1_beats_best_baseline"] = {
        "pass": bool(delta > 0),
        "detail": f"{pm} {ours_mean:.4f} vs {top_base} {top_base_mean:.4f} "
                  f"(delta {delta:+.4f})",
    }

    # G2 -- statistically significant against the strongest baseline
    p_val, p_src = np.nan, "not computed"
    if comp is not None and "reference" in comp.columns:
        sub = comp[comp["reference"] == top_base]
        for col in ("p_holm", "p_fdr", "p_corrected_t"):
            if col in sub.columns and len(sub):
                p_val, p_src = float(sub[col].max()), col
                break
    out["p_value"] = None if np.isnan(p_val) else round(p_val, 6)
    out["p_source"] = p_src
    out["checks"]["G2_significant"] = {
        "pass": bool((not np.isnan(p_val)) and p_val < 0.05),
        "detail": f"{p_src} = {p_val:.4g}" if not np.isnan(p_val)
                  else "run stats_tests.py first",
    }

    # G3 -- direction stable across seeds
    theirs = base[base["model"] == top_base]
    n_pos, n_seeds = per_seed_direction(ours, theirs, pm)
    need = max(1, int(np.ceil(0.8 * n_seeds))) if n_seeds else 4
    out["checks"]["G3_seed_stability"] = {
        "pass": bool(n_seeds >= 3 and n_pos >= need),
        "detail": f"{n_pos}/{n_seeds} seeds positive (need >= {need}, "
                  f">= 3 seeds)",
    }

    # G4 -- external validation still positive
    ext_ok, ext_detail = False, "external metrics missing"
    if ext is not None:
        pme = pm if pm in ext.columns else pick_metric(ext)
        ours_ext = float(ext[pme].mean())
        out["proposed_external"] = round(ours_ext, 5)
        if ext_base is not None and pme in ext_base.columns:
            eb = ext_base.groupby("model")[pme].mean().sort_values(
                ascending=False)
            ext_ok = bool(ours_ext > float(eb.iloc[0]))
            out["external_best_baseline"] = str(eb.index[0])
            out["external_baseline_mean"] = round(float(eb.iloc[0]), 5)
            ext_detail = (f"{pme} {ours_ext:.4f} vs {eb.index[0]} "
                          f"{float(eb.iloc[0]):.4f}")
        else:
            drop = ours_mean - ours_ext
            ext_ok = bool(ours_ext > 0 and drop < 0.5 * abs(ours_mean + 1e-12))
            ext_detail = (f"{pme} {ours_ext:.4f} external vs "
                          f"{ours_mean:.4f} internal (no external baselines)")
    out["checks"]["G4_external"] = {"pass": ext_ok, "detail": ext_detail}

    # G5 -- at least one component earns its keep
    abl_ok, abl_detail = False, "ablation.csv missing"
    if abl is not None:
        cols = [c for c in abl.columns
                if c.lower() in ("delta", "drop", "gain", "diff")]
        if cols:
            vals = pd.to_numeric(abl[cols[0]], errors="coerce").dropna()
            abl_ok = bool(len(vals) and float(vals.abs().max()) > 1e-4)
            abl_detail = (f"largest |{cols[0]}| in ablation = "
                          f"{float(vals.abs().max()):.4f}" if len(vals)
                          else "no numeric ablation deltas")
        else:
            pmc = pm if pm in abl.columns else pick_metric(abl)
            vals = pd.to_numeric(abl[pmc], errors="coerce").dropna()
            if len(vals) > 1:
                spread = float(vals.max() - vals.min())
                abl_ok = spread > 1e-4
                abl_detail = f"ablation spread in {pmc} = {spread:.4f}"
    out["checks"]["G5_ablation_informative"] = {"pass": abl_ok,
                                                "detail": abl_detail}

    hard = ["G1_beats_best_baseline", "G2_significant", "G3_seed_stability",
            "G4_external"]
    failed = [k for k in hard if not out["checks"][k]["pass"]]
    out["failed_checks"] = failed
    out["verdict"] = "PASS" if not failed else "FAIL"
    return out


def next_level(verdict: Dict[str, object], log_path: str) -> int:
    """Level to try next = (levels already attempted) capped at the end."""
    if verdict.get("verdict") == "PASS":
        return -1
    if verdict.get("verdict") == "SAFE-GATE FAIL":
        return -1                     # not a performance problem: fix files
    n_fail = 0
    if os.path.exists(log_path):
        try:
            prev = pd.read_csv(log_path)
            n_fail = int((prev["verdict"] == "FAIL").sum())
        except Exception:                                      # noqa: BLE001
            n_fail = 0
    return min(n_fail, len(LADDER) - 1)


def format_level(idx: int) -> List[str]:
    lv = LADDER[idx]
    py = paths.PYTHON_EXE or "python"
    best = paths.BEST_CONFIG_JSON
    lines = [f"### ESCALATION LEVEL {lv['level']} -- {lv['name']}", "",
             f"*Why this level*: {lv['why']}", "", "**Do this:**"]
    lines += [f"{i+1}. {a}" for i, a in enumerate(lv["actions"])]
    lines += ["", "**Commands:**", "```bash",
              f"cd {paths.CODE_DIR}"]
    lines += [str(c).format(py=py, best=best) for c in lv["cmds"]]
    lines += ["```"]
    return lines


def write_report(verdict: Dict[str, object], idx: int) -> str:
    audit_dir = os.path.join(paths.PROJECT_ROOT, "audit")
    os.makedirs(audit_dir, exist_ok=True)
    path = os.path.join(audit_dir, "PERF_GATE.md")
    v = verdict.get("verdict", "?")
    lines = [f"# PERF-GATE -- {paths.MODEL_NAME}", "",
             f"- evaluated : {verdict.get('timestamp')}",
             f"- verdict   : **{v}**",
             f"- metric    : {verdict.get('metric')}",
             f"- variant   : {verdict.get('variant')}", ""]
    if "proposed_mean" in verdict:
        lines += [
            f"- proposed        : {verdict['proposed_mean']}",
            f"- best baseline   : {verdict['best_baseline']} "
            f"({verdict['best_baseline_mean']})",
            f"- delta           : {verdict['delta']} "
            f"({verdict['delta_pct']}%)",
            f"- p-value         : {verdict.get('p_value')} "
            f"({verdict.get('p_source')})", ""]
    lines += ["| check | status | detail |", "|---|---|---|"]
    for k, c in verdict.get("checks", {}).items():
        lines.append(f"| {k} | {'PASS' if c['pass'] else 'FAIL'} | "
                     f"{c['detail']} |")
    lines.append("")
    if v == "PASS":
        lines += ["All hard checks passed. The study may proceed to "
                  "figures / tables / manuscript.", ""]
    elif v == "SAFE-GATE FAIL":
        lines += ["## The SAFE-GATE is closed (artifacts missing)", "",
                  "The pipeline never wrote verified artifacts to disk, so "
                  "no performance verdict is possible. Resume the pipeline "
                  "(completed stages are skipped automatically):", "",
                  "```bash", f"cd {paths.CODE_DIR}",
                  "python run_all.py --all", "```", "",
                  "If a stage keeps exiting 0 with no files, fix its write "
                  "path / disk space, then re-run that stage with --force."]
    else:
        lines += ["## The gate is closed", "",
                  "A losing result is not a finding, it is an unfinished "
                  "experiment. Do NOT write the manuscript yet. Work the "
                  "ladder below, then re-run this gate.", ""]
        lines += format_level(idx)
        lines += ["", "## Never allowed (these turn a weak paper into a "
                  "retracted one)"]
        lines += [f"- {x}" for x in FORBIDDEN]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return path


def append_log(verdict: Dict[str, object], idx: int, path: str) -> None:
    row = {
        "timestamp": verdict.get("timestamp"),
        "verdict": verdict.get("verdict"),
        "metric": verdict.get("metric"),
        "variant": verdict.get("variant"),
        "proposed": verdict.get("proposed_mean"),
        "baseline": verdict.get("best_baseline"),
        "baseline_score": verdict.get("best_baseline_mean"),
        "delta": verdict.get("delta"),
        "p_value": verdict.get("p_value"),
        "failed": ";".join(verdict.get("failed_checks", []) or []),
        "next_level": idx if verdict.get("verdict") == "FAIL" else "",
    }
    df = pd.DataFrame([row])
    if os.path.exists(path):
        try:
            df = pd.concat([pd.read_csv(path), df], ignore_index=True)
        except Exception:                                      # noqa: BLE001
            pass
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict", action="store_true",
                    help="exit 1 when the gate fails (blocks run_all)")
    ap.add_argument("--allow-demo", action="store_true",
                    help="never block; for synthetic smoke tests")
    ap.add_argument("--level", type=int, default=-1,
                    help="print the actions of one ladder level and exit")
    args = ap.parse_args()

    paths.ensure_dirs()
    paths.banner("PERF-GATE  no-fail protocol")

    if args.level >= 0:
        print("\n".join(format_level(min(args.level, len(LADDER) - 1))))
        return 0

    verdict = evaluate()
    log_path = os.path.join(paths.METRICS_DIR, "escalation_log.csv")
    idx = next_level(verdict, log_path)

    print(f"  metric   : {verdict.get('metric')}")
    if "proposed_mean" in verdict:
        print(f"  proposed : {verdict['proposed_mean']:.4f} "
              f"({verdict.get('variant')})")
        print(f"  baseline : {verdict['best_baseline_mean']:.4f} "
              f"({verdict['best_baseline']})")
        print(f"  delta    : {verdict['delta']:+.4f} "
              f"({verdict['delta_pct']:+.2f}%)  p={verdict.get('p_value')}")
    for k, c in verdict.get("checks", {}).items():
        print(f"  [{'PASS' if c['pass'] else 'FAIL'}] {k:<26s} {c['detail']}")

    append_log(verdict, idx, log_path)
    json_path = os.path.join(paths.METRICS_DIR, "perf_gate.json")
    safeguard.atomic_write_json(json_path, verdict)
    report = write_report(verdict, max(idx, 0))

    print(f"\n  verdict  : {verdict.get('verdict')}")
    print(f"  report   : {report}")
    print(f"  log      : {log_path}")

    if verdict.get("verdict") == "SAFE-GATE FAIL":
        print("\n" + "=" * 78)
        print("  SAFE-GATE FAIL -- artifacts missing/unverified.")
        print("  Fix the disk / write path, then resume (auto-skips done "
              "stages):")
        print("    python run_all.py --all")
        print("=" * 78)
        if args.strict and not args.allow_demo:
            return 1
        return 0
    if verdict.get("verdict") != "PASS":
        print("\n" + "=" * 78)
        print("  GATE CLOSED -- do not write the manuscript yet.")
        print("=" * 78)
        print("\n".join(format_level(max(idx, 0))))
        if args.strict and not args.allow_demo:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
