"""Publication figure driver (lightweight build-out).

This module is referenced by run_all.py's "figures" stage. It renders a compact
set of summary figures from the intermediate tables produced by the earlier
stages. The full publication-quality, multi-panel figures shipped with the
manuscript are in the repository's figures/ directory (vector PDF) and were
composed from these same frozen intermediate tables.

Usage
-----
    python figures.py

Outputs PNG summaries into paths.FIGURES_DIR (created if absent).
"""
from __future__ import annotations

import _runtime_guard  # noqa: F401  (must be first)
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import paths


def _load_first(pattern: str):
    import glob
    files = sorted(glob.glob(os.path.join(paths.STATS_DIR, pattern)))
    if not files:
        return None
    if files[0].endswith(".json"):
        with open(files[0], encoding="utf-8") as fh:
            return json.load(fh)
    return pd.read_csv(files[0])


def main():
    os.makedirs(paths.FIGURES_DIR, exist_ok=True)
    ablation = _load_first("v60_ablation*.json")
    made = 0
    if isinstance(ablation, dict) and "arms" in ablation:
        arms = ablation["arms"]
        names = list(arms.keys())
        means = [float(arms[n].get("mean_AUROC", 0)) for n in names]
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.barh(names, means, color="#3B6EA8")
        ax.set_xlabel("Mean AUROC")
        ax.set_title("MEND component accounting")
        fig.tight_layout()
        fig.savefig(os.path.join(paths.FIGURES_DIR, "summary_ablation.png"), dpi=300)
        plt.close(fig)
        made += 1
    print(f"[figures] wrote {made} summary figure(s) to {paths.FIGURES_DIR}")


if __name__ == "__main__":
    main()
