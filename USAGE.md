# Using MEND — a practical guide

This guide is written for someone who wants to **apply MEND to their own cohort**. No prior familiarity with this repository is assumed. If you only want the numbers behind the paper, skip to `data/intermediate/` and `supplementary/`.

The toolkit is designed to be picked up and used. Nothing here is a locked-away artefact for inspection.

---

## 0. Set up the environment (one time)

```bash
cd <repo>/code
pip install -r requirements.txt
python paths.py          # prints PROJECT_ROOT, DEVICE (cuda/cpu), PYTHON_EXE
```

A GPU is optional: MEND detects CUDA automatically and falls back to CPU. Python 3.10 or newer is recommended.

---

## 1. Prepare your data (the only format you need to know)

MEND takes **one compressed NumPy archive** as input — not an h5ad file, not a CSV. Build it from your own donor-level expression matrix:

```python
import numpy as np
np.savez_compressed(
    "data/processed/dataset.npz",
    X=np.asarray(X, dtype=np.float32),                 # (n, d) raw values, NOT scaled
    Y=np.asarray(Y, dtype=np.float32),                 # (n, t) target matrix
    groups=np.asarray(groups, dtype="<U64"),           # (n,) donor / batch id
    cond=np.asarray(cond, dtype=np.int32),             # (n,) cell-type index; zeros if none
    cond_levels=np.asarray(cond_levels, dtype="<U64"), # (k,) readable condition names
    feature_names=np.asarray(feature_names, dtype="<U128"),
    target_names=np.asarray(target_names, dtype="<U64"),
    modality_ends=np.asarray(modality_ends, dtype=np.int32),   # e.g. [24, 40]
    modality_names=np.asarray(modality_names, dtype="<U64"),
    task_type=np.array("classification", dtype="<U16"),
    sample_ids=np.asarray(sample_ids, dtype="<U64"),
)
```

Key points:
- **Do not scale, impute, or select features beforehand.** MEND does that inside each cross-validation fold.
- `groups` is the donor/batch key that keeps folds separated — it must never leak.
- If you have a second, independent cohort, write it the same way to `data/external/dataset_external.npz`.
- A ready-made example you can inspect is included at `data/processed/dataset_v4.npz`.

To read an archive back and check it: `from build_dataset import load_dataset; load_dataset("data/processed/dataset.npz")`.

---

## 2. Run the full pipeline

From the `code/` directory:

```bash
python data_qc.py                     # 1. quality and leakage checks
python tuner.py --quick               # 2. hyperparameter search and ablation
python trainer.py --config results/tuning/best_config.json --tag myrun   # 3. train
python baselines.py --quick           # 4. classical baselines, same protocol
python stats_tests.py                 # 5. statistical comparisons
python interpret.py --quick           # 6. program- and gene-level attribution
python tables.py                      # 7. tables (CSV + LaTeX + Markdown)
python figures.py                     # 8. summary figures
```

**One-command version:**

```bash
python run_all.py --all --skip download
```

This runs the stages in order (`download → build → qc → tune → train → baselines → stats → gate → interpret → figures → tables → paper`), skips stages already completed, and continues from where it stopped if interrupted.

Want to see the plan first? `python run_all.py --all --dry-run`.
Want a small synthetic dataset to try the wiring? `python run_all.py --all --demo --quick`.

---

## 3. What you get out

| Output | Location | Use |
|---|---|---|
| Donor scores and cross-validation tables | `results/` | downstream analysis |
| Frozen intermediate tables (JSON/CSV) | `data/intermediate/` | inspect and compare your outputs |
| Program and gene attribution | `results/interpret/` | mechanistic hypotheses |
| Publication summary figures | `figures/` | visualise your results |
| Complete Supplementary Materials | `supplementary/` | full methods and disclosure |

---

## 4. Working from h5ad instead (optional)

If your data come from the same idiopathic-inflammatory-myopathy muscle atlas, the encoding chain is:

```
fetch_marker_sequences.py → encode_marker_prior.py → build_programs.py → build_dataset.py
```

This path needs external model weights (ESM/ProtBert/ProtGPT2) and has a few environment-specific paths in `paths.py`; adjust those to your machine. **If you already have your own `.npz`, you can skip this entire section.**

---

## 5. Questions

Open an issue in this repository. The intermediate data and the Supplementary Materials are provided precisely so you can see what each stage produces and make use of it directly.
