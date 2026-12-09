"""Smoke test: train MEND baseline config on the real internal donor panel.

Not a reported result - pipeline verification only (H40 pre-flight spirit).
"""
from __future__ import annotations

import _runtime_guard  # noqa: F401
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths  # noqa: E402
from build_dataset import load_dataset  # noqa: E402
from trainer import (TrainConfig, inner_val_split,  # noqa: E402
                     predict, train_single)
from sklearn.metrics import balanced_accuracy_score, f1_score  # noqa: E402


def main() -> int:
    paths.ensure_dirs()
    paths.banner("SMOKE TRAIN (pipeline verification, not a result)")
    ds = load_dataset(paths.DATASET_NPZ)
    X, Y = ds["X"], ds["Y"].astype(int).ravel()
    C = np.asarray(ds["cond"]).astype(int)
    n_cond = len(ds["cond_levels"])
    print(f"X={X.shape} classes={sorted(set(Y))} cond={n_cond} "
          f"device={paths.DEVICE}")

    cfg = TrainConfig(
        n_classes=len(set(Y)),
        d_model=64, n_blocks=2, n_heads=4, dropout=0.25,
        n_tokens1=8, use_modality2=False, use_modality_gate=True,
        fusion="concat",
        use_contrastive=False, use_mfm=False, use_mixup=False,
        use_swa=True, use_sam=False, use_ema=True,
        max_epochs=60, patience=20, batch_size=16, lr=1.5e-3,
        loss_type="cb_focal", select_metric="val_macro_f1",
        label_smoothing=0.05,
    )
    tr_idx, va_idx = inner_val_split(ds, np.arange(len(X)), seed=0,
                                     val_frac=0.25)
    ends = [int(e) for e in ds["modality_ends"]]
    model, hist = train_single(cfg, X[tr_idx], np.zeros((len(tr_idx), 0)),
                               C[tr_idx], Y[tr_idx].reshape(-1, 1).astype(float),
                               X[va_idx], np.zeros((len(va_idx), 0)),
                               C[va_idx], Y[va_idx].reshape(-1, 1).astype(float),
                               n_cond, "classification", seed=0, verbose=True,
                               modality_ends=ends)
    outs = predict(model, cfg, X[va_idx], np.zeros((len(va_idx), 0)),
                   C[va_idx], n_cond, "classification")
    pred = np.argmax(outs[0], axis=1)
    print("selected:", hist.get("model_selected"), "epochs:", hist.get("epochs_run"))
    print("SMOKE val macro-F1 =", round(f1_score(Y[va_idx], pred, average="macro"), 4),
          "| bacc =", round(balanced_accuracy_score(Y[va_idx], pred), 4))
    print("SMOKE PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
