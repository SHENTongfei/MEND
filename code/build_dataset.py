"""Turn raw downloads into the canonical dataset.npz / dataset_external.npz.

Canonical schema (both files identical in structure)
----------------------------------------------------
    X              float32 (n, d)   feature matrix, RAW values (no scaling!)
    Y              float32 (n, t)   target matrix
    groups         <U64    (n,)     grouping key for GroupKFold (subject /
                                    cluster / scaffold / batch). Never leak.
    cond           int32   (n,)     CATEGORICAL condition index, e.g. cell type,
                                    material family, assay platform. Feeds the
                                    learnable embedding + FiLM. Use all-zeros
                                    with a single level if the study has none.
    cond_levels    <U64    (k,)     human-readable name of each condition index
    feature_names  <U128   (d,)
    target_names   <U64    (t,)
    modality_ends  int32   (m,)     cumulative column ends per modality;
                                    e.g. [24, 40] = modality 1 is cols 0:24,
                                    modality 2 is cols 24:40
    modality_names <U64    (m,)
    task_type      <U16    scalar   "regression" | "classification"
    sample_ids     <U64    (n,)

IMPORTANT: scaling / imputation / feature selection are NOT done here.
They happen inside each CV fold (trainer.py) to prevent leakage.

Usage
-----
    python build_dataset.py --demo          # synthetic data, for smoke tests
    python build_dataset.py                 # real build (fill in the TODOs)
"""

from __future__ import annotations

import _runtime_guard  # noqa: F401  (must be first)
import argparse
import os
import sys

import numpy as np

import paths


# --------------------------------------------------------------------------- #
# Saving / loading
# --------------------------------------------------------------------------- #
def save_dataset(
    path: str,
    X: np.ndarray,
    Y: np.ndarray,
    groups,
    feature_names,
    target_names,
    cond=None,
    cond_levels=None,
    modality_ends=None,
    modality_names=None,
    task_type: str = "regression",
    sample_ids=None,
) -> None:
    X = np.asarray(X, dtype=np.float32)
    Y = np.asarray(Y, dtype=np.float32)
    if Y.ndim == 1:
        Y = Y.reshape(-1, 1)
    n, d = X.shape
    t = Y.shape[1]

    if cond is None:
        cond = np.zeros(n, dtype=np.int32)
        cond_levels = ["all"]
    cond = np.asarray(cond, dtype=np.int32).reshape(-1)
    if cond_levels is None:
        cond_levels = [f"level_{i}" for i in range(int(cond.max()) + 1)]
    if modality_ends is None:
        modality_ends, modality_names = [d], ["all"]
    if sample_ids is None:
        sample_ids = np.array([f"s{i:05d}" for i in range(n)])

    assert Y.shape[0] == n, "X/Y row mismatch"
    assert len(groups) == n, "groups length mismatch"
    assert len(cond) == n, "cond length mismatch"
    assert cond.min() >= 0, "cond must be non-negative indices"
    assert int(cond.max()) < len(cond_levels), "cond index out of range"
    assert len(feature_names) == d, "feature_names length mismatch"
    assert len(target_names) == t, "target_names length mismatch"
    assert int(modality_ends[-1]) == d, "modality_ends must end at d"

    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(
        path,
        X=X,
        Y=Y,
        groups=np.asarray(groups).astype("<U64"),
        cond=cond,
        cond_levels=np.asarray(cond_levels).astype("<U64"),
        feature_names=np.asarray(feature_names).astype("<U128"),
        target_names=np.asarray(target_names).astype("<U64"),
        modality_ends=np.asarray(modality_ends).astype(np.int32),
        modality_names=np.asarray(modality_names).astype("<U64"),
        task_type=np.asarray(task_type),
        sample_ids=np.asarray(sample_ids).astype("<U64"),
    )
    print(f"  saved {path}")
    print(f"    X={X.shape}  Y={Y.shape}  "
          f"groups={len(set(map(str, groups)))} unique  "
          f"cond_levels={len(cond_levels)}  task={task_type}")


def load_dataset(path: str) -> dict:
    """Load a canonical npz into a plain dict."""
    z = np.load(path, allow_pickle=False)
    out = {k: z[k] for k in z.files}
    out["task_type"] = str(out["task_type"])
    # v3 builders wrote npz directly (np.savez_compressed) without the
    # sample_ids key that older save_dataset callers always emitted; the
    # canonical semantics there were donor ids == groups. Restore that view
    # here so all downstream consumers see a uniform schema (no data rewrite).
    if "sample_ids" not in out and "groups" in out:
        out["sample_ids"] = out["groups"]
    return out


def split_modalities(X: np.ndarray, modality_ends) -> tuple:
    """Return (X1, X2) using the first modality boundary. X2 may be width 0."""
    ends = [int(e) for e in modality_ends]
    if len(ends) == 1:
        return X, np.zeros((X.shape[0], 0), dtype=np.float32)
    return X[:, :ends[0]], X[:, ends[0]:ends[1]]


# --------------------------------------------------------------------------- #
# Demo generator (only for pipeline smoke tests -- NEVER for the paper)
# --------------------------------------------------------------------------- #
def make_demo(n: int, seed: int, shift: float = 0.0) -> dict:
    """Synthetic two-modality, two-task problem with genuine nonlinearity.

    A covariate shift can be injected to emulate an independent cohort.
    """
    rng = np.random.default_rng(seed)
    d1, d2, k_cond = 24, 16, 3
    m1 = rng.normal(shift * 0.35, 1.0, size=(n, d1))
    m2 = rng.normal(0.0, 1.0, size=(n, d2)) + shift * 0.2
    cond = rng.integers(0, k_cond, size=n)

    w1 = rng.normal(0, 1, d1) * (np.arange(d1) < 8)      # 8 informative
    w2 = rng.normal(0, 1, d2) * (np.arange(d2) < 5)      # 5 informative
    lin = m1 @ w1 + m2 @ w2
    inter = 0.6 * m1[:, 0] * m2[:, 1] + 0.4 * np.tanh(m1[:, 2] * 1.5)
    cond_eff = np.array([0.0, 1.2, -0.9])[cond] * m1[:, 3]

    y1 = lin + inter + cond_eff + rng.normal(0, 0.8, n)
    y2 = 0.7 * lin - 0.5 * inter + 0.4 * cond_eff + rng.normal(0, 0.9, n)

    X = np.hstack([m1, m2]).astype(np.float32)
    Y = np.column_stack([y1, y2]).astype(np.float32)
    groups = np.array([f"g{i % max(6, n // 8):03d}" for i in range(n)])
    fnames = ([f"mod1_f{i:02d}" for i in range(d1)]
              + [f"mod2_f{i:02d}" for i in range(d2)])
    return dict(
        X=X, Y=Y, groups=groups, cond=cond,
        cond_levels=[f"context_{i}" for i in range(k_cond)],
        feature_names=fnames, target_names=["target_A", "target_B"],
        modality_ends=[d1, d1 + d2], modality_names=["mod1", "mod2"],
        task_type="regression",
        sample_ids=np.array([f"{'ext' if shift else 'int'}{i:05d}"
                             for i in range(n)]),
    )


# --------------------------------------------------------------------------- #
# Real builders -- MEND (IIM muscle atlas donor panel)
# --------------------------------------------------------------------------- #
_H5AD = os.path.join(paths.RAW_DIR, "iim_muscle_atlas.h5ad")
_DATASET_BIN = os.path.join(paths.PROCESSED_DIR, "dataset_bin.npz")
_SSL_CELLS = os.path.join(paths.PROCESSED_DIR, "ssl_cells.npz")
_PROGRAM_NPZ = os.path.join(paths.PROCESSED_DIR, "program_bank.npz")
CLASS_ORDER = ["antisynthetase syndrome", "immune-mediated necrotizing myopathy",
               "inclusion body myositis", "normal"]
TOP_CT = 13          # all 13 CellType levels
MAX_SSL_CELLS_PER_DONOR = 1200


def _load_atlas():
    import anndata as ad
    import scipy.sparse as sp
    a = ad.read_h5ad(_H5AD)
    X = a.X if sp.issparse(a.X) else sp.csr_matrix(a.X)
    return a, X


def _align_program_bank(a):
    with np.load(_PROGRAM_NPZ) as z:
        P = z["P"].astype(np.float32)
        prog_genes = z["genes"].astype(str)
    var_names = np.asarray([str(v) for v in a.var_names])
    gpos = {g: i for i, g in enumerate(prog_genes)}
    col = np.array([gpos.get(v, -1) for v in var_names])
    return P, col


def _donor_panel(a, X):
    """Donor-level cell-state panel.

    Blocks: [composition(C) | programs_allcell(160) | ct1 programs | ... ct13].
    Program activations = mean log-expression (mapped genes) @ program matrix P,
    where P comes from the 10-tower BLM embedding bank (no model downloads).
    """
    import pandas as pd

    P, col = _align_program_bank(a)
    inbank = col >= 0

    ct_all = a.obs["CellType"].astype(str)
    ct_names = ct_all.value_counts().index.tolist()[:TOP_CT]
    donor_of = a.obs["donor_id"].astype(str).values
    donors = sorted(set(donor_of))

    lab_col = None
    for cand in ("Group", "disease", "disease_ontology_term_id"):
        if cand in a.obs.columns:
            if set(a.obs[cand].astype(str).unique()) & set(CLASS_ORDER):
                lab_col = cand
                break
    assert lab_col is not None, "no four-class label column found"
    labels = a.obs[lab_col].astype(str).values

    sex_col = None
    for cand in ("sex_ontology_term_id", "sex"):
        if cand in a.obs.columns:
            sex_col = cand
            break
    sexes = sorted(set(a.obs[sex_col].astype(str).unique())) if sex_col else ["na"]
    sex_idx = {s: i for i, s in enumerate(sexes)}

    Xcsr = X.tocsr()
    rows, ys, yb, groups, conds, sids = [], [], [], [], [], []

    # ---- Channel D: prior-modulated marker channel (whitelist BLMs) -------
    # marker expression (32) modulated by deterministic PCA bases of the
    # 32 markers' esm2_650M / prot_bert embeddings (32+32 dims, no labels)
    mp = np.load(os.path.join(paths.DATA_DIR, "marker_prior.npz"),
                 allow_pickle=True)
    mk_genes = [str(g) for g in mp["genes"]]
    from sklearn.decomposition import PCA
    E32 = PCA(n_components=32, random_state=paths.PRIMARY_SEED).fit_transform(
        mp["esm2"].astype(np.float32))                    # (32 markers, 32)
    P32 = PCA(n_components=32, random_state=paths.PRIMARY_SEED).fit_transform(
        mp["protbert"].astype(np.float32))
    E32 = (E32 - E32.mean(0)) / (E32.std(0) + 1e-6)
    P32 = (P32 - P32.mean(0)) / (P32.std(0) + 1e-6)
    # symbol -> column in adata (var['feature_name'] carries symbols)
    sym = (a.var["feature_name"].astype(str).values
           if "feature_name" in a.var else np.array([""] * a.n_vars))
    sym_pos = {}
    for i, s in enumerate(sym):
        sym_pos.setdefault(s, i)
    mk_cols = np.array([sym_pos.get(g, -1) for g in mk_genes])
    mk_ok = mk_cols >= 0

    for d in donors:
        idx = np.where(donor_of == d)[0]
        blk = Xcsr[idx]
        mean_expr = np.asarray(blk.mean(axis=0)).ravel()
        prog_all = mean_expr[inbank] @ P
        cts_d = pd.Series(ct_all.values[idx]).value_counts()
        comp = np.array([cts_d.get(c, 0) for c in ct_names], dtype=np.float64)
        comp = comp / max(comp.sum(), 1.0)
        per_ct = np.zeros((len(ct_names), P.shape[1]), dtype=np.float32)
        ct_d = ct_all.values[idx]
        for ci, c in enumerate(ct_names):
            m = ct_d == c
            if m.sum() >= 3:
                per_ct[ci] = np.asarray(blk[m].mean(axis=0)).ravel()[inbank] @ P
        # prior-modulated marker channel: expression modulates PCA of the
        # markers' protein-BLM embeddings (esm2_650M + prot_bert, whitelist)
        m_expr = np.asarray(blk[:, mk_cols[mk_ok]].mean(axis=0)).ravel()
        m_full = np.zeros(len(mk_genes), dtype=np.float32)
        m_full[mk_ok] = m_expr
        m_std = (m_full - m_full.mean()) / (m_full.std() + 1e-6)
        mk_chan = np.concatenate([m_std, m_std @ E32.T * 3.0,
                                  m_std @ P32.T * 3.0])
        feats = np.concatenate([comp, prog_all, per_ct.ravel(),
                                mk_chan]).astype(np.float32)
        rows.append(feats)
        lab = labels[idx][0]
        ys.append(CLASS_ORDER.index(lab))
        yb.append(0 if lab == "normal" else 1)
        groups.append(d)
        sids.append(d)
        conds.append(sex_idx[a.obs[sex_col].astype(str).values[idx][0]] if sex_col else 0)

    Xp = np.vstack(rows)
    n_ct = len(ct_names)
    n_mk = mk_chan.shape[0]
    feat_names = ([f"comp::{c}" for c in ct_names]
                  + [f"prog_all::{i}" for i in range(P.shape[1])]
                  + [f"ct{ci}::prog::{i}" for ci in range(n_ct)
                     for i in range(P.shape[1])]
                  + [f"mk::{i}" for i in range(n_mk)])
    ends = [n_ct, n_ct + P.shape[1]]
    mod_names = ["composition", "programs_allcell"] + [f"ct::{c}" for c in ct_names]
    for _ci in range(n_ct):
        ends.append(ends[-1] + P.shape[1])
    ends.append(ends[-1] + n_mk)
    mod_names.append("markers_prior_modulated")
    dset = dict(
        X=Xp,
        Y=np.array(ys, dtype=np.float32).reshape(-1, 1),
        groups=groups,
        feature_names=feat_names,
        target_names=["subtype"],
        cond=np.array(conds, dtype=np.int32),
        cond_levels=sexes,
        modality_ends=ends,
        modality_names=mod_names,
        task_type="classification",
        sample_ids=sids,
    )
    dset_bin = dict(dset)
    dset_bin["Y"] = np.array(yb, dtype=np.float32).reshape(-1, 1)
    dset_bin["target_names"] = ["disease_vs_normal"]
    return dset, dset_bin


def _ssl_cells(a, X):
    """Cell-level program activations for self-supervised stage-1 (no labels)."""
    rng = np.random.default_rng(paths.PRIMARY_SEED)
    P, col = _align_program_bank(a)
    inbank = col >= 0
    donor_of = a.obs["donor_id"].astype(str).values
    Xcsr = X.tocsr()
    acts, dons, cts, labs = [], [], [], []
    labels = (a.obs["Group"].astype(str).values if "Group" in a.obs
              else a.obs["disease_ontology_term_id"].astype(str).values)
    for d in sorted(set(donor_of)):
        idx = np.where(donor_of == d)[0]
        if len(idx) > MAX_SSL_CELLS_PER_DONOR:
            idx = rng.choice(idx, MAX_SSL_CELLS_PER_DONOR, replace=False)
        A = (Xcsr[idx][:, inbank] @ P).astype(np.float16)
        acts.append(A)
        dons += [d] * len(idx)
        cts += a.obs["CellType"].astype(str).values[idx].tolist()
        labs += labels[idx].tolist()
    A = np.vstack(acts)
    np.savez_compressed(_SSL_CELLS, A=A, donor=np.array(dons),
                        ct=np.array(cts), label=np.array(labs))
    print(f"  saved {_SSL_CELLS}  A={A.shape}")


def build_internal() -> dict:
    """Real MEND internal build: 22-donor IIM muscle atlas -> donor panel."""
    print("  [internal] loading", _H5AD)
    a, X = _load_atlas()
    dset, dset_bin = _donor_panel(a, X)
    save_dataset(paths.DATASET_NPZ, **dset)
    save_dataset(_DATASET_BIN, **dset_bin)
    _ssl_cells(a, X)
    return dset


def build_external() -> dict:
    """Independent cohorts are built by build_external.py (GSE tars + Census
    h5ad). This stub keeps the scaffold's --all path honest: it raises so the
    pipeline never silently reports an external set that does not exist."""
    raise NotImplementedError(
        "run build_external.py for GSE334588 / GSE303609 / JDM; this stage "
        "refuses to fabricate an external split from the internal set."
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true",
                    help="generate synthetic data to smoke-test the pipeline")
    ap.add_argument("--n-internal", type=int, default=420)
    ap.add_argument("--n-external", type=int, default=160)
    args = ap.parse_args()

    paths.ensure_dirs()
    paths.banner("STEP 2/9  BUILD DATASET")

    if args.demo:
        print("!! DEMO MODE -- synthetic data. Never report these numbers. !!")
        internal = make_demo(args.n_internal, seed=paths.PRIMARY_SEED, shift=0.0)
        external = make_demo(args.n_external, seed=999, shift=1.0)
        save_dataset(paths.DATASET_NPZ, **internal)
        save_dataset(paths.EXTERNAL_NPZ, **external)
    else:
        internal = build_internal()
        save_dataset(paths.DATASET_NPZ, **internal)
        try:
            external = build_external()
            save_dataset(paths.EXTERNAL_NPZ, **external)
        except NotImplementedError:
            # externals live in build_external.py (GSE tars + Census h5ad);
            # this stage only refuses to FABRICATE them from the internal set
            print("  [warn] external build delegated to build_external.py; "
                  "internal saved. Continue.")
    if args.demo:
        a = load_dataset(paths.DATASET_NPZ)
        b = load_dataset(paths.EXTERNAL_NPZ)
        same_feats = list(a["feature_names"]) == list(b["feature_names"])
        same_targs = list(a["target_names"]) == list(b["target_names"])
        print(f"\n  feature space identical : {same_feats}")
        print(f"  target space identical  : {same_targs}")
        if not (same_feats and same_targs):
            print("  ERROR: internal and external must share feature/target space.")
            return 1
    print("\nDataset build finished.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
