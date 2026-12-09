# MEND — Myositis Endotyping via Neural Discrimination

A ready-to-use toolkit for analysing idiopathic inflammatory myopathies (IIM) from single-cell muscle and skin landscapes. MEND places donor profiles in a health-anchored, whitened representation space and decodes them into testable, named program-level and gene-level hypotheses.

This repository is the companion resource to the manuscript *"MEND: a multi-input network decoder links health-anchored representation geometry to testable mechanistic hypotheses in idiopathic inflammatory myopathies"*. It is built to be **used**: the code, intermediate data assets, figures, and Supplementary Materials below are provided so that other researchers can apply the toolkit to their own cohorts, inspect the intermediate outputs, and build on the analysis.

> **No special permissions or requests are needed.** Everything here is openly available.

---

## What is in this repository

| Directory | Contents |
|---|---|
| `code/` | Core MEND scripts — representation build, health-anchor whitening, donor-level head, rank-mean fusion, counterfactual decoding, and attribution/enrichment. |
| `data/intermediate/` | Frozen intermediate result tables (JSON/CSV): ablations, counterfactuals, gene/program rankings, external-readout records, enrichment tests. |
| `figures/` | Publication figures (PDF, vector, with editable text labels). |
| `manuscript/` | The manuscript source and compiled PDF. |
| `supplementary/` | Supplementary Materials — complete disclosure of non-advantageous results, expanded Materials and Methods, and intermediate quantitative records (tables S1–S20). |

---

## Quick start

Detailed, step-by-step usage instructions are in [`USAGE.md`](USAGE.md). In short:

1. Open `USAGE.md` and follow the environment setup for your platform.
2. Point the configuration at your own donor expression matrix (10x-style, with cell-type annotations).
3. Run the driver script. The toolkit builds the health-anchored representation, decodes donor scores, and emits program- and gene-level attribution tables.
4. Inspect the intermediate outputs against the frozen examples in `data/intermediate/`.

---

## Data sources and acknowledgement

MEND uses publicly available single-cell datasets. We gratefully acknowledge the investigators who generated and shared these resources. Full citations, accessions, and a ready-to-paste acknowledgement paragraph are provided in [`DATA_SOURCES.md`](DATA_SOURCES.md).

The intermediate tables in `data/intermediate/` are derived from these public datasets; they are shared here so that the analysis can be examined, reused, and extended without re-downloading or re-processing the raw deposits.

---

## Supplementary Materials

The Supplementary Materials are included in `supplementary/` (both `.tex` source and compiled `.pdf`). They contain:

- complete disclosure of outcomes that did not favour the main hypothesis;
- an expanded Materials and Methods section;
- intermediate quantitative records (tables S1–S20).

---

## Licence and contact

See [`LICENSE`](LICENSE) for reuse terms. For questions about applying MEND to your data, please open an issue in this repository.
