# Data sources and acknowledgement

MEND is built entirely on publicly available single-cell datasets. We are grateful to the investigators who generated and shared these resources. Every source below was accessed without restriction; no on-request or restricted-access data were used.

## Sources used

| Cohort in MEND | Resource / accession | Source publication | DOI |
|---|---|---|---|
| Internal training cohort (22 donors; 96,822 cells) | CZ CELLxGENE Discover collection `bec32fb0-9b52-423a-83c4-5e15053b84ad`, dataset `c7c1fff0` | Nelke C et al., *Inflammation reprograms fibro-adipogenic progenitors to sustain immunopathogenic niches in myositis*, Cell Death & Disease 2026;17(1):567 | [10.1038/s41419-026-08966-w](https://doi.org/10.1038/s41419-026-08966-w) |
| Healthy reference and self-supervised corpus (1,821,725 cells; 108 donors) | Allen Institute for Immunology, Human Immune Health Atlas (via CZ CELLxGENE Census) | Gong Q et al., *Multi-omic profiling reveals age-related immune dynamics in healthy adults*, Nature 2025;648:696–706 | [10.1038/s41586-025-09686-5](https://doi.org/10.1038/s41586-025-09686-5); atlas [10.57785/e9e1-wh09](https://doi.org/10.57785/e9e1-wh09) |
| ext1 external cohort | GEO **GSE334588** (SRA PRJNA1475987) | Anufrieva KS et al., *Spatial transcriptomics identifies immune-stromal niches associated with cancer in adult dermatomyositis*, Nature Communications 2026;17(1):8000 | [10.1038/s41467-026-74871-7](https://doi.org/10.1038/s41467-026-74871-7) |
| ext2 external cohort | GEO **GSE303609** | Osborne GA et al., *Dermatomyositis is characterized by JAK1-mediated monocyte-driven vasculopathy and inflammation*, Science Translational Medicine 2025;17(830):eaea9007 | [10.1126/scitranslmed.aea9007](https://doi.org/10.1126/scitranslmed.aea9007) |
| Juvenile dermatomyositis cohort | CZ CELLxGENE collection `c672834e-c3e3-49cb-81a5-4c844be4a975` | Rabadam G et al., *Coordinated immune dysregulation in juvenile dermatomyositis revealed by single-cell genomics*, JCI Insight 2024;9(12):e176963 | [10.1172/jci.insight.176963](https://doi.org/10.1172/jci.insight.176963) |
| Data platform | CZ CELLxGENE Discover / Census | CZI Single-Cell Biology Program et al., *CZ CELL×GENE Discover: a single-cell data platform for scalable exploration, analysis and modelling of aggregated data*, bioRxiv 2023 | [10.1101/2023.10.30.563174](https://doi.org/10.1101/2023.10.30.563174) |

## Acknowledgement (ready to paste)

> We gratefully acknowledge the investigators who generated and publicly released the single-cell resources used in this study: the Nelke et al. myositis fibro-adipogenic progenitor atlas (CZ CELLxGENE collection `bec32fb0`), the Allen Institute Human Immune Health Atlas, the GEO cohorts GSE334588 and GSE303609, and the juvenile dermatomyositis collection of Rabadam et al. (CZ CELLxGENE collection `c672834e`). We also acknowledge the CZ CELLxGENE Discover and Census platform. Their open data made this work possible.

## Derived intermediate data

The files in `data/intermediate/` and `data/processed/` are derived from the public sources above. They are shared openly so that others can inspect, reuse, and build on the analysis without re-downloading or re-processing the raw deposits.
