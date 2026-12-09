# Colour legend for the tables

Colours in the tables are semantic, not decorative. The same visual grammar is used in the main article and in the Supplementary Materials, so that a shade means the same thing wherever it appears.

| Colour | Meaning | Where it appears |
|---|---|---|
| **Blue** (`#E2EFF9` background, `#2E5C8A` text) | A component or result that passed the pre-specified validation rule; a dominant or validated finding | Validated ablation arms (main Table 2; Table S5), the KRTAP gene family (main Table 3), validated status (Table S6) |
| **Amber** (`#EFCFA6` background, `#7A4709` text) | An honest negative result, an excluded attempt, or a boundary condition | NO_GAIN ablation arms (main Table 2; Table S5/S6), the discarded +0.2737 reconstruction (Table S9), the ext1 gap (Table S3), zero passing static configurations (Table S13), Holm p=1.0 (Table S14), non-significant alignments (Table S12) |
| **Blue-green** (`#A8DCCB` / `#C8E8DC` / `#E4F4EE`) | Clearance above a pre-specified gate, in three graded levels | Margin column of the external-cohort table (main Table 1) |
| **Cohort identity** (light blue `#DCEAF7`, amber `#F5D9B0`, light purple `#E8DDF2`) | Each external cohort is a distinct, non-interchangeable dataset | Cohort column of the external-cohort table (main Table 1) |
| **Grey** (`#F2F5F8` / `#E9EDF1`) | A preset threshold, a constant, or a reference row — background information, not a result | Gate column (main Table 1), constant Program/Tower and Corrected-drop columns, reference rows |

## Design notes

- Blue and amber were chosen instead of red/green so the tables remain readable for readers with colour-vision deficiency and in greyscale printing. All foreground/background pairs meet the WCAG AA contrast threshold of 4.5:1 (validated text 5.95:1; negative-result text 5.18:1; all default black text on shaded cells 10:1 or higher).
- Negative results use amber, **not grey**: they carry equal visual weight to positive results so that honest disclosure is not visually downplayed.
- Graded shading is used only where the underlying quantity is genuinely graded (margin above gate, magnitude of a validated effect). Columns with a single constant value are never given a fake gradient.
- Tables that are pure records with no decision-relevant distinction are left uncoloured.
