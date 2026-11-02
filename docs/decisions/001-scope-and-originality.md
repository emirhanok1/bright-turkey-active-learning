# 001 · Scope and originality

**Date:** 29 October 2026

## Context
The BRIGHT paper already uses Türkiye in its cross-event test. Zero-shot and one-shot mIoU from its Table 10:
- DamageFormer: 37.20 / 40.27
- ChangeMamba: 41.28 / 42.80

Earthquake-to-earthquake transfer has also been studied by LEViM-Net (Remote Sensing, 2026). Other optical, SAR and fusion studies exist for the 2023 Türkiye earthquake:
- Macchiarulo et al. 2025: VHR SAR
- BDANet 2023: transfer from xBD
- Li et al. 2026: regional transfer within Türkiye

Active learning for disaster damage is limited and scattered:
- Sendai, SVM with optical + SAR (2022)
- studies on xView2
- HASTE 2026 (random-label curves only)

## Decision
- **Main contribution (RQ1):** a controlled comparison of active learning strategies against random selection on the Türkiye 2023 BRIGHT building labels, with a geographically separated fixed test area and an equal building label budget.
- **Secondary contributions:**
  - RQ2: effect of disaster type with equal-size source pools
  - RQ3: SAR only and modality dropout when pre-event optical is missing

## Rationale
"Zero-shot testing in Türkiye" alone is not new. Searches found no building-budgeted, geographically split, repeated comparison of active learning. The contribution will therefore be phrased as "to our knowledge", against the closest related work; "first" is never claimed.
