# 003 · Review corrections

**Date:** 29 October 2026

## Context
Plan v2 was reviewed again. Some facts were verified at source:
- **Zenodo 15349462:** DamageFormer and U-Net models that never saw Türkiye or Noto exist.
- **SİU 2027:** deadline 1 February 2027; at most 4 pages; Turkish only.
- **Smart Transfer (Li et al., arXiv 2604.02627):** the paper really exists.

The review found two errors and three gaps.

## Corrections
1. **Statistical decision rule (error).**
   - "Holm-corrected confidence interval" was inconsistent: Holm is defined for p-values. Confidence intervals are now computed at the 97.5% level with Bonferroni.
   - The decision looked only at test uncertainty; seed uncertainty did not enter it. New rule: for H1, the lower bound of the confidence interval must be above zero and the difference must be positive in every seed.
   - This item replaces the statistics decision in 002.
2. **Forgetting source knowledge (gap).** Fine-tuning on few Türkiye labels only may damage the model's source knowledge and make it worse than the zero-shot model. An option of fine-tuning mixed with source-event tiles was added.
3. **Cost of having no validation set in Türkiye (gap).** If the training amount rule is chosen badly, all arms degrade together. The rule and the fine-tuning data will therefore be chosen in P1 with the Noto earthquake as a "proxy target", using the ready model that never saw Noto under the same protocol; Türkiye test labels are never seen.
4. **Compute cost of RQ2 (gap).** Every pool needs full training, which on a single T4 may exceed the weekly free quota. RQ2 is therefore not a separate work package in the application but an "additional analysis"; after F2 it will be shrunk or dropped.
5. **Publication target (error).** SİU 2027 is Turkish and closes on 1 February; the main experiment of the minimum plan cannot be ready by then. The main target became UBMK/ASYU 2027. SİU is tried only if early results are ready.
