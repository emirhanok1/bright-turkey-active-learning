# 004 · Verification of the technical start-up and novelty research

**Date:** 29 October 2026

## Context
An external research report on the technical start-up, compute limits and novelty was prepared. Its claims were checked one by one against primary sources: full texts of the papers, Crossref, OpenAlex, the Zenodo API, GitHub code and official platform docs.

**Overall result:**
- No fabricated links were found.
- All figures from the BRIGHT paper are correct.
- Errors came mostly from mis-framed numbers: a composite score reported as F1, a validation result reported as a test result, and similar.

## Verified facts that entered the plan
1. **Noto can serve as a proxy target.**
   - Labels are public: 79 tiles.
   - Instance labels exist for 70 tiles: 6,981 buildings (5,907 intact / 283 damaged / 791 destroyed).
   - Holdout tiles have no instance labels.
2. **The data source is settled.** Version 2.4 of Zenodo 14619797 (record 20072020): `cvprw26_trainval_instance_labels.zip` and `target.zip`.
3. **Kaggle limits (official docs):**
   - sessions up to 12 hours
   - weekly GPU quota of 30 hours or slightly more
   - 20 GB persistent output
   - a single P100 or two T4s
   - the docs conflict on the idle timeout (20 and 60 minutes)
   - how two GPUs count against the quota is not documented; to be measured in F2
4. **Prior active learning evidence is negative or mixed.**
   - Dankers (2023, Tilburg master's thesis): on five wind-driven xBD events, BALD, BatchBALD and WAAL did not beat random selection.
   - For a study on aerial imagery (Yang et al. 2025) only the abstract could be verified.
   - H1 does not change, but the likelihood of the risk "active learning does not beat random" became medium–high. In the application this mixed evidence is used as the rationale for why the question is open.
5. **The case for a geographically separated test got stronger.**
   - Russo et al. (2026, IEEE JSTARS, Türkiye, SAR): out-of-city testing drops the damaged-class F1 to 0.17–0.38, while the same model reaches a kappa of 0.85–0.87 under random cross-validation.
   - Macchiarulo et al. (2025): overall accuracy of 53–72% in out-of-region testing.
6. **No study applying active learning to BRIGHT was found.**
   - Sources searched: the 79 unique works citing BRIGHT in OpenAlex, and arXiv searches.
   - This is not proof of absence; "first" is still never claimed.
7. **Close-work risk.**
   - U2AL (University of Bonn): an active learning method for ordinal damage classes.
   - Status "submitted for publication"; its content is not yet public.
   - To be searched again before the application.

## Deliberately left out of the plan
- **Loss function comparisons** (focal, Dice, class weights): the BRIGHT recipe (CE + Lovász-Softmax) stays fixed across arms. Changing the loss blurs the primary question and consumes the compute budget.
- **Pseudo-labels and competition tricks** (TTA, ensembles, post-processing): the primary question is the selection strategy; these change all arms together.
- **Separate experiment-tracking services and mid-epoch resume:** a CSV log and an end-of-round checkpoint are enough.

## Figures not used for comparison
- **LEViM-Net's Türkiye "F1 80.49%":** a composite score including background (0.3 · localisation + 0.7 · classification). Its per-class F1s in Türkiye are intact 60.2 / damaged 52.8 / destroyed 68.1. The paper is also internally inconsistent.
- **ADSFNet's 71.36 / 73.98:** also composite scores, not F1.
- **Competition code:** the published code of the first and second teams does not match the recipes in their papers, and neither repo has a license file. This code is not used.

## Update (2 November 2026)
Kaggle retired the P100 on 15 September 2026 (Kaggle's kaggle-api docs list only "GPU T4 ×2" as of September 2026; Google Cloud's P100 end-of-support notice gives the same date). The "single P100" option in item 3 no longer exists; compute plans use T4×2.
