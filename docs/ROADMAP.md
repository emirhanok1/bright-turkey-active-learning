# Roadmap

**Project:** Post-Earthquake Building Damage Mapping from Optical and SAR Satellite Imagery: Adapting with Few Labels to the 2023 Türkiye Earthquake
**Principal investigator:** Emirhan Oktay (Kocaeli University, Information Systems Engineering)
**Scope:** TÜBİTAK 2209-A application (deadline 11 November 2026, 17:30) and graduation project

This document is the single source of the project plan. Phase status lives in `PROGRESS.md`, decisions in `decisions/`.

---

## 1. Research questions and hypotheses

### Single primary objective
**RQ1:** In the 2023 Türkiye earthquake, on a fixed, geographically separated test area and with the same query budget, does uncertainty- and diversity-based building selection increase building-level destroyed recall compared with random selection?

### Secondary and exploratory questions
- **RQ2 (source pool):** How does transfer to Türkiye change when the pre-training pool contains only earthquakes, only non-earthquake disasters, or all events?
  - The earthquake-only pool is thin: outside Türkiye there are 807 destroyed buildings (counted in F1): Noto 791, Haiti 9, Morocco 7.
  - The result is therefore reported as "the difference observed with these pools", not as a general "disaster type" finding.
- **RQ3 (missing optical):** How much performance survives with SAR only when no suitable pre-event optical image exists? Does randomly switching off the optical input during training (modality dropout) reduce this loss?

### Hypotheses
- **H1:** At a 5% query budget, uncertainty- or diversity-based selection yields higher destroyed recall than random selection.
- **H2 (exploratory):** An earthquake-only pool of equal size yields higher destroyed recall in Türkiye than a non-earthquake pool.
- **H3:** Without optical input, a model trained with modality dropout performs close to, or better than, a model always fine-tuned without optical input.

**Reporting language:** Hypotheses are not "accepted" or "rejected". They are "supported" or "not supported", with effect size and confidence interval (Section 6). An unsupported hypothesis is also a finding to report.

---

## 2. Minimum completable plan and extensions

### Minimum plan (must be completed)
1. Application phases F0–F8.
2. **P0 Infrastructure and P1 Baselines:**
   - lower bound: zero-shot model
   - upper bound: fine-tuning on the whole candidate pool
3. **P3 core (RQ1):**
   - 3 strategies: random, entropy, k-center
   - 1% start → 2%, 3%, 4%, 5% (4 query rounds)
   - 3 seeds
   - analysis
4. Minimum P5: static web map of the test area.
5. Graduation report.

### Extensions (in this order, as time and GPU allow)
1. P3: raise the number of seeds to 5 (curve up to 5%)
2. P3: hybrid arm. If cold start is triggered (Section 4), this item moves to first place.
3. P4: RQ3 with the whole candidate pool
4. P3: 7.5%, 10%, 15%, 20% budgets
5. P2: RQ2 (exploratory). The most expensive extension, since every pool needs full training. After the F2 measurements it can be shrunk with U-Net and shortened training, or dropped.
6. P3: "retrain from scratch every round" sensitivity test at 5%
7. P4: RQ3 at the 5% budget
8. Second paper

Work packages in F4 follow this split. The minimum plan is the core of the work packages; extensions are written as parts that the B plans can shorten. Recommendation: RQ2 is not a separate work package in the application but an "additional analysis" inside the method.

---

## 3. Fixed decisions

| Topic | Decision |
|---|---|
| Data | BRIGHT (Chen et al., ESSD 2025): pre-event VHR optical + post-event VHR SAR, 14 events, expert-labelled |
| Target event | 2023 Türkiye earthquake, 2026 instance release of the building labels: 1,001 tiles, 119,714 buildings (counted in F1, `data_summary.md`) |
| Task | Footprint-conditioned damage classification. Pixel predictions are aggregated to buildings within their footprints |
| Classes | intact / damaged / destroyed (+ background at pixel level) |
| Primary metric | Building-level destroyed recall on the test blocks at a 5% query budget |
| Secondary metrics | destroyed precision and F1, per-class F1, macro-F1, confusion matrix, pixel mIoU (comparison with BRIGHT), AULC |
| Split | Geographic blocks within Türkiye: candidate pool and test, separated by a buffer. No separate validation set in Türkiye (Section 4) |
| Starting model | `ckpt_DamageFormer_cross_event_zeroshot_turkey-earthquake.pth` (Zenodo 15349462, 268.8 MB; existence verified): BRIGHT's model that never saw Türkiye. The same record holds the U-Net counterpart and models that never saw Noto |
| Model family | DamageFormer (main), U-Net (control) |
| Training regime | Each round continues from the previous round's weights (warm start). Equal training amount per round. No early stopping or checkpoint selection; the last weights are used |
| Compute | Training on Kaggle, Colab as backup. Per Kaggle's official docs (verified 29 October): sessions up to 12 hours, weekly GPU quota of 30 hours or slightly more, 20 GB persistent output. GPU: two T4s only; Kaggle retired the P100 on 15 September 2026 (verified 2 November from Kaggle's kaggle-api docs and Google Cloud's P100 end-of-support notice). The local GTX 1050 (3 GB) is only for data scripts and small code tests |
| Publication | Mandatory outputs: graduation report and one paper. Target venue UBMK or ASYU 2027 (2027 dates not announced; the 2026 deadline was in June). SİU 2027 only if P1 and early P3 results are ready: deadline 1 February 2027, at most 4 pages, Turkish (verified). Conference fees cannot be charged to the 2209-A budget |

### Open decisions to settle in F1–F3
| Topic | Default | When, based on what |
|---|---|---|
| Class codes | **Settled:** 0 background, 1 intact, 2 damaged, 3 destroyed; instance codes are the same | Read from the files in F1. The mapping table is fixed in the protocol |
| Building split at a tile border | **Settled:** one sample per tile part (15.4% of buildings are split candidates) | F1 (`data_summary.md` Section 4) |
| Training amount per round | A rule tied to the number of labelled buildings (e.g., a fixed number of epoch equivalents on the labelled set, capped). All arms get the same amount at the same budget | The selection method is written in F3; the choice is made in P1 on the proxy target (Noto) |
| Fine-tuning data | Labelled Türkiye buildings + a fixed share of source-event tiles, to keep the model from forgetting source knowledge when fine-tuning on few labels. Option: Türkiye only | Selection method in F3; choice in P1 on the proxy target (Noto) |
| Background pixels | Included in the loss (Section 5) | F3; compared with an "ignore" option in P1 |
| Aggregation to buildings | Mean probability (Section 5). Compared with majority vote and class-weighted vote | P1, only on validation data of events outside Türkiye |
| k-center features | Feature map before the decision layer, averaged inside the footprint, L2-normalised | F3; the layer name is fixed after reading the code |
| Hybrid arm trigger | Section 4 | Numerically in F3 |
| Number of seeds | Minimum 3, 5 in the extension | F2 timing measurements |

---

## 4. Label budget and cost definitions

| Term | Definition |
|---|---|
| **Candidate pool (P)** | All building samples in the candidate pool blocks. Their number is N_P |
| **Query budget** | Number of buildings whose label active learning reveals for training ÷ N_P, including the 1% start. "5%" always means this ratio |
| **Test (T)** | Buildings in the test blocks. They enter no decision; reporting only |
| **Validation** | No separate validation set in Türkiye. Design decisions are made outside Türkiye:<br>• Aggregation method and background mask: on validation data of events outside Türkiye.<br>• Training amount rule and fine-tuning data: with the Noto earthquake as a "proxy target". The ready DamageFormer model that never saw Noto is used (on Zenodo, verified) and the same few-label protocol is applied. Noto labels are public: 79 tiles; instance labels for 70 tiles, 6,981 buildings in total (intact 5,907 / damaged 283 / destroyed 791). The proxy target is small, so it is used only for coarse decisions.<br>These decisions never see Türkiye test labels. |
| **Total labelling cost** | The sum of labels revealed in Türkiye, i.e., the query budget itself. There is no hidden validation cost. This is the realistic situation in a new disaster |

**Actual numbers (F1):** N_P = 84,668, so 1% = 847 buildings and 5% = 4,233 buildings.

**Cold-start indicator:** For each seed the number of destroyed buildings in the 1% start set is reported. The destroyed share in the pool is 1.51%, so about 13 destroyed buildings are expected among 847. The hybrid arm is triggered in either case; thresholds are set numerically in F3:
- the number of destroyed buildings in a seed's start set falls below a threshold
- the entropy arm selects fewer destroyed buildings than random in the first two rounds

---

## 5. From building labels to pixel loss

### Training mask (rebuilt every round)
| Where is the pixel? | Its label in the loss |
|---|---|
| Inside the footprint of a building whose label is revealed | That building's damage class |
| Inside the footprint of a building whose label is not revealed | Ignored (`ignore_index = 255`) |
| Inside no building footprint | Background |

**Rationale:** The task is footprint-conditioned. Pre-event building footprints are known in a real disaster too (open building inventories), so the "no building here" information does not count against the label budget. Rules for overlapping footprints and very small buildings are in `data_summary.md` Section 4.

### Building-level prediction
1. In every footprint pixel take the intact, damaged and destroyed probabilities. Drop the background probability and renormalise the three.
2. Average these probabilities over all pixels of the building. The largest one is the building's class.
3. This is the default. In P1 it is compared with majority vote and class-weighted vote; the chosen method does not change afterwards.

### Selection scores
- **Entropy:** Mean, over the building, of the pixel entropies of the same renormalised probabilities. Not the sum; otherwise large buildings win simply because they contain more pixels.
- **k-center:** Greedy k-center on the building feature vectors defined in Section 3.

---

## 6. Statistics and adequacy criteria

### Comparison
- **Primary comparison:** Δ = (strategy − random), destroyed recall at the 5% budget.
- **Pairing:** Within a seed, all arms use the same start buildings and the same model seed.

### Uncertainty is reported from two separate sources
1. **Seed variability:** Δ per seed; mean, standard deviation, minimum and maximum. The minimum plan has 3 seeds. This is a starting point for estimating the direction and size of the difference; no claim of certainty rests on it.
2. **Test sampling:** The independent unit is the test block. Blocks are resampled with replacement 10,000 times (block bootstrap). In every resample the seed-averaged Δ is computed and a 95% confidence interval is derived.

### Decision rule and reporting
- Two strategies are compared with random, so confidence intervals are computed at the 97.5% level (Bonferroni correction).
- **Decision rule:** H1 is "supported" for a strategy only if both conditions hold; otherwise it is "not supported". The effect size (percentage points) is given in both cases.
  - (a) The lower bound of the 97.5% block bootstrap confidence interval of the seed-averaged Δ is above zero.
  - (b) Δ is positive in every seed.

  Condition (b) brings the training randomness that the bootstrap does not capture into the decision.
- **Additional reports:** AULC (1%–5%), confusion matrices, the curve of every seed.

### Adequacy criteria
Checked in F1; if not met, the split is redesigned. Targets:
- **At least 300 destroyed buildings in test.** If recall is around 50%, the half-width of the binomial confidence interval is about ±6 points.
- **At least 15 independent test blocks,** so that the block bootstrap is meaningful. Only blocks containing destroyed buildings contribute to destroyed recall, so only those blocks are counted.
- **At least 2 cities.**

If the data do not allow these targets, the values reached and the resulting limitation are stated openly. **F1 result:** 450 destroyed, 23 blocks with destroyed buildings (34 in total), 7 cities.

---

## 7. RQ2 and RQ3 condition design

### RQ2: source pools (exploratory)
- **Pools:**
  - Earthquake (excluding Türkiye): Haiti 2021, Morocco 2023, Noto 2024
  - Non-earthquake: the other events
  - All
- **Equalisation:** Pools are equalised in building count (subsampling to the smallest pool). Differences that cannot be equalised are reported.
- **Pool characteristics table:** number of events, number of tiles, buildings per class, sensors and resolution.
- **Cost warning:** Every pool needs full training from a pre-trained backbone. This is the most expensive secondary experiment. 3 pools × 3 seeds = 9 full trainings; the "all, full size" reference is covered by the ready model.
  - BRIGHT's full training is 50,000 iterations. On a single T4 this alone could exceed the weekly free quota.
  - After the F2 measurements one of three options is chosen: shrink with U-Net and shortened training, reduce the number of seeds, or drop RQ2.
- **Test:** In Türkiye, zero-shot and with 5% random labels.

### RQ3: missing optical
| Condition | Training input | Test input | Initial weights |
|---|---|---|---|
| K1 Fusion | optical + SAR | optical + SAR | zero-shot BRIGHT model |
| K2 Fine-tuning without optical | SAR; optical input always zero | SAR; optical zero | zero-shot BRIGHT model |
| K3 Modality dropout | optical + SAR; optical zeroed with probability p (p set in F3) | SAR; optical zero | zero-shot BRIGHT model |
| K4 Optical zeroed at test | K1 model (no retraining) | SAR; optical zero | K1 |

- All conditions are trained from the same initial weights and on the same data. K2 and K3 differ only in the probability of zeroing the optical input (1 and p).
- "Zero" = a zero tensor in the normalised space.
- Building footprints are also given at test time, so even if the model loses its ability to find buildings when optical is off, the evaluation is unaffected. Only the loss in damage classification is measured.

---

## 8. Invariant quality rules

1. **Test blocks are frozen.** Queries, thresholds, loss, training amount and source selection never see test labels.
2. **Arms differ only in the selection strategy.** Start buildings, model, loss function, data augmentation, optimiser, training amount and the last-weights rule are identical.
3. **Every label revealed in Türkiye counts against the budget.** There is no hidden validation set in Türkiye.
4. **Every run is logged:** configuration, seed, manifest hash, git commit (and uncommitted changes, if any), library versions and GPU name are written to `experiments.csv`.
5. **Units are not mixed.** Building counts, building pixels and tile counts are reported separately.
6. **Never claim "first".** The contribution is stated narrowly and provably, against the closest related work.
7. **Raw data never enters the repo.** License: optical and labels CC BY-NC 4.0, SAR CC BY 4.0.

---

## 9. Part A: 2209-A application (27 October – 23 November 2026)

No phase starts before the previous phase's "done" criteria are met. The principal investigator approves the outputs.

The schedule was compressed on 1 November; current dates are below and in `PROGRESS.md`. The advisor will read the draft and ask for revisions, so the form is sent early in two parts.

### F0 · Preparation (27 October – 2 November)
- ARBİS registration
- Kaggle phone verification and noting the weekly GPU quota
- Informing the advisor of the 11 November 17:30 approval deadline
- Downloading the 2209-A application documents from the TÜBİTAK page (kept outside the repo; contain personal information)
- Repo and roadmap

**Done:** ARBİS complete, GPU available on Kaggle, form fields at hand.

### F1 · Data pilot (1–2 November)
1. Download the Türkiye building labels (instance release), target masks and tile location information.
   - **Source:** current version 2.4 of BRIGHT Zenodo record 14619797 (record 20072020).
     - Instance labels: `cvprw26_trainval_instance_labels.zip` (31.2 MB, COCO format)
     - Pixel labels: `target.zip` (47.6 MB)
     - Images: `pre-event.zip` (8.0 GB) and `post-event.zip` (3.3 GB)
   - The instance labels lack the holdout tiles kept hidden by the 2026 competition (9 of Noto's 79 tiles). The 1,114 − 1,001 = 113-tile gap in Türkiye comes from this (verified in F1).
   - Ready models verified: DamageFormer and U-Net models that never saw Türkiye or Noto are in Zenodo 15349462.
2. Read class codes and label format from the files. Write the mapping table.
3. Pin down the building unit: buildings split at tile borders, overlapping footprints, very small buildings.
4. Count classes per tile and per building, also for the source events (RQ2 pool table).
5. Build geographic blocks and the buffer. Create the candidate pool and test splits by distributing blocks stratified by destroyed share. Test should span more than one city.
6. Check the adequacy criteria (Section 6).

**Outputs:**
- counting and block scripts under `scripts/`
- `docs/data_summary.md`
- block map (PNG)
- `splits/split_manifest.csv` and its hash

**Done:**
- Numbers are reproducible by script.
- The 1,001 tiles / 119,714 buildings claim is verified or corrected.
- Class codes are fixed.
- Adequacy criteria are met, or the reason is written down.

### F2 · Compute pilot (2–3 November)
1. Kaggle notebook: BRIGHT code, Türkiye images, ready zero-shot model. The data are saved once to a private Kaggle dataset. Limits: 200 GB per dataset, at most 50 top-level files.
2. Run the ready model on BRIGHT's own Türkiye test and compare with the paper (DamageFormer zero-shot mIoU 37.20). Then measure at building level on our test blocks.
3. Measure:
   - iteration time and peak memory in a short fine-tuning
   - time of one prediction pass over the whole candidate pool
   - checkpoint save time
   - one T4 versus two T4s: can two runs work at the same time, one per GPU? How much quota do they use? A 2022 Kaggle staff post says T4×2 uses one quota hour per hour; the quota page is checked before and after the run to confirm.
   - fp32 versus mixed precision (fp16): the T4 has Tensor Cores, so mixed precision may be much faster.
4. Try the resume path once:
   - Long runs run in the background as "Save & Run All" versions. An interactive session may close when idle (Kaggle's pages say 20 or 60 minutes).
   - After an interruption, training resumes from the checkpoint in the previous version's output.

**Outputs:**
- `notebooks/kaggle_pilot.ipynb`
- pilot results table
- measured timings
- `requirements.txt`

**Done:** Reproduction consistent with the paper; any difference explained in writing. Timings measured in a form that feeds the F3 run matrix.

**B plan:** If the ready model cannot be loaded, a short U-Net baseline.

### F3 · Experiment protocol (2–3 November)
`docs/EXPERIMENT_PROTOCOL.md` is written:
- All open decisions of Section 3 are settled numerically: training amount rule per round, hybrid trigger thresholds, k-center layer, dropout probability p.
- **Block bootstrap sensitivity analysis:** The bootstrap is repeated with test blocks merged 2×2 (≈2 km). Rationale (F1): some test blocks are adjacent, and 40% of the 450 destroyed test buildings sit in two blocks.
- **Full run matrix, one table:** every experiment, arm, seed and round. For each: training steps, pool prediction pass and checkpoint load. RQ2's full trainings and the RQ3 conditions included.
- **GPU-hour estimate:** separately for the minimum plan and each extension, with a 30% margin.

**Done:** Every research question is tied to an experiment, a metric and a decision rule. The minimum plan fits the quota comfortably; the cost of the extensions is known.

### F4 · Project management (4–5 November)
- **Work packages:** months 1–12. The minimum plan forms the core. Every work package has a success criterion and a contribution share; total 100. Literature, reporting, dissemination and purchasing are not separate work packages.
- **Risk and B plan table:** Extensions are written as parts that can be cut.
- **Budget:** at most 12,000 TL, with a rationale for each item. Conference, publication, accommodation and meal costs cannot be included.
- **Broader impact:** three categories (scientific, economic/social, new project).
- **Research facilities:** personal computer, cloud GPU, open data and code.

### F5 · Form texts (3–5 November)
Section numbers come from the downloaded form. Sent to the advisor in two parts:
- **Part 1 (evening of 3 November):** summary, objective, originality, literature, references. The references go early on purpose.
- **Part 2 (evening of 5 November):** method, work plan, risks, budget rationale, broader impact, declaration line.

**Reference rule:** Zero tolerance for fabricated references. According to the advisor, many projects approved last term were rejected for this reason.
- No source enters without being opened and read.
- Every DOI resolves on Crossref; title and authors match exactly.
- A sentence attributed to a source is really in that source. Numbers come from the full text.

Every section is written and approved separately. **Done (per section):**
- at least 350 characters
- numbers identical to F1–F4
- every source's DOI verified
- no brand names highlighted
- no promised results

### F6 · Advisor revisions and quality control (6–8 November)
- The advisor's revisions are applied.
- The **source verification table** is given to the advisor: source, DOI link, the sentence it supports, where it was verified (full text or abstract).
- Consistency matrix: research question ↔ objective ↔ method ↔ work package ↔ success criterion ↔ risk ↔ broader impact
- Character counts, DOI and link checks
- Reviewer-style reading against the 35/25/20/20 criteria
- Advisor reading

### F7 · TYBS (9–10 November)
Entry, check of the preview PDF, submission by 10 November at the latest. Advisor approval by 11 November 17:30.

### F8 · Institutional e-signature (16–23 November)
Followed up.

---

## 10. Part B: Project execution (November 2026 – 2027)

The 2209-A project period is 12 months from the announcement of results; the announcement is likely in May 2027. Work under the graduation project starts in November 2026. Work done before the announcement is described as preliminary work in the application.

The work package mapping next to the phases is a draft; it is settled in F4.

### P0 · Infrastructure (November – December 2026) → WP1
- Data loader, manifest and training-mask generation (Section 5)
- Metrics module: building-level recall, precision, F1, confusion matrix, mIoU, AULC. Verified on a hand-computed toy example.
- Statistics module: block bootstrap, Bonferroni-corrected confidence intervals and the decision rule of Section 6
- YAML configuration, seed management, `experiments.csv`
- **Run log and resume:**
  - Every run has a fixed id and a status: pending, running, interrupted, done. An interrupted run resumes under the same id.
  - A checkpoint holds: model, optimiser, learning-rate scheduler, AMP scaler, random states and the active learning state (building ids selected in each round).
  - A checkpoint is first written under a temporary name and then moved into place, so no half-written file remains.
  - The log is a CSV; no separate experiment-tracking service is needed.

**Done:** The training → prediction → building evaluation → logging chain runs with one command. The metrics module is correct on the toy example.

### P1 · Baselines (December 2026) → WP1
- Lower bound: zero-shot model on our test blocks
- Upper bound: fine-tuning on the whole candidate pool
- Decision on the aggregation method and the background mask: made on validation data of events outside Türkiye and frozen
- Proxy-target experiments (Noto): the training amount rule and the fine-tuning data (target only / mixed with source) are chosen and frozen. It is also checked here that the fine-tuned model is not worse than the zero-shot model at any budget

**Done:** Lower and upper bounds known. Aggregation method frozen.

### P2 · Source pools, exploratory (extension 5) → additional analysis in the application
Design in Section 7. **Done:** Pool differences and the pool characteristics table reported.

### P3 · Active learning, main experiment (January – April 2027) → WP3
1. Run the whole loop end to end with one seed and fix bugs.
2. Complete the minimum plan: 3 strategies × 3 seeds, 1% → 5%.
3. Add the extensions in the order of Section 2.
4. Analysis: Section 6.

Against session drops, every round's checkpoint and result are saved immediately; the loop can resume where it stopped.

**Done:** Minimum plan completed under identical conditions. H1 reported with the decision rule of Section 6.

### P4 · Missing optical (extensions 3 and 7) → WP4
The four conditions of Section 7. **Done:** Each condition reported on its own row, with training input, test input and initial weights.

### P5 · Damage map prototype (May – June 2027) → WP5
- Buildings in the test blocks are exported as GeoJSON: true class, prediction, uncertainty.
- Single-page map with MapLibre, published on Vercel. Only the test area is shown; license attributions complete.

### P6 · Writing (continuous; peak in June 2027)
- Graduation report, paper, 2209-A final report
- Before the repo goes public: README and reproduction instructions

---

## 11. Risks and B plans

| Risk | Likelihood | B plan |
|---|---|---|
| Active learning does not beat random | Medium–high: on xBD, uncertainty-based methods did not beat random (Dankers 2023) | The equal-condition comparison is still reported; a negative result is a contribution too. In the application this mixed prior evidence is the rationale for why the question is still open |
| Workload underestimated | Medium | Full run matrix in F3 and a 30% margin. Extensions are cut from the end; the minimum plan is protected |
| Not enough GPU time | Medium | Smaller crops and batches, Colab backup, extensions cut |
| Few destroyed buildings or independent blocks in test | Low–medium | Split redesigned in F1; otherwise the limitation is written down |
| Earthquake-only pool too thin | High | RQ2 exploratory; pool characteristics table and an explicit limitation |
| Cold start | Medium | Hybrid arm triggered; the number of destroyed buildings at the start is reported per seed |
| Ready model fails to load or is inconsistent | Low | Ready U-Net model or a short U-Net training |
| Fine-tuning on few labels makes the model forget source knowledge and fall below the zero-shot model | Medium | Fine-tuning mixed with source tiles and a training amount rule, chosen in P1 on the proxy target (Noto) |
| Geographic leakage | Low | Buffer zone and manifest checks |
| License restriction | Low | Non-commercial use, attribution, no redistribution of data |
| A very close study is published. U2AL (University of Bonn), an active learning method for ordinal damage classes, is under review; its data is not yet known | Low–medium | Searched again before 10 November. Our difference: optical + SAR, earthquake target, geographic block test, building-unit budget |

---

## 12. Reproducibility standard

- **Code:** Every experiment is tied to a git commit.
- **Configuration:** One YAML file.
- **Data:** `split_manifest.csv`, its hash and the BRIGHT version number (currently Zenodo 2.4).
- **Randomness:** Separate seeds for model initialisation, minibatch order and queries.
- **Log:** `experiments.csv`.
- **Decisions:** `docs/decisions/NNN-title.md`.
