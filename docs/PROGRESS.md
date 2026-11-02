# Progress

| Phase | Status | Dates | Note |
|---|---|---|---|
| F0 Preparation | In progress | 27 Oct – 2 Nov | Repo and roadmap ready. Kaggle phone verified (GPU quota 30 h/week); application documents downloaded. Remaining: ARBİS |
| F1 Data pilot | Done (approved) | 1 Nov | Numbers verified; split, manifest and map ready (`data_summary.md`) |
| F2 Compute pilot | In progress | 2–3 Nov | The principal investigator runs the notebooks on Kaggle |
| F3 Experiment protocol | Pending | 2–3 Nov | |
| F4 Project management | Pending | 4–5 Nov | |
| F5 Form texts | Pending | 3–5 Nov | Part 1 to the advisor on the evening of 3 Nov, part 2 on the evening of 5 Nov |
| F6 Revision and quality control | Pending | 6–8 Nov | Source verification table to the advisor |
| F7 TYBS | Pending | 9–10 Nov | Deadline 11 Nov 17:30 (including advisor approval) |
| F8 E-signature | Pending | 16–23 Nov | |

## Log
- **29 Oct 2026:** Repo created. Roadmap and scope decision (001) written.
- **29 Oct 2026:** Four risk measures added to the plan:
  - RQ2 exploratory
  - cut order if GPU time runs short
  - test blocks stratified by destroyed share
  - trigger for the hybrid arm
- **29 Oct 2026:** Plan rewritten after an external review (decision 002):
  - RQ1 as the single primary objective
  - minimum plan and ordered extensions
  - no validation set in Türkiye
  - training mask rule
  - statistics and adequacy criteria
  - RQ2/RQ3 condition tables
  - full run matrix requirement
- **29 Oct 2026:** Review corrections (decision 003):
  - statistical decision rule corrected
  - option of fine-tuning mixed with source data added
  - Noto set as the proxy target
  - RQ2 became an additional analysis in the application
  - main paper target became UBMK/ASYU
  - Zenodo models and SİU dates verified
- **29 Oct 2026:** Technical start-up and novelty research verified at source (decision 004):
  - Noto labels are public; usable as a proxy target
  - Zenodo record of the instance labels found
  - Kaggle limits taken from the official docs
  - run log and resume rules added to P0
  - active learning risk raised, close-work risk added
- **30 Oct 2026:** Advisor's notes:
  - the application documents are downloaded from the TÜBİTAK page and filled in
  - the draft is not left to the last day; the advisor reads it and asks for revisions
  - zero tolerance for fabricated references
- **1 Nov 2026:** Schedule compressed. The form goes to the advisor in two parts: 3 November and 5 November.
- **1 Nov 2026:** F1 data pilot (`data_summary.md`):
  - Türkiye numbers verified: 1,001 tiles, 119,714 buildings. The 113 missing tiles are the 2026 competition's holdout list.
  - Class codes fixed: 0 background, 1 intact, 2 damaged, 3 destroyed.
  - Rules for the building unit, overlaps and small buildings written.
  - Split built: 3×3-tile blocks, 100 m buffer, N_P = 84,668. Test holds 450 destroyed buildings, 23 blocks with destroyed buildings, 7 cities.
- **2 Nov 2026:** Repo switched to English names: folders, files, scripts, CSV columns and commits. The split manifest got English column names; the tile assignment is unchanged (verified value by value), its SHA-256 changed.
- **2 Nov 2026:** Kaggle retired the P100 on 15 September 2026; compute plans use T4×2 only.
