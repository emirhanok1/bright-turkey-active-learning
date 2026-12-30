# Building Damage Mapping with Few Labels: Active Learning on the 2023 Türkiye Earthquake

**Emirhan Oktay** · Graduation project, Information Systems Engineering, Kocaeli University · Advisor: Assoc. Prof. Zeynep Hilal Kilimci

After a large earthquake, responders need to know which buildings collapsed, and they need it fast. A model trained on earlier disasters does not transfer: on our test area, the published BRIGHT model that has never seen Türkiye finds **none** of the 450 destroyed buildings. Labels from the new disaster are needed, but an expert can label only a few thousand buildings in the first days.

This project asks a simple question: **if an expert can label only 5% of the buildings, which buildings should they label?** We compare random selection with two active-learning strategies on the 2023 Kahramanmaraş earthquake, using pre-event optical and post-event radar (SAR) satellite images.

**Interactive map of the results:** https://bright-turkiye-hasar-haritasi.vercel.app (research prototype, not an official damage assessment)

## Key results at a glance

| | Random selection | Entropy | k-center |
|---|---|---|---|
| Destroyed buildings found (recall) with 5% of the labels | 9.4% | **22.6%** | **23.6%** |
| Share of "destroyed" calls that are correct (precision) | 21.3% | 32.9% | 32.2% |
| Destroyed buildings among the first 100 a model flags | 24 | 51 | **54** |

- With the same labelling effort, active learning finds about **2.5 times** as many destroyed buildings as random selection. The gain is positive in all five repetitions and passes a decision rule written before the results were seen.
- With every pool label (84,668 buildings), the model reaches 32.2% recall. Active learning gets to about three quarters of that ceiling with 5% of the labels.
- An inspector who starts from the model's most probable buildings finds 54 destroyed buildings in the first 100. Picking 100 buildings at random gives 1.7 on average.

## How it works

### Data

We use the Türkiye part of [BRIGHT](https://doi.org/10.5194/essd-17-6217-2025) (Chen et al., 2025): 1,001 image tiles of 1024×1024 pixels (0.30–0.35 m resolution) from seven settlements, with 119,714 labelled buildings.

| Class | Buildings | Share |
|---|---|---|
| Intact | 114,777 | 95.9% |
| Damaged | 3,080 | 2.6% |
| Destroyed | 1,857 | 1.6% |

The classes are heavily imbalanced: about 2 in 100 buildings collapsed. A model that calls every building intact scores 95.4% accuracy on the test area and finds nothing, so accuracy is not used. The main metric is **recall on destroyed buildings**.

### The model

```mermaid
flowchart LR
    A["Pre-event optical image"] --> M["DamageFormer<br/>(two-branch Swin Transformer)"]
    B["Post-event SAR image"] --> M
    M --> P["Per-pixel probabilities<br/>intact / damaged / destroyed"]
    P --> V["Weighted vote inside<br/>each building footprint"]
    V --> L["One label per building"]
```

- **Model:** DamageFormer from the BRIGHT benchmark. Training starts from the published weights that have never seen Türkiye and is fine-tuned on the buildings whose labels are revealed.
- **Settings:** Türkiye has no separate validation set. All training settings (learning rate 1e-5, training amount, mixing in tiles from other disasters) were therefore chosen on a proxy target, the 2024 Noto earthquake, and then frozen. No Türkiye label was used to tune anything.

### A geographic split

Neighbouring buildings look alike, so a random split would leak information and make the results look better than they are. Instead, the tiles are grouped into 3×3-tile blocks (about 1 km × 1 km). 34 blocks across all seven settlements form a fixed test area, and a 100 m buffer separates it from the training pool.

![Geographic split: test tiles in orange, pool tiles in blue](docs/img/block_map.png)

- **Candidate pool:** 84,668 buildings, 1,279 of them destroyed. The labelling budget is a share of this pool (1% = 847 buildings, 5% = 4,233).
- **Test area:** 26,326 buildings, 450 of them destroyed, in 23 blocks. Test labels are never used for training, selection or tuning.
- **Buffer:** 8,404 buildings are left out.

### The active-learning loop

```mermaid
flowchart LR
    S["Label 847 random buildings (1%)"] --> T["Fine-tune the model"]
    T --> E["Evaluate on the fixed test blocks"]
    T --> Q["Score every unlabelled pool building"]
    Q --> P["Select about 847 buildings<br/>random / entropy / k-center"]
    P --> R["Reveal their labels"]
    R --> T
```

The loop simulates an expert labelling buildings after the earthquake: labels stay hidden until a strategy picks a building. Four query rounds take the budget from 1% to 5%. The three strategies differ **only** in how they pick buildings; the starting buildings, model and training amount are identical.

- **Random:** buildings are drawn by lot. This is the baseline.
- **Entropy (uncertainty):** pick the buildings the model is least sure about, measured by the entropy of its three class probabilities.
- **k-center (diversity):** pick the buildings least similar to those already labelled, in the model's feature space (Sener and Savarese, 2018).

The whole experiment is repeated with five random seeds.

### How results are judged

Buildings in the same block are not independent, so uncertainty comes from a **block bootstrap**: the 23 test blocks with destroyed buildings are resampled 10,000 times. Hypothesis H1 holds only if all three conditions are met at the 5% budget:

1. The 97.5% interval of the recall gain over random is above zero (Bonferroni correction for two comparisons).
2. The gain is positive in every seed.
3. Precision does not drop by more than 3 points.

The rule, the control experiments and the analysis scripts were written into the [experiment protocol](docs/EXPERIMENT_PROTOCOL.md) before the corresponding results were seen.

## Results

### 1. Active learning beats random selection

![Destroyed-building recall against the labelling budget](docs/img/readme_learning_curves.png)

*Points are the mean of five seeds, whiskers the worst and best seed, the dashed line the upper bound. Random selection leads at 2%. k-center pulls ahead from 3% on; entropy trails or matches random up to 4% and catches up at 5%.*

| Strategy | Recall gain over random (5%) | 97.5% interval | Gain in each seed | Decision |
|---|---|---|---|---|
| Entropy | +13.2 points | +6.4 to +18.1 | +11.6 / +14.4 / +18.4 / +11.3 / +10.2 | H1 supported |
| k-center | +14.2 points | +5.5 to +23.3 | +15.3 / +14.2 / +12.9 / +14.9 / +13.6 | H1 supported |

Precision rises by about 11 points instead of falling. Random selection is unstable: its recall at 5% ranges from 4.7% to 18.0% across seeds.

### 2. Where the gain comes from

Active learning labels many more destroyed buildings than random selection (at 5%: random 70, entropy 332, k-center 221). To separate *how many* destroyed buildings are labelled from *which* ones are picked, two control arms were run:

- **Matched random:** randomly picks exactly as many intact, damaged and destroyed buildings as the active-learning arm did in each round, using the true labels. The class counts are identical; only the choice within each class differs. This is a control, not a usable method.
- **Prediction-stratified random:** uses no true labels. Half of each query comes from buildings the model calls damaged or destroyed, half from those it calls intact.

![Precision against recall for all arms at the 5% budget](docs/img/readme_control_arms.png)

*Small markers are single seeds, large markers the mean. Grey curves mark equal F1. Higher means more destroyed buildings found; further right means fewer false alarms.*

- **Recall comes from class composition:** matched random reaches even higher recall (43.2% and 36.2%), but calls 915 to 1,397 buildings "destroyed" and its precision halves (16–19%).
- **Precision and ranking come from the selection itself:** active learning sits up and to the right, closer to the upper bound.
- **The simple stratified rule is not a substitute:** it matches k-center's class mix and recall, but its precision stays at the random level (20.8%). By the pre-registered rule it is worse than entropy on destroyed-building F1 (−7.1 points, −10.2 to −3.5) and not distinguishable from k-center.

### 3. What the model misses

Error analysis looks at the 266 destroyed buildings the upper-bound model misses in all three of its seeds, the 110 it always finds, and its 95 consistent false alarms.

- **Missed buildings look intact to the model:** most of them are called "intact", not "damaged". The active-learning models miss largely the same buildings (212–243 of the 266).
- **They are dark in SAR:** inside the footprint, their median SAR brightness (within-tile percentile) is 58.1, against 64.9 for the destroyed buildings that are found (difference −6.9, 95% interval −10.2 to −4.6). They also sit in denser blocks (4.3 neighbours within 30 m, against 2.6).
- **It is not a labelling error:** in a blind visual check with post-event optical imagery (Maxar Open Data), 80% of the missed and 79% of the found destroyed buildings looked destroyed, while only 1 of 20 false alarms did (shares exclude "can't tell" answers). That imagery was used only for this check, never by the model.

### 4. The model relies on the pre-event optical image

At test time the upper-bound model was run twice: with all inputs (K1), and with the pre-event optical image set to zero (K4). The SAR input was the same and there was no retraining.

![Recall and ranking with the optical image on and off](docs/img/readme_optical_off.png)

*Mean of three seeds. Recall falls from 32.2% to 1.3% (−30.9 points, 95% interval −43.0 to −17.7), and the number of buildings called destroyed falls from 332 to 8. The ranking largely survives: AUC drops from 0.908 to 0.855, and AP stays about 13 times above a random ranking (0.017).*

The SAR image carries damage information, but the model has learned to decide mostly from the optical image. Because the model never saw optical-free input during training, this test does not show what is possible without optical imagery; that needs optical-free (K2) and modality-dropout (K3) training, the next planned step.

### 5. Using the model in the field

![Destroyed buildings found against the number of buildings inspected](docs/img/readme_audit_curve.png)

*Buildings are ranked by the model's probability of "destroyed" and inspected from the top. Lines are the mean of five seeds (upper bound: three); shading spans the worst and best seed; the dashed line is random inspection.*

- **Ranking works:** the first 100 buildings on the k-center model's list contain 54 destroyed buildings on average, against 1.7 for random inspection.
- **Counting does not:** the models call 251–358 buildings destroyed when there are 450. A random audit of 1,000 buildings gives an unbiased count, but its 95% interval is ±206 buildings.
- **Web map:** the [interactive map](https://bright-turkiye-hasar-haritasi.vercel.app) shows all 119,714 buildings, the predictions of the three strategies in the test blocks, their errors, the "destroyed" probability, the split, and a 100-building inspection list per settlement that can be downloaded as CSV.

## Limitations

- **One event:** the results hold for seven settlements of one earthquake.
- **Training setup:** recall at the decision threshold is very sensitive to the class mix of the labelled set. Threshold tuning and class weighting have not been tried yet.
- **Repetitions:** the main experiment has five seeds; the control arms and the optical-off test have three.
- **Labels:** BRIGHT labels come from visual interpretation of optical imagery. Our blind check is small (20 buildings per group) and was done by a non-expert.

## Repository layout

| Path | Contents |
|---|---|
| `src/bright_al/` | Python package: data reading, splitting, model setup, active-learning loop, evaluation, statistics |
| `tests/` | pytest suite (229 tests) |
| `scripts/` | split construction, decision scripts, analyses (counting, errors, neighbourhood, optical-off) and map export |
| `notebooks/` | Kaggle notebooks, generated by `notebooks/build_notebooks.py` |
| `splits/` | the fixed split (`split_manifest.csv`) |
| `docs/` | experiment protocol, roadmap, progress log, decisions, data summary (in Turkish) |
| `pages/damage_map/` | the web map page |

## Running the code

```
pip install -r requirements.txt
python -m pytest
```

- Model tests are skipped unless the BRIGHT code is available (`BRIGHT_ROOT` environment variable).
- Training runs on Kaggle with two T4 GPUs. The notebooks pull the code from this repository; the data are attached as Kaggle datasets built by `notebooks/f2_data_prep.ipynb` and `notebooks/p0_sources_prep.ipynb`.
- The decision scripts read saved run outputs, for example `python scripts/p3_decision.py --roots <run folders> --out decision.json`. The README figures come from `scripts/make_readme_figures.py`.
- `scripts/export_map_layers.py` and `scripts/fetch_post_optical.py` also need `rasterio` and `pyproj`.
- All training so far took about 86.8 hours of two-GPU sessions on Kaggle's free tier.

## Data and licences

No images, labels or model weights are stored in this repository.

- **Labels:** BRIGHT building-level labels, Zenodo record 20072020.
- **Model weights:** BRIGHT's published models, Zenodo record 15349462.
- **Images:** BRIGHT's Hugging Face mirror. Every file was checked against the original archive by size and CRC32.
- **Licences:** BRIGHT optical images and labels are CC BY-NC 4.0; SAR images are CC BY 4.0. The post-event optical images used in the blind check come from the Maxar Open Data Program (CC BY-NC 4.0). This is a non-commercial academic project.

Chen, H. et al. (2025). BRIGHT: A globally distributed multimodal building damage assessment dataset with very-high-resolution for all-weather disaster response. *Earth System Science Data*, 17(11), 6217–6253. https://doi.org/10.5194/essd-17-6217-2025

Sener, O. and Savarese, S. (2018). Active learning for convolutional neural networks: A core-set approach. *ICLR*. https://doi.org/10.48550/arXiv.1708.00489

## Documentation (in Turkish)

- [Experiment protocol](docs/EXPERIMENT_PROTOCOL.md): decision rules and analyses, written before the results
- [Progress log](docs/PROGRESS.md)
- [Roadmap](docs/ROADMAP.md)
- [Decisions](docs/decisions/)
- [Data summary](docs/data_summary.md)

## Status

The second progress report was completed in December 2026, and the graduation project ends this semester. If the work continues, the next steps are optical-free and modality-dropout training (K2, K3) and choosing the decision threshold on a separate validation block.
