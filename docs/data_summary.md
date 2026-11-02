# Data summary (F1 data pilot)

**Date:** 1 November 2026
**Source:** BRIGHT, Zenodo [10.5281/zenodo.20072020](https://doi.org/10.5281/zenodo.20072020), version 2.4 (8 May 2026). Checked on 1 November to be the record's latest version.

All numbers come from the outputs of `scripts/count_labels.py` and `scripts/make_split.py` (Section 7).

---

## 1. Downloaded files

| File | Size | MD5 (same as Zenodo) | Content |
|---|---|---|---|
| `cvprw26_trainval_instance_labels.zip` | 31.2 MB | `b8b7e8202856966d0f4ff0e3b3aa9b77` | One COCO JSON per tile, 3,029 tiles, 11 events |
| `target.zip` | 47.6 MB | `d7f48f686e0b01772949c1b5e56e3146` | Pixel labels (GeoTIFF), 4,246 tiles, 14 events |

- The images (`pre-event.zip` 8.0 GB, `post-event.zip` 3.3 GB) were not needed in F1, because the tile locations are in the label files. The images go to Kaggle in F2.
- **License:** According to the Zenodo record, labels carry the same license as the event's optical imagery. Türkiye's optical imagery comes from Maxar Open Data, i.e., CC BY-NC 4.0.

## 2. Label format and class codes

- **Instance labels:**
  - Every tile has its own JSON; every building is a single polygon. No multi-polygons or RLE in Türkiye.
  - Tiles are 1024×1024 pixels.
  - `images[0].geo_reference` holds the EPSG code, the top-left corner coordinate and the pixel size. In Türkiye: EPSG 32637 (UTM 37N).
  - Note: despite the names `origin_lon` and `origin_lat`, the values are UTM easting/northing in metres, not degrees.
- **Class codes:** Pixel labels and instance `category_id` use the same codes. No mapping is needed.

| Code | Meaning | In pixel labels | In instance labels |
|---|---|---|---|
| 0 | background | yes | no |
| 1 | intact | yes | `intact` |
| 2 | damaged | yes | `damaged` |
| 3 | destroyed | yes | `destroyed` |

- **Checks:**
  - Pixel values in Türkiye's 1,001 tiles are only 0–3.
  - The building polygon class and the majority pixel class in its footprint agree for 99.97% of the 119,398 buildings with at least one pixel.
  - The GeoTIFF georeference equals the JSON value in all 1,001 tiles.
- **In training:** pixels of buildings whose label is not revealed become 255 (ignore) (ROADMAP Section 5).

## 3. Counts

### Türkiye: claim verified
| | Tiles | Buildings | Intact | Damaged | Destroyed |
|---|---|---|---|---|---|
| Count (instance release) | 1,001 | 119,714 | 114,777 | 3,080 | 1,857 |
| Claim in the ROADMAP | 1,001 | 119,714 | 114,777 | 3,080 | 1,857 |

**The 113-tile gap.** The gap between the paper's 1,114 tiles and 1,001 is explained.
- Lists in the BRIGHT GitHub repository:
  - [`cvprw26/data/splits/`](https://github.com/ChenHongruixuan/BRIGHT/tree/master/cvprw26/data/splits): in Türkiye 777 training, 224 validation, 113 holdout tiles.
  - [`bda_benchmark/dataset/splitname/standard_ML/`](https://github.com/ChenHongruixuan/BRIGHT/tree/master/bda_benchmark/dataset/splitname/standard_ML): 777 training, 113 validation, 224 test tiles.
- The 113 holdout tiles are exactly the `standard_ML` validation list.
- The instance labels cover only the training and validation tiles (777 + 224 = 1,001).
- The holdout tiles have pixel labels in `target.zip` (1,114 Türkiye tiles) but no instance labels. The building unit comes from the instance labels, so these 113 tiles are not used in the experiments.

### Türkiye: cities
The tiles form seven separate clusters. The closest two are Osmaniye and İslahiye, 29.1 km apart. Cluster names were verified by OpenStreetMap reverse geocoding of the cluster centres.

| City (province) | Pixel (m) | Tiles | Intact | Damaged | Destroyed |
|---|---|---|---|---|---|
| Antakya (Hatay) | 0.3052 | 114 | 10,264 | 1,487 | 735 |
| Adıyaman | 0.3071 | 158 | 16,132 | 454 | 403 |
| Kahramanmaraş | 0.3127 | 142 | 20,904 | 288 | 304 |
| Malatya | 0.3052 | 152 | 18,391 | 512 | 202 |
| İslahiye (Gaziantep) | 0.3052 | 114 | 5,889 | 281 | 135 |
| Osmaniye | 0.3052 | 160 | 20,933 | 57 | 76 |
| Gaziantep | 0.3500 | 161 | 22,264 | 1 | 2 |

40% of the destroyed buildings are in Antakya. Gaziantep has almost no damage.

### Source events (RQ2 pools, instance labels)
| Pool | Events | Tiles | Intact | Damaged | Destroyed | Total |
|---|---|---|---|---|---|---|
| Earthquake (excluding Türkiye) | Haiti, Morocco, Noto | 641 | 27,169 | 451 | 807 | 28,427 |
| Non-earthquake | Bata, Beirut, Congo, Hawaii, La Palma, Libya, Marshall | 1,387 | 82,149 | 4,365 | 10,321 | 96,835 |

- 791 of the 807 destroyed buildings in the earthquake pool are in Noto; Haiti has 9, Morocco 7.
- The per-event table is in `outputs/f1/events.csv`.
- Mexico, Myanmar and Ukraine have no instance labels; their optical imagery is downloaded separately. Their pixel labels are in `target.zip`.

## 4. Building unit decisions

1. **Unit:** an instance polygon within a tile.
   - The parts of a building split at a tile border count as separate samples. This matches BRIGHT's counting.
   - Buildings touching an edge that has a neighbouring tile: 18,474 (15.4%). Among destroyed buildings: 359 (19.3%), because destroyed buildings are larger.
   - A split building cannot be shared between the candidate pool and test (buffer rule, Section 5).
2. **Rasterisation:** a pixel belongs to a building when its centre lies inside the polygon (rasterio's `all_touched=False` rule).
   - Fills that also paint boundary pixels give two buildings sharing a wall the same pixels. That is why 63% of the buildings looked "overlapping" in the first attempt.
3. **Overlapping footprints:** 12,837 buildings (10.7%) share at least one pixel with another building.
   - In 10,148 of them the overlap is at most 2% of the footprint; these are wall strips.
   - For 2,197 buildings more than 90% of the footprint lies inside another building (nested polygons).
   - Overlapping a building of another class: 450 buildings, 68,545 pixels.
   - **Proposal for the P0 training mask (written into the protocol in F3):** a pixel takes a class when all revealed buildings covering it agree on that class, otherwise it becomes 255. Unrevealed buildings do not change this.
   - In building-level prediction every building is averaged over all pixels of its own footprint.
4. **Very small buildings:**
   - 316 buildings have no pixel under the centre rule (304 intact, 6 damaged, 6 destroyed). They enter neither the candidate pool nor the test.
   - No area threshold is used. The 936 buildings smaller than 10 m² (0.8%) stay as long as they have at least one pixel.
   - Median area: intact 169.8 m², damaged 264.1 m², destroyed 345.8 m².
   - Buildings with at least one pixel are called "valid buildings" below (119,398 buildings).

## 5. Geographic split

![Block map](img/block_map.png)

- **Blocks:** 3×3 tiles in each city's tile grid. Block side 0.94–1.08 km depending on the pixel size. 172 blocks in total.
- **Test candidates:** blocks with at least 100 valid buildings (137 blocks). Small fragments at city edges always stay in the candidate pool.
- **Selection:**
  - In each city, candidate blocks are sorted by destroyed share in descending order (ties broken at random).
  - They are cut into consecutive groups of four; one random block from each group goes to test. From a short last group, one block is drawn with probability group size ÷ 4.
  - **Acceptance conditions:** at least 300 destroyed buildings in test; at least 15 test blocks with destroyed buildings; at least 2 cities; the test share of valid buildings and of destroyed buildings between 20% and 30%.
  - The first seed meeting the conditions is used. The first seed (0) met them directly.
- **Buffer:** a candidate building is buffered out and never used in the experiments in two cases:
  - its centre is within 100 m of a test tile,
  - it touches an edge shared with a test tile.

  No building is removed from the test side.

### Result
| Split | Intact | Damaged | Destroyed | Total |
|---|---|---|---|---|
| Candidate pool (P) | 81,290 | 2,099 | 1,279 | **84,668** |
| Test (T) | 25,105 | 771 | 450 | 26,326 |
| Buffer | 8,078 | 204 | 122 | 8,404 |
| No pixel | 304 | 6 | 6 | 316 |
| **Total** | 114,777 | 3,080 | 1,857 | 119,714 |

- **Label budget:** N_P = 84,668, so 1% = 847 buildings and 5% = 4,233 buildings.
- **Cold start:** the destroyed share in the pool is 1.51%. About 13 destroyed buildings are expected in the 1% start set.
- **Test:** 220 tiles, 34 blocks, 3–6 blocks from each of the seven cities. Destroyed share 1.71%.
- The city × split breakdown is in `outputs/f1/make_split_log.txt`.

### Adequacy (ROADMAP Section 6)
| Criterion | Target | Result |
|---|---|---|
| Destroyed buildings in test | ≥ 300 | 450 ✓ (if recall is around 50%, the binomial confidence interval is about ±4.6 points) |
| Independent test blocks | ≥ 15 | 34 blocks; 23 with destroyed buildings ✓ |
| Cities in test | ≥ 2 | 7 ✓ |

### Manifest
`splits/split_manifest.csv` (1,001 rows, one per tile). Columns:
- `tile`, `city`, `block`
- `split`: `pool` or `test`
- `buffer_ann_ids`: `ann_id`s of the buildings buffered out in that tile, separated by `;`
- `zero_pixel_ann_ids`: buildings without any pixel

The SHA-256 is in `splits/split_manifest.sha256`: `a49933c57b76d3c3805954d74867b2b700c6c67b7e3aaf8cd82f5f8690db5475`. Line endings are pinned by `.gitattributes`. (On 2 November the column names were switched to English; the tile assignment is identical to the first version, whose SHA-256 was `22651d3e…`.)

## 6. Differences from the plan and caveats

- **Block criterion tightened.** The ROADMAP says "at least 15 independent test blocks". Only blocks containing destroyed buildings contribute to destroyed recall, so the condition was applied as "at least 15 blocks with destroyed buildings".
- **Block size and buffer width were not fixed in the plan.** Reasons for the choice:
  - With 4×4-tile blocks the number of test blocks with destroyed buildings stayed at 15–16, i.e., at the limit.
  - With 3×3 blocks this number is 23 and the first seed suffices; the split is not a draw selected by searching for conditions.
  - A buffer excluding every tile adjacent to a test tile removed about 25 thousand buildings and more than 400 destroyed ones from the pool in the 4×4 trial. The 100 m buffer removes 8,404 buildings and 122 destroyed ones. This distance comfortably exceeds the size of large buildings (p99 area 1,218 m², about 35 m × 35 m).
- **Adjacent test blocks are not independent.**
  - For example, the four test blocks in Kahramanmaraş touch each other along an edge or at a corner.
  - 40% of the 450 destroyed test buildings sit in two blocks: 93 in `malatya_0301` and 87 in `kahramanmaras_0202`.
  - The block bootstrap may therefore make the confidence interval too narrow. In F3 the bootstrap is repeated as a sensitivity analysis with blocks merged 2×2 (≈2 km) (ROADMAP F3).
- **Gaziantep has hardly any damage.** 19.3% of the candidate pool is in Gaziantep. Random selection spends about a fifth of its budget on these buildings. This is the structure of a real disaster area, so the data were not filtered. 11 of the 34 test blocks have no destroyed buildings.
- **Split buildings** count as two samples, so the two parts of one building need two separate queries. This is the same for all arms.

## 7. Reproduction

Environment: Python 3.11.9, numpy 2.4.4, pandas 3.0.2, matplotlib 3.10.9, Pillow 12.2.0. Run the commands from the repo root; `data/` and `outputs/` are not tracked by git.

```bash
mkdir -p data/raw/zenodo_20072020/instance_labels data/raw/zenodo_20072020/target
curl -L -C - -o data/raw/zenodo_20072020/instance_labels/cvprw26_trainval_instance_labels.zip \
  "https://zenodo.org/records/20072020/files/cvprw26_trainval_instance_labels.zip?download=1"
curl -L -C - -o data/raw/zenodo_20072020/target/target.zip \
  "https://zenodo.org/records/20072020/files/target.zip?download=1"
md5sum data/raw/zenodo_20072020/*/*.zip   # compare with Section 1

# Counting (about 1 minute). Reads downloaded data, hence -I.
python -I scripts/count_labels.py \
  --instance-zip data/raw/zenodo_20072020/instance_labels/cvprw26_trainval_instance_labels.zip \
  --target-zip data/raw/zenodo_20072020/target/target.zip --out outputs/f1

# Split, manifest and map. Reads derived CSVs only.
python scripts/make_split.py --counts outputs/f1
cd splits && sha256sum -c split_manifest.sha256
```
