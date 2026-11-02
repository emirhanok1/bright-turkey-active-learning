# Post-Earthquake Building Damage Mapping from Optical and SAR: Adapting with Few Labels to the 2023 Türkiye Earthquake

Building-level damage classification (intact / damaged / destroyed) from pre-event very-high-resolution optical and post-event SAR imagery. The project studies three questions:

1. **Active learning:** With the same building label budget, does choosing which buildings to label (uncertainty, diversity) find destroyed buildings better than random selection?
2. **Source disaster type:** How does pre-training on earthquakes, non-earthquake disasters or all events affect transfer to Türkiye?
3. **Missing optical:** How much performance survives with SAR only when no pre-event optical image exists?

Data: [BRIGHT](https://doi.org/10.5194/essd-17-6217-2025) (Chen et al., 2025). Evaluation uses fixed, geographically separated test blocks within Türkiye.

## Documents
- [Roadmap](docs/ROADMAP.md)
- [Progress](docs/PROGRESS.md)
- [Decisions](docs/decisions/)
- [Data summary](docs/data_summary.md)

## Data and license
Images and labels are not stored in this repository. In BRIGHT, optical images and labels are licensed CC BY-NC 4.0 and SAR images CC BY 4.0. This is a non-commercial academic study.

## Status
Planning and pilot stage. Carried out as a graduation project and a TÜBİTAK 2209-A application.
