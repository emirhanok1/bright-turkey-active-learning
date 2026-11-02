# 002 · Label budget, validation and masking

**Date:** 29 October 2026

## Context
Reviewing the plan revealed three ambiguities:
- The rule "the budget denominator is the candidate pool" contradicted the rule "validation labels also count against the budget".
- It was undefined which pixels enter the loss when a building is selected.
- The statistical decision language ("accept/reject") and the adequacy criteria were vague.

## Decision
- **No separate validation set in Türkiye.** Türkiye labels are used in only two places: query labels revealed by active learning, and the test.
  - Design decisions are made on validation data of events outside Türkiye: aggregation to buildings, background mask, training amount rule.
  - No early stopping or checkpoint selection within a round; the last weights are used.
  - As a result, the total labelling cost equals the query budget.
- **Training mask:**
  - pixels of revealed buildings → the building's class
  - pixels of unrevealed buildings → ignored
  - outside footprints → background
- **Building prediction:** normalised probabilities of the three non-background classes are averaged inside the footprint.
- **Statistics** (decision rule replaced by 003): the primary comparison is the difference (strategy − random) in destroyed recall at 5%.
  - Seed variability is reported separately.
  - Test uncertainty is computed with a block bootstrap; the unit is the test block.
  - Holm correction is applied.
  - Results are reported as "supported / not supported", with effect size and confidence interval.
- **Adequacy targets:** at least 300 destroyed buildings in test, at least 15 independent blocks, at least 2 cities.
- **Scope:** RQ1 is the single primary objective. A minimum completable plan and ordered extensions are defined.

## Rationale
- **Validation:** A validation set in Türkiye would have to be larger than the 5% query budget to hold a meaningful number of destroyed buildings, which would weaken the "few labels" claim. Deciding on data outside Türkiye mirrors the real situation in a new disaster and affects all arms equally.
- **Masking:** Pre-event building footprints are known in a real disaster too, so background information does not count against the label budget.
