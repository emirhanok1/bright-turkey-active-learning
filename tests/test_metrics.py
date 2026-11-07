import numpy as np
import pytest

from bright_al.metrics import BuildingConfusion, PixelConfusion, aulc, footprint_mean, footprint_summary


def test_pixel_confusion_hand_example():
    pc = PixelConfusion()
    pc.update(np.array([[0, 1], [2, 3]]), np.array([[0, 1], [3, 3]]))
    pc.update(np.array([[255]]), np.array([[2]]))  # ignore label is skipped
    # IoU per class: 1/1, 1/1, 0/1, 1/2
    assert pc.iou() == pytest.approx([1, 1, 0, 0.5], abs=1e-6)
    assert pc.miou() == pytest.approx(0.625, abs=1e-6)


def test_footprint_mean_averages_inside_mask_only():
    probs = np.zeros((3, 4, 4))
    probs[2, 1, 1] = probs[2, 1, 2] = 1.0  # destroyed on the two footprint pixels
    probs[0, 0, 0] = 1.0                    # outside the footprint, ignored
    mask = np.array([[True, True]])
    assert footprint_mean(probs, (1, 1, mask)) == pytest.approx([0, 0, 1])
    with pytest.raises(ValueError):
        footprint_mean(probs, (0, 0, np.zeros((1, 1), bool)))


def test_building_confusion_hand_example():
    bc = BuildingConfusion()
    bc.update([1, 1, 2, 3, 3, 3], [1, 2, 2, 3, 3, 1])
    s = bc.summary()
    assert (s["recall_destroyed"], s["precision_destroyed"], s["f1_destroyed"]) == pytest.approx((2 / 3, 1.0, 0.8))
    assert (s["recall_intact"], s["precision_intact"]) == pytest.approx((0.5, 0.5))
    assert (s["recall_damaged"], s["precision_damaged"]) == pytest.approx((1.0, 0.5))
    assert s["macro_f1"] == pytest.approx((0.5 + 2 / 3 + 0.8) / 3)
    assert s["n_buildings"] == 6


def test_building_confusion_undefined_precision_is_nan():
    bc = BuildingConfusion()
    bc.update([3], [1])
    assert np.isnan(bc.precision()[2]) and bc.recall()[2] == 0


def test_footprint_summary_mean_votes_and_mean_entropy():
    probs = np.zeros((3, 2, 2))
    probs[:, 0, 0] = [0.5, 0.5, 0.0]   # entropy ln 2; argmax tie -> class index 0
    probs[:, 0, 1] = [0.0, 0.0, 1.0]   # entropy 0
    probs[:, 1, 0] = [0.2, 0.2, 0.6]   # outside the footprint
    s = footprint_summary(probs, (0, 0, np.array([[True, True]])))
    assert s.mean == pytest.approx([0.25, 0.25, 0.5])
    assert list(s.votes) == [1, 0, 1]
    assert s.entropy == pytest.approx(np.log(2) / 2)


def test_aulc_is_the_trapezoid_area_over_the_budget_span():
    assert aulc([1, 2, 3, 4, 5], [0.0, 0.1, 0.2, 0.3, 0.4]) == pytest.approx(0.2)   # (0.05+0.15+0.25+0.35) / 4
    assert aulc([1, 3], [0.2, 0.6]) == pytest.approx(0.4)
    with pytest.raises(ValueError):
        aulc([1, 1], [0.1, 0.2])


def test_never_predicted_class_counts_as_zero_f1_not_as_missing():
    import warnings
    bc = BuildingConfusion()
    bc.update([1, 1, 2, 3], [1, 1, 1, 1])           # damaged and destroyed exist but are never predicted
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        s = bc.summary()
    assert s["f1_intact"] == pytest.approx(4 / 6) and s["f1_damaged"] == 0 and s["f1_destroyed"] == 0
    assert s["macro_f1"] == pytest.approx((4 / 6) / 3)  # not 0.667: absent predictions must not drop out
    assert np.isnan(s["precision_destroyed"])


def test_class_absent_from_truth_and_predictions_is_left_out_of_macro_f1():
    bc = BuildingConfusion()
    bc.update([1, 3], [1, 3])                        # no damaged building, none predicted
    s = bc.summary()
    assert np.isnan(s["f1_damaged"]) and s["macro_f1"] == 1.0


def test_f1_formula_matches_the_harmonic_mean_on_the_f2_confusion():
    bc = BuildingConfusion()                         # DamageFormer zero-shot on our test split (compute_pilot.md)
    bc.matrix = np.array([[19412, 5673, 20], [553, 217, 1], [298, 149, 3]])
    p, r = bc.precision(), bc.recall()
    np.testing.assert_allclose(bc.f1(), 2 * p * r / (p + r))
    assert round(bc.summary()["macro_f1"], 3) == 0.311


def test_class_auc_matches_sklearn_with_ties():
    from sklearn.metrics import roc_auc_score
    from bright_al.metrics import class_auc
    rng = np.random.default_rng(0)
    truth = rng.choice([1, 2, 3], size=300, p=[0.7, 0.1, 0.2])
    scores = np.round(rng.random(300) + 0.3 * (truth == 3), 1)      # rounding makes many ties
    assert class_auc(truth, scores) == pytest.approx(roc_auc_score(truth == 3, scores))
    assert class_auc(truth, scores, label=2) == pytest.approx(roc_auc_score(truth == 2, scores))
    assert class_auc([3, 3, 1], [0.9, 0.8, 0.1]) == 1.0 and class_auc([3, 3, 1], [0.1, 0.2, 0.9]) == 0.0
    assert class_auc([3, 1], [0.5, 0.5]) == 0.5
    with pytest.raises(ValueError):
        class_auc([1, 1], [0.1, 0.2])


def test_recall_at_share_flags_the_top_of_the_ranking():
    from bright_al.metrics import recall_at_share
    truth = [3, 1, 3, 1, 1, 3, 1, 1, 1, 1]
    scores = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0]
    assert recall_at_share(truth, scores, 0.1) == pytest.approx(1 / 3)
    assert recall_at_share(truth, scores, 0.3) == pytest.approx(2 / 3)
    assert recall_at_share(truth, scores, 0.6) == 1.0
    assert recall_at_share(truth, scores, 0.0001) == pytest.approx(1 / 3)   # at least one building is flagged
    with pytest.raises(ValueError):
        recall_at_share(truth, scores, 0.0)
