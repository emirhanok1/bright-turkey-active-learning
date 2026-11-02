import numpy as np
import pytest

from bright_al.metrics import BuildingConfusion, PixelConfusion, footprint_mean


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
