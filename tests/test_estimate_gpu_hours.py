import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("estimate", Path(__file__).parents[1] / "scripts" / "estimate_gpu_hours.py")
est = importlib.util.module_from_spec(spec)
spec.loader.exec_module(est)


def test_budgets_and_round_cap():
    assert est.BUDGETS == [847, 1693, 2540, 3387, 4233]
    assert [est.per_round(n, 10) for n in est.BUDGETS] == [8470, 16930, 20000, 20000, 20000]


def test_core_shares_round_zero_across_arms():
    core = next(r for r in est.rows(10) if r[1].startswith("P3"))
    assert core[2:] == (3 * (8470 + 3 * 76930), 3 * 13 * 220, 3 * 7 * 781)
