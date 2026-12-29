import numpy as np
import pytest

from ml import evaluate as ev


def test_metrics_match_hand_computation():
    y = np.array([0, 0, 0, 1, 1, 1, 1, 1])
    p = np.array([0.1, 0.6, 0.2, 0.9, 0.8, 0.4, 0.7, 0.3])  # 1 false fake, 2 false real
    m = ev.classification_metrics(y, p)
    assert m["confusion_matrix"]["rows_true_cols_pred"] == [[2, 1], [2, 3]]
    assert m["accuracy"] == pytest.approx(5 / 8, abs=1e-4)
    assert m["false_real"] == {"count": 2, "rate": 0.4}
    assert m["false_fake"]["count"] == 1
    assert m["per_class"]["fake"]["precision"] == pytest.approx(0.75, abs=1e-4)
    assert m["per_class"]["real"]["recall"] == pytest.approx(2 / 3, abs=1e-4)
    assert m["balanced_accuracy"] == pytest.approx((2 / 3 + 0.6) / 2, abs=1e-4)
    assert m["brier"] == pytest.approx(np.mean((p - y) ** 2), abs=1e-4)
    assert 0 <= m["roc_auc"] <= 1 and "roc_curve" in m


def test_abstention_threshold_rules():
    y = np.array([0] * 20 + [1] * 20)
    assert ev.choose_abstention_threshold(y, np.where(y == 1, 0.95, 0.05)) == {"tau": 0.6, "target_reached": True}
    # wrong but confident on a few items -> target cannot be met by raising tau
    p = np.where(y == 1, 0.99, 0.01)
    p[:5] = 0.99
    t = ev.choose_abstention_threshold(y, p)
    assert t["target_reached"] is False and t["tau"] == 0.90
    # errors only at low confidence -> tau rises just above them
    p = np.where(y == 1, 0.97, 0.03)
    p[:4] = 0.7
    t = ev.choose_abstention_threshold(y, p)
    assert t["target_reached"] and 0.7 < t["tau"] <= 0.97


def test_selective_metrics_coverage():
    y = np.array([0, 1, 1, 0])
    s = ev.selective_metrics(y, np.array([0.1, 0.55, 0.9, 0.45]), tau=0.6)
    assert s["n_inconclusive"] == 2 and s["coverage"] == 0.5 and s["selective_accuracy"] == 1.0


def test_group_bootstrap_is_reproducible_and_brackets_point_estimate():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 120)
    p = np.clip(y * 0.7 + rng.normal(0.15, 0.2, 120), 0, 1)
    groups = np.repeat(np.arange(40), 3)
    a, b = ev.group_bootstrap_ci(y, p, groups, n_boot=200), ev.group_bootstrap_ci(y, p, groups, n_boot=200)
    assert a == b
    acc = ev.classification_metrics(y, p)["accuracy"]
    assert a["accuracy"]["low"] <= acc <= a["accuracy"]["high"]


def test_selection_prefers_f1_then_false_real_rate():
    def r(mid, f1, fr, lat=1.0):
        return {"model_id": mid, "validation": {"macro_f1": f1, "false_real": {"rate": fr}}, "latency_ms": {"median": lat}}

    reports = {"dummy_majority": r("dummy_majority", 0.99, 0.0), "a": r("a", 0.90, 0.10), "b": r("b", 0.898, 0.05), "c": r("c", 0.80, 0.0)}
    assert ev.select_model(reports) == "b"
