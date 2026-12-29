"""Hashing, grouping, splitting and leakage. The last tests run on the real manifest
and split when the dataset has been downloaded (skipped otherwise, e.g. in CI)."""

import numpy as np
import pandas as pd
import pytest

from conftest import REAL_DATA, synthetic_logo
from ml import config
from ml.audit import _union_find_groups, dhash, hamming_matrix, phash
from ml.preprocessing import letterbox, to_gray
from ml.split import leakage_checks, main_split


def _hashes(rgb):
    g = to_gray(letterbox(rgb))
    return phash(g), dhash(g)


def test_perceptual_hash_matches_resized_copy_not_unrelated_image():
    import cv2

    rng = np.random.default_rng(0)
    a = synthetic_logo(rng)
    small = cv2.resize(a, None, fx=0.8, fy=0.8, interpolation=cv2.INTER_AREA)
    other = np.full_like(a, 255)
    cv2.line(other, (0, 0), (69, 69), (0, 0, 0), 6)
    d = hamming_matrix([_hashes(a)[0], _hashes(small)[0], _hashes(other)[0]])
    assert d[0, 0] == 0 and d[0, 1] <= 6 and d[0, 2] > 10


def test_union_find_merges_transitively_and_names_stably():
    groups = _union_find_groups(["c", "a", "b", "d"], [(0, 1), (1, 2)])
    assert groups == ["a", "a", "a", "d"]


def _toy_manifest():
    rows = []
    for g in range(30):
        for t in ("none", "rotate_30", "scale_0.8"):
            rows.append({"image_id": f"kfr-{len(rows):04d}", "rel_path": f"x/{g}/{t}.jpg", "label": "real" if t == "none" else "fake", "fake_type": t,
                         "brand": f"b{g % 7}", "source_id": f"s{g}", "group_id": f"s{g}", "validation_status": "ok"})
    return pd.DataFrame(rows)


def test_split_is_deterministic_and_keeps_groups_whole():
    m = _toy_manifest()
    a, b = main_split(m, seed=1), main_split(m, seed=1)
    assert a.equals(b)
    assert (a.groupby("group_id").split.nunique() == 1).all()
    assert set(a.split) == {"train", "val", "test"}
    assert not main_split(m, seed=2).split.equals(a.split)


def test_leakage_check_detects_a_split_group():
    m = _toy_manifest()
    rng = np.random.default_rng(0)
    m["sha256"] = [f"{i:064x}" for i in range(len(m))]
    m["phash"] = m["dhash"] = [rng.integers(0, 2**63).item().to_bytes(8, "big").hex() for _ in range(len(m))]
    s = main_split(m)
    assert leakage_checks(s, m)["passed"]
    s.loc[s.index[0], "split"] = "test" if s.loc[s.index[0], "split"] != "test" else "train"
    assert not leakage_checks(s, m)["passed"]


@pytest.mark.skipif(not REAL_DATA, reason="real dataset not downloaded")
def test_real_manifest_labels_and_counts():
    m = pd.read_csv(config.MANIFEST_CSV)
    assert len(m) == 825 and (m.validation_status == "ok").all()
    assert m.folder_label_agrees.all()
    assert m.label.value_counts().to_dict() == {"fake": 550, "real": 275}
    assert set(m.loc[m.label == "real", "fake_type"]) == {"none"}
    assert m.groupby("source_id").size().eq(3).all()  # 1 genuine + 2 derived fakes


@pytest.mark.skipif(not REAL_DATA, reason="real dataset not downloaded")
def test_real_split_has_no_leakage():
    m = pd.read_csv(config.MANIFEST_CSV)
    s = pd.read_csv(config.SPLIT_CSV)
    checks = leakage_checks(s, m)
    assert checks["passed"], checks
    assert s.equals(main_split(m))  # the committed split is reproducible from the seed
