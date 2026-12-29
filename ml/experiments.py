"""Generalisation experiments beyond the main split (python -m ml.experiments).

1. Unseen-brand: 5 brand-disjoint folds (data/processed/splits/brand_folds.csv).
2. Unseen-manipulation: train with genuine + ONE fake type, test on genuine + the other.
3. Feature-family ablation on the validation split (each family alone / removed).

All use the best classical configuration (highest validation macro-F1), re-fitted
with the same calibration protocol. These are extra experiments: they do not select
models or thresholds.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedGroupKFold

from ml import config
from ml import evaluate as ev
from ml.features import GROUPS
from ml.train_classical import SPECS, featurize


def best_classical() -> tuple[dict, object]:
    reports = [r for r in ev.load_model_reports().values() if r["family"] == "classical" and not r["model_id"].startswith("dummy")]
    best = max(reports, key=lambda r: r["validation"]["macro_f1"])
    est = clone(SPECS[best["model_id"]][1]).set_params(**best["best_params"])
    return best, est


def calibrated(est, X, y, groups):
    cv = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=config.SEED).split(X, y, groups))
    return CalibratedClassifierCV(clone(est), method="sigmoid", cv=cv, n_jobs=-1).fit(X, y)


def _summary(rows: list[dict], keys: list[str]) -> dict:
    return {k: {"mean": round(float(np.mean([r[k] for r in rows])), 4), "std": round(float(np.std([r[k] for r in rows])), 4)} for k in keys}


def brand_heldout(est, use_denoise: bool) -> dict:
    folds = pd.read_csv(config.BRAND_FOLDS_CSV)
    X, y = featurize(folds, use_denoise), (folds.label == "fake").astype(int).to_numpy()
    rows = []
    for k in sorted(folds.brand_fold.unique()):
        tr, te = (folds.brand_fold != k).to_numpy(), (folds.brand_fold == k).to_numpy()
        p = calibrated(est, X[tr], y[tr], folds.group_id[tr]).predict_proba(X[te])[:, 1]
        m = ev.classification_metrics(y[te], p)
        sub = ev.subgroup_metrics(folds[te].assign(y=y[te], p_fake=p))
        rows.append({
            "fold": int(k), "n": int(te.sum()), "held_out_brands": sorted(folds.loc[te, "brand"].unique()),
            "accuracy": m["accuracy"], "balanced_accuracy": m["balanced_accuracy"], "macro_f1": m["macro_f1"],
            "roc_auc": m.get("roc_auc"), "false_real_rate": m["false_real"]["rate"], "false_fake_rate": m["false_fake"]["rate"],
            "by_fake_type": {t: v["accuracy"] for t, v in sub["by_fake_type"].items()},
        })
    return {"folds": rows, "summary": _summary(rows, ["accuracy", "balanced_accuracy", "macro_f1", "roc_auc", "false_real_rate", "false_fake_rate"])}


def manipulation_heldout(est, use_denoise: bool) -> dict:
    split = pd.read_csv(config.SPLIT_CSV)
    X, y = featurize(split, use_denoise), (split.label == "fake").astype(int).to_numpy()
    out = {}
    for seen, unseen in (("rotate_30", "scale_0.8"), ("scale_0.8", "rotate_30")):
        tr = ((split.split == "train") & split.fake_type.isin(["none", seen])).to_numpy()
        te = ((split.split == "test") & split.fake_type.isin(["none", unseen])).to_numpy()
        p = calibrated(est, X[tr], y[tr], split.group_id[tr]).predict_proba(X[te])[:, 1]
        m = ev.classification_metrics(y[te], p)
        out[f"train_{seen}__test_{unseen}"] = {
            "n_train": int(tr.sum()), "n_test": int(te.sum()),
            "unseen_manipulation_detection_rate": m["per_class"]["fake"]["recall"],
            "genuine_specificity": m["per_class"]["real"]["recall"],
            "macro_f1": m["macro_f1"], "roc_auc": m.get("roc_auc"),
        }
    return out


def feature_ablation(est, use_denoise: bool) -> dict:
    split = pd.read_csv(config.SPLIT_CSV)
    tr, va = split[split.split == "train"], split[split.split == "val"]
    Xtr, Xva = featurize(tr, use_denoise), featurize(va, use_denoise)
    ytr, yva = (tr.label == "fake").astype(int).to_numpy(), (va.label == "fake").astype(int).to_numpy()
    every = sorted(i for c in GROUPS.values() for i in c)
    configs = {"all_features": every} | {f"only_{g}": c for g, c in GROUPS.items()} | {f"without_{g}": sorted(set(every) - set(c)) for g, c in GROUPS.items()}
    out = {}
    for name, cols in configs.items():
        p = calibrated(est, Xtr[:, cols], ytr, tr.group_id).predict_proba(Xva[:, cols])[:, 1]
        m = ev.classification_metrics(yva, p)
        out[name] = {"n_features": len(cols), "val_macro_f1": m["macro_f1"], "val_roc_auc": m.get("roc_auc"), "val_balanced_accuracy": m["balanced_accuracy"]}
    return out


def main() -> None:
    best, est = best_classical()
    dn = best["use_denoise"]
    print(f"experiments use {best['model_id']} {best['best_params']} denoise={dn}")
    result = {
        "model_family": best["model_id"],
        "params": best["best_params"],
        "use_denoise": dn,
        "main_split_reference": {"test_macro_f1": best["test"]["macro_f1"], "test_balanced_accuracy": best["test"]["balanced_accuracy"], "test_roc_auc": best["test"].get("roc_auc")},
        "brand_heldout_5fold": brand_heldout(est, dn),
        "manipulation_heldout": manipulation_heldout(est, dn),
        "feature_family_ablation_validation": feature_ablation(est, dn),
    }
    path = config.REPORTS_DIR / "experiments.json"
    previous = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps(previous | result, indent=2))
    s = result["brand_heldout_5fold"]["summary"]
    print("unseen-brand macro-F1 {mean} ± {std}".format(**s["macro_f1"]), "| balanced acc {mean} ± {std}".format(**s["balanced_accuracy"]))
    for k, v in result["manipulation_heldout"].items():
        print(k, v)
    for k, v in result["feature_family_ablation_validation"].items():
        print(f"  {k:18s} n={v['n_features']:3d} val_f1={v['val_macro_f1']:.4f} auc={v['val_roc_auc']}")


if __name__ == "__main__":
    main()
