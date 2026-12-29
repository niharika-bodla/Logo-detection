"""Run the integrity / duplicate / leakage / shortcut audit, assign leakage-safe
group ids into the manifest and write ml/reports/dataset_audit.json + EDA figures."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from ml import config  # noqa: E402
from ml.audit import audit, eda_figures  # noqa: E402

if __name__ == "__main__":
    manifest = pd.read_csv(config.MANIFEST_CSV).drop(columns=["group_id"], errors="ignore")
    manifest, report = audit(manifest)
    manifest.to_csv(config.MANIFEST_CSV, index=False)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.REPORTS_DIR / "dataset_audit.json").write_text(json.dumps(report, indent=2, default=float))
    eda_figures(manifest, report)
    d = report["duplicates"]
    print(f"valid images: {report['n_valid']} / {report['n_files']}; classes: {report['class_counts']}")
    print(f"exact duplicate sets: {len(report['exact_duplicate_sets'])}; cross-label: {len(report['exact_duplicates_across_labels'])}")
    print(
        f"genuine near-dup pairs: {d['genuine_near_duplicate_pairs']} (cross-brand {d['genuine_near_duplicate_pairs_cross_brand']}); "
        f"rotated-fake corner-artifact matches excluded: {d['rotated_fake_matches_excluded_as_corner_artifact']}"
    )
    print(f"groups: {d['n_derivation_groups']} derivation -> {d['n_final_groups']} final; sizes {d['group_size_distribution']}")
    for k, v in report["shortcut_probes_group_cv"].items():
        print(f"shortcut probe {k}: balanced_accuracy {v['balanced_accuracy']['mean']:.3f} ± {v['balanced_accuracy']['std']:.3f}")
