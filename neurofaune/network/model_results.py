"""Write the network classifiers and regressors as results-specification folders.

``tests.csv`` (one row per model) is written into the run's ``classification/`` or
``regression/`` folder beside its plots and JSON. Its column dictionary, ``analysis.json``
and ``provenance.json`` need the optional results package (Lumière), as for decoding,
TBSS and VBM, and a modality: given, or found from the metric in Lumière's measure
vocabulary.
"""
from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path

import pandas as pd

from neurofaune.analysis.stats.readout_results import analysis_id, now

logger = logging.getLogger(__name__)

_NOT_COMPUTED = "not computed: no power calculation exists for a cross-validated model"

_COMMON = {
    "contrast": {"Description": "What is predicted, from which features", "Standard": "contrast"},
    "measure": {"Description": "The ROI metric the features are", "Standard": "measure"},
    "model": {"Description": "The estimator"},
    "tested_direction": {"Description": "What the test asks of the score",
                         "Standard": "tested_direction"},
    "n": {"Description": "Rows (sessions) scored", "Standard": "n"},
    "n_animals": {"Description": "Animals; folds and relabellings keep each one's rows together"},
    "n_features": {"Description": "Features before PCA"},
    "n_splits": {"Description": "Cross-validation folds (one animal out)"},
    "pca": {"Description": "PCA inside each fold, if any"},
    "null_mean": {"Description": "Mean score under relabelling between animals"},
    "permutations": {"Description": "Relabellings between animals"},
    "p_value": {"Description": "Permutation p-value of the score", "Standard": "p_value",
                "PKind": "perm"},
    "mde_note": {"Description": "Why no minimum detectable effect", "Standard": "mde_note"},
}

CLASSIFICATION_COLUMNS = {
    **_COMMON,
    "classes": {"Description": "The groups, in order, comma-separated"},
    "class_balance": {"Description": "Rows per group, 'group:rows; ...'"},
    "chance": {"Description": "Balanced accuracy of guessing: 1 / number of groups"},
    "accuracy": {"Description": "Cross-validated accuracy (not chance-corrected)"},
    "balanced_accuracy": {"Description": "Cross-validated balanced accuracy"},
    "roc_auc": {"Description": "Cross-validated AUC; with more than two groups the mean of "
                               "one-vs-rest AUCs"},
    "stat": {"Description": "The score tested: cross-validated balanced accuracy",
             "Standard": "stat", "StatName": "balanced accuracy"},
}

REGRESSION_COLUMNS = {
    **_COMMON,
    "target": {"Description": "What is predicted"},
    "r2": {"Description": "Cross-validated R2"},
    "mae": {"Description": "Mean absolute error of the cross-validated predictions"},
    "spearman_rho": {"Description": "Rank correlation of predicted with actual"},
    "stat": {"Description": "The score tested: cross-validated R2", "Standard": "stat",
             "StatName": "R2"},
}


def modality_of_metric(metric: str) -> str | None:
    """The modality Lumière's measure vocabulary gives ``metric`` (FA -> dwi), else None."""
    from neurofaune import results

    if not results.AVAILABLE:
        return None
    vocabulary = results.spec.measure_vocabulary()
    canonical, _ = results.spec.canonical_measure(metric, vocabulary)
    if canonical is None:
        return None
    modalities = results.spec.entry_modalities(vocabulary[canonical])
    return modalities[0] if len(modalities) == 1 else None


def _pca(use_pca: bool) -> str:
    return "95% of the variance, fitted in each training fold" if use_pca else "none"


def classification_rows(results: Mapping[str, dict], metric: str, contrast: str,
                        use_pca: bool) -> list[dict]:
    rows = []
    for model, r in results.items():
        s = r["scores"]
        classes = s.get("classes") or f"{s['negative_class']},{s['positive_class']}"
        rows.append({
            "contrast": contrast, "measure": metric, "model": model,
            "tested_direction": "balanced accuracy above the permutation null",
            "n": s["n_samples"], "n_animals": s["n_animals"], "n_features": s["n_features"],
            "n_splits": s["n_splits"], "pca": _pca(use_pca),
            "classes": classes, "class_balance": s["class_balance"], "chance": r["chance"],
            "accuracy": r["accuracy"], "balanced_accuracy": r["balanced_accuracy"],
            "roc_auc": r["roc_auc"], "stat": r["balanced_accuracy"],
            "null_mean": s["null_mean"], "permutations": s["permutations"],
            "p_value": r["permutation_p_value"], "mde_note": _NOT_COMPUTED,
        })
    return rows


def regression_rows(results: Mapping[str, dict], metric: str, contrast: str, target: str,
                    use_pca: bool) -> list[dict]:
    rows = []
    for model, r in results.items():
        s = r["scores"]
        rows.append({
            "contrast": contrast, "measure": metric, "model": model,
            "tested_direction": "R2 above the permutation null",
            "n": s["n_samples"], "n_animals": s["n_animals"], "n_features": s["n_features"],
            "n_splits": s["n_splits"], "pca": _pca(use_pca), "target": target,
            "r2": r["r_squared"], "mae": r["mae"], "spearman_rho": r["spearman_rho"],
            "stat": r["r_squared"], "null_mean": s["null_mean"],
            "permutations": s["permutations"], "p_value": r["permutation_p_value"],
            "mde_note": _NOT_COMPUTED,
        })
    return rows


def write_model_results(
    folder: Path,
    rows: Sequence[dict],
    *,
    kind: str,
    name: Sequence[str],
    metric: str,
    title: str,
    n_groups: Mapping[str, int],
    modality: str | None = None,
    started: str | None = None,
):
    """Write ``tests.csv`` into ``folder``; with the results package, the rest too.

    ``kind`` is ``classification`` or ``regression``; ``name`` the parts of the analysis id
    after ``<modality>/decoding/network/<kind>/``. Returns the conformance report, or None
    when only the table was written.
    """
    from neurofaune import results

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    tests = pd.DataFrame(list(rows))
    tests.to_csv(folder / "tests.csv", index=False)
    if not results.AVAILABLE:
        logger.warning("Wrote %s; not its column dictionary, analysis.json or "
                       "provenance.json: %s", folder / "tests.csv", results.INSTALL_HINT)
        return None
    modality = modality or modality_of_metric(metric)
    if modality is None:
        logger.warning("Wrote %s; not analysis.json: no modality for %r (pass modality=)",
                       folder / "tests.csv", metric)
        return None
    from neurofaune.provenance import generated_by
    from neurofaune.results import provenance as provenance_record
    from neurofaune.results import write_analysis, write_columns

    columns = CLASSIFICATION_COLUMNS if kind == "classification" else REGRESSION_COLUMNS
    write_columns(folder / "tests.csv", {k: v for k, v in columns.items() if k in tests.columns})
    identifier = analysis_id(modality, "decoding", "network", kind, *name)
    score = "balanced accuracy" if kind == "classification" else "R2"
    report = write_analysis(
        folder,
        {
            "id": identifier,
            "title": title,
            "description": (
                f"Cross-validated {kind} from ROI-level {metric}: folds grouped by animal (one "
                "animal out), imputation, scaling and PCA fitted inside each fold, and the "
                f"{score} tested against relabelling between animals."
            ),
            "analysis_type": "decoding",
            "modality": modality,
            "measures": [metric],
            "role": "exploratory",
            "design": {"n": int(tests["n_animals"].max()),
                       "groups": {str(k): int(v) for k, v in n_groups.items()}},
            "inference": {
                "method": "label permutation between animals",
                "n_permutations": int(tests["permutations"].max()),
                "correction": {
                    "p_kind": "perm",
                    "family": "each model alone",
                    "statement": (f"Permutation p of each model; not corrected over the "
                                  f"{len(tests)} models in this table"),
                },
            },
            "effect": {"measure": None,
                       "reason": f"the cross-validated {score} in 'stat' is the magnitude; "
                                 "no interval is computed"},
            "tables": [{
                "path": "tests.csv", "role": "tests", "headline": True,
                "n_rows": len(tests), "rows": "one model",
                "description": "every model run, significant or not",
            }],
        },
        provenance_record(generated_by(), status="completed", start=started or now(),
                          end=now()),
        strict=False,
    )
    for e in report.errors:
        logger.error("results spec: %s", e)
    for w in report.warnings:
        logger.warning("results spec: %s", w)
    return report
