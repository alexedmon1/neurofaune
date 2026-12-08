"""The network classifier and regressors on the decoding harness.

Folds and relabellings keep an animal's rows together, imputation, scaling and PCA are
fitted inside each fold, and each run writes a results-specification folder.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from neurofaune.network.classification import ClassificationAnalysis
from neurofaune.network.classification.classifiers import run_classification
from neurofaune.network.regression import FoldPLS, RegressionAnalysis, run_regression

ROIS = [f"R{i}_{side}" for i in range(8) for side in "LR"]
DOSES = ["C", "L", "M", "H"]


def _rows(subjects, session, seed, signal=0.0, extra=None):
    """One row per animal; ``signal`` moves R0 and R1 with the dose index."""
    rng = np.random.default_rng(seed)
    rows = []
    for i, subject in enumerate(subjects):
        values = rng.normal(0.5, 0.05, len(ROIS))
        dose = i % 4
        values[:4] += signal * dose
        rows.append({"subject": subject, "session": session, "dose": DOSES[dose],
                     "sex": "M" if i % 2 else "F", **dict(zip(ROIS, values, strict=True)),
                     **(extra(i) if extra else {})})
    return rows


def _animals(n=24):
    return [f"sub-{i:02d}" for i in range(n)]


def _roi_dir(tmp_path, rows, metric="FA"):
    roi = tmp_path / "roi"
    roi.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(roi / f"roi_{metric}_wide.csv", index=False)
    return roi


def test_an_animals_second_row_does_not_help_the_classifier():
    """Each animal's two rows are identical and its group random: row-wise cross-validation
    recognises the animal and scores near 1; grouped by animal it is near chance."""
    rng = np.random.default_rng(0)
    base = rng.normal(size=(24, 10))
    X = np.vstack([base, base])
    y = np.tile(rng.integers(0, 4, 24), 2)
    animals = np.tile(_animals(), 2)
    names = [f"f{i}" for i in range(10)]

    grouped = run_classification(X, y, DOSES, names, groups=animals, n_permutations=0)["svm"]
    by_row = run_classification(X, y, DOSES, names, groups=np.arange(48).astype(str),
                                n_permutations=0)["svm"]

    assert by_row["balanced_accuracy"] > 0.9
    assert grouped["balanced_accuracy"] < 0.6
    assert grouped["scores"]["n_animals"] == 24 and grouped["chance"] == 0.25


def test_classification_finds_a_dose_signal_and_writes_a_conforming_folder(tmp_path):
    pytest.importorskip("lumiere")  # optional: writes or checks a results folder
    from neurofaune.results import check

    roi = _roi_dir(tmp_path, _rows(_animals(), "ses-p30", 1, signal=0.2))
    analysis = ClassificationAnalysis(roi_dir=roi, output_dir=tmp_path / "out", metric="FA")
    summary = analysis.run(cohort="p30", feature_set="bilateral", n_permutations=20)

    assert summary["status"] == "completed" and "p_value" in summary["permanova"]
    svm = summary["classification_svm"]
    assert svm["balanced_accuracy"] > 0.6 and svm["chance"] == 0.25
    folder = analysis._result_dir("p30", "bilateral") / "classification"
    assert not [e for r in check(folder) for e in r.errors]
    meta = json.loads((folder / "analysis.json").read_text())
    assert meta["id"] == "dwi/decoding/network/classification/fa/p30/bilateral"
    assert meta["design"]["groups"] == {"C": 6, "L": 6, "M": 6, "H": 6}
    tests = pd.read_csv(folder / "tests.csv")
    assert list(tests["model"]) == ["svm"] and tests.loc[0, "classes"] == "C,L,M,H"


def test_regression_finds_a_dose_signal_in_pooled_cohorts(tmp_path):
    """Two sessions of the same animals: the regressors take them, kept together."""
    pytest.importorskip("lumiere")  # optional: writes or checks a results folder
    from neurofaune.results import check

    rows = (_rows(_animals(), "ses-p30", 1, signal=0.2)
            + _rows(_animals(), "ses-p60", 2, signal=0.2))
    analysis = RegressionAnalysis(roi_dir=_roi_dir(tmp_path, rows),
                                  output_dir=tmp_path / "out", metric="FA")
    summary = analysis.run(cohort=None, feature_set="bilateral", n_permutations=10)

    assert summary["status"] == "completed"
    assert summary["n_samples"] == 48 and summary["n_animals"] == 24
    assert summary["regression_ridge"]["r_squared"] > 0.5
    folder = analysis._result_dir(None, "bilateral") / "regression"
    assert not [e for r in check(folder) for e in r.errors]
    tests = pd.read_csv(folder / "tests.csv")
    assert list(tests["model"]) == ["svr", "ridge", "pls"]
    assert (tests["n_animals"] == 24).all() and (tests["n"] == 48).all()


def test_a_target_that_differs_within_an_animal_is_refused_and_writes_nothing(tmp_path):
    rows = (_rows(_animals(), "ses-p30", 1, extra=lambda i: {"log_auc": float(i)})
            + _rows(_animals(), "ses-p60", 2, extra=lambda i: {"log_auc": float(i) + 0.5}))
    out = tmp_path / "out"
    analysis = RegressionAnalysis(roi_dir=_roi_dir(tmp_path, rows), output_dir=out,
                                  metric="FA", target="log_auc")
    summary = analysis.run(cohort=None, feature_set="bilateral", n_permutations=2)

    assert summary["status"] == "refused"
    assert "cannot be permuted between animals" in summary["reason"]
    assert not any(p.is_file() for p in out.rglob("*"))
    # one cohort at a time is one row per animal
    assert analysis.run(cohort="p30", feature_set="bilateral",
                        n_permutations=2)["status"] == "completed"


def test_pca_weights_come_back_in_roi_space():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(24, 12))
    y = np.arange(24) % 4
    X[:, 0] += y
    names = [f"f{i}" for i in range(12)]
    animals = _animals()

    reg = run_regression(X, y, DOSES, names, groups=animals, n_permutations=0, use_pca=True)
    clf = run_classification(X, y, DOSES, names, groups=animals, n_permutations=0,
                             use_pca=True)["svm"]

    for result in (*reg.values(), clf):
        assert result["roi_weights"].shape == (12,)
        assert 1 <= result["pca_n_components"] <= 12
    assert reg["ridge"]["top_features"][0][0] == "f0"


def test_pls_asks_for_no_more_components_than_a_fold_has():
    X = np.random.default_rng(0).normal(size=(10, 2))
    model = FoldPLS(n_components=5).fit(X, X[:, 0])
    assert model.model_.n_components == 2 and model.predict(X).shape == (10,)


def test_features_reach_the_models_unscaled(tmp_path, monkeypatch):
    """Scaling and imputation belong inside the folds, so the models get the raw values."""
    import neurofaune.network.classification.classifiers as classifiers

    seen = {}
    real = classifiers.run_classification

    def spy(X, *args, **kwargs):
        seen["X"] = np.asarray(X)
        return real(X, *args, **kwargs)

    monkeypatch.setattr(classifiers, "run_classification", spy)
    rows = _rows(_animals(), "ses-p30", 1)
    rows[0]["R3_L"] = np.nan
    roi = _roi_dir(tmp_path, rows)
    ClassificationAnalysis(roi_dir=roi, output_dir=tmp_path / "out", metric="FA").run(
        cohort="p30", feature_set="all", n_permutations=0, skip_manova=True)

    assert np.isnan(seen["X"]).sum() == 1
    assert 0.3 < np.nanmean(seen["X"]) < 0.7  # not z-scored


def test_an_unknown_metric_needs_its_modality(tmp_path, caplog):
    pytest.importorskip("lumiere")  # optional: writes or checks a results folder
    rows = _rows(_animals(), "ses-p30", 1, signal=0.2)
    roi = _roi_dir(tmp_path, rows, metric="Mystery")
    out = tmp_path / "out"

    first = ClassificationAnalysis(roi_dir=roi, output_dir=out, metric="Mystery")
    first.run(cohort="p30", feature_set="bilateral", n_permutations=0)
    folder = first._result_dir("p30", "bilateral") / "classification"
    assert (folder / "tests.csv").exists() and not (folder / "analysis.json").exists()
    assert "no modality" in caplog.text

    second = ClassificationAnalysis(roi_dir=roi, output_dir=tmp_path / "out2",
                                    metric="Mystery", modality="msme")
    second.run(cohort="p30", feature_set="bilateral", n_permutations=0)
    meta = json.loads((second._result_dir("p30", "bilateral") / "classification"
                       / "analysis.json").read_text())
    assert meta["id"].startswith("msme/decoding/network/classification/mystery/")


def test_without_the_results_package_the_table_is_still_written(tmp_path, monkeypatch):
    import neurofaune.results as nr

    monkeypatch.setattr(nr, "AVAILABLE", False)
    roi = _roi_dir(tmp_path, _rows(_animals(), "ses-p30", 1))
    analysis = RegressionAnalysis(roi_dir=roi, output_dir=tmp_path / "out", metric="FA")
    analysis.run(cohort="p30", feature_set="bilateral", n_permutations=0)
    folder = analysis._result_dir("p30", "bilateral") / "regression"
    assert (folder / "tests.csv").exists() and not (folder / "analysis.json").exists()
