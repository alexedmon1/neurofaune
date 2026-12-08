"""
Cross-validated classification with permutation testing, on the decoding harness.

A linear SVM is scored by :func:`neurofaune.analysis.decoding.harness.evaluate`, under
its rules: folds grouped by animal (one animal out), the permutation null made by moving
labels between animals, and imputation, scaling and PCA fitted inside each fold. With
``use_pca`` the components kept are those explaining 95% of the variance in each training
fold, and model weights are mapped back to ROI space for interpretation from one fit on
every row (display only).

Until 2026-12 this module cross-validated by row (LeaveOneOut), permuted rows, and scaled
and chose the PCA size on every row before cross-validation; scores from that code are not
comparable with these.
"""

import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from neurofaune.network.classification.visualization import (
    plot_confusion_matrix,
    plot_permutation_distribution,
)

logger = logging.getLogger(__name__)

#: Share of the variance the in-fold PCA keeps when ``use_pca`` is set.
PCA_VARIANCE = 0.95


def _extract_roi_weights(pipe, feature_names: Sequence[str]) -> dict:
    """Map a fitted pipeline's SVM weights back to ROI space through its PCA.

    Weights are in the scaled-feature space. One-vs-one SVMs have a row per class pair;
    the ROI weight is the mean absolute weight over them. Returns roi_weights and the top
    20 features.
    """
    svm = pipe.steps[-1][1]
    coef = np.atleast_2d(svm.coef_)
    if "pca" in pipe.named_steps:
        coef = coef @ pipe.named_steps["pca"].components_
    roi_weights = coef[0] if coef.shape[0] == 1 else np.mean(np.abs(coef), axis=0)
    order = np.argsort(np.abs(roi_weights))[::-1]
    top_features = [(feature_names[i], float(roi_weights[i])) for i in order[:20]]
    return {"roi_weights": roi_weights, "top_features": top_features}


def run_classification(
    X: np.ndarray,
    y: np.ndarray,
    label_names: Sequence[str],
    feature_names: Sequence[str],
    *,
    groups: Sequence[str],
    n_permutations: int = 1000,
    seed: int = 42,
    output_dir: Path | None = None,
    use_pca: bool = False,
    workers: int = 1,
) -> dict:
    """Animal-grouped cross-validated linear SVM over every group, with a permutation test.

    Parameters
    ----------
    X : ndarray, shape (n_samples, n_features)
        Feature matrix as loaded: neither scaled nor imputed, since both are fitted inside
        each fold.
    y : ndarray, shape (n_samples,)
        Integer group labels, indices into ``label_names``.
    label_names : sequence of str
        Group names, in order.
    feature_names : sequence of str
        Feature names.
    groups : sequence of str
        The animal of each row. Folds and relabellings keep an animal's rows together.
    n_permutations : int
        Relabellings between animals for the p-value (default 1000).
    seed : int
        Seeds the relabellings.
    output_dir : Path, optional
        Directory for output plots.
    use_pca : bool
        PCA inside each fold, keeping 95% of the variance; ROI weights from one fit on
        every row.
    workers : int
        Parallel jobs for the permutation null.

    Returns
    -------
    dict with key 'svm':
        accuracy, balanced_accuracy, chance, roc_auc : float
        confusion_matrix : ndarray
        permutation_p_value : float -- of the balanced accuracy
        null_distribution : ndarray -- balanced accuracies under relabelling
        per_class_accuracy : dict
        scores : dict -- the harness's scores (n_animals, n_splits, ...)
        roi_weights, top_features, pca_n_components (only when use_pca=True)
    """
    from neurofaune.analysis.decoding.harness import DecodeSettings, evaluate, make_pipeline

    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

    label_names = list(label_names)
    y = np.asarray(y, dtype=int)
    frame = pd.DataFrame(np.asarray(X, dtype=float), columns=list(feature_names))
    labels = pd.Series([label_names[i] for i in y], index=frame.index)
    animals = pd.Series(np.asarray(groups), index=frame.index)
    settings = DecodeSettings(
        cv_folds="loo",
        pca_components=PCA_VARIANCE if use_pca else None,
        permutations=int(n_permutations),
        workers=int(workers),
        seed=int(seed),
    )
    clf_name = "svm"
    logger.info("Running %s, one animal out (%d animals, %d rows)...",
                clf_name, animals.nunique(), len(frame))
    scores, predictions, null = evaluate(
        frame, labels, animals, settings, "classification",
        classes=label_names, multiclass=True, return_null=True,
    )
    predicted = predictions["y_pred" if "y_pred" in predictions else "y_pred_binary"]
    if "y_pred_binary" in predictions and "y_pred" not in predictions:
        two = [c for c in label_names if c in set(labels)]
        predicted = predicted.map(lambda k: two[int(k)])
    y_pred = np.array([label_names.index(c) for c in predicted])

    acc = float(np.mean(y_pred == y))
    bal_acc = float(scores["balanced_accuracy"])
    cm = confusion_matrix(y, y_pred, labels=list(range(len(label_names))))
    per_class = {name: float(np.mean(y_pred[y == i] == i))
                 for i, name in enumerate(label_names) if (y == i).any()}
    perm_p = float(scores["p_permutation"])
    logger.info("  %s: balanced=%.3f (chance %.3f), accuracy=%.3f, p=%.4f (%d relabellings)",
                clf_name, bal_acc, 1 / len(per_class), acc, perm_p, len(null))

    result = {
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "chance": 1 / len(per_class),
        "roc_auc": float(scores["roc_auc"]),
        "confusion_matrix": cm,
        "permutation_p_value": perm_p,
        "null_distribution": null,
        "per_class_accuracy": per_class,
        "scores": scores,
    }

    if use_pca:
        pipe = make_pipeline(settings, len(frame), n_features=frame.shape[1])
        pipe.fit(frame.values, y)
        weights = _extract_roi_weights(pipe, list(feature_names))
        result["roi_weights"] = weights["roi_weights"]
        result["top_features"] = weights["top_features"]
        result["pca_n_components"] = int(pipe.named_steps["pca"].n_components_)

    if output_dir is not None:
        plot_confusion_matrix(
            cm, label_names,
            title=f"{clf_name.upper()} Confusion Matrix (balanced acc={bal_acc:.2f})",
            out_path=output_dir / f"{clf_name}_confusion.png",
        )
        if len(null):
            plot_permutation_distribution(
                null, bal_acc, perm_p,
                title=f"{clf_name.upper()} Permutation Test (labels moved between animals)",
                xlabel="Cross-validated balanced accuracy",
                out_path=output_dir / f"{clf_name}_permutation.png",
            )

    return {clf_name: result}
