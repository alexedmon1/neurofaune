"""
Data preparation for multivariate classification and regression analysis.

Loads ROI-level wide CSVs (reusing covnet data loading), applies cohort
filtering, selects bilateral or territory feature sets, and standardises
features for downstream classifiers/regressors.
"""

import logging
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from neurofaune.network.matrices import (
    bilateral_average,
    load_and_prepare_data,
)

logger = logging.getLogger(__name__)

# Session -> AUC column mapping
_SESSION_TO_AUC = {
    "ses-p30": "AUC_p30",
    "ses-p60": "AUC_p60",
    "ses-p90": "AUC_p90",
}


class RepeatedAnimalError(ValueError):
    """The rows of a pooled analysis are not independent animals."""


def check_independent_animals(sample_info: pd.DataFrame, analysis: str) -> None:
    """Refuse a table in which any animal has more than one row.

    PERMANOVA, MANOVA and MCCA permute rows as though each were its own animal,
    which overstates the result when an animal has several rows. (The SVM and the
    regressors no longer need this: they run on the decoding harness, which keeps
    an animal's rows together in folds and relabellings.) Called on the rows that
    will actually be analysed, after every filter, so one session per animal
    passes however it was arrived at.

    Raises
    ------
    RepeatedAnimalError
        Naming how many animals repeat, and an example.
    """
    counts = sample_info["subject"].value_counts()
    repeated = counts[counts > 1]
    if repeated.empty:
        return
    example = repeated.index[0]
    sessions = sample_info.loc[sample_info["subject"] == example, "session"].tolist()
    raise RepeatedAnimalError(
        f"{analysis}: {len(repeated)} of {len(counts)} animals have more than one "
        f"row among these {len(sample_info)} (e.g. {example}: {', '.join(sessions)}). "
        f"Rows of one animal are not independent, so this analysis would overstate "
        f"its result. Run one cohort at a time (cohort_filter / cohort=)."
    )


def _load_filter_select(
    wide_csv: Union[str, Path],
    feature_set: str = "bilateral",
    cohort_filter: Optional[str] = None,
    exclusion_csv: Optional[Union[str, Path]] = None,
    standardize: bool = True,
    # Appended, not inserted: both call sites pass positionally, so adding a
    # parameter mid-signature silently rebinds standardize= to it.
    meta_cols: Optional[list] = None,
) -> dict:
    """Shared data loading, filtering, feature selection, and scaling.

    Returns dict with: df, X, X_raw, feature_names, scaler, dropped_sessions. ``X_raw``
    is the features as loaded, before imputation and scaling, for models that fit both
    inside their folds (the decoding harness).
    """
    # This module is dose/sex-shaped by design (it filters cohorts and targets
    # dose), so it declares those as metadata. Generalising THIS layer -- the
    # loaders -- is separate follow-up work; the declaration is what stops the
    # columns being correlated as if they were ROIs.
    dropped_sessions: list = []
    df, roi_cols = load_and_prepare_data(
        wide_csv, exclusion_csv, meta_cols=list(meta_cols or ("dose", "sex")),
        dropped_sessions=dropped_sessions)

    # Filter to known cohorts (drop ses-unknown)
    df = df[df["cohort"].isin(["p30", "p60", "p90"])].copy()

    # Cohort filter
    if cohort_filter is not None:
        df = df[df["cohort"] == cohort_filter].copy()
        dropped_sessions = [d for d in dropped_sessions if d["cohort"] == cohort_filter]
        if len(df) == 0:
            raise ValueError(f"No subjects remaining after cohort filter '{cohort_filter}'")
        logger.info("Cohort filter '%s': n=%d", cohort_filter, len(df))

    # Select feature set. ``bilateral`` (and the ``region`` alias) average
    # paired _L/_R columns; ``all`` keeps every individual L/R ROI.
    if feature_set in ("bilateral", "region"):
        df, roi_cols = bilateral_average(df, roi_cols)
        feature_names = [c for c in roi_cols if not c.startswith("territory_")]
        if not feature_names:
            raise ValueError("No region ROI columns found after bilateral averaging")
    elif feature_set == "territory":
        feature_names = [c for c in roi_cols if c.startswith("territory_")]
        if not feature_names:
            raise ValueError("No territory columns found in data")
    elif feature_set == "all":
        feature_names = [c for c in roi_cols if not c.startswith("territory_")]
        if not feature_names:
            raise ValueError("No individual ROI columns found in data")
    else:
        raise ValueError(
            f"Unknown feature_set: {feature_set!r}. Use 'bilateral', 'territory', or 'all'."
        )

    logger.info("Feature set '%s': %d features", feature_set, len(feature_names))

    # Build feature matrix
    X = df[feature_names].values.astype(np.float64)
    X_raw = X.copy()

    # Median imputation for any remaining NaN values
    n_nan = np.isnan(X).sum()
    if n_nan > 0:
        logger.info("Imputing %d NaN values with column medians", n_nan)
        col_medians = np.nanmedian(X, axis=0)
        nan_mask = np.isnan(X)
        for j in range(X.shape[1]):
            X[nan_mask[:, j], j] = col_medians[j]

    # Standardize
    scaler = None
    if standardize:
        scaler = StandardScaler()
        X = scaler.fit_transform(X)

    return {
        "df": df,
        "X": X,
        "X_raw": X_raw,
        "feature_names": feature_names,
        "scaler": scaler,
        "dropped_sessions": dropped_sessions,
    }


def prepare_classification_data(
    wide_csv: Union[str, Path],
    feature_set: str = "bilateral",
    cohort_filter: Optional[str] = None,
    exclusion_csv: Optional[Union[str, Path]] = None,
    standardize: bool = True,
) -> dict:
    """Load, filter, and scale ROI data for classification.

    Raises :class:`RepeatedAnimalError` if an animal has more than one row. See
    :func:`load_classification_rows` for parameters and return value.
    """
    data = load_classification_rows(
        wide_csv, feature_set, cohort_filter, exclusion_csv, standardize,
    )
    check_independent_animals(data["sample_info"], "Classification")
    return data


def load_classification_rows(
    wide_csv: Union[str, Path],
    feature_set: str = "bilateral",
    cohort_filter: Optional[str] = None,
    exclusion_csv: Optional[Union[str, Path]] = None,
    standardize: bool = True,
) -> dict:
    """Load, filter, and scale ROI data, without the independence check.

    For a caller that combines tables and checks the rows it ends up with, as
    MCCA does after intersecting its views.

    Parameters
    ----------
    wide_csv : Path
        Path to wide-format ROI CSV (from extract_roi_means.py).
    feature_set : str
        Which features to use:
        - ``'bilateral'``: bilateral-averaged region ROIs (~50 features)
        - ``'territory'``: territory aggregate ROIs (~15 features)
        - ``'all'``: all individual L/R ROIs (~234 features)
    cohort_filter : str, optional
        Restrict to a single cohort (e.g. ``'p30'``). If None, pool all
        known cohorts (p30, p60, p90).
    exclusion_csv : Path, optional
        Path to exclusion CSV (subject, session columns).
    standardize : bool
        Whether to z-score features (recommended for SVM/LDA).

    Returns
    -------
    dict with keys:
        X : ndarray, shape (n_samples, n_features) — imputed, and scaled if asked
        X_raw : ndarray — the same rows as loaded, for the decoding harness
        y : ndarray, shape (n_samples,) — integer dose labels
        label_names : list[str] — ordered dose group names
        feature_names : list[str]
        sample_info : DataFrame — subject, session, dose, cohort per row
        scaler : StandardScaler or None
        dropped_sessions : list[dict] — sessions the loader removed for zero ROIs
    """
    loaded = _load_filter_select(
        wide_csv, feature_set, cohort_filter, exclusion_csv, standardize,
    )
    df = loaded["df"]
    X = loaded["X"]
    X_raw = loaded["X_raw"]
    feature_names = loaded["feature_names"]

    # Encode dose as integer labels
    dose_order = ["C", "L", "M", "H"]
    dose_col = df["dose"].values
    # Map to integers (C=0, L=1, M=2, H=3)
    label_map = {d: i for i, d in enumerate(dose_order)}
    valid_mask = np.array([d in label_map for d in dose_col])
    if not valid_mask.all():
        n_dropped = (~valid_mask).sum()
        logger.warning("Dropping %d samples with unrecognised dose labels", n_dropped)
        X = X[valid_mask]
        X_raw = X_raw[valid_mask]
        df = df[valid_mask].copy()
        dose_col = dose_col[valid_mask]

    y = np.array([label_map[d] for d in dose_col], dtype=int)
    label_names = [d for d in dose_order if d in set(dose_col)]
    # Re-map so labels are contiguous 0..n-1
    if len(label_names) < len(dose_order):
        new_map = {d: i for i, d in enumerate(label_names)}
        y = np.array([new_map[d] for d in dose_col], dtype=int)

    info_cols = ["subject", "session", "dose", "cohort"]
    if "sex" in df.columns:
        info_cols.append("sex")
    sample_info = df[info_cols].reset_index(drop=True)

    logger.info(
        "Classification data: n=%d, features=%d, groups=%s",
        X.shape[0], X.shape[1],
        {name: int((y == i).sum()) for i, name in enumerate(label_names)},
    )

    return {
        "X": X,
        "X_raw": X_raw,
        "y": y,
        "label_names": label_names,
        "feature_names": feature_names,
        "sample_info": sample_info,
        "scaler": loaded["scaler"],
        "dropped_sessions": loaded["dropped_sessions"],
    }


def prepare_regression_data(
    wide_csv: Union[str, Path],
    feature_set: str = "bilateral",
    cohort_filter: Optional[str] = None,
    exclusion_csv: Optional[Union[str, Path]] = None,
    standardize: bool = True,
    target: str = "dose",
) -> dict:
    """Load, filter, and scale ROI data for regression.

    Parameters
    ----------
    wide_csv : Path
        Path to wide-format ROI CSV (from extract_roi_means.py).
    feature_set : str
        Which features to use:
        - ``'bilateral'``: bilateral-averaged region ROIs (~50 features)
        - ``'territory'``: territory aggregate ROIs (~15 features)
        - ``'all'``: all individual L/R ROIs (~234 features)
    cohort_filter : str, optional
        Restrict to a single cohort (e.g. ``'p30'``). If None, pool all
        known cohorts (p30, p60, p90).
    exclusion_csv : Path, optional
        Path to exclusion CSV (subject, session columns).
    standardize : bool
        Whether to z-score features (recommended for SVR/Ridge).
    target : str
        Target variable:
        - ``'dose'``: ordinal encoding (C=0, L=1, M=2, H=3)
        - ``'auc'``: session-matched AUC from ROI CSV columns

    An animal may have several rows: the regressors run on the decoding harness, which
    keeps them together. A target that differs between an animal's rows (session-matched
    AUC) cannot be relabelled between animals, and the harness then refuses it.

    Returns
    -------
    dict with keys:
        X : ndarray, shape (n_samples, n_features) — imputed, and scaled if asked
        X_raw : ndarray — the same rows as loaded, for the decoding harness
        y : ndarray, shape (n_samples,) — float target values
        feature_names : list[str]
        dose_labels : ndarray, shape (n_samples,) — int group per sample for coloring
        label_names : list[str] — dose group names (C, L, M, H)
        target_name : str — e.g. "AUC" or "Dose (ordinal)"
        sample_info : DataFrame — subject, session, dose, cohort per row
        scaler : StandardScaler or None
        dropped_sessions : list[dict] — sessions the loader removed for zero ROIs
    """
    loaded = _load_filter_select(
        wide_csv, feature_set, cohort_filter, exclusion_csv, standardize,
    )
    df = loaded["df"]
    X = loaded["X"]
    X_raw = loaded["X_raw"]
    feature_names = loaded["feature_names"]

    # Filter to valid dose labels
    dose_order = ["C", "L", "M", "H"]
    label_map = {d: i for i, d in enumerate(dose_order)}
    dose_col = df["dose"].values
    valid_mask = np.array([d in label_map for d in dose_col])
    if not valid_mask.all():
        n_dropped = (~valid_mask).sum()
        logger.warning("Dropping %d samples with unrecognised dose labels", n_dropped)
        X = X[valid_mask]
        X_raw = X_raw[valid_mask]
        df = df[valid_mask].copy()
        dose_col = dose_col[valid_mask]

    # Integer dose labels (always needed for plot coloring)
    label_names = [d for d in dose_order if d in set(dose_col)]
    contiguous_map = {d: i for i, d in enumerate(label_names)}
    dose_labels = np.array([contiguous_map[d] for d in dose_col], dtype=int)

    if target == "dose":
        y = dose_labels.astype(float)
        target_name = "Dose (ordinal)"

    elif target == "auc":
        # Extract session-matched AUC
        auc_values = []
        for _, row in df.iterrows():
            session = row["session"]
            auc_col = _SESSION_TO_AUC.get(session)
            if auc_col is not None and auc_col in df.columns:
                auc_values.append(row.get(auc_col, np.nan))
            else:
                auc_values.append(np.nan)
        auc_arr = np.array(auc_values, dtype=float)

        # Drop rows with NaN AUC
        valid_auc = ~np.isnan(auc_arr)
        if not valid_auc.all():
            n_dropped = (~valid_auc).sum()
            logger.warning("Dropping %d samples with NaN AUC", n_dropped)
            X = X[valid_auc]
            X_raw = X_raw[valid_auc]
            df = df[valid_auc].copy()
            dose_labels = dose_labels[valid_auc]
            auc_arr = auc_arr[valid_auc]

        y = auc_arr
        target_name = "AUC"

    elif target == "log_auc":
        # Use log-transformed AUC (log1p) from the wide CSV column
        if "log_auc" not in df.columns:
            raise ValueError("Wide CSV has no 'log_auc' column. Run prepare_pbtk_auc.py --merge-into-roi-dir first.")
        log_auc_arr = df["log_auc"].values.astype(float)

        valid = ~np.isnan(log_auc_arr)
        if not valid.all():
            n_dropped = (~valid).sum()
            logger.warning("Dropping %d samples with NaN log_auc", n_dropped)
            X = X[valid]
            X_raw = X_raw[valid]
            df = df[valid].copy()
            dose_labels = dose_labels[valid]
            log_auc_arr = log_auc_arr[valid]

        y = log_auc_arr
        target_name = "log(1+AUC)"
    else:
        raise ValueError(f"Unknown target: {target!r}. Use 'dose', 'auc', or 'log_auc'.")

    info_cols = ["subject", "session", "dose", "cohort"]
    if "sex" in df.columns:
        info_cols.append("sex")
    sample_info = df[info_cols].reset_index(drop=True)

    logger.info(
        "Regression data: n=%d, features=%d, target=%s, y range=[%.2f, %.2f]",
        X.shape[0], X.shape[1], target_name, y.min(), y.max(),
    )

    return {
        "X": X,
        "X_raw": X_raw,
        "y": y,
        "feature_names": feature_names,
        "dose_labels": dose_labels,
        "label_names": label_names,
        "target_name": target_name,
        "sample_info": sample_info,
        "scaler": loaded["scaler"],
        "dropped_sessions": loaded["dropped_sessions"],
    }
