"""
Cross-validated regression with permutation testing, on the decoding harness.

SVR, Ridge and PLS are each scored by
:func:`neurofaune.analysis.decoding.harness.evaluate`, under its rules: folds grouped by
animal (one animal out), the permutation null made by moving the target between animals,
and imputation, scaling and PCA fitted inside each fold. With ``use_pca`` the components
kept are those explaining 95% of the variance in each training fold, and model weights
are mapped back to ROI space from one fit on every row (display only).

Until 2026-12 this module cross-validated by row (LeaveOneOut), permuted rows, and scaled
and chose the PCA size on every row before cross-validation; scores from that code are not
comparable with these.
"""

import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sp_stats
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.svm import SVR

from neurofaune.network.classification.visualization import (
    plot_permutation_distribution,
    plot_predicted_vs_actual,
)

logger = logging.getLogger(__name__)

#: Share of the variance the in-fold PCA keeps when ``use_pca`` is set.
PCA_VARIANCE = 0.95


class FoldPLS(RegressorMixin, BaseEstimator):
    """PLS regression whose component count is capped by the data it is fitted on.

    The components asked for may exceed what a training fold has (after an in-fold PCA
    that keeps a share of the variance), which PLSRegression refuses. Predictions are 1-D.
    """

    def __init__(self, n_components: int = 2):
        self.n_components = n_components

    def fit(self, X, y):
        X = np.asarray(X)
        k = max(1, min(int(self.n_components), X.shape[1], X.shape[0] - 1))
        self.model_ = PLSRegression(n_components=k).fit(X, y)
        self.coef_ = np.ravel(self.model_.coef_)
        return self

    def predict(self, X):
        return np.ravel(self.model_.predict(X))


def _compute_regression_metrics(
    y: np.ndarray, y_pred: np.ndarray,
) -> tuple[float, float, float, np.ndarray]:
    """Compute R², MAE, Spearman rho from true and predicted values."""
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r_squared = float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0
    mae = float(np.mean(np.abs(y - y_pred)))
    rho, _ = sp_stats.spearmanr(y, y_pred)
    spearman_rho = float(rho) if not np.isnan(rho) else 0.0

    return r_squared, mae, spearman_rho, y_pred


def _extract_roi_weights(pipe, feature_names: Sequence[str]) -> dict:
    """Map a fitted pipeline's regression weights back to ROI space through its PCA.

    Weights are in the scaled-feature space. Returns roi_weights and the top 20 features.
    """
    coef = np.ravel(pipe.steps[-1][1].coef_)
    if "pca" in pipe.named_steps:
        coef = coef @ pipe.named_steps["pca"].components_
    roi_weights = np.ravel(coef)
    order = np.argsort(np.abs(roi_weights))[::-1]
    top_features = [(feature_names[i], float(roi_weights[i])) for i in order[:20]]
    return {"roi_weights": roi_weights, "top_features": top_features}


def run_regression(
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
    continuous_target: bool = False,
    dose_labels: np.ndarray | None = None,
    target_name: str | None = None,
    workers: int = 1,
) -> dict:
    """Animal-grouped cross-validated SVR, Ridge and PLS, each with a permutation test.

    Parameters
    ----------
    X : ndarray, shape (n_samples, n_features)
        Feature matrix as loaded: neither scaled nor imputed, since both are fitted inside
        each fold.
    y : ndarray, shape (n_samples,)
        Target values (ordinal ints or continuous floats). Must be the same on every row
        of an animal, since it is relabelled between animals.
    label_names : sequence of str
        Group names (e.g. ['C', 'L', 'M', 'H']), for the plots.
    feature_names : sequence of str
        Feature names.
    groups : sequence of str
        The animal of each row. Folds and relabellings keep an animal's rows together.
    n_permutations : int
        Relabellings between animals for each p-value (default 1000).
    seed : int
        Seeds the relabellings.
    output_dir : Path, optional
        Directory for output plots.
    use_pca : bool
        PCA inside each fold, keeping 95% of the variance; ROI weights from one fit on
        every row.
    continuous_target, dose_labels, target_name
        Plot options: a continuous x-axis, the group of each row for colour, the axis label.
    workers : int
        Parallel jobs for the permutation null.

    Returns
    -------
    dict with keys per regressor ('svr', 'ridge', 'pls'):
        r_squared, mae, spearman_rho : float
        permutation_p_value : float -- for R² exceeding the null
        null_distribution : ndarray -- R² under relabelling between animals
        y_pred : ndarray -- cross-validated predictions
        scores : dict -- the harness's scores (n_animals, n_splits, ...)
        roi_weights, top_features, pca_n_components (only when use_pca=True)
    """
    from neurofaune.analysis.decoding.harness import DecodeSettings, evaluate, make_pipeline

    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

    y_float = np.asarray(y, dtype=float)
    frame = pd.DataFrame(np.asarray(X, dtype=float), columns=list(feature_names))
    target = pd.Series(y_float, index=frame.index)
    animals = pd.Series(np.asarray(groups), index=frame.index)
    settings = DecodeSettings(
        cv_folds="loo",
        pca_components=PCA_VARIANCE if use_pca else None,
        permutations=int(n_permutations),
        workers=int(workers),
        seed=int(seed),
    )
    # PLS asks for one component fewer than the target has values (n_classes - 1 for an
    # ordinal dose); FoldPLS caps it at what each fold has.
    regressors = {
        "svr": SVR(kernel="linear", C=1.0),
        "ridge": Ridge(alpha=1.0),
        "pls": FoldPLS(n_components=max(1, len(np.unique(y_float)) - 1)),
    }

    results = {}
    for reg_name, reg in regressors.items():
        logger.info("Running %s, one animal out (%d animals, %d rows)...",
                    reg_name, animals.nunique(), len(frame))
        scores, predictions, null = evaluate(
            frame, target, animals, settings, "regression", estimator=reg, return_null=True,
        )
        y_pred = predictions["y_pred"].to_numpy(dtype=float)
        r2, mae, rho, _ = _compute_regression_metrics(y_float, y_pred)
        perm_p = float(scores["p_permutation"])
        logger.info("  %s: R²=%.3f, MAE=%.3f, ρ=%.3f, p=%.4f (%d relabellings)",
                    reg_name, r2, mae, rho, perm_p, len(null))

        results[reg_name] = {
            "r_squared": r2,
            "mae": mae,
            "spearman_rho": rho,
            "permutation_p_value": perm_p,
            "null_distribution": null,
            "y_pred": y_pred,
            "scores": scores,
        }

        if use_pca:
            pipe = make_pipeline(settings, len(frame), "regression", estimator=reg,
                                 n_features=frame.shape[1])
            pipe.fit(frame.values, y_float)
            weights = _extract_roi_weights(pipe, list(feature_names))
            results[reg_name]["roi_weights"] = weights["roi_weights"]
            results[reg_name]["top_features"] = weights["top_features"]
            results[reg_name]["pca_n_components"] = int(pipe.named_steps["pca"].n_components_)

        if output_dir is not None:
            plot_predicted_vs_actual(
                y_float, y_pred, label_names,
                r_squared=r2, spearman_rho=rho,
                title=f"{reg_name.upper()} — Predicted vs Actual",
                out_path=output_dir / f"{reg_name}_predicted_vs_actual.png",
                continuous_target=continuous_target,
                dose_labels=dose_labels,
                target_name=target_name,
            )
            if len(null):
                plot_permutation_distribution(
                    null, r2, perm_p,
                    title=f"{reg_name.upper()} Permutation Test (target moved between animals)",
                    xlabel="Cross-validated R²",
                    out_path=output_dir / f"{reg_name}_permutation.png",
                )

    return results


def _target_varies_within_animal(y: np.ndarray, animals: np.ndarray) -> str | None:
    """Why ``y`` cannot be relabelled between animals (it differs within one), else None."""
    spread = pd.Series(np.asarray(y, dtype=float)).groupby(np.asarray(animals)).nunique()
    varying = spread[spread > 1]
    if varying.empty:
        return None
    return (f"the target differs between rows of {len(varying)} of {len(spread)} animals "
            f"(e.g. {varying.index[0]}), so it cannot be permuted between animals; run one "
            "cohort at a time (cohort=)")


# ---------------------------------------------------------------------------
# Path resolution helper
# ---------------------------------------------------------------------------


def _resolve_regression_paths(
    config_path: Path | None = None,
    roi_dir: Path | None = None,
    output_dir: Path | None = None,
) -> tuple[Path, Path]:
    """Resolve ROI and regression output paths from config or args.

    Priority: explicit arguments override config values.

    Parameters
    ----------
    config_path : Path, optional
        Study config.yaml.  Derives roi_dir and output_dir from
        ``paths.network.roi`` and ``paths.network.regression``.
    roi_dir : Path, optional
        Explicit ROI directory override.
    output_dir : Path, optional
        Explicit regression output directory override.

    Returns
    -------
    (roi_dir, output_dir) : tuple of Path
    """
    cfg_roi = None
    cfg_output = None

    if config_path is not None:
        from neurofaune.config import get_config_value, load_config

        config = load_config(Path(config_path))
        cfg_roi = get_config_value(config, "paths.network.roi")
        cfg_output = get_config_value(config, "paths.network.regression")
        if cfg_roi is not None:
            cfg_roi = Path(cfg_roi)
        if cfg_output is not None:
            cfg_output = Path(cfg_output)

    resolved_roi = roi_dir if roi_dir is not None else cfg_roi
    resolved_output = output_dir if output_dir is not None else cfg_output

    if resolved_roi is None:
        raise ValueError(
            "ROI directory not specified. Provide config_path or roi_dir."
        )
    if resolved_output is None:
        raise ValueError(
            "Output directory not specified. Provide config_path or output_dir."
        )

    return Path(resolved_roi), Path(resolved_output)


# ---------------------------------------------------------------------------
# RegressionAnalysis
# ---------------------------------------------------------------------------


class RegressionAnalysis:
    """Multivariate dose-response regression analysis.

    Follows the same pattern as ``ClassificationAnalysis``: resolve paths
    from config, check for existing results before running, and provide a
    clean Python API that scripts can wrap.
    """

    def __init__(
        self,
        roi_dir: Path,
        output_dir: Path,
        metric: str,
        exclusion_csv: Path | None = None,
        atlas_labels: Path | None = None,
        target: str = "dose",
        force: bool = False,
        modality: str | None = None,
    ):
        self.roi_dir = Path(roi_dir)
        self.output_dir = Path(output_dir)
        self.metric = metric
        self.exclusion_csv = exclusion_csv
        self.atlas_labels = atlas_labels
        self.target = target
        self.force = force
        # For the results folder's id; found from the metric (FA -> dwi) when not given.
        self.modality = modality

    @classmethod
    def prepare(
        cls,
        config_path: Path | None = None,
        roi_dir: Path | None = None,
        output_dir: Path | None = None,
        metric: str = "FA",
        exclusion_csv: Path | None = None,
        atlas_labels: Path | None = None,
        target: str = "dose",
        force: bool = False,
        modality: str | None = None,
    ) -> "RegressionAnalysis":
        """Prepare a regression analysis.

        Parameters
        ----------
        config_path : Path, optional
            Study config.yaml.  Derives roi_dir and output_dir from
            ``paths.network.roi`` and ``paths.network.regression``.
        roi_dir, output_dir : Path, optional
            Explicit path overrides.
        metric : str
            Metric name (e.g. ``"FA"``).
        exclusion_csv : Path, optional
            CSV of sessions to exclude.
        atlas_labels : Path, optional
            SIGMA atlas labels CSV for territory mapping in weight plots.
        target : str
            Target variable: ``"dose"`` (ordinal C=0..H=3) or any column
            name from the wide CSV.
        force : bool
            If True, delete existing results before running.
        modality : str, optional
            The modality of the metric, for the results folder (default: Lumière's
            measure vocabulary, e.g. FA -> dwi).
        """
        resolved_roi, resolved_output = _resolve_regression_paths(
            config_path, roi_dir, output_dir
        )

        # Validate wide CSV exists
        wide_csv = resolved_roi / f"roi_{metric}_wide.csv"
        if not wide_csv.exists():
            raise FileNotFoundError(f"Wide CSV not found: {wide_csv}")

        return cls(
            roi_dir=resolved_roi,
            output_dir=resolved_output,
            metric=metric,
            exclusion_csv=exclusion_csv,
            atlas_labels=atlas_labels,
            target=target,
            force=force,
            modality=modality,
        )

    # ------------------------------------------------------------------
    # Path helpers
    # ------------------------------------------------------------------

    def _result_dir(
        self, cohort: str | None = None, feature_set: str = "all"
    ) -> Path:
        """Output dir for one combo: ``{output_dir}/{metric}/{cohort}/{feature_set}/``."""
        cohort_label = cohort or "pooled"
        if self.target != "dose":
            return self.output_dir / self.target / self.metric / cohort_label / feature_set
        return self.output_dir / self.metric / cohort_label / feature_set

    def _check_or_clear(
        self, cohort: str | None = None, feature_set: str = "all"
    ) -> None:
        """Check for existing results; error unless force is set.

        If ``self.force`` is True, removes the target directory for a clean
        slate.  If False and the directory has result files, raises
        ``FileExistsError``.
        """
        import shutil

        target = self._result_dir(cohort, feature_set)
        if not target.exists():
            return

        result_files = [f for f in target.rglob("*") if f.is_file()]
        if not result_files:
            return

        if not self.force:
            file_list = "\n  ".join(str(f) for f in result_files[:10])
            extra = (
                f"\n  ... and {len(result_files) - 10} more"
                if len(result_files) > 10
                else ""
            )
            raise FileExistsError(
                f"Results already exist at {target} "
                f"({len(result_files)} files):\n  {file_list}{extra}\n\n"
                f"Use force=True (or --force) to delete existing results "
                f"and rerun."
            )

        logger.warning("--force: removing existing results at %s", target)
        shutil.rmtree(target)

    # ------------------------------------------------------------------
    # Main pipeline
    # ------------------------------------------------------------------

    def run(
        self,
        cohort: str | None = None,
        feature_set: str = "all",
        n_permutations: int = 1000,
        seed: int = 42,
        workers: int = 1,
    ) -> dict:
        """Run regression pipeline for one metric/cohort/feature_set combo.

        The regressors run on the decoding harness, so a table in which animals have
        several rows (cohorts pooled) is scored with each animal's rows kept together. A
        target that differs between an animal's rows (session-matched AUC) cannot be
        relabelled between animals: such a run is refused (``status: refused``) and
        writes nothing.

        Parameters
        ----------
        cohort : str, optional
            PND cohort filter (e.g. ``"p30"``).  None = pooled.
        feature_set : str
            Feature set name (``"all"``, ``"bilateral"``, ``"territory"``).
        n_permutations : int
            Number of permutations for the regression test.
        seed : int
            Random seed.
        workers : int
            Parallel jobs for the permutation nulls.

        Returns
        -------
        dict
            Summary dictionary with status, metrics, and results.
        """
        import json

        from neurofaune.analysis.stats.readout_results import now
        from neurofaune.network.classification.data_prep import prepare_regression_data
        from neurofaune.network.model_results import regression_rows, write_model_results

        cohort_label = cohort or "pooled"
        combo_dir = self._result_dir(cohort, feature_set)
        wide_csv = self.roi_dir / f"roi_{self.metric}_wide.csv"

        logger.info(
            "\n%s\n  Metric: %s | Cohort: %s | Features: %s | Target: %s\n%s",
            "=" * 60, self.metric, cohort_label, feature_set, self.target,
            "=" * 60,
        )

        # Phase 1: Data preparation
        logger.info("[Phase 1] Preparing data...")
        started = now()
        try:
            data = prepare_regression_data(
                wide_csv=wide_csv,
                feature_set=feature_set,
                cohort_filter=cohort if cohort else None,
                exclusion_csv=self.exclusion_csv,
                target=self.target,
            )
        except ValueError as exc:
            logger.warning(
                "Skipping %s/%s/%s: %s",
                self.metric, cohort_label, feature_set, exc,
            )
            return {"status": "skipped", "reason": str(exc)}

        animals = data["sample_info"]["subject"].to_numpy()
        refusal = _target_varies_within_animal(data["y"], animals)
        if refusal is not None:
            logger.error("Refusing %s/%s/%s: %s", self.metric, cohort_label, feature_set,
                         refusal)
            return {"status": "refused", "reason": refusal}

        # After the load, so --force does not delete results of a run it refuses.
        self._check_or_clear(cohort, feature_set)

        X, y = data["X"], data["y"]
        label_names = data["label_names"]
        feature_names = data["feature_names"]
        dose_labels = data["dose_labels"]
        target_name = data["target_name"]
        n_samples, n_features = X.shape
        continuous = self.target != "dose"

        if n_samples < 10:
            logger.warning("Too few samples (n=%d) — skipping", n_samples)
            return {"status": "skipped", "reason": f"n={n_samples} too small"}

        if len(np.unique(y)) < 2:
            logger.warning("Fewer than 2 unique target values — skipping")
            return {"status": "skipped", "reason": "fewer than 2 unique values"}

        summary: dict = {
            "status": "completed",
            "metric": self.metric,
            "cohort": cohort_label,
            "feature_set": feature_set,
            "target": self.target,
            "target_name": target_name,
            "n_samples": n_samples,
            "n_animals": int(len(set(animals))),
            "n_features": n_features,
            "label_names": label_names,
            "group_sizes": {
                name: int((dose_labels == i).sum())
                for i, name in enumerate(label_names)
            },
            "dropped_sessions": data["dropped_sessions"],
        }

        # Phase 2: Regression
        use_pca = feature_set == "all"
        logger.info(
            "[Phase 2] Regression (one animal out, %s + permutation)...", target_name
        )
        reg_dir = combo_dir / "regression"
        reg_results = run_regression(
            data["X_raw"], y, label_names, feature_names,
            groups=animals,
            n_permutations=n_permutations,
            seed=seed,
            output_dir=reg_dir,
            use_pca=use_pca,
            continuous_target=continuous,
            dose_labels=dose_labels,
            target_name=target_name if continuous else None,
            workers=workers,
        )

        # Serialise regression results
        reg_json: dict = {}
        for reg_name, result in reg_results.items():
            reg_json[reg_name] = {
                "r_squared": result["r_squared"],
                "mae": result["mae"],
                "spearman_rho": result["spearman_rho"],
                "permutation_p_value": result["permutation_p_value"],
            }
            if "pca_n_components" in result:
                reg_json[reg_name]["pca_n_components"] = result[
                    "pca_n_components"
                ]
                reg_json[reg_name]["top_features"] = result["top_features"]
            summary[f"regression_{reg_name}"] = {
                "r_squared": result["r_squared"],
                "mae": result["mae"],
                "spearman_rho": result["spearman_rho"],
                "permutation_p_value": result["permutation_p_value"],
            }
            if "pca_n_components" in result:
                summary[f"regression_{reg_name}"]["pca_n_components"] = result[
                    "pca_n_components"
                ]

            # Territory-grouped weight plot
            if "roi_weights" in result and self.atlas_labels is not None:
                try:
                    from neurofaune.network.classification.visualization import (
                        plot_territory_weights,
                    )
                    from neurofaune.network.covnet.pipeline import (
                        build_territory_mapping,
                    )

                    roi_to_territory = build_territory_mapping(
                        list(feature_names), self.atlas_labels,
                    )
                    plot_territory_weights(
                        result["roi_weights"],
                        feature_names,
                        roi_to_territory,
                        title=(
                            f"{reg_name.upper()} — {self.metric} "
                            f"{cohort_label} weights"
                        ),
                        out_path=reg_dir / f"{reg_name}_territory_weights.png",
                    )
                except Exception as exc:
                    logger.warning(
                        "Failed to plot territory weights for %s: %s",
                        reg_name, exc,
                    )

        with open(reg_dir / "regression.json", "w") as f:
            json.dump(reg_json, f, indent=2)

        group_animals = (data["sample_info"].assign(group=[label_names[i] for i in dose_labels])
                         .drop_duplicates("subject")["group"].value_counts().to_dict())
        write_model_results(
            reg_dir,
            regression_rows(reg_results, self.metric, f"{target_name} from {self.metric}",
                            target_name, use_pca),
            kind="regression",
            name=[self.metric, cohort_label, feature_set]
            + ([self.target] if self.target != "dose" else []),
            metric=self.metric,
            title=(f"{self.metric} ROI regression on {target_name}: {cohort_label}, "
                   f"{feature_set} features"),
            n_groups=group_animals,
            modality=self.modality,
            started=started,
        )

        # Save per-combo summary
        combo_dir.mkdir(parents=True, exist_ok=True)
        with open(combo_dir / "summary.json", "w") as f:
            json.dump(summary, f, indent=2, default=str)

        return summary

    # ------------------------------------------------------------------
    # Design description
    # ------------------------------------------------------------------

    def write_design_description(
        self,
        feature_sets: list[str],
        n_permutations: int,
        seed: int,
    ) -> None:
        """Write human-readable analysis description to output_dir.

        Parameters
        ----------
        feature_sets : list[str]
            Feature sets being analysed (e.g. ``["all", "bilateral"]``).
        n_permutations : int
            Number of permutations for the regression test.
        seed : int
            Random seed.
        """
        from datetime import datetime

        if self.target == "dose":
            target_desc = "Dose as ordinal: C=0, L=1, M=2, H=3"
        else:
            target_desc = f"{self.target} (continuous column from wide CSV)"

        lines = [
            "ANALYSIS DESCRIPTION",
            "====================",
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"Analysis: {self.target.upper() if self.target != 'dose' else 'Dose'}-Response Regression",
            "",
            "DATA SOURCE",
            "-----------",
            f"ROI directory: {self.roi_dir}",
            f"Exclusion list: {self.exclusion_csv or 'None'}",
            f"Metric: {self.metric}",
            f"Feature sets: {', '.join(feature_sets)}",
            "",
            "EXPERIMENTAL DESIGN",
            "-------------------",
            f"Target: {target_desc}",
            "Cohorts analysed: p30, p60, p90, and pooled",
            "",
            "FEATURE SETS",
            "------------",
        ]

        if "bilateral" in feature_sets:
            lines.append(
                "- bilateral: Bilateral-averaged region ROIs (~50 features)"
            )
            lines.append("  L/R ROI pairs averaged, territories excluded")

        if "territory" in feature_sets:
            lines.append("- territory: Territory aggregate ROIs (~15 features)")
            lines.append("  Coarser anatomical groupings")

        if "all" in feature_sets:
            lines.append("- all: All individual L/R ROIs (~234 features)")
            lines.append(
                "  PCA keeping 95% of the variance, fitted inside each fold"
            )
            lines.append(
                "  Model weights mapped back to ROI space for interpretation"
            )

        lines.extend([
            "",
            "STATISTICAL METHODS",
            "-------------------",
            "1. Linear SVR (C=1.0)",
            "   - Support Vector Regression with linear kernel",
            "   - One animal out (decoding harness)",
            "",
            "2. Ridge Regression (alpha=1.0)",
            "   - L2-regularised linear regression",
            "   - One animal out (decoding harness)",
            "",
            "3. PLS Regression",
            "   - Partial Least Squares (n_components = distinct target values - 1, capped",
            "     at the features and rows of each training fold)",
            "   - One animal out (decoding harness)",
            "",
            "PERMUTATION TESTING",
            "-------------------",
            f"- {n_permutations} relabellings between animals per regressor",
            "- Null distribution of cross-validated R²",
            "- Empirical p-value: (n_null >= observed + 1) / (n_perm + 1)",
            "",
            "METRICS REPORTED",
            "----------------",
            "- R² (coefficient of determination)",
            "- MAE (mean absolute error)",
            "- Spearman rho (rank correlation)",
            "- Permutation p-value for R²",
            "",
            "PREPROCESSING",
            "-------------",
            "- Z-score standardisation and median imputation, fitted inside each fold",
            "- ROIs with >20% zeros or all-NaN excluded",
            "",
            "PARAMETERS",
            "----------",
            f"Permutations: {n_permutations}",
            f"Random seed: {seed}",
        ])

        output_path = self.output_dir / "design_description.txt"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        output_path.write_text("\n".join(lines))
        logger.info("Saved analysis description: %s", output_path)
