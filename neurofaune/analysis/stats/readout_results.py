"""A randomise read-out written as a results-specification folder.

`read_randomise` (readout.py) returns a tests table and a clusters table. This
module writes them -- ``tests.csv`` and ``clusters.csv``, where the TBSS and
VBM / voxelwise-fMRI pipelines always wrote them -- with their column
dictionaries, ``analysis.json`` and ``provenance.json`` (docs/RESULTS_SPEC.md), so
any reader can use the results without neurofaune.

The column dictionary below covers every column `read_randomise` can produce;
a test fails if it ever writes one that is not described here.

**Minimum detectable effect** (DUET #151, `power`). A test row carries ``whole_se``
and ``whole_mde`` -- the difference the whole-mask GLM detects with power 0.80 at
two-sided alpha 0.05, nominal and uncorrected by the user's decision -- with power and
alpha written on the column (``Power`` / ``Alpha``), ``whole_mde_percent`` against the
group weighted -1, and ``whole_mde_note`` when no MDE could be computed. Cluster rows
carry ``mde_note`` "not computed: cluster selected by the test". The voxelwise maps get
no number -- randomise corrects them by permutation -- and the folder says so in a
caveat (``power.MAP_NOTE``).
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import pandas as pd

from neurofaune.analysis.stats import power

logger = logging.getLogger("neurofaune.stats")

_DIRECTION = {"Description": "what a positive statistic means, in the design's terms "
                             "(randomise tests each contrast one-sided, t > 0)",
              "Standard": "tested_direction"}

#: Columns common to both tables (from the design and the contrast).
_BASE: dict[str, dict[str, Any]] = {
    "contrast": {"Description": "contrast number in design.con (1-based)"},
    "contrast_name": {"Description": "contrast name, from the design record or design.con",
                      "Standard": "contrast"},
    "contrast_vector": {"Description": "the contrast weights, one per design column"},
    "design": {"Description": "how the contrast reads in the design",
               "Levels": {"two-group": "+1/-1 on two indicator columns",
                          "one-sample": "a weight on a constant column",
                          "single-column": "the sign of one column's coefficient",
                          "general": "any other weighting, written out"}},
    "tested_direction": _DIRECTION,
    "contrast_tests": {"Description": "what the contrast tests, in words, from the design record "
                                      "(empty when the design has no record)",
                       "Standard": "contrast_label"},
    "n": {"Description": "rows (subjects) in the design", "Standard": "n"},
    "df": {"Description": "error degrees of freedom, n - rank(X)", "Standard": "df"},
}

TESTS_COLUMNS: dict[str, dict[str, Any]] = {
    **_BASE,
    "mask_voxels": {"Description": "voxels in the analysis mask", "Units": "voxels"},
    "n_vox_fwe": {"Description": "voxels with FWE-corrected p below alpha", "Units": "voxels",
                  "Standard": "n_significant", "PKind": "fwe"},
    "frac_mask_fwe": {"Description": "n_vox_fwe as a fraction of the mask",
                      "Standard": "frac_significant", "PKind": "fwe"},
    "min_p_fwe": {"Description": "smallest FWE-corrected voxel p in the map",
                  "Standard": "p_value", "PKind": "fwe", "PScope": "minimum over the mask"},
    "n_vox_uncorr": {"Description": "voxels with uncorrected p below alpha (empty when randomise "
                                    "wrote no uncorrected maps)", "Units": "voxels",
                     "PKind": "uncorrected"},
    "frac_mask_uncorr": {"Description": "n_vox_uncorr as a fraction of the mask", "PKind": "uncorrected"},
    "min_p_uncorr": {"Description": "smallest uncorrected voxel p in the map", "PKind": "uncorrected"},
    "peak_t": {"Description": "largest t in the map", "Standard": "stat", "StatName": "t",
               "StatScope": "peak"},
    "cluster_definition": {"Description": "how clusters were formed for this test"},
    "n_clusters": {"Description": "clusters under cluster_definition"},
    "largest_cluster_vox": {"Description": "voxels in the largest cluster", "Units": "voxels"},
    "significant_fwe": {"Description": "any voxel with FWE-corrected p below alpha",
                        "Standard": "significant"},
    "whole_effect_n": {"Description": "subjects with a finite whole-mask mean"},
    "whole_effect_df": {"Description": "degrees of freedom of the whole-mask effect"},
    "whole_estimate": {"Description": "the contrast estimate c'b on each subject's mean over the "
                                      "whole mask, in the measure's units", "Standard": "estimate"},
    "whole_d": {"Description": "c'b / residual SD on each subject's mean over the whole mask: pooled-SD "
                               "Cohen's d for two groups without covariates, mean / SD for one sample; "
                               "never selected", "Standard": "effect_size", "EffectMeasure": "d",
                "EffectScope": "whole mask, unselected"},
    "whole_d_ci_low": {"Description": "lower bound of whole_d (exact, noncentral t)",
                       "Standard": "effect_ci_low"},
    "whole_d_ci_high": {"Description": "upper bound of whole_d (exact, noncentral t)",
                        "Standard": "effect_ci_high"},
    "whole_d_raw": {"Description": "whole-mask d without covariate adjustment (pooled-SD for two "
                                   "groups, mean / SD for one sample)"},
    "whole_mean_pos": {"Description": "whole-mask mean of the group weighted +1", "Standard": "mean_a"},
    "whole_mean_neg": {"Description": "whole-mask mean of the group weighted -1", "Standard": "mean_b"},
    "whole_n_pos": {"Description": "subjects in the group weighted +1", "Standard": "n_a"},
    "whole_n_neg": {"Description": "subjects in the group weighted -1", "Standard": "n_b"},
    "whole_mean": {"Description": "whole-mask mean (one-sample tests)", "Standard": "mean"},
    "whole_observed_direction": {"Description": "the direction the whole-mask effect went",
                                 "Standard": "observed_direction"},
    "whole_se": {"Description": "standard error of whole_estimate from the fitted GLM (covariates "
                                "included): residual SD * sqrt(c'(X'X)^-1 c), in the measure's units",
                 "Standard": "se"},
    "whole_mde": {"Description": "minimum detectable effect: the whole_estimate the design detects with "
                                 "power 0.80 at two-sided alpha 0.05 (nominal, no multiple-comparison "
                                 "correction), (t(0.975, df) + t(0.80, df)) * whole_se on "
                                 "whole_effect_df, in the measure's units. It is the MDE of the test on "
                                 "each subject's whole-mask mean, not of the voxelwise map (not computed: "
                                 "randomise corrects the map by permutation)",
                  "Standard": "mde", "Power": power.POWER, "Alpha": power.ALPHA},
    "whole_mde_percent": {"Description": "whole_mde as a percent of the whole-mask mean of the group "
                                         "weighted -1 (the comparison group of a two-group contrast), "
                                         "scaled by its weight; empty for one-sample, regression and "
                                         "general contrasts, and where that mean is within one residual "
                                         "SD of zero", "Standard": "mde_percent", "Units": "%",
                          "PercentOf": "the whole-mask mean of the comparison group (weighted -1), on the "
                                       "estimate's scale, of the data the test was run on: where those "
                                       "data are changes, that group's mean change, not the measure's mean"},
    "whole_mde_note": {"Description": "empty when whole_mde is given; otherwise why not, starting "
                                      "'not computed: '", "Standard": "mde_note"},
}

CLUSTERS_COLUMNS: dict[str, dict[str, Any]] = {
    **_BASE,
    "cluster": {"Description": "cluster id within its test", "Standard": "element", "ElementName": "cluster"},
    "n_voxels": {"Description": "cluster extent", "Units": "voxels", "Standard": "n_voxels"},
    "mm3": {"Description": "cluster extent", "Units": "mm^3", "Standard": "volume_mm3"},
    "peak_t": {"Description": "largest t in the cluster", "Standard": "stat", "StatName": "t",
               "StatScope": "peak"},
    "peak_ijk": {"Description": "peak voxel indices, 'i j k'"},
    "peak_xyz_mm": {"Description": "peak coordinate, 'x y z' in mm (image affine)",
                    "Standard": "peak_xyz_mm"},
    "cog_xyz_mm": {"Description": "centre of gravity, 'x y z' in mm"},
    "min_p_fwe": {"Description": "smallest FWE-corrected p in the cluster", "Standard": "p_value",
                  "PKind": "fwe", "PScope": "minimum within the cluster"},
    "min_p_uncorr": {"Description": "smallest uncorrected p in the cluster", "PKind": "uncorrected"},
    "fwe_significant": {"Description": "the cluster holds a voxel with FWE-corrected p below alpha",
                        "Standard": "significant"},
    "peak_region": {"Description": "atlas region at the peak", "Standard": "peak_region"},
    "top_region": {"Description": "atlas region with the most cluster voxels"},
    "regions": {"Description": "every region the cluster covers, 'name:voxels; ...', largest first",
                "Standard": "regions"},
    "n_regions": {"Description": "regions the cluster covers"},
    "outside_atlas_vox": {"Description": "cluster voxels with no atlas label", "Units": "voxels"},
    "crosses_midline": {"Description": "the cluster covers left and right regions",
                        "Standard": "crosses_midline"},
    "effect_n": {"Description": "subjects with a finite cluster mean"},
    "effect_df": {"Description": "degrees of freedom of the cluster effect"},
    "estimate": {"Description": "the contrast estimate on each subject's mean over the cluster",
                 "Standard": "estimate"},
    "d": {"Description": "d on each subject's mean over the cluster -- computed on voxels chosen "
                         "for significance, so inflated", "Standard": "effect_size",
          "EffectMeasure": "d", "EffectScope": "cluster mean, selected"},
    "d_ci_low": {"Description": "lower bound of d (does not hold its coverage: selected)",
                 "Standard": "effect_ci_low"},
    "d_ci_high": {"Description": "upper bound of d (does not hold its coverage: selected)",
                  "Standard": "effect_ci_high"},
    "d_raw": {"Description": "cluster d without covariate adjustment"},
    "mean_pos": {"Description": "cluster mean of the group weighted +1", "Standard": "mean_a"},
    "mean_neg": {"Description": "cluster mean of the group weighted -1", "Standard": "mean_b"},
    "n_pos": {"Description": "subjects in the group weighted +1", "Standard": "n_a"},
    "n_neg": {"Description": "subjects in the group weighted -1", "Standard": "n_b"},
    "mean": {"Description": "cluster mean (one-sample tests)", "Standard": "mean"},
    "observed_direction": {"Description": "the direction the cluster effect went",
                           "Standard": "observed_direction"},
    "effect_selected": {"Description": "the effect was computed on voxels chosen for significance",
                        "Standard": "effect_selected"},
    "se": {"Description": "standard error of the cluster estimate from the fitted GLM -- on voxels "
                          "chosen for significance", "Standard": "se"},
    "mde": {"Description": "minimum detectable effect; always empty here (see mde_note): an MDE on "
                           "voxels chosen for significance would describe the selection, not the design",
            "Standard": "mde", "Power": power.POWER, "Alpha": power.ALPHA},
    "mde_percent": {"Description": "mde as a percent of the comparison group's mean; empty, as mde is",
                    "Standard": "mde_percent", "Units": "%",
                    "PercentOf": "the comparison group's mean (weighted -1) of the data the test was run on"},
    "mde_note": {"Description": "why mde is not given: 'not computed: cluster selected by the test'",
                 "Standard": "mde_note"},
}

#: Header of an empty clusters table, so a run with no clusters still writes a readable file.
EMPTY_CLUSTERS = ["contrast", "contrast_name", "tested_direction", "n", "df", "cluster", "n_voxels",
                  "mm3", "peak_t", "peak_xyz_mm", "peak_region", "regions", "min_p_fwe", "d",
                  "effect_selected"]


def _fsl_version() -> dict | None:
    import os
    fsldir = os.environ.get("FSLDIR")
    if not fsldir:
        return None
    f = Path(fsldir) / "etc" / "fslversion"
    try:
        return {"Name": "FSL", "Version": f.read_text().split(":")[0].strip(),
                "Description": "randomise"}
    except OSError:
        return None


def _same_grid(a: Path, b: Path) -> bool:
    import nibabel as nib
    import numpy as np

    ia, ib = nib.load(str(a)), nib.load(str(b))
    return ia.shape[:3] == ib.shape[:3] and np.allclose(ia.affine, ib.affine, atol=1e-3)


def _contrasts(tests: pd.DataFrame, design_record: Mapping[str, Any] | None,
               labels: Mapping[str, str] | None = None) -> list[dict]:
    """The analysis's declared contrasts (specification §3.6), one per contrast name, with the
    group names and kind the design record gives. Two contrasts whose weights are each other's
    negation (randomise's A > B and B > A) name each other as ``opposite`` (§3.8), so readers
    draw them as one signed row -- unless a name carries different weights in different runs, or
    a vector has more than one negation among the names.

    A contrast's label is ``labels[name]`` when given; otherwise the words its tests say
    (``contrast_tests``, else ``tested_direction``) when every run says the same. Where the runs
    word it differently (each names its own measure or interval), no label is written, so a
    reader shows the name rather than one run's words under every run."""
    record = {str(c.get("name")): c for c in (design_record or {}).get("contrasts") or []}
    vectors: dict[str, set[tuple[float, ...]]] = {}
    for _, r in tests.iterrows():
        vec = tuple(float(v) for v in str(r.get("contrast_vector", "")).split())
        vectors.setdefault(str(r.contrast_name), set()).add(vec)
    single = {n: next(iter(v)) for n, v in vectors.items() if len(v) == 1 and next(iter(v))}
    out = []
    for _, r in tests.drop_duplicates("contrast_name").iterrows():
        name = str(r.contrast_name)
        label = (labels or {}).get(name) or _one_wording(tests[tests.contrast_name.astype(str) == name])
        entry: dict[str, Any] = {"id": name, **({"label": str(label)} if isinstance(label, str) and label else {})}
        rec = record.get(name) or {}
        if rec.get("test_kind"):
            entry["kind"] = "regression" if rec["test_kind"] == "regression" else "contrast"
        entry.update({k: str(rec[k]) for k in ("group_a", "group_b") if rec.get(k)})
        if name in single:
            neg = tuple(-v + 0.0 for v in single[name])
            partners = [n for n, v in single.items() if n != name and v == neg]
            if len(partners) == 1:
                entry["opposite"] = partners[0]
        out.append(entry)
    return out


def _one_wording(rows: pd.DataFrame) -> str | None:
    """What a contrast's rows say it tests, when they all say the same; else None."""
    for column in ("contrast_tests", "tested_direction"):
        if column in rows:
            said = {str(v) for v in rows[column] if isinstance(v, str) and v}
            if said:
                return next(iter(said)) if len(said) == 1 else None
    return None


def now() -> str:
    """The current UTC time as the results specification writes it (lumiere.write.now)."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def analysis_id(modality: str, analysis_type: str, *name: str) -> str:
    """An analysis id, ``<modality>/<analysis_type>/<name>``: checked by Lumière when it is
    installed, joined as-is when it is not (the results files are then not written)."""
    from neurofaune import results

    if results.AVAILABLE:
        return results.spec.analysis_id(modality, analysis_type, *name)
    return "/".join((modality, analysis_type, *name))


def write_readout_results(
    output_dir: Path,
    tests: pd.DataFrame,
    clusters: pd.DataFrame,
    *,
    analysis_id: str,
    title: str,
    description: str,
    analysis_type: str,
    measure_column: str,
    measures: Sequence[str],
    run_dirs: Mapping[str, Path] | None = None,
    run_dir_of: Callable[[pd.Series], Path] | None = None,
    facet_column: str | None = None,
    prefix: str = "randomise",
    n_permutations: int,
    alpha: float,
    mask_name: str,
    space: str,
    inference: str,
    role: str = "exploratory",
    modality: str | None = None,
    extra_columns: Mapping[str, Mapping[str, Any]] | None = None,
    design_record: Mapping[str, Any] | None = None,
    contrast_labels: Mapping[str, str] | None = None,
    started: str | None = None,
    inputs: Sequence[Mapping[str, Any]] = (),
    settings: Mapping[str, Any] | None = None,
    caveats: Sequence[str] = (),
    mask: Path | None = None,
    background: Path | None = None,
    design: Mapping[str, Any] | None = None,
    decision: Mapping[str, Any] | None = None,
    references: Sequence[Mapping[str, str]] = (),
    run: Mapping[str, Any] | str | None = None,
    tests_file: str = "tests.csv",
    clusters_file: str = "clusters.csv",
    axes: str | None = None,
    plane: str | None = None,
    generated_by: Sequence[Mapping[str, Any]] = (),
    derived_from: Sequence[Mapping[str, Any]] | None = None,
    strict: bool = False,
):
    """Write tests.csv, clusters.csv, their dictionaries, analysis.json and provenance.json.

    Args:
        output_dir: the analysis folder (holds ``run_dirs``).
        tests, clusters: from `read_randomise`, concatenated over measures.
        measure_column: the `labels` key that names the measure (e.g. "metric").
        run_dirs: measure -> its randomise folder (inside ``output_dir``), when each
            measure has one run; otherwise ``run_dir_of(row)`` gives a test row's folder.
        facet_column: a labels column that splits the tests further (e.g. window); it is
            marked as the standard ``facet`` and maps carry it.
        prefix: randomise's output prefix in the run folders.
        design: the analysis's design block (n, groups, ...), for a battery of designs;
            by default it is taken from ``design_record`` and the first test row.
        decision, references: passed into analysis.json as the specification defines them.
        run: this run of the analysis (specification §3.2): a run id, or ``{id, label,
            supersedes}``; by default a run id from the current time.
        tests_file, clusters_file: table names, so a folder that already holds other
            tables of those names can adopt the specification without losing them.
        axes: the anatomical direction each voxel axis of the maps runs toward (e.g. "LIA",
            ``neurofaune.atlas.study_space.study_space_axes``); written on every map so
            readers orient by it, not by the header.
        plane: the plane to show the maps in (axial / coronal / sagittal).
        generated_by: the producing package when it is not neurofaune (e.g. neurovrai,
            which reads its randomise runs with this module), as BIDS GeneratedBy entries.
            They come first in provenance.json's generated_by; neurofaune, which wrote the
            read-out, and FSL follow.
        derived_from: the tools whose outputs the analysis read, upstream first
            (provenance.json's derived_from, Lumière 0.4.5).
        mask_name: what the mask is, in words ("TBSS skeleton", "brain mask").
        space: template space of the maps (e.g. "SIGMA").
        inference: how the maps were corrected, as a noun phrase: "2-D TFCE" (skeleton),
            "3-D TFCE", or "voxel-wise maximum t".
        extra_columns: dictionary entries for other constant `labels` columns.
        design_record: the run's design.json content, when it has one.
        contrast_labels: {contrast name: label} for analysis.json's contrasts, worded for every
            run. Without one, a contrast whose runs word it differently gets no label.
        mask, background: the analysis mask, and the intensity template of the atlas the
            maps are in (``neurofaune.atlas.study_space.study_space_template``), copied into
            the folder as mask.nii.gz / background.nii.gz so the folder is complete on its
            own. A background on another grid than the mask is left out, with a warning:
            readers draw maps on it voxel for voxel.
        strict: raise when the folder does not conform; otherwise log and return.

    Returns:
        The conformance report, or None when the optional results package (Lumière)
        is not installed: the tables are then written without their descriptions.
    """
    output_dir = Path(output_dir)
    if (run_dirs is None) == (run_dir_of is None):
        raise ValueError("give exactly one of run_dirs and run_dir_of")
    if run_dir_of is None:
        def run_dir_of(row):
            return Path(run_dirs[row[measure_column]])
    extra = {measure_column: {"Description": "the measure tested", "Standard": "measure"},
             "analysis": {"Description": "analysis name"}, **(extra_columns or {})}
    if facet_column:
        extra[facet_column] = {**extra.get(facet_column, {"Description": "the test within the battery"}),
                               "Standard": "facet"}
    clusters = clusters if len(clusters.columns) else pd.DataFrame(columns=EMPTY_CLUSTERS)
    tests.to_csv(output_dir / tests_file, index=False)
    clusters.to_csv(output_dir / clusters_file, index=False)
    # The tables are written either way. Their column dictionaries, analysis.json and
    # provenance.json need the optional results package (Lumière).
    from neurofaune import results

    if not results.AVAILABLE:
        logger.warning("Wrote %s and %s; not their column dictionaries, analysis.json or "
                       "provenance.json: %s", tests_file, clusters_file, results.INSTALL_HINT)
        return None
    from neurofaune.results import provenance as provenance_record
    from neurofaune.results import write_analysis, write_columns
    space_q = {"peak_xyz_mm": {**CLUSTERS_COLUMNS["peak_xyz_mm"], "Space": space}}
    write_columns(output_dir / tests_file, TESTS_COLUMNS, extra)
    write_columns(output_dir / clusters_file, CLUSTERS_COLUMNS, {**extra, **space_q})

    from neurofaune.analysis.stats.readout import _map
    maps = []
    keys = ["contrast", measure_column] + ([facet_column] if facet_column else [])
    for _, r in tests.drop_duplicates(keys).iterrows():
        rd = Path(run_dir_of(r))
        test = {"measure": str(r[measure_column]), "contrast": str(r.contrast_name),
                **({"facet": str(r[facet_column])} if facet_column else {})}
        found = {}
        for kind, key, what in (("stat", "tstat", "t statistic"),
                                ("p_corrected", "corrp", "1 - FWE-corrected p (randomise's convention)"),
                                ("p_uncorrected", "p", "1 - uncorrected p (randomise's convention)")):
            f = _map(rd, prefix, key, int(r.contrast))
            if f is not None:
                found[kind] = f
                maps.append({"path": f.relative_to(output_dir).as_posix(), "kind": kind, "space": space,
                             **test, "description": f"{what}, {r.contrast_name} on {r[measure_column]}",
                             **({"values": "one_minus_p"} if kind != "stat" else {}),
                             **({"stat": {"name": "t", "df": int(r.df)}} if kind == "stat" else {})})
        # the voxelwise d beside the t map (effect_size.generate_effect_size_maps), listed only
        # with its test's corrected p: an effect map is never drawn alone (specification §3.8)
        d_map = found["stat"].with_name(found["stat"].name.replace("_tstat", "_cohend")) \
            if "stat" in found else None
        if d_map is not None and d_map.exists() and "p_corrected" in found:
            maps.append({"path": d_map.relative_to(output_dir).as_posix(), "kind": "effect", "space": space,
                         **test, "effect": {"measure": "d"},
                         "description": f"voxelwise Cohen's d (t scaled by the contrast's design factor), "
                                        f"{r.contrast_name} on {r[measure_column]}"})
    import shutil
    if background is not None and mask is not None and Path(background).exists() \
            and Path(mask).exists() and not _same_grid(Path(background), Path(mask)):
        logger.warning(f"results spec: {background} is not on the grid of {mask}; "
                       "no background listed")
        background = None
    for src, name, kind, what in ((mask, "mask.nii.gz", "mask", f"the {mask_name}"),
                                  (background, "background.nii.gz", "background",
                                   f"intensity template of the {space} atlas, on the maps' grid")):
        if src is not None and Path(src).exists():
            if Path(src).resolve() != (output_dir / name).resolve():
                shutil.copyfile(src, output_dir / name)
            maps.append({"path": name, "kind": kind, "space": space, "description": what})
    if axes:
        for m in maps:
            m["axes"] = axes
    run_folders = sorted({Path(run_dir_of(r)) for _, r in tests.iterrows()})
    records = [p.relative_to(output_dir).as_posix()
               for p in [output_dir / "design.json", *(d / "design.json" for d in run_folders)]
               if p.exists()]

    caveats = list(caveats)
    if "whole_mde" in tests.columns:
        caveats.append(f"Minimum detectable effects (whole_mde) are for the test on each subject's "
                       f"whole-mask mean, at power {power.POWER:g} and two-sided alpha {power.ALPHA:g}, "
                       f"uncorrected; for the voxelwise maps, {power.MAP_NOTE}.")
    groups = dict((design_record or {}).get("groups") or {})
    kinds = sorted({c.get("test_kind") for c in (design_record or {}).get("contrasts", [])
                    if c.get("test_kind")})
    analysis = {
        "id": analysis_id, "title": title, "description": description,
        "analysis_type": analysis_type, "measures": list(measures), "role": role,
        "design": {**(dict(design) if design else
                      {"n": int(tests["n"].iloc[0]), **({"groups": groups} if groups else {}),
                       **({"test_kinds": kinds} if kinds else {})}),
                   **({"records": records} if records else {})},
        "inference": {
            "method": f"FSL randomise, {inference}, {n_permutations} permutations",
            "n_permutations": int(n_permutations),
            "correction": {"p_kind": "fwe", "alpha": float(alpha),
                           "family": f"voxels in the {mask_name}, per contrast and measure",
                           "statement": f"{inference}, FWE p < {alpha:g} by {n_permutations} permutations, "
                                        f"per contrast over the {mask_name}"}},
        "effect": {"measure": "d", "ci_level": 0.95, "scope": "whole mask, unselected (tests); "
                   "cluster mean, selected (clusters)",
                   "definition": "contrast estimate over the residual SD of each subject's mean over "
                                 "the voxels: pooled-SD Cohen's d for two groups without covariates, "
                                 "mean / SD for one sample; 95% CI exact under normal residuals"},
        "tables": [
            {"path": tests_file, "role": "tests", "headline": True, "n_rows": int(len(tests)),
             "rows": "one t-contrast on one measure, significant or not",
             "description": "every test with its whole-mask effect, CI, extent and peak"},
            {"path": clusters_file, "role": "clusters", "n_rows": int(len(clusters)),
             "rows": "one cluster of one test",
             "description": "clusters with extent, peak, named regions and the (selected) cluster effect"},
        ],
        "maps": maps,
        "contrasts": _contrasts(tests, design_record, contrast_labels),
        **({"modality": modality} if modality else {}),
        **({"caveats": caveats} if caveats else {}),
        **({"decision": dict(decision)} if decision else {}),
        **({"display": {"plane": plane}} if plane else {}),
        **({"references": [dict(r) for r in references]} if references else {}),
        **({"run": {"id": run} if isinstance(run, str) else dict(run)} if run else {}),
    }
    from neurofaune.provenance import generated_by as neurofaune_generated_by
    gen = [dict(g) for g in generated_by] + neurofaune_generated_by()
    fsl = _fsl_version()
    prov = provenance_record(gen + ([fsl] if fsl else []), status="completed",
                             start=started or now(), end=now(), inputs=[dict(i) for i in inputs],
                             subjects={"n": int((design or {}).get("n", tests["n"].iloc[0])),
                                       **({"groups": dict((design or {}).get("groups") or groups)}
                                          if (design or {}).get("groups") or groups else {})},
                             settings=dict(settings or {}),
                             **({"derived_from": [dict(d) for d in derived_from]}
                                if derived_from else {}))
    report = write_analysis(output_dir, analysis, prov, strict=strict)
    for e in report.errors:
        logger.error(f"results spec: {e}")
    for w in report.warnings:
        logger.warning(f"results spec: {w}")
    if report.ok:
        report = _with_montages(output_dir, alpha, report)
    return report


def _with_montages(output_dir: Path, alpha: float, report):
    """Draw the folder's montages (display only) and list them; the folder's report after.

    A montage that cannot be drawn never costs the results: it is logged, and the folder is
    left as written."""
    from neurofaune.analysis.stats.montage import add_montages
    from neurofaune.results import check_analysis

    try:
        add_montages(output_dir, alpha=alpha)
    except Exception as exc:  # noqa: BLE001 - figures are display only
        logger.warning(f"results spec: no montages for {output_dir}: {exc}")
        return report
    after = check_analysis(output_dir)
    for e in after.errors:
        logger.error(f"results spec (montages): {e}")
    return after
