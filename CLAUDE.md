# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Build and Development Commands

**Package manager**: Always use `uv` for Python operations, never `pip` directly. All Python invocations must go through `uv run python` (never bare `python`).

```bash
# Install in development mode
uv pip install -e ".[dev]"

# Run all tests
uv run pytest

# Run single test file
uv run pytest tests/unit/test_atlas.py -v

# Run specific test
uv run pytest tests/unit/test_atlas.py::TestAtlasManager::test_initialization -v

# Run tests with markers
uv run pytest -m "not slow"          # Skip slow tests
uv run pytest -m integration          # Integration tests only

# Linting and formatting
uv run ruff check .                   # Check for issues
uv run ruff check --fix .             # Auto-fix issues
uv run black .                        # Format code

# Type checking
uv run mypy neurofaune/
```

**⚠️ Before every commit/push — regenerate the capabilities catalog.** A gate test
(`tests/unit/test_capabilities.py`) fails if `CAPABILITIES.md` is stale, and it goes
stale whenever you add/rename an entry point **or a config key** (e.g. a new
`get_config_value(...)` read). Always run this before committing so the push doesn't
fail the gate:
```bash
make capabilities   # regenerate CAPABILITIES.md, then commit it alongside the change
make check          # THE GATE — tests + regression; must pass before push/tag/pin
```

### Versioning and tags

Tag at **milestones**, not after every change. Passing `make check` means a commit is
safe to *pin*; it does not mean it should be tagged. 27 tags in three months (two in one
day, one of them 2 commits on top of the previous) is what happens when every pin gets a
tag.

- **During active development, studies pin a commit SHA.** A SHA is just as immutable
  as a tag. Provenance already records `CommitID`, so outputs stay traceable.
- **Tag when** a cohort run will produce reported results, before sharing with someone
  outside the project, or when a second study needs a stable point.
- **What to bump** depends on outputs, not on how much code changed. Ask: *does a study
  pinned to the previous tag need to re-run anything?*
  - **Minor (`0.Y.0`)**: yes. The change alters outputs on existing data (a bug fix
    that moves numbers counts), or changes the API or a config key/default.
  - **Patch (`0.y.Z`)**: no. Docs, performance, tests, new features that are off by
    default, fixes to paths no workflow calls.
- **Tag format is `vX.Y.Z`, no `-alpha`.** `0.x` already says pre-stable. Tags up to
  `v0.11.0-alpha` keep their names.
- **A release commit** sets `version` in `pyproject.toml`, regenerates `CAPABILITIES.md`,
  passes `make check` (and `make integration` where ANTs/FSL are available), and is
  then tagged. Between releases the version string is left alone.

**Batch processing scripts** (in `scripts/`):
```bash
# Phase 1: Initialize (one-time per study)
uv run python scripts/init_study.py /path/to/study --name "Study" --bids-root /path/to/bids
uv run python scripts/build_templates.py --config config.yaml --cohort p60 --modality anat

# Phase 2: Preprocessing (all subjects). Anat runs its own phases in order:
# 0 first-pass strip + seeded mask refinement -> 1 templates -> 2 register/propagate
uv run python scripts/batch_preprocess_anat.py /path/to/bids /path/to/study --config config.yaml
uv run python scripts/batch_preprocess_dwi.py --config config.yaml \
    --bids-root /path/to/bids --output-root /path/to/study
uv run python scripts/batch_preprocess_func.py \
    --bids-root /path/to/bids --output-root /path/to/study --config config.yaml
```

`scripts/batch_preprocess_for_templates.py` takes no arguments and still hardcodes a
deleted example config — do not use it as-is; point it at your study config first.
See README.md for the verified CLI of every documented script.

## Architecture Overview

Neurofaune is a rodent-specific MRI preprocessing pipeline built on Nipype/ANTs.

### Module Structure
```
neurofaune/
├── config.py                 # YAML config loader with variable substitution
├── atlas/                    # SIGMA atlas management
│   ├── manager.py            # AtlasManager class for atlas access
│   ├── slice_extraction.py   # Modality-specific slice extraction
│   ├── tissue_priors.py      # Atlas-derived Atropos priors (see note below)
│   └── groups/               # Composite structure definitions per atlas
├── preprocess/
│   ├── workflows/            # Main preprocessing pipelines
│   │   ├── anat_preprocess.py   # T2w anatomical
│   │   ├── dwi_preprocess.py    # DTI/DWI diffusion
│   │   ├── func_preprocess.py   # fMRI functional
│   │   ├── msme_preprocess.py   # Multi-echo T2 mapping
│   │   └── mrs_preprocess.py    # SVS PRESS spectroscopy
│   ├── qc/                   # Quality control per modality
│   │   ├── anat/             # Anatomical QC
│   │   ├── dwi/              # DTI QC (eddy, tensor metrics)
│   │   ├── func/             # Functional QC (motion, confounds)
│   │   └── msme/             # MSME T2 mapping QC
│   └── utils/                # Preprocessing utilities
│       └── func/             # Functional-specific utils (ICA, aCompCor, skull stripping)
├── registration/             # Cross-modal registration utilities
│   ├── slice_correspondence.py  # Partial-to-full volume slice matching
│   └── qc_visualization.py      # Registration QC figures (checkerboard, edge overlay)
├── network/                  # ROI-based analyses
│   ├── classification/       # PERMANOVA, PCA, LDA, SVM + PCA weight inversion
│   ├── regression/           # Dose-response regression (SVR, Ridge, PLS)
│   └── mcca.py               # Multi-modal CCA
├── templates/                # Template building and registration
│   ├── builder.py            # ANTs template construction
│   ├── registration.py       # Subject-to-template, atlas propagation
│   └── slice_registration.py # Study-space atlas setup
└── utils/
    ├── transforms.py         # Transform registry system
    ├── exclusion.py          # Subject exclusion tracking
    ├── orientation.py        # Image orientation utilities
    └── select_anatomical.py  # Automatic T2w scan selection
```

Key architectural decisions:

### Transform Registry Pattern
All workflows share transforms through a centralized registry to avoid redundant computation:
- Location: `{study_root}/transforms/sub-{subject}/`
- Format: ANTs composite transforms (.h5)
- Supports slice-specific metadata for partial-brain acquisitions (e.g., 11 hippocampal slices for DTI)

```python
from neurofaune.utils.transforms import create_transform_registry
registry = create_transform_registry(config, subject='sub-001', cohort='p60')

# Check before computing
if not registry.has_transform('T2w', 'SIGMA'):
    # compute and save
    registry.save_ants_composite_transform(...)
else:
    transform = registry.get_ants_composite_transform('T2w', 'SIGMA')
```

### Workflow Pattern
Workflows are function-based (not class-based), accepting `output_dir` as the **study root**:

```python
from neurofaune.preprocess.workflows.anat_preprocess import run_anatomical_preprocessing

results = run_anatomical_preprocessing(
    config=config,
    subject='sub-001',
    t2w_file=Path('T2w.nii.gz'),
    output_dir=Path('/study'),  # Creates derivatives/sub-001/anat/ automatically
    transform_registry=registry
)
```

### Directory Hierarchy (neurovrai-compatible)
```
{study_root}/
├── raw/bids/sub-{subject}/          # Input BIDS data
├── derivatives/sub-{subject}/       # Preprocessed outputs by modality
├── templates/{modality}/{cohort}/   # Age-specific templates
├── transforms/sub-{subject}/        # Transform registry
├── analysis/                        # Voxelwise group analyses (TBSS, VBM, fALFF, ReHo)
├── network/                         # ROI/atlas-based analyses
│   ├── covnet/{test}/{modality}/{metric}/ # Covariance network analysis
│   ├── classification/{dwi,msme,func}/ # Multivariate classification
│   ├── regression/{dwi,msme,func}/ #   Dose-response regression
│   ├── mcca/                        #   Multi-modal CCA
│   ├── connectome/{atlas}/          #   Group-stacked structural connectomes
│   └── roi/                         #   ROI extractions (wide/long CSVs)
├── tractography/                    # Structural connectivity stage (MRtrix3)
│   ├── {subject}/{session}/         #   FODs, responses, tractogram, SIFT2, matrix
│   ├── template/                    #   Group FOD template (FBA)
│   ├── fixel/                       #   Group fixel metrics (FD / logFC / FDC)
│   └── stats/                       #   fixelcfestats output
├── qc/sub-{subject}/                # Quality control reports
└── work/                            # Temporary Nipype files (deletable)
    └── {subject}/{session}/tractography/  # .mif duplicates, pre-norm FODs
```

**Why `tractography/` is a study-root stage and not part of `derivatives/`:**
at 1M streamlines it produces ~300 MB/session that is kept and ~390 MB that is
not — an order of magnitude more than the scalar derivatives beside it. Keeping
it separate leaves `derivatives/` small enough to sync and archive, lets the
whole stage be deleted or moved in one operation, and avoids empty
`tractography/` directories throughout the subject tree in the many studies that
never run it (it is the only stage needing MRtrix3). Paths are derived in
`neurofaune/tractography/layout.py` — never hardcode them.

### Slice Correspondence for Partial-Coverage Modalities
DWI (11 slices) and fMRI (9 slices) don't cover the full brain (41 T2w slices). The slice correspondence system determines which T2w slices correspond to partial volumes:

```python
from neurofaune.registration import find_slice_correspondence

result = find_slice_correspondence(
    partial_image='sub-001_dwi_b0.nii.gz',
    full_image='sub-001_T2w.nii.gz',
    modality='dwi'
)
# result.start_slice, result.end_slice - T2w slice indices
# result.combined_confidence - matching confidence score
# result.physical_offset - offset in mm from T2w start
```

Uses dual-approach matching: intensity correlation + ventricle landmark detection.

### Study-Space Atlas Pattern
SIGMA atlas must be reoriented to match study acquisition orientation before registration:

```python
from neurofaune.templates.slice_registration import setup_study_atlas

# Run once per study - creates atlas/SIGMA_study_space/
setup_study_atlas(
    config_path=Path('config.yaml'),
    sigma_base_path=Path('/path/to/SIGMA_scaled')
)
```

This avoids resampling every image to atlas orientation.

**The reorientation is a rotation, never a mirror.** It goes from the atlas header's
orientation (SIGMA: RAS) to the study's native voxel orientation, `study_axes`
(default `RIA`: neurofaune's Bruker conversion writes identity affines, and its axial rat
images run Right, Inferior, Anterior -- traced for every session of the cuprizone study).
Both codes must be right-handed (`is_right_handed`); `atlas_metadata.json` records them and
`reorientation_determinant` (+1), and the config gets `atlas.study_space.axes` /
`display_plane`. **Until 2026-10-06 this was a transpose and two flips -- a mirror**: every
study-space atlas built before then names each hemisphere by the other's name.
`study_atlas_is_mirrored(dir)` tells; `setup_study_atlas` refuses to overwrite such an
atlas unless `replace_mirrored=True`, because the study's registrations were made against
it. A study already registered keeps it and swaps its `.L` / `.R` names (the cuprizone
study: `preprocessing/code/relabel_atlas_hemispheres.py`).

### Tissue segmentation priors

`segment_brain_tissue_atropos` (in `preprocess/workflows/anat_preprocess.py`) takes
optional atlas priors. **Do not get these into subject space by resampling the SIGMA
tissue maps** — a geometric resample uses only the two affines and so skips the
registration; measured on the cuprizone cohort a resampled WM prior reaches 0.20
inside the corpus callosum where it should be ~0.9.

Instead `atlas/tissue_priors.py` reduces the tissue maps to a **per-label
composition** in atlas space and paints it onto the subject's already-warped
parcellation, which is aligned by construction and needs no transform chain. Pair it
with `mask_from_atlas=True`: a skull-strip mask is deliberately generous (2774 mm³
against 2156 mm³ of labelled brain on that cohort) and the surplus is scored as CSF.

The difference is not cosmetic. KMeans inside the brain mask scores the corpus
callosum **0.65 GM / 0.16 WM** — it calls white matter grey. The atlas-prior path
gives **0.27 GM / 0.57 WM**.

It also shows up downstream: group decoding from composite volumes (murinet, 34
animals, cuprizone vs control) went from balanced accuracy 0.746 (p=0.016) to 0.887
(p=0.001) purely by switching which posteriors morphometry integrated.

### Multivariate analysis is coming back from murinet, through one harness

Analyses that train or cross-validate a model are being folded back into neurofaune,
since they use the same libraries. The line is the job, not the technique: a method that
meets a job's contract (the harness below, the results specification) can live here.
**murinet** stays a workbench for work not yet validated, mostly deep learning on GPU.
ROI decoding, searchlight and whole-brain decoding came back on 2026-11-10:
`neurofaune/analysis/decoding/` (from murinet's `decode.py`, `design.py` and
`searchlight.py`). `run_decoding(config, output_dir)` reads `decoding:`;
`run_searchlight`, `run_whole_brain` and `coverage_report` read `searchlight:` and the
`space-SIGMA` maps under `paths.derivatives`. A searchlight joins several maps into one
feature vector, so it runs only where every map has data in every animal (MSME is a slab:
about half the brain); run `coverage_report` before committing hours to a run.

Every model here goes through `analysis/decoding/harness.py` (`evaluate`), whose rules
are not optional: **folds grouped by animal** (`groups` is required and no caller passes
its own splitter; with fewer folds than animals, classification folds are also stratified,
because `GroupKFold` deals animals by sorted id and gave one-class test folds where ids
alternate by group), **a permutation null with labels moved between animals**, scored by
balanced accuracy or R2 rather than against 50%, and **everything fitted inside the
fold** (imputation, scaling, PCA). These are why `analysis/mvpa/` was removed: it
cross-validated with StratifiedKFold/KFold and never passed `groups=`, so an animal
with several sessions could appear in train and test at once. (No MVPA results on
disk were produced by the affected code path -- the only outputs found were already
marked corrupted from an unrelated 2026-05 event.) Do not bring an analysis in with
its own cross-validation loop; give its estimator to the harness.

Labels come from the StudyDesign or from a design directory built here for VBM/TBSS
(`decoding.design_dir`), which murinet's `murinet.design` also reads, so the
mass-univariate and multivariate analyses cannot disagree about group membership.

The network SVM (`network/classification/classifiers.py`) and the SVR / Ridge / PLS
regressors (`network/regression.py`) run on the harness since 2026-12-08: one animal out,
relabelling between animals, imputation, scaling and PCA (95% of the variance, chosen per
fold) inside each fold, and a results folder (`network/model_results.py`). The SVM scores
every dose group at once, so `evaluate` takes `multiclass=True` (balanced accuracy over k
groups, chance 1/k); decoding and the searchlight stay two-class. They take pooled cohorts.
A regression target that differs between an animal's rows (session-matched AUC) cannot be
relabelled between animals, so that run is refused. PERMANOVA, MANOVA and MCCA are not
cross-validated and still permute rows, so they still refuse a table in which an animal has
more than one row (`RepeatedAnimalError`): MCCA's `run()` returns `status: "refused"` and
writes nothing; `ClassificationAnalysis.run()` runs the SVM and records the omnibus tests
as refused. Scores from before 2026-12-08 (row-wise LeaveOneOut, global scaling) are not
comparable.

### The study design has no `cohort` field

`neurofaune/study_design.py` (`load_study_design(config)`) reads who and what each session
is from the participants and sessions tables, and raises rather than guesses. It has fixed
fields `animal`, `session`, `group`, `sex`, `age_days`, `template`; every other column is
carried through and can be filtered on, but is never interpreted. "Cohort" can mean an age
band, a batch or a separate study, so new code asks for the thing it needs
(`template_of`, `age_of`, `where(timepoint=...)`) instead. No workflow calls it yet: existing
`cohort=` arguments and `templates/<modality>/<name>/` paths stay until each is converted.
The `design:` keys stay out of `default.yaml`, whose contents go into the provenance digest.

### Morphometry vs ROI extraction

`network/roi_extraction.py` answers "what is the mean of this metric in this region".
`network/morphometry.py` answers "how much tissue is there", which needs partial-
volume weighting by a tissue posterior (`sum_v P_tissue(v) * voxel_mm3`, not a voxel
count — rodent anatomicals are ~6x anisotropic so through-plane partial volume is
severe) and an anatomical rollup into composite structures.

SIGMA's `Matter` column is **not** used to derive tissue volumes: it is a coarse
territory annotation that files the entire brainstem, pons and thalamus as "White
Matter". Label sets say *where*; the subject's posterior says how much of what.
Composite structures follow FreeSurfer's aseg conventions — cortex and cerebellum get
a GM/WM split, discrete subcortical nuclei get a total volume, because on rodent T2 a
three-class model puts myelin-dense nuclei in the WM class (thalamus 89% WM).

Morphometry is native-space only. In atlas space every subject shares one mask, so
per-region volumes are identical by construction.

### Structural covariance runs on covnet, not on new machinery

`network/structural_covariance.py` reshapes the morphometry tables into the wide
table `CovNetAnalysis` already reads (`scripts/run_covnet_morphometry.py` drives
it). It adds no statistics. Two rules travel with it:

- **Always remove global head size.** Regional volumes share one size factor, so a
  raw-volume covariance matrix is a picture of how big the animals are — nearly
  every edge positive. Default is to regress each node on total brain volume, sex
  and cohort and correlate the residuals, pooled across the sample (within a group
  only TBV varies, and fitting nuisance terms inside a cell of n≈10 costs more than
  it removes).
- **Node count is bounded by group size, not session count.** Every edge is a
  correlation across the subjects *in one group*. Region-level SCN needs a much
  larger cohort than the ~10-12 per cell these designs give.
- **Nodes must not nest.** The composite structures overlap by design
  (`subcortical` contains hippocampus/amygdala/thalamus/striatum, `fiber_tracts`
  contains the named tracts, `cerebellum_any` is its own GM/WM split summed), which
  is fine for volumes and fatal for a network — those edges are the label sets, not
  the anatomy. `prune_overlapping_nodes` drops them from `structure_labels.json`,
  leaving 12 nodes on the SIGMA InVivo group file.

`define_groups` derives cohorts from the data rather than assuming p30/p60/p90, and
raises when a filter leaves nothing — the comparison helpers likewise read the dose
levels off the group labels. Do not reintroduce a hardcoded cohort or dose list;
the package serves more than one study.

### Every randomise design says what it tests

A `design.mat` / `design.con` pair is numbers; which subject each row is, what each
column codes and what each contrast asks live in the code that built them. So every
design carries a **design record** beside it — `design.json` (schema
`neurofaune.design/1`) and `design.md` (the same as a README) — from
`neurofaune.analysis.stats.design_record`:

- `write_design(dir, X, columns, contrasts, rows=...)` builds matrices and record in one
  call (hand-built designs, a study's own orchestration);
- `write_design_record(dir, helper.describe())` for a `neuroaider.DesignHelper` design;
- `run_randomise` (and dual regression) copies the design and its record into the run's
  output folder and writes `randomise.json` (how the test was run). A design with no
  `design.json` is **warned about** for now; a record that contradicts its matrices is
  refused.

A record names every row, gives every column a meaning, and gives every contrast a
sentence, a test kind (`two_group` names `group_a`, higher when the statistic is
positive, and `group_b`) and its vector. Nothing vague is written: "Design column" or
an empty "tests" is an error, not a placeholder.

### Results are written to the results specification

Every analysis writes a folder any reader can use without neurofaune: `analysis.json`
(what it is, the correction and what it is over, the effect measure, each table's role),
`provenance.json`, and every table with a column dictionary beside it, its columns mapped
to the standard vocabulary. The reporting contract -- magnitude, direction, extent,
location, nulls -- is checked: `neurofaune results check <dir>`. TBSS, VBM and voxelwise
fMRI write it through `analysis.stats.readout_results`.

**The specification, schemas, checker and writer live in Lumière** (package `lumiere`,
github.com/alexedmon1/lumiere; neurobox-dev until 2026-11-10; moved from here on
2026-11-03), so other tools use them without neurofaune; Lumière also builds a study's
gallery (`neurofaune gallery build`). Its `docs/RESULTS_SPEC.md` and
`docs/RESULTS_PRODUCERS.md` are the spec and the producers' guide; change the spec there,
not here. `neurofaune/results` is now a thin re-export: `neurofaune.results.<module>` is
the Lumière module itself. Keep it standard-library only.

## Key Design Constraints

1. **T2w is primary anatomical modality** (not T1w) - better rodent brain contrast
2. **ANTs for all registrations** - better quality than FSL for rodent brains
3. **QC must be integrated into workflows** - runs during preprocessing, not after
4. **Age cohorts** (p30, p60, p90) tracked in transform registry and config
5. **SIGMA atlas** - standard rat brain atlas, scaled 10x for FSL/ANTs compatibility
6. **Voxel scaling** - rodent MRI has sub-mm voxels; scale 10x for FSL/ANTs compatibility

## Resource Monitoring

**Before launching any resource-intensive script** (batch preprocessing, template building, ANTs registrations, or any parallelized pipeline), always check system resources first:

```bash
# Check CPU and memory usage
top -bn1 | head -20

# Check available memory
free -h

# Check running preprocessing/ANTs/FSL processes
ps aux | grep -E '(antsRegistration|antsBuildTemplate|bet|eddy|mcflirt|melodic|python.*batch_)' | grep -v grep
```

If the system is already under heavy load (e.g., >80% memory used, multiple ANTs registrations running, or high CPU utilization), **do not start additional resource-intensive jobs**. Instead, inform the user of the current load and ask how to proceed (wait, reduce parallelism, or queue for later).

## System Dependencies

- **FSL 6.0+**: BET, eddy, MCFLIRT, MELODIC
- **ANTs 2.3+**: Registration, N4 bias correction, Atropos segmentation
- **MRtrix3 3.0+** (optional): only for `neurofaune.tractography` — MSMT-CSD,
  tractography, connectomes, fixel-based analysis. Install with
  `conda install -c mrtrix3 mrtrix3` (the channel is `mrtrix3`, not conda-forge).
  Resolved from `tractography.mrtrix_bin` → `$MRTRIX_BIN` → `PATH`.
- **CUDA** (optional): GPU-accelerated eddy correction

None of these come from PyPI, so a successful `uv sync` says nothing about
whether a workflow will run. Verify with `neurofaune check-deps` (add
`--group tractography` to check just the connectivity tools, `--strict` to
gate CI). Requirements and their install hints live together in
`neurofaune/utils/dependencies.py` — add new external tools there so the CLI
report, the README and the exception messages stay in sync.

## Configuration System

Configs use YAML with variable substitution (`${paths.study_root}`, `${HOME}`):
- `neurofaune/configs/default.yaml` - package defaults (never edit per-study)
- `{study_root}/config.yaml` - study-specific overrides generated by `init_study.py`

Merge order is `default.yaml < configs/species/<species>.yaml < study config`, so a study
config must hold **overrides only**: a copied default hides the species profile. Never write
merged defaults into a study config (init did until 2026-10-29; a mouse study loaded 22 rat
values). `neurofaune config slim <config>` repairs an old one (dry run unless `--write`).

```python
from neurofaune.config import load_config, get_config_value
config = load_config(Path('config.yaml'))
n_classes = get_config_value(config, 'anatomical.skull_strip.n_classes', default=5)
```

## Testing Patterns

```bash
# Run all unit tests
uv run pytest tests/unit/ -v

# Run with coverage
uv run pytest --cov=neurofaune --cov-report=term-missing

# Test specific module
uv run pytest tests/unit/test_slice_correspondence.py -v
```

Tests use synthetic data generation - no external data files required. Integration tests marked with `@pytest.mark.integration` require FSL/ANTs installed.

## Development Philosophy

All analysis logic lives at the **module level** (`neurofaune/`). The `config.yaml` is the single source of truth for paths and analysis parameters.

**Scripts in `scripts/` are examples.** They are kept updated as reference CLI wrappers, but they are not the primary interface. Each study should create its own wrapper scripts that import from the library directly. For example:

```python
from neurofaune.network.covnet import CovNetAnalysis

analysis = CovNetAnalysis.prepare(
    config_path=Path("/path/to/config.yaml"),
    modality="dwi", metric="FA", sex="M", force=True,
)
analysis.save()
analysis.run_abs_distance(n_perm=1000, seed=42)
```

When making changes:
1. Implement at the module level first
2. Update example scripts to reflect the new API
3. Update study-specific wrappers as needed
4. Never add logic that only exists in scripts — if it's useful, it belongs in the module

## Current Status

See **README.md** and **CAPABILITIES.md** for current workflow documentation and
the authoritative catalog of what the package exposes:
- Two-phase workflow (Initialize → Preprocessing)
- Study-space atlas setup
- Batch processing commands
- Output directory structure
