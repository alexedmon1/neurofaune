# Neurofaune

Rodent MRI preprocessing and analysis pipeline built on ANTs and FSL. Handles multi-modal **rat and mouse** brain imaging: rat with age-cohort templates and normalization to the SIGMA rat atlas, mouse with registration to the Antwerp C57BL/6 template carrying Allen CCFv3 labels (see [Species support](#species-support)).

## Prerequisites

- Python 3.10+
- [FSL 6.0+](https://fsl.fmrib.ox.ac.uk/fsl/)
- [ANTs 2.3+](https://github.com/ANTsX/ANTs)
- [MRtrix3 3.0+](https://www.mrtrix.org/download/) — **only** for structural connectivity (`neurofaune.tractography`: MSMT-CSD, tractography, connectomes, fixel-based analysis). Not needed for anatomical, functional, DTI-scalar, MSME or MRS workflows.
- CUDA (optional, for GPU-accelerated eddy correction)

These suites are not installable from PyPI, so `uv sync` succeeding does not
mean the pipeline can run. Check what you actually have:

```bash
neurofaune check-deps                        # everything, grouped by feature area
neurofaune check-deps --group tractography   # just the connectivity tools
neurofaune check-deps --strict               # non-zero exit if anything required is missing
```

It reports each binary as found or missing and prints install commands for
whatever is absent, so you do not have to discover the gap from a
`FileNotFoundError` mid-workflow.

### Installing MRtrix3

Needed only if you are running structural connectivity. Any of these work:

```bash
conda install -c mrtrix3 mrtrix3    # no root, all platforms — recommended
sudo apt install mrtrix3            # Ubuntu/Debian
brew install mrtrix3                # macOS
docker pull mrtrix3/mrtrix3         # container
```

Note the channel is `mrtrix3`, not `conda-forge` — conda-forge does not carry it.

Structural connectivity writes to its own study-root stage directory, so it can
be archived or deleted wholesale and does not bloat `derivatives/`. Pass the
**study root** as `output_dir` and the layout is derived for you:

```
{study_root}/
├── tractography/{subject}/{session}/   FODs, responses, tractogram, SIFT2 weights,
│                                       connectome matrix + node coverage + JSON
├── tractography/{template,fixel,stats}/   group FOD template and FBA
├── network/connectome/{atlas}/         group-stacked matrices (feed CovNet / NBS)
└── work/{subject}/{session}/tractography/   discardable intermediates
```

Budget roughly **300 MB/session kept** and **390 MB discardable** at 1M
streamlines (measured on 0.25 × 0.25 × 0.5 mm, 27-slice data) — about 27 GB and
36 GB respectively across 92 sessions. The `work/` tree can be deleted once a
stage is frozen.

neurofaune finds MRtrix3 in this order: `tractography.mrtrix_bin` in your study
config, then `$MRTRIX_BIN`, then `PATH`. Setting the config key is preferable
for a study you intend to freeze, since the path is then recorded alongside the
results rather than depending on the shell that happened to launch the run:

```yaml
tractography:
  mrtrix_bin: "/path/to/mrtrix3/bin"   # blank -> fall back to MRTRIX_BIN, then PATH
```

Development and verification were done against MRtrix3 3.0.8; 3.0.0 is the
earliest release providing every command used.
- [neuroaider](https://github.com/alexedmon1/neuroaider) — **only** for FSL design-matrix scripts (`prepare_tbss_designs.py`, `prepare_tbss_dose_response_designs.py`, `prepare_vbm_designs.py`, `prepare_mvpa_designs.py`). Those wrappers import `DesignHelper` from a sibling clone (`../neuroaider` next to this repo). Voxelwise randomise itself does not need it.

```bash
git clone https://github.com/alexedmon1/neurofaune.git
cd neurofaune
uv pip install -e ".[dev]"
```

## Species support

The species is selected by `study.species` in the study config (`rat` or `mouse`; default `rat`).
Configs merge in this order:

```
neurofaune/configs/default.yaml  <  neurofaune/configs/species/<species>.yaml  <  study config.yaml
```

so a species profile only overrides values that depend on brain size or on the reference atlas
(see `neurofaune/species.py`).

The study config is the top layer, so it must hold **only the study's own settings**: a value
copied from `default.yaml` hides the profile's value for that key. `init_study.py` writes
overrides only. Configs written by it before this fix carry a full copy of the defaults
(a mouse study then loaded rat values); `neurofaune config slim config.yaml` lists the copied
values and which loaded values removing them changes, and `--write` applies it (the original
is kept as `config.yaml.pre-slim`). For a rat study nothing changes.

| | rat | mouse |
|---|---|---|
| Reference space | SIGMA (study-space, reoriented per study) | Antwerp C57BL/6 in vivo T2w template; CCFv3 labels via the Perens et al. 2023 template (allen26/32/64 parcels) |
| BIDS geometry | identity affine, 10x voxel scale | scanner affines (mixed slice orientations), 10x voxel scale |
| Stereotaxic frame | — | skull-derived bregma frame (Perens micro-CT sutures) |
| Size-dependent parameters | rat defaults | profile values in `neurofaune/configs/species/mouse.yaml` (bet4animal radii and long axis, FD head radius, erosion, N4) |

Mouse-specific behaviour, all config-gated so rat processing is unchanged:

- **Anatomical:** bet4animal with automatic long-axis detection, atlas-seeded mask refinement, native 3D grid.
- **Functional:** anatomy-guided BOLD mask, atlas-derived WM/CSF masks for aCompCor and ICA
  classification, in-plane erosion, topup from reverse phase-encode pairs (`functional.topup.enabled`),
  per-run output names (`functional.output_entities`).
- **Diffusion:** topup + `eddy --field`, acquisition parameters from the BIDS sidecar, anatomy-guided
  mask with an empirical noise floor, registration to template via the T2w,
  `diffusion.dti.max_bval` selection by nominal shell.

BIDS b-vectors are written in FSL convention (x negated for det > 0) for both species.
The mouse profile values are starting points tuned on a pilot; check the QC output on a new cohort.

## Developer Gate

Two tiers, both defined in the `Makefile`:

```bash
make check        # BLOCKING — unit + regression tests. Must pass before commit/tag.
make advisory     # INFORMATIONAL — ruff + mypy. Never blocks.
make integration  # SLOW — real ANTs/FSL end-to-end. Run before a release tag.
```

`make check` includes a gate test that fails if `CAPABILITIES.md` is stale.
Regenerate and commit it in the same change whenever you add or rename an entry
point **or a config key**:

```bash
make capabilities   # rewrites CAPABILITIES.md
```

Study-side code that hardcodes a template→SIGMA transform filename will keep
working until the layout changes, then silently skip. Gate it with:

```bash
neurofaune check-paths path/to/study/code
```

`make advisory` currently reports several thousand ruff findings and ~1,180 mypy
errors, nearly all stylistic (`UP006`/`UP045` typing modernization) or `nibabel`
stub gaps. It is advisory by design — a clean run is not a precondition for
anything.

## Workflow Overview

Processing follows a strict order. Anatomical preprocessing must complete first to build age-cohort templates; all modalities then register directly to template before warping to SIGMA atlas space.

```
1. Initialize Study        → directory structure, config, study-space atlas
2. Bruker → BIDS           → convert raw scanner data to standard format
3. Anatomical (T2w)        → N4, skull strip, segment, build templates, register
4. Other Modalities        → DTI, fMRI, MSME (each registers directly to template)
   MR Spectroscopy         → reads raw Bruker, not BIDS; self-contained under mrs/
5. Analysis (voxelwise)    → TBSS, VBM, voxelwise fMRI (fALFF, ReHo)
   Decoding                → ROI, searchlight and whole-brain, folds grouped by animal
6. Network (ROI-based)     → ROI extraction, CovNet, classification, regression, MCCA
7. Reporting               → Unified dashboard across all analysis types
```

### Normalization Strategy

All analysis is performed in SIGMA atlas space. Subject data is warped **to** SIGMA (not labels to subjects):

```
Subject native → Subject T2w → Cohort Template → SIGMA Atlas
                    Affine/Rigid      SyN              SyN
```

## Quick Start

### 1. Initialize a Study

```bash
uv run python scripts/init_study.py /path/to/study \
    --name "My Study" --code mystudy \
    --bids-root /path/to/bids \
    --sigma-atlas /path/to/SIGMA_scaled \
    --validate-workflows
```

`--species mouse` selects the mouse profile (use `--no-atlas`: the SIGMA study-space setup is
rat-only). This creates the directory structure, generates `config.yaml` holding only this
study's settings (name, species, paths, atlas), sets up the study-space SIGMA atlas, and
discovers available BIDS data:

```
{study_root}/
├── config.yaml                  # Study settings only; defaults + species profile supply the rest
├── atlas/SIGMA_study_space/     # SIGMA reoriented to study acquisition orientation
├── raw/bids/                    # BIDS data
├── derivatives/                 # Preprocessed outputs (per subject/session)
├── templates/                   # Age-specific templates
├── transforms/                  # Cross-modal transforms
├── analysis/                    # Voxelwise group analyses (TBSS, VBM, fMRI)
├── network/                     # ROI-based analyses (covnet, classification, MCCA)
├── qc/                          # Quality control reports
└── work/                        # Temporary files (deletable)
```

### 2. Convert Bruker Data

```bash
# Config-driven Bruker -> BIDS (raw/bids roots + session regex live in config.yaml;
# --raw/--bids override). Add --dry-run to preview discovered sessions first.
neurofaune bids --config config.yaml
```

---

## Preprocess

All preprocessing scripts live in `scripts/` and use library code from `neurofaune/preprocess/`. Each modality has a batch script that discovers BIDS data and processes all subjects.

### Template Building

Age-specific templates are built from a subset of subjects and used for group-level normalization:

```bash
# Select and preprocess template subjects.
# NOTE: takes no arguments — it reads paths from configs/bpa_rat_example.yaml,
# which no longer ships with the repo, and hardcodes cohorts p30/p60/p90 and a
# sub-Rat* subject glob. Point it at your own config before use.
uv run python scripts/batch_preprocess_for_templates.py

# Build ANTs templates — both --cohort (singular) and --modality are REQUIRED.
uv run python scripts/build_templates.py \
    --config config.yaml --cohort p60 --modality anat

# ...or every cohort in one invocation:
uv run python scripts/build_templates.py \
    --config config.yaml --cohort all --modality anat
```

### Anatomical (T2w)

N4 bias correction, two-pass Atropos+BET skull stripping, tissue segmentation (GM/WM/CSF), optional 3D-to-2D resampling, registration to age-matched template (ANTs SyN). 3D isotropic acquisitions are automatically detected and resampled to standard 2D geometry.

```bash
# bids_dir and output_dir are POSITIONAL and required, even with --config.
uv run python scripts/batch_preprocess_anat.py \
    /path/to/bids /path/to/study --config config.yaml
```

**Atlas-guided mask refinement.** A second skull-strip pass re-draws the brain
boundary from the atlas and the unstripped T2w
(`anatomical.skull_strip.refine.method: atlas_iterative`, on by default; set `none` to
disable). It runs in **phase 0, before any template is built**: each first-pass T2w is
registered straight to SIGMA (`transforms/<sub>/<ses>/<sub>_<ses>_T2w_to_SIGMA_seed_*`,
fixed image per `refine.seed_template`), and the parcellation pulled back through that
seed guides the refinement. `refine.apply: true` (the default) replaces
`desc-brain_mask` (the original is kept as `desc-initialbrain_mask`) and re-strips
`desc-skullstrip`/`desc-preproc_T2w`, so the templates are built from the refined
brains. Templates built from first-pass strips carry the non-brain tissue the
refinement removes, and every subject then registers to that target. With
`apply: false` it only writes `desc-refinedbrain_mask` for review, and the templates
come from the first-pass brains. Tissue probsegs still come
from the first-pass mask. QC table and outline montages: `qc/mask_refinement/{cohort}/`.

```bash
# fresh study, before templates (what phase 0 runs):
uv run python scripts/refine_brain_masks.py --config config.yaml --seeded [--no-apply]
# an already registered study, through its template chain:
uv run python scripts/refine_brain_masks.py --config config.yaml [--no-apply]
```

### Diffusion (DTI)

5D-to-4D conversion, intensity normalization, skull stripping, GPU-accelerated eddy correction with slice padding, DTI tensor fitting (FA, MD, AD, RD), FA-to-T2w registration (ANTs affine).

```bash
uv run python scripts/batch_preprocess_dwi.py --config config.yaml \
    --bids-root /path/to/bids --output-root /path/to/study
```

### Functional (fMRI)

Volume discarding, adaptive skull stripping, motion correction (MCFLIRT), ICA denoising (MELODIC), spatial smoothing, temporal bandpass filtering, confound extraction (24 motion + aCompCor), BOLD-to-T2w registration.

```bash
# Takes no positional arguments — paths are given as flags.
uv run python scripts/batch_preprocess_func.py \
    --bids-root /path/to/bids --output-root /path/to/study --config config.yaml
```

### MSME T2 Mapping

Skull stripping, NNLS-based T2 fitting, Myelin Water Fraction (MWF) and compartment analysis, MSME-to-T2w registration.

```bash
# Takes no positional arguments — paths are given as flags.
uv run python scripts/batch_preprocess_msme.py \
    --bids-root /path/to/bids --output-root /path/to/study --config config.yaml
```

### MR Spectroscopy (single-voxel PRESS)

Bruker PRESS to quantified metabolite concentrations: conversion, coil
combination, shot alignment, eddy-current correction, basis-set fitting,
water-scaled quantification with measured tissue fractions, and QC.

```bash
# see which PRESS scan is selected per session, and what anatomy is available
neurofaune mrs /path/to/bruker /path/to/study/mrs --config config.yaml --dry-run

neurofaune mrs /path/to/bruker /path/to/study/mrs \
    --config config.yaml \
    --derivatives /path/to/study/preprocessing/derivatives \
    --basis /path/to/basis/gamma_press_te20_7t_v1 --n-jobs 4
```

The batch is part of the installed package (`neurofaune.preprocess.workflows.mrs_batch`),
so a study that pins neurofaune pins it too. `scripts/batch_preprocess_mrs.py` takes the
same arguments (`--subjects a b` where the command takes `--subject a --subject b`) and is
kept for existing callers; run from a checkout, it uses the checkout's code.

Two things differ from the other modalities. It reads the **raw Bruker tree
rather than BIDS**, because `spec2nii` cannot read ParaVision 360.3 SVS data —
PV-360 no longer writes the TopSpin-style `fid`, and `brukerapi` rejects the
`rawdata.job0` that replaced it — so spectroscopy is never converted during
BIDS-ification and neurofaune ships its own reader. And its outputs are
**self-contained** rather than living under `derivatives/`:

```
{study}/mrs/{sub}/{ses}/      NIfTI-MRS, voxel mask, tissue fractions, preproc/, fit/
                              {sub}_{ses}_metabolites.csv    tidy per-session results
                              {sub}_{ses}_fit-curves.csv      ppm, data, fit, baseline, residual
                              {sub}_{ses}_fit-metabolites.csv ppm + one column per metabolite
                              {sub}_{ses}_mm-areas.csv        upfield MM/lipid band areas
                              {sub}_{ses}_mm-envelope.csv     MM spline + its anchor line
{study}/mrs/qc/{sub}/{ses}/   QC report, voxel-placement overlay, CRLB chart
{study}/mrs/logs/             batch summaries, failure tracebacks
{study}/mrs/index.html        study QC index: sortable, links every report
{study}/mrs/mrs_metabolites_long.csv    combined table for group analysis
```

No conda environment is needed — FSL 6.0.7+ bundles `fsl_mrs`, and the workflow
shells out to it as the other modalities do for BET and ANTs. Point
`spectroscopy.fsl_bin` elsewhere to use a different build.

`--derivatives` supplies the T2w segmentation used to measure the voxel's
GM/WM/CSF content. Without it the workflow assumes fractions, which affects
water-scaled concentrations but not ratios to creatine.

#### Configuration

| key | default | |
|---|---|---|
| `basis` | — | FSL-MRS basis directory (required) |
| `fsl_bin` | `$FSLDIR/bin` | where to find `fsl_mrs` |
| `prefer_raw` | `true` | read `rawdata.job0`, keeping coils and averages |
| `preproc` | `internal` | or `fsl_mrs_preproc` for the stock chain |
| `align_window` | `32` | shots per alignment window; `0` disables |
| `remove_outliers` | `true` | drop averages unlike the rest |
| `remove_water` | `false` | HLSVD; also applied automatically as a retry |
| `phase_method` | `search` | or `tcr` |
| `fitter` | `fsl_mrs` | or `lcmodel` |
| `lcmodel.basis` / `.bin` / `.license` | — | LCModel `.basis` file, binary, licence |
| `export_curves` | `true` | write plottable CSVs alongside the HTML report |
| `ppmlim` | `[0.2, 4.2]` | fit range |
| `baseline` | `poly,4` | higher order compensates for a basis without MM |
| `metab_groups` | `["NAA"]` | separate lineshape groups |
| `free_shift` | `true` | let the fit find peak positions |
| `internal_ref` | `["Cr","PCr"]` | falls back to NAA if it fits to zero |
| `combine` | NAA+NAAG etc. | metabolites reported as sums |
| `target_structure` | `null` | e.g. `hippocamp` — enables the placement check |
| `atlas_labels` | SIGMA labels CSV | label table for that check |

#### Preprocessing

`spectroscopy.preproc` selects `internal` (default) or `fsl_mrs_preproc`. Both
do coil combination, windowed alignment, outlier removal, averaging and
eddy-current correction; they differ in how they finish.

The stock pipeline ends with `shift_to_reference` and `phase_correct`, which
both take `argmax(|spectrum|)` in a hardcoded 2.9–3.1 ppm window and move that
point to 3.027 ppm. When the wrong point wins, the spectrum is displaced and
arbitrarily phased and nothing can be fit. On cuprizone data that cost 6–7 of
53 sessions, and the window is not adjustable from the command line.

The `internal` chain drops `shift_to_reference` — the converter has already
referenced the spectrum (below) — but **keeps** zero-order phasing, since
leaving phase to `fsl_mrs` as a free parameter costs about 30% of the fitted
SNR. `phase_method` selects how:

- `search` (default) scans the full ±180° circle, scoring the whole 0.5–4.2 ppm
  band for absorptive character. Covering the whole circle matters: `fsl_mrs`
  fits phase by local descent from zero with concentrations bounded
  non-negative, so a spectrum near 180° out cannot be recovered — the
  metabolites simply go to zero. Against phasing on tCr alone it was equal or
  better on all 53 sessions, six improved by 16–107%.
- `tcr` phases on the creatine peak over 2.95–3.10 ppm.

A session the fitter declines is retried with HLSVD water removal, then
reported as `unquantifiable` rather than counted as a failure, with its
preprocessed data left on disk. HLSVD is not the default because it costs SNR
on sessions that do not need it.

#### Frequency referencing

`fsl_mrs_preproc`'s window search assumes tCr is already near 3.027 ppm, and
nothing upstream guarantees that — its alignment step aligns the shots to each
other, not to an absolute chemical shift. So the converter references the
spectrum itself: water to its true shift from the unsuppressed reference, then
tCr onto 3.027. Across 52 sessions that moved tCr from 2.939 ± 0.012 — worst
case 0.019 ppm from falling out of the window — to 3.0269 ± 0.0007.

The tCr search window is deliberately wide (2.7–3.4 ppm), which is safe because
the result is cross-checked against NAA: the two singlets are a fixed 1.019 ppm
apart, so a misidentified peak is caught and the session falls back to water
referencing. Measured separation was 1.0212 ± 0.0010 with no failures.

#### Voxel localisation

Locating the voxel on the T2w is affine composition, as in human MRS. Bruker
writes the DICOM-equivalent geometry in `pdata/*/visu_pars`
(`VisuCoreOrientation`, `VisuCorePosition`, `VisuCoreExtent`), which defines
the index-to-world affine outright — signs and axis order included. A
parameter-reconstructed mapping survives only as a fallback when `visu_pars` is
unusable.

One piece is irreducible. A PRESS scan's `visu_pars` has `VisuCoreDim = 1` and
no spatial fields, so the voxel exists only in gradient coordinates while
images are in subject coordinates. The two differ by a signed permutation set
by `VisuSubjectPosition`, and it cannot be recovered from the files: with a
square FOV and the slice package at isocentre — 47 of 50 cuprizone sessions —
every candidate rotation reproduces the geometry equally well. It is therefore
calibrated once per subject position and validated (`Head_Supine` →
`diag(1,-1,-1)`, 71.2% mean hippocampal overlap against 32.7% for the next best
candidate), cross-checked per scan by requiring the gradient axes to align with
the image axes, and an unknown subject position raises rather than guesses.

**Check placement automatically.** Set `spectroscopy.target_structure` (a
substring matched against the atlas label table, e.g. `hippocamp`) and every
session is scored against the structure the voxel was aimed at, using the
parcellation anatomical preprocessing warps into subject space. The score lands
in the QC metrics, gates `overall_pass`, and gets a column in the study index.

This is worth enabling on every study, because a wrong geometry convention is
otherwise silent: the spectrum still fits and the concentrations still look
physiological — only the tissue fractions are wrong. Three sign errors were
found this way during development, each invisible on the majority of sessions
because the error was proportional to an offset that is zero for most
acquisitions (an unrotated voxel, a voxel at isocentre, an un-offset slice
package). A spot check on one session cannot find those; a score across a study
can. `read_anat_geometry` additionally warns on acquisitions outside what has
been validated — non-axial slices, 3D acquisitions, multiple slice packages, a
non-zero phase offset, or an unvalidated `RECO_transposition`.

#### Fitting, figures, and the macromolecule caveat

`spectroscopy.fitter` selects `fsl_mrs` (default) or `lcmodel`. LCModel needs
`spectroscopy.lcmodel.basis` — a `.basis` file, not the JSON directory
`spectroscopy.basis` points at.

`fsl_mrs` writes an interactive HTML report and a summary PNG but no fit curves
as data, so `export_curves` additionally writes `*_fit-curves.csv` and
`*_fit-metabolites.csv`: real-valued spectra over the fit range, so a figure
with the fit, baseline, residual and individual metabolite traces is a plain
matplotlib call over two CSVs.

LCModel is worth running as an independent check — same basis, same
preprocessed FID, different implementation, so agreement validates the whole
chain rather than just the fit. On cuprizone data the two agreed closely on the
major ratios (NAA+NAAG 1.25 vs 1.28, Glu 1.25 vs 1.26, GPC+PCh 0.188 vs 0.188
against tCr) while LCModel reported lower CRLBs and fit sessions `fsl_mrs`
could not.

They are **not interchangeable within an analysis**, because they treat
macromolecules differently. LCModel simulates 13 MM/lipid components at analysis
time (`NSIMUL`) with priors on their shifts, widths and concentration ratios;
these are never in the `.basis` file, so this is not something the JSON
conversion loses. On cuprizone data it fits MM09 at 1.17 relative to tCr,
comparable to NAA. FSL-MRS has no equivalent and pushes that signal into the
polynomial baseline.

Both adding FSL-MRS's default MM peaks and transcribing LCModel's `CHSIMU`
parameters were tested and rejected — the first made agreement slightly worse,
the second produced degenerate fits, because in LCModel the peaks only work
alongside constraint machinery FSL-MRS cannot express. A correct MM basis has
to be *measured*, with a metabolite-nulled acquisition; it cannot be simulated,
since MM is not a spin system. Until then, treat metabolites under the MM
resonances with more caution than NAA, tCr, Glu and Ins. The evidence is written
up in `mrs/basis/README.md` in the study tree (outside this repo).

#### Macromolecule areas, measured after the fit

What *can* be recovered without an MM basis is measured post hoc, by
`quantify_mm` (on by default; needs `export_curves`). It runs after the
metabolite fit and never feeds back into it, which is precisely why it is safe
— the failures above all came from letting MM components compete with the
baseline *during* fitting.

Because `fit` is metabolites plus baseline, the metabolite-free spectrum is
`residual + baseline`. Adding the baseline back is the point, not an oversight:
with an MM-free basis, the polynomial is where the MM signal went. A cubic
spline through that recovers the upfield envelope, where the basis is nearly
empty (lactate and alanine are its only occupants and both are subtracted).

Areas are measured against a line through MM-poor flank windows, not against
zero. A pedestal of about −0.15 runs the full width of the spectrum — present
even with the baseline switched off entirely — and integrating from zero gave
negative areas and a mean CV of 34% across baseline orders. Anchoring fixes
that, at the cost of a stated convention: areas are relative to the 1.55–1.80
ppm level.

The criterion for whether a band means anything needs no second fitting
package. The area is measured partly *from* the polynomial, so the failure mode
is that it reports the polynomial — in which case changing the baseline order
changes the answer. Across four sessions and baseline orders `poly,2`–`poly,5`:

Measured on all 92 sessions of the full study; baseline CV from 4 sessions
fitted at `poly,2`–`poly,5`:

| band | window | median /tCr | baseline CV | between-session CV | negative | verdict |
|------|--------|-------------|-------------|--------------------|----------|---------|
| MM09 | 0.70–0.95 | 0.763 | 4.7% | 19.5% | 0% | measurable |
| MM12 | 1.10–1.40 | 0.290 | 44% | 36.5% | 0% | `provisional` |
| MM14 | — | −0.020 | 88% | 138% | 78% | **not reported** |
| MM17 | — | 0.006 | — | 92% | 14% | **not reported** |

Those are two different quantities. Baseline CV is stability of one session
under a changed fit; between-session CV is spread across animals, mixing real
biology with measurement error. On the same sessions the metabolites give
between-session CVs of 8.1% (Glu+Gln), 8.8% (NAA+NAAG), 18.9% (GSH), 24.3%
(Tau) — so MM09 sits alongside GSH: usable, but needing larger groups than NAA
to detect an effect of a given size.

Whether MM14 and MM17 are unreportable because of the *data* or because of
where the anchor sits was tested directly, on 87 sessions across four zero
references (both flanks sloped/flat, upfield flank only sloped/flat). Dropping
the upper flank does free MM17 to be non-zero — and it is still negative in 26%
of sessions with a 184% robust CV. MM14 is negative in 39–86% under every
variant. MM09 is nearly indifferent to the choice (median 0.566–0.577, never
negative). The default is kept.

Plotting the envelope (`plot_mm_envelope`, included in the QC report) turned up
something the numbers alone hid: a systematic negative trough at 0.95–1.10 ppm
in every session, just downfield of the MM09 peak. MM09 therefore ends at 0.95
rather than the conventional 1.10 — the usual window integrates straight
through it and subtracts real signal. Narrowing took MM09's baseline-order CV
from 7.6% to 5.2%.

**The trough is the dispersion lobe of the MM09 resonance.** Fitting the
metabolite-free spectrum over 0.60–1.35 ppm with a single complex Lorentzian of
free phase explains the peak and the trough *together*. Across all 92 sessions
it converges every time, improves the RMS by a median 21%, and returns a
negative angle in 92 of 92 (median −59.5°, 5th–95th −71° to −44°). The centre
lands at 0.887 ppm with a 1.5% CV — MM09, not a noise excursion — and the angle
is the same in every cohort (−58.8° to −61.0°), so it is systematic rather than
biological or batch-specific.

Three alternatives were tested and ruled out rather than assumed:

- **Not metabolite over-subtraction** — the model peaks at 0.23 there against a
  −0.76 trough, and the excursion is in the raw data.
- **Not eddy-current correction** — running the production chain with
  `--no-ecc` leaves it in place, and makes one of three sessions twice as bad.
- **Not a global zero-order phase** — rotating the whole spectrum trades the
  trough against the peak (MM09 drops 20–46% to flatten it), because the offset
  is *differential*, between MM and metabolites, not global.

**Mechanism: residual group delay, supported but not proven.** A delay of *d*
dwell periods is a linear phase ramp, separating two resonances *f* Hz apart by
360·*f*·*d*·dwell degrees. MM09 and tCr are 643 Hz apart at 300.4 MHz with a
300 µs dwell → 69.4°/dwell, so −59.5° implies ≈0.86 of a dwell.

Tested directly by perturbing the converter's resolved delay and re-running the
real chain. The phase responds strongly and monotonically and extrapolates to
zero at −0.5 to −1.1 dwell, consistent with that 0.86. But the coefficient did
not pin down: 61–70°/dwell in the production configuration (matching the
predicted 69.4) versus 142–151°/dwell with the zero-order phase search
disabled, where the two setups should differ by a constant, not a slope — and
that second run had points railed at the fit's ±180° bound. Well-supported in
direction and magnitude; unproven in detail.

If confirmed it would matter less than it sounds: `fsl_mrs` fits Phi0 and Phi1,
so a residual delay is largely absorbed for the *metabolites* — which is why
concentrations look fine and nothing else flagged it. Macromolecules aren't in
the model, so they keep it.

Practically, band areas are absorption-mode projections of a signal ~59° out of
phase, capturing roughly cos(59°) ≈ 0.5 of the MM09 amplitude. `fit_mm_lineshape`
recovers the rest (`*_mm-lineshape.csv`), and **both are reported, because
neither dominates**:

| measure | median /tCr | baseline-order CV | between-session CV |
|---|---|---|---|
| band integral | 0.763 | 1.5% | 19.5% |
| phase-corrected | 1.341 | 1.7% | 21.2% |

Estimating the phase per session costs a little precision, so the band integral
is marginally better for group contrasts and the corrected area is the better
estimate of absolute MM content. That choice belongs to the analysis.

MM12 is noise-limited rather than trough-limited (narrowing makes it worse,
44% → 60% → 88%), so it keeps the conventional window and its flag.

Only MM09 is claimed. MM14 and MM17 are omitted rather than emitted as numbers
that look like measurements; MM17 also defines the upper anchor and would be
zero by construction.

These are **area ratios, not concentrations**: no MM relaxation correction is
applied, and at TE 20 ms an unknown fraction of the MM signal has already
decayed. Nor can this separate macromolecules from instrumental baseline roll —
the polynomial absorbed both. It measures the one resonance that survives
without a metabolite-nulled acquisition; it does not replace one.

**The creatine denominator is the tCr methyl singlet, not the whole spectrum.**
Integrating the modelled creatine across the full fit range makes the reference
report *phase* rather than amplitude, because a wide-range integral of a real
spectrum is dominated by the t=0 value of its FID. Five of 92 sessions
collapsed that way — one to a **negative** area, returning −11.7 /tCr from an
ordinary MM area of 0.18 — while their fitted creatine amplitudes were normal
(Cr+PCr 0.201 against a 0.252 median), their Cr/NAA ratios were normal, and all
five passed SNR, linewidth and placement QC. They were not bad sessions; the
denominator was bad.

Restricting the reference to 2.90–3.15 ppm fixes it on every count: the
reference is never non-positive (min 0.131 vs −0.016), MM09's between-session
CV falls from 247% to 19.5%, its baseline-order CV from 5.2% to 4.7%, and no
session needs excluding. `check_reference` remains as a safety net — it rejects
a non-positive reference, or one where creatine holds under 50% of the modelled
signal in its own window (observed 0.795–2.94, median 0.998) — and fires on
none of the 92. A refused session gets a finite `area`, a `NaN` ratio and
`mm_reference_ok: false` in QC, never a plausible wrong number.

Outputs are `{sub}_{ses}_mm-areas.csv` (band, area, area_per_tcr, ppm limits,
provisional flag) and `{sub}_{ses}_mm-envelope.csv` (ppm, signal, envelope,
anchor). The QC report plots them, and validated band areas are added to the
per-session QC metrics as `mm_mm09_per_tcr`; provisional bands stay in the CSV
and the figure, where their flag travels with them.
Configured by `spectroscopy.quantify_mm`, `mm_range`, `mm_knot_spacing` and
`mm_flanks`.

### Resting-State Metrics

Individual scripts for each resting-state metric (run after functional preprocessing):

```bash
# fALFF (fractional ALFF) — from unfiltered regressed BOLD
uv run python scripts/batch_falff_analysis.py --config config.yaml --n-workers 6

# ReHo (Regional Homogeneity) — from bandpass-filtered BOLD
uv run python scripts/batch_reho_analysis.py --config config.yaml --n-workers 6
```

All support `--dry-run`, `--subjects sub-Rat49 sub-Rat50`, `--force`, and `--skip-sigma`.

### Cross-Modal Registration

Standalone registration scripts for individual modality-to-template steps:

```bash
# DWI → SIGMA (preferred): FA → cohort template → SIGMA in one pass.
uv run python scripts/batch_register_dwi.py --study-root /path/to/study --n-cores 4

# These take --study-root (not --config) and derive the rest from the study tree.
# All support --dry-run and --force; all but the last also take --n-cores.
# FA→T2w is the older chain; prefer batch_register_dwi.py for new work.
uv run python scripts/batch_register_fa_to_t2w.py        --study-root /path/to/study
uv run python scripts/batch_register_fa_to_template.py   --study-root /path/to/study
uv run python scripts/batch_register_bold_to_t2w.py      --study-root /path/to/study
uv run python scripts/batch_register_bold_to_template.py --study-root /path/to/study
uv run python scripts/batch_register_msme.py             --study-root /path/to/study
uv run python scripts/batch_warp_bold_to_sigma.py        --study-root /path/to/study
```

### Quality Control

```bash
# Batch QC summary with outlier detection.
# study_root is POSITIONAL; --modality takes ONE of {dwi,anat,func,msme,all}.
uv run python scripts/generate_batch_qc.py /path/to/study --modality all

# Restrict to specific subjects, or change the outlier threshold:
uv run python scripts/generate_batch_qc.py /path/to/study \
    --modality dwi --subjects sub-Rat49 sub-Rat50 --z-threshold 3.0

# Skull stripping QC montages (study_root also positional)
uv run python scripts/batch_skull_strip_qc.py /path/to/study --modality anat
```

---

## Network

ROI-based analyses that operate in SIGMA atlas space. Outputs are organized under `{study_root}/network/` with subdirectories per analysis type and modality.

### ROI Extraction

Extract mean metric values (FA, MD, T2, etc.) per SIGMA atlas region across all subjects:

```bash
uv run python scripts/extract_roi_means.py \
    --derivatives-dir /path/to/study/derivatives \
    --parcellation /path/to/study/atlas/SIGMA_study_space/SIGMA_InVivo_Anatomical_Brain_Atlas.nii.gz \
    --labels-csv /path/to/atlases/SIGMA/SIGMA_InVivo_Anatomical_Brain_Atlas_Labels.csv \
    --study-tracker /path/to/tracker.csv \
    --modality dwi --metrics FA MD AD RD \
    --output-dir /path/to/study/network/roi
```

Produces wide and long CSVs with per-region and per-territory means (234 regions, 11 territories).

```python
from neurofaune.network.roi_extraction import extract_all_subjects, to_long_format

wide_by_metric = extract_all_subjects(
    derivatives_dir, parcellation_path, labels_csv_path,
    modality="dwi", metrics=["FA", "MD"],
)
fa_wide = wide_by_metric["FA"]
# Optional tidy form: to_long_format(fa_wide, labels_df, metric_name="FA")
```

### Functional Connectivity

ROI-to-ROI Pearson correlation from SIGMA-space BOLD timeseries with Fisher z-transform:

```bash
uv run python scripts/batch_fc_analysis.py --config config.yaml --n-workers 6
```

```python
from neurofaune.network.functional import extract_roi_timeseries, compute_fc_matrix

timeseries, labels = extract_roi_timeseries(bold_4d, atlas, mask=brain_mask)
fc_matrix = compute_fc_matrix(timeseries)  # Pearson r → Fisher z
```

### Covariance Network Analysis (CovNet)

Builds Spearman correlation matrices per experimental group and compares them using network distance tests (absolute and relative), NBS with post-hoc characterization, graph theory, and territory-level analysis.

**Primary interface** is the Python API. Paths are derived from `config.yaml`:

```python
from pathlib import Path
from neurofaune.network.covnet import CovNetAnalysis

# Prepare and run a single metric
analysis = CovNetAnalysis.prepare(
    config_path=Path("/path/to/config.yaml"),
    modality="dwi", metric="FA",
    sex="M",       # optional: sex-stratified analysis
    force=True,    # overwrite existing results
)
analysis.save()
analysis.run_abs_distance(n_perm=1000)      # Mantel, Frobenius, spectral
analysis.run_rel_distance(n_perm=5000)      # shift relative to reference
analysis.run_nbs(n_perm=1000, posthoc=True) # NBS + edge direction + characterization
analysis.run_graph_metrics(n_perm=1000)     # clustering, centrality, small-worldness
analysis.run_territory()                    # Fisher z + FDR at territory level
```

Each `run_*()` method checks for existing results and errors unless `force=True`, preventing accidental overwrites or ambiguous mixed results.

**Example CLI scripts** in `scripts/` demonstrate usage but are not the primary interface. Each study should create its own wrapper scripts:

```bash
# Example: run absolute distance for all DTI metrics
uv run python scripts/run_covnet_abs_distance.py \
    --config /path/to/config.yaml \
    --modality dwi --metrics FA MD AD RD \
    --n-permutations 1000 --n-workers 4 --force
```

**Config requirements** — add network paths to your `config.yaml`:
```yaml
paths:
  network:
    roi: ${paths.study_root}/network/roi
    covnet: ${paths.study_root}/network/covnet
```

**Cohorts** are read from the data. `CovNetAnalysis.prepare(cohorts=[...])` restricts
the analysis; the default keeps every cohort present except `ses-unknown`, and an
empty result raises rather than returning no groups. Pass `cohort_order=` when the
timepoint names do not sort chronologically — cross-timepoint comparisons use that
order to decide which cohort is "earlier".

### Structural Covariance Networks

The same machinery run on morphometry instead of a metric mean: correlate regional
*volumes* across subjects within a group, then compare the resulting networks.
`scripts/run_covnet_morphometry.py` bridges `extract_morphometry.py` to CovNet.

```bash
# 1. volumes (see "Composite morphometry" above)
uv run python scripts/extract_morphometry.py \
    --derivatives-dir /path/to/derivatives \
    --parcellation /path/to/SIGMA_study_space/..._Atlas.nii.gz \
    --labels-csv /path/to/SIGMA_..._Labels.csv \
    --voxel-scale 10 --output-dir /path/to/network/morphometry

# 2. structural covariance
uv run python scripts/run_covnet_morphometry.py \
    --morphometry-dir /path/to/network/morphometry \
    --study-tracker /path/to/study_tracker.csv \
    --config /path/to/config.yaml \
    --exclusion-csv /path/to/exclusions/anat_exclusions.csv \
    --tests abs-distance graph --n-perm 5000 --force
```

Two defaults are deliberate and worth understanding before overriding them:

- **`--normalise residual`.** Regional volumes all scale with the animal, so a
  covariance matrix built from raw volumes is dominated by one global size factor
  and nearly every edge comes out strongly positive. Each node is regressed on
  total brain volume, sex and cohort, and the residuals are correlated.
  `--normalise proportion` divides by total brain volume instead; `--normalise none`
  exists so the inflation can be demonstrated rather than asserted.
- **`--nodes structures`**, not the 234 regions. Every edge is a correlation
  *across subjects within one group*, so the sample size is the group size, not the
  session count. At region level with n≈10–12 per cell the matrix is noise.
  `--nodes regions --bilateral` halves the node count and is the next step up; full
  unilateral region-level SCN needs a much larger cohort.

Nodes that nest inside one another are pruned automatically, using the label sets
`extract_morphometry.py` writes to `structure_labels.json`: `subcortical` contains
hippocampus/amygdala/thalamus/striatum, `fiber_tracts` contains the named tracts,
and `cerebellum_any` is the sum of its own GM/WM split — edges between a structure
and its own parts are high because of the label sets, not the anatomy. Where a
structure carries both a weighted and an unweighted measure, the aseg convention
decides: a GM/WM split survives and loses its sum, a discrete nucleus keeps its
total. On the SIGMA InVivo group file this leaves 12 nodes. `--allow-nested` keeps
everything; every drop is logged with its reason.

Phenotype comes from either `--participants` (a BIDS `participants.tsv`; the
`--group-col` column becomes the grouping factor) or `--study-tracker` (the bpa-rat
`irc.ID`/`dose.level` CSV).

`--nodes thickness` uses the plane-restricted cortical thickness and inherits its
exploratory status. `--export-only` writes the CovNet input table and a provenance
JSON without running any test, which is the right first step on a new study.

### Edge Regression

Edge-level regression testing whether pairwise ROI co-variation scales with a continuous covariate (e.g. log-AUC). Uses NBS-style component extraction with permutation FWER correction. This is appropriate **only for continuous targets** — for categorical group comparisons, use NBS instead. Results are saved under `network/edge_regression/`, separate from CovNet.

```bash
uv run python scripts/run_edge_regression.py \
    --roi-dir /path/to/network/roi \
    --output-dir /path/to/network/edge_regression \
    --modality dwi --metrics FA MD AD RD \
    --exclusion-csv /path/to/exclusions.csv \
    --target log_auc --auc-csv /path/to/auc_lookup.csv \
    --n-permutations 1000 --seed 42
```

### Classification

PERMANOVA, PCA, LDA, and a linear SVM over every dose group on the decoding harness: one animal out, labels permuted between animals, balanced accuracy against chance (1 / number of groups), and imputation, scaling and PCA fitted inside each fold. The default `all` feature set uses all individual L/R ROIs (~234 features) with PCA keeping 95% of the variance in each training fold. Model weights are mapped back to ROI space via weight inversion (`coef_ @ pca.components_`, one fit on every row, display only) and visualized grouped by atlas territory. Each run also writes a results folder (`tests.csv`, `analysis.json`) in its `classification/` directory. Pooled cohorts are accepted by the SVM; PERMANOVA and MANOVA permute rows, so on a pooled table they are not run and the summary says why.

```bash
uv run python scripts/run_classification_analysis.py \
    --roi-dir /path/to/network/roi \
    --output-dir /path/to/network/classification/dwi \
    --metrics FA MD AD RD \
    --feature-sets all \
    --atlas-labels /path/to/SIGMA_Labels.csv \
    --n-permutations 5000
```

Feature sets: `all` (default, all L/R ROIs + PCA), `bilateral` (bilateral-averaged ~50 features), `territory` (coarse aggregates ~15 features).

### Regression

Dose-response regression with SVR, Ridge, and PLS, on the decoding harness like classification (one animal out, target permuted between animals, in-fold PCA, weight inversion, a results folder in `regression/`). Supports both ordinal dose groups (`--target dose`, default) and continuous pharmacokinetic exposure (`--target auc`) as the target variable. AUC values are session-matched from the ROI wide CSVs, so they differ between an animal's sessions: run one cohort at a time (a pooled AUC run is refused).

```bash
# Ordinal dose-response (default)
uv run python scripts/run_regression_analysis.py \
    --roi-dir /path/to/network/roi \
    --output-dir /path/to/network/regression/dwi \
    --metrics FA MD AD RD \
    --feature-sets all \
    --atlas-labels /path/to/SIGMA_Labels.csv \
    --n-permutations 5000

# Continuous AUC target
uv run python scripts/run_regression_analysis.py \
    --roi-dir /path/to/network/roi \
    --output-dir /path/to/network/regression_auc/dwi \
    --metrics FA MD AD RD \
    --feature-sets all --target auc \
    --atlas-labels /path/to/SIGMA_Labels.csv \
    --n-permutations 5000
```

### MCCA (Multiset Canonical Correlation Analysis)

Cross-modality integration that finds linear combinations of ROI features maximizing correlation across modality views. Uses regularized generalized eigenvalue decomposition with Ledoit-Wolf shrinkage and PCA dimensionality reduction for fast permutation testing. Supports `--target auc` for continuous AUC-based dose-response association.

```bash
uv run python scripts/run_mcca_analysis.py \
    --roi-dir /path/to/network/roi \
    --output-dir /path/to/network/mcca \
    --views dwi:FA,MD,AD,RD msme:MWF,IWF,CSFF,T2 func:fALFF,ReHo,ALFF \
    --feature-sets bilateral \
    --n-components 5 \
    --regs lw \
    --n-permutations 5000 --seed 42

# With continuous AUC target
uv run python scripts/run_mcca_analysis.py \
    --roi-dir /path/to/network/roi \
    --output-dir /path/to/network/mcca_auc \
    --views dwi:FA,MD,AD,RD msme:MWF,IWF,CSFF,T2 func:fALFF,ReHo,ALFF \
    --feature-sets bilateral --target auc \
    --n-components 5 --regs lw --n-permutations 5000
```

Per cohort (pooled, p30, p60, p90), the pipeline runs:
1. Load and intersect subjects across all views (bilateral ROIs, z-scored per view)
2. Fit regularized MCCA via generalized eigenvalue problem
3. Permutation test for significance of canonical correlations (5000 perms)
4. Dose-response association (Spearman correlation with ordinal dose or continuous AUC per canonical variate)
5. PERMANOVA on MCCA score space (group separability)
6. Generate visualizations (canonical correlations, score scatter plots, loading heatmaps, null distributions)

```python
from neurofaune.network.mcca import load_multiview_data, run_mcca, permutation_test_mcca

Xs, view_names, feature_names, metadata = load_multiview_data(
    roi_dir, views={"dwi": ["FA", "MD"], "msme": ["MWF", "T2"]},
    feature_set="bilateral",
)
result = run_mcca(Xs, n_components=5, regs="lw")
perm = permutation_test_mcca(Xs, result.canonical_correlations, n_permutations=5000)
```

---

## Analysis

Voxel-wise group-level statistical analysis tools in `neurofaune/analysis/`. All operate on data already warped to SIGMA atlas space.

### TBSS (Tract-Based Spatial Statistics)

WM-skeleton voxel-wise analysis for DTI and MSME metrics using FSL randomise with 2D TFCE:

```bash
# Prepare TBSS skeleton (DTI)
uv run python -m neurofaune.analysis.tbss.prepare_tbss --config config.yaml \
    --output-dir /path/to/analysis/tbss/dwi

# Prepare designs (group contrasts + dose-response).
# These scripts import DesignHelper from neuroaider (see Prerequisites).
uv run python scripts/prepare_tbss_designs.py \
    --study-tracker /path/to/tracker.csv \
    --tbss-dir /path/to/analysis/tbss/dwi \
    --output-dir /path/to/analysis/tbss/dwi/designs
uv run python scripts/prepare_tbss_dose_response_designs.py \
    --study-tracker /path/to/tracker.csv \
    --tbss-dir /path/to/analysis/tbss/dwi \
    --output-dir /path/to/analysis/tbss/dwi/designs

# AUC dose-response designs (continuous pharmacokinetic exposure)
uv run python scripts/prepare_tbss_dose_response_designs.py \
    --study-tracker /path/to/tracker.csv \
    --tbss-dir /path/to/analysis/tbss/dwi \
    --output-dir /path/to/analysis/tbss/dwi/designs \
    --target auc --auc-csv /path/to/auc_lookup.csv

# Run randomise (permutation testing)
uv run python scripts/run_tbss_analysis.py \
    --tbss-dir /path/to/analysis/tbss/dwi --config config.yaml
```

### Voxelwise fMRI Analysis

Whole-brain voxel-wise analysis for fALFF and ReHo using FSL randomise with 3D TFCE:

```bash
# Prepare and run ReHo
uv run python scripts/prepare_fmri_voxelwise.py \
    --study-root $STUDY_ROOT \
    --output-dir $STUDY_ROOT/analysis/reho --metrics ReHo

uv run python scripts/run_voxelwise_fmri_analysis.py \
    --analysis-dir $STUDY_ROOT/analysis/reho --metrics ReHo --config config.yaml
```

### VBM (Voxel-Based Morphometry)

Voxel-wise analysis of tissue density (GM, WM, CSF) using FSL randomise. Design scripts support both ordinal dose and continuous AUC targets. `prepare_vbm_designs.py` needs neuroaider (see Prerequisites).

```bash
# Designs are written to {vbm-dir}/designs — there is no --output-dir.
uv run python scripts/prepare_vbm_designs.py \
    --study-tracker /path/to/tracker.csv \
    --vbm-dir /path/to/analysis/vbm

# AUC designs
uv run python scripts/prepare_vbm_designs.py \
    --study-tracker /path/to/tracker.csv \
    --vbm-dir /path/to/analysis/vbm \
    --target auc --auc-csv /path/to/auc_lookup.csv

uv run python scripts/run_vbm_analysis.py \
    --vbm-dir /path/to/analysis/vbm \
    --analyses auc_response_p30 auc_response_p60 auc_response_p90 \
    --n-permutations 5000
```

### Decoding: ROI, searchlight and whole-brain

Analyses that train or cross-validate a model came back from murinet on 2026-11-10 and
run on one harness (`neurofaune.analysis.decoding`): folds grouped by animal (and, for
classification with fewer folds than animals, stratified, so no test fold holds one
class), labels permuted between animals, and scaling, imputation and PCA fitted inside
each fold.

```python
from neurofaune.analysis.decoding import (
    coverage_report, run_decoding, run_searchlight, run_whole_brain,
)

run_decoding(config, out)        # ROI-level features; settings under decoding:
coverage_report(config)          # what searchlight.maps leave of each structure: run first
run_searchlight(config, out)     # sliding sphere, FWE by the maximum statistic
run_whole_brain(config, out)     # one model over every usable voxel, with weight maps
```

The searchlight reads the `space-SIGMA` maps under `paths.derivatives` and joins every map
in `searchlight.maps` into one feature vector, so it runs only where every map has data in
every animal (MSME-derived maps cover about half the brain). Each run writes a
results-specification folder under `<out>/<modality>/decoding/`.

Labels come from the study design, or from a design directory built here for VBM/TBSS
(`decoding.design_dir`, `searchlight.design_dir`), so the mass-univariate and
multivariate analyses cannot disagree about group membership. `prepare_mvpa_designs.py`
builds those directories and still needs neuroaider (see Prerequisites).

The MVPA module removed from here earlier cross-validated with `StratifiedKFold`/`KFold`
and never passed `groups=`, so an animal contributing several sessions could land in
train and test at once. The harness refuses to run without groups.

---

## Reporting

The `neurofaune/reporting/` module provides a unified analysis dashboard. Every analysis script automatically registers its results; the index generator builds a self-contained HTML dashboard.

### Generating the Dashboard

```bash
# Backfill existing results (scans analysis/ and sibling network/) and generate dashboard
uv run python scripts/generate_analysis_index.py \
    --analysis-root /path/to/analysis \
    --study-name "BPA Rat Study" \
    --backfill

# Regenerate from existing registry
uv run python scripts/generate_analysis_index.py \
    --analysis-root /path/to/analysis

# List registered entries
uv run python scripts/generate_analysis_index.py \
    --analysis-root /path/to/analysis --list
```

### Programmatic Usage

```python
from neurofaune.reporting import register, backfill_registry, generate_index_html

# Register an analysis result
register(
    analysis_root=Path("/study/analysis"),
    entry_id="tbss_per_pnd_p60",
    analysis_type="tbss",
    display_name="TBSS: PND60 Dose Response",
    output_dir="tbss/dwi/randomise/per_pnd_p60",
    summary_stats={"n_subjects": 49, "metrics": ["FA", "MD", "AD", "RD"]},
)

# Discover and register all existing results
n_added = backfill_registry(Path("/study/analysis"), study_name="BPA Rat Study")

# Regenerate the HTML dashboard
generate_index_html(Path("/study/analysis"))
```

Supported analysis types: `tbss`, `roi_extraction`, `covnet`, `connectome`, `classification`, `regression`, `mcca`, `mvpa`, `batch_qc`.

---

## Configuration System

Neurofaune uses a three-layer YAML configuration system:

- **`neurofaune/configs/default.yaml`** — Package defaults shipped with neurofaune (never edit per-study). These are tuned for rat.
- **`neurofaune/configs/species/<species>.yaml`** — Species profile, selected by `study.species` (default `rat`). It overrides only what depends on brain size or the reference atlas. `rat.yaml` is empty because the defaults already are the rat values. `mouse.yaml` sets the 10x voxel scale, scanner affines, the Antwerp atlas, and rescaled QC and size parameters. An unknown species is an error.
- **`{study_root}/config.yaml`** — Study-specific overrides generated by `init_study.py`. These win over the species profile.

At runtime, `load_config()` merges defaults < species profile < study overrides and resolves `${variable}` references:

```python
from neurofaune.config import load_config, get_config_value

config = load_config(Path('config.yaml'))
n_classes = get_config_value(config, 'anatomical.skull_strip.n_classes', default=5)
```

### BIDS conversion options (`bids.*`)

`neurofaune bids --config config.yaml` reads a `bids:` block, merged over the species profile's:

```yaml
bids:
  raw_root: /path/to/bruker
  bids_root: /path/to/study/raw/bids
  session_regex: '_(?P<subject>Mouse\d+)_(?P<session>\d+)__'
  voxel_scale: 10.0        # voxel inflation for FSL/ANTs (species profile)
  affine: scanner          # 'identity' (default; scaled identity) or 'scanner'
  scan_rules:              # first match wins over the method -> modality map
    - {where: {PVM_EpiBlipsOff: "Yes"}, skip: "epi-blips-off-reference"}
    - {name: "^SE_EPI.*RevPE_No", modality: fmap, suffix: epi, entities: "acq-seax_dir-fwd"}
    - {name: "^T2star_FID_EPI_sat_300reps", modality: func, suffix: bold, entities: "task-rest_acq-ax"}
```

- **`affine: scanner`** writes each scan's real geometry from `visu_pars`, rotated into animal RAS (`neurofaune/utils/bruker_geometry.py`). Use it when a session mixes slice orientations, so that sagittal, axial and coronal scans overlay. The subject-to-anatomical rotation is calibrated per `(VisuSubjectType, VisuSubjectPosition)`; uncalibrated positions are refused rather than guessed.
- **`scan_rules`** classify scans the method alone cannot tell apart. In a typical EPI protocol, every BOLD run, reverse-phase-encode pair and blips-off reference scan is `Bruker:EPI`. A rule matches on `name` (a regex searched in `ACQ_scan_name`) and/or `where` (exact `method`/`acqp` values). It then either skips the scan (`skip: <reason>`, recorded in `scans.tsv`) or names its `modality`, `suffix` and BIDS `entities`.

### Variable Substitution

Config values can reference other config keys using `${section.key}` syntax, with chained references resolved automatically:

```yaml
paths:
  study_root: "/mnt/data/my-study"
  derivatives: "${paths.study_root}/derivatives"

atlas:
  study_space:
    base_path: "${paths.study_root}/atlas/SIGMA_study_space"
    template: "${atlas.study_space.base_path}/SIGMA_InVivo_Brain_Template.nii.gz"
```

### Per-Modality Configuration

All preprocessing parameters are configurable. Workflows read from config with sensible defaults — existing behavior is unchanged unless you override a value.

**Anatomical T2w** (`anatomical.*`):

```yaml
anatomical:
  skull_strip:
    method: "atropos_bet"          # 'atropos_bet', 'atropos', 'bet', or 'auto'
    n_classes: 5                   # Atropos tissue classes
    atropos_iterations: 5
    atropos_convergence: 0.0
    mrf_smoothing_factor: 0.1
    mrf_radius: [1, 1, 1]
    tissue_confidence_threshold: 0.35
    adaptive_bet:
      cnr_thresholds: [1.5, 3.0]
      frac_mapping: [0.20, 0.28, 0.38]
  n4:
    iterations: [50, 50, 30, 20]
    shrink_factor: 3
    convergence_threshold: 1.0e-6
  intensity_normalization:
    factor: 1000.0
  registration:
    smoothing_sigmas: [[3, 2, 1, 0], [2, 1, 0]]
    shrink_factors: [[8, 4, 2, 1], [4, 2, 1]]
    iterations: [[1000, 500, 250, 100], [100, 70, 50, 20]]
    syn_params: [0.1, 3.0, 0.0]
    metric_bins: 32
```

**Diffusion DWI** (`diffusion.*`):

```yaml
diffusion:
  skull_strip:
    method: "atropos_bet"
    n_classes: 3                   # 3-class: brightest = brain (for b0 images)
  eddy:
    phase_encoding_direction: "0 -1 0"
    readout_time: 0.05
    repol: true
    data_is_shelled: true
    slice_padding: 2
```

**MSME T2 Mapping** (`msme.*`):

```yaml
msme:
  skull_strip:
    method: "adaptive"             # per-slice BET; 'atropos_bet' fails on 5-slice MSME
    n_classes: 3
  t2_fitting:
    n_components: 120              # NNLS spectrum components
    t2_range: [10, 2000]           # T2 distribution range (ms)
    lambda_reg: 0.5                # Tikhonov regularization
    myelin_water_cutoff: 25        # T2 cutoff for myelin water (ms)
    intra_extra_cutoff: 40         # Intra/extra-cellular boundary (ms)
```

**Functional fMRI** (`functional.*`):

```yaml
functional:
  skull_strip_adaptive:
    target_ratio: 0.15
    frac_range: [0.30, 0.90]
    frac_step: 0.05
  motion_qc:
    fd_threshold: 0.5
```

See `neurofaune/configs/default.yaml` for all parameters. A study-specific `config.yaml` is
generated in your study root by `scripts/init_study.py` and overrides these
defaults; `neurofaune/configs/` ships defaults only, with no per-study example.

### Config Validation

Validate that all required parameters are present before running preprocessing:

```bash
# Validate during initialization
uv run python scripts/init_study.py /path/to/study --name "My Study" --code mystudy --validate-workflows

# Validate programmatically
uv run python -c "
from neurofaune.config import load_config
from neurofaune.config_validator import validate_all_workflows
config = load_config('config.yaml')
validate_all_workflows(config)
"
```

## Skull Stripping

Neurofaune automatically selects the skull stripping method based on image geometry. This is critical because rodent MRI modalities have vastly different slice coverage:

| Modality | Slices | Method | Strategy |
|----------|--------|--------|----------|
| T2w anatomical | 41 | `atropos_bet` (5-class) | Middle 3 classes by volume = brain |
| DTI diffusion | 11 | `atropos_bet` (3-class) | Brightest class = brain |
| BOLD functional | 9 | `adaptive` | Per-slice BET with iterative frac |
| MSME T2 mapping | 5 | `adaptive` | Per-slice BET (`atropos_bet` fails on 5-slice slabs) |

The threshold between methods is 10 slices. Standard 3D BET fails on partial-coverage data (BOLD, MSME) where the volume is essentially a flat slab.

```python
from neurofaune.preprocess.utils.skull_strip import skull_strip

brain, mask, info = skull_strip(
    input_file=image_path,
    output_file=brain_path,
    mask_file=mask_path,
    work_dir=work_dir,
    method='auto',  # selects based on slice count
)
```

All skull stripping parameters are configurable per modality in `config.yaml`.

## Architecture

```
neurofaune/
├── config.py                        # YAML config with variable substitution
├── config_validator.py              # Per-modality config validation
├── study_initialization.py          # Study setup, BIDS discovery, config generation
├── atlas/                           # SIGMA atlas management + slice extraction
├── preprocess/
│   ├── workflows/                   # Per-modality pipelines
│   │   ├── anat_preprocess.py       # T2w: N4, skull strip, segment, register
│   │   ├── dwi_preprocess.py        # DTI: eddy, tensor fit, FA→T2w
│   │   ├── func_preprocess.py       # fMRI: motion, ICA, filter, BOLD→T2w
│   │   ├── msme_preprocess.py       # MSME: T2 mapping, MWF, MSME→T2w
│   │   ├── mrs_preprocess.py        # SVS PRESS: convert, fit, quantify
│   │   ├── multishell_models.py     # DKI / NODDI
│   │   └── bruker_session.py        # Single-session orchestrator
│   ├── qc/                          # Quality control (per modality)
│   └── utils/
│       └── skull_strip.py           # Unified skull stripping dispatcher
├── connectome/                      # Deprecated shims → neurofaune.network
├── network/                         # ROI-based analyses
│   ├── matrices.py                  # Spearman correlation matrices per group
│   ├── roi_extraction.py            # Atlas-based ROI means and territory aggregation
│   ├── functional.py                # BOLD FC matrices (Pearson, Fisher z)
│   ├── covnet/                      # Covariance network analysis (CovNet)
│   │   ├── pipeline.py              # CovNetAnalysis orchestrator class
│   │   ├── nbs.py                   # Network-Based Statistic (permutation testing)
│   │   ├── graph_metrics.py         # Efficiency, clustering, modularity
│   │   ├── whole_network.py         # Mantel, Frobenius, spectral divergence
│   │   └── visualization.py         # Heatmaps, network plots, comparison charts
│   ├── classification/              # PERMANOVA, PCA, LDA, SVM + PCA weight inversion
│   ├── regression/                  # Dose-response regression (SVR, Ridge, PLS)
│   ├── mcca.py                      # MCCA: load, fit, permutation, dose, PERMANOVA
│   └── mcca_visualization.py        # Canonical correlations, scores, loadings plots
├── analysis/                        # Voxelwise group-level statistical analysis
│   ├── func/                        # fALFF, ReHo, group MELODIC
│   ├── stats/                       # FSL randomise wrapper, cluster reporting
│   ├── tbss/                        # Tract-based spatial statistics
│   ├── vbm/                         # Voxel-based morphometry
│   ├── mvpa/                        # Multi-voxel pattern analysis
│   ├── progress.py                  # Lightweight progress tracking for runner scripts
│   └── provenance.py                # Analysis-side hashing / batch-run manifests
├── provenance.py                    # BIDS GeneratedBy records for preprocess derivatives
├── qa/                              # Path-hygiene checks (`neurofaune check-paths`)
├── reporting/                       # Unified analysis dashboard
│   ├── registry.py                  # JSON registry (file-locked, NFS-safe)
│   ├── discover.py                  # Backfill existing results into registry
│   ├── section_renderers.py         # Per-type HTML section builders
│   └── index_generator.py           # Self-contained HTML dashboard generator
├── templates/                       # Template building and registration
├── registration/                    # Cross-modal registration utilities
└── utils/                           # Transforms, exclusions, orientation
```

Key design decisions:
- **T2w is the primary anatomical modality** (better rodent brain contrast than T1w)
- **ANTs for all registrations** (better quality than FSL for rodent brains)
- **10x voxel scaling** for FSL/ANTs compatibility (sub-mm rodent voxels)
- **Age cohorts** (p30, p60, p90) with cohort-specific templates
- **Config-driven** — all preprocessing parameters configurable via YAML, validated per modality

## Testing

```bash
uv run pytest                                    # All tests
uv run pytest tests/unit/ -v                     # Unit tests
uv run pytest --cov=neurofaune --cov-report=term-missing  # Coverage
```

Tests use synthetic data generation (no external data required). Integration tests (`@pytest.mark.integration`) require FSL/ANTs.

## Script Status

`scripts/` holds **example CLI wrappers**, not the supported interface — the
library under `neurofaune/` is. Scripts vary in maturity:

| Tier | Scripts | Notes |
|---|---|---|
| Documented | the invocations shown above | verified against `--help` |
| Undocumented | ~25 others, incl. `prepare_vbm.py`, `run_covnet_nbs.py`, `run_melodic_clean.py`, `fit_multishell_models.py` | working, but no README coverage — run `--help` |
| Ad-hoc | `test_anat_registration.py`, `test_msme_multi_subject.py`, `test_msme_adaptive_skull_strip.py` | developer scratch scripts with absolute paths hardcoded to one machine; **not** part of the pytest suite despite the `test_` prefix |

Several scripts hardcode `/mnt/arborea/...` paths. Check the source before
running one that is not documented above.

### TBSS entry points

There are four overlapping TBSS drivers. The active pair is:

```bash
scripts/run_template_tbss_prepare.py   # called by run_template_tbss_pipeline.sh
scripts/run_tbss_analysis.py           # end-to-end driver
```

`run_tbss_prepare.py` and `run_tbss_stats.py` are thin wrappers that may be
superseded by `run_tbss_analysis.py` (see `docs/CLEANUP_TODO.md`). Prefer
`run_tbss_analysis.py` for new work.

## Acknowledgments

- [SIGMA rat brain atlas](https://doi.org/10.1016/j.neuroimage.2019.06.063) (Barriere et al., 2019)
- Built on [ANTs](https://github.com/ANTsX/ANTs), [FSL](https://fsl.fmrib.ox.ac.uk/fsl/), and [Nipype](https://nipype.readthedocs.io/)
