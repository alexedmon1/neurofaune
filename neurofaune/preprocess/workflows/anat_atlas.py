"""Subject T2w <-> atlas template, for species registered straight to the atlas (no cohort template).

The rat pipeline builds a study (cohort) template and registers each T2w to it in
``scripts/batch_preprocess_anat.py``; ``func``/``dwi``/``msme`` then reach template
space by composing their own moving->T2w registration with that
``T2w_to_template_*`` transform. A mouse study registers to the atlas template
directly (``atlas.study_space.template_masked``), so here the "template" those
workflows are handed is the atlas template and ``T2w_to_template_*`` is T2w ->
atlas. Writing it under the same names keeps every consumer unchanged.

:func:`atlas_tissue_to_anat` brings the atlas WM/CSF masks
(``atlas.study_space.wm_prob`` / ``csf_prob``) into T2w space as
``label-{WM,CSF}_desc-atlas_probseg``, for aCompCor and the ICA CSF feature when
``functional.denoising.acompcor.tissue_source`` is ``atlas``.
"""

from pathlib import Path
from typing import Any, Dict

from neurofaune.config import get_config_value
from neurofaune.templates.sigma_warp import inverse_transform_args

TEMPLATE_NAME = 'T2w_to_template'
ATLAS_TISSUES = {'WM': 'wm_prob', 'CSF': 'csf_prob'}


def _anat_dir(study_root: Path, subject: str, session: str) -> Path:
    return Path(study_root) / 'derivatives' / subject / session / 'anat'


def _transforms_dir(study_root: Path, subject: str, session: str) -> Path:
    return Path(study_root) / 'transforms' / subject / session


def atlas_template(config: Dict[str, Any]) -> Path:
    """The atlas template a T2w is registered to: brain-only, matching the skull-stripped preproc T2w."""
    return Path(get_config_value(config, 'atlas.study_space.template_masked'))


def register_anat_to_atlas_template(
    config: Dict[str, Any],
    subject: str,
    session: str,
    study_root: Path,
    n_cores: int = 4,
    force: bool = False,
) -> Dict[str, Path]:
    """SyN-register the preproc (skull-stripped) T2w to the atlas template.

    Writes ``transforms/<sub>/<ses>/<sub>_<ses>_T2w_to_template_{0GenericAffine.mat,
    1Warp, 1InverseWarp, Warped}``. Skips the registration when the inverse warp
    already exists, unless ``force``.
    """
    from neurofaune.templates.anat_registration import register_anat_to_template

    out = _transforms_dir(study_root, subject, session)
    prefix = out / f'{subject}_{session}_{TEMPLATE_NAME}_'
    paths = {
        'affine_transform': Path(f'{prefix}0GenericAffine.mat'),
        'warp_transform': Path(f'{prefix}1Warp.nii.gz'),
        'inverse_warp': Path(f'{prefix}1InverseWarp.nii.gz'),
        'warped_t2w': Path(f'{prefix}Warped.nii.gz'),
    }
    if paths['inverse_warp'].exists() and paths['affine_transform'].exists() and not force:
        return paths
    anat = _anat_dir(study_root, subject, session)
    t2w = anat / f'{subject}_{session}_desc-preproc_T2w.nii.gz'
    mask = anat / f'{subject}_{session}_desc-brain_mask.nii.gz'
    return register_anat_to_template(
        t2w_file=t2w, template_file=atlas_template(config), output_dir=out,
        subject=subject, session=session, mask_file=mask,
        template_mask=Path(get_config_value(config, 'atlas.study_space.brain_mask')),
        n_cores=n_cores, generate_qc=True,
    )


def atlas_tissue_path(study_root: Path, subject: str, session: str, label: str) -> Path:
    return _anat_dir(study_root, subject, session) / f'{subject}_{session}_label-{label}_desc-atlas_probseg.nii.gz'


def atlas_tissue_to_anat(
    config: Dict[str, Any],
    subject: str,
    session: str,
    study_root: Path,
    force: bool = False,
) -> Dict[str, Path]:
    """Warp the atlas WM/CSF masks into T2w space (Linear, so the result is a partial-volume fraction).

    Needs :func:`register_anat_to_atlas_template` first. Returns ``{'WM': path, 'CSF': path}``.
    """
    import subprocess

    tdir = _transforms_dir(study_root, subject, session)
    affine = tdir / f'{subject}_{session}_{TEMPLATE_NAME}_0GenericAffine.mat'
    inv_warp = tdir / f'{subject}_{session}_{TEMPLATE_NAME}_1InverseWarp.nii.gz'
    if not affine.exists():
        raise FileNotFoundError(
            f'{affine} not found: run register_anat_to_atlas_template() first')
    anat = _anat_dir(study_root, subject, session)
    ref = anat / f'{subject}_{session}_desc-preproc_T2w.nii.gz'
    inv = [a for t in inverse_transform_args(affine, inv_warp if inv_warp.exists() else None)
           for a in ('-t', t)]
    out: Dict[str, Path] = {}
    for label, key in ATLAS_TISSUES.items():
        src = get_config_value(config, f'atlas.study_space.{key}', default=None)
        if not src:
            raise ValueError(f'atlas.study_space.{key} is not set; the atlas tissue source needs it')
        dest = atlas_tissue_path(study_root, subject, session, label)
        if force or not dest.exists():
            subprocess.run(['antsApplyTransforms', '-d', '3', '-i', str(src), '-r', str(ref), *inv,
                            '-o', str(dest), '--interpolation', 'Linear'],
                           check=True, capture_output=True, text=True)
        out[label] = dest
    return out


# ---------------------------------------------------------------------------------------------
# Bregma and a skull frame in T2w space; electrode arrays on the skull
# ---------------------------------------------------------------------------------------------

def skullframe_path(study_root: Path, subject: str, session: str) -> Path:
    return _anat_dir(study_root, subject, session) / f'{subject}_{session}_skullframe.json'


def _template_point_maps(study_root: Path, subject: str, session: str, scale: float, work: Path):
    """subject <-> atlas point maps (true mm) through T2w_to_template (registered in scaled mm)."""
    import numpy as np
    from neurofaune.atlas.label_transfer import transform_points_mm

    tdir = _transforms_dir(study_root, subject, session)
    affine = tdir / f'{subject}_{session}_{TEMPLATE_NAME}_0GenericAffine.mat'
    warp = tdir / f'{subject}_{session}_{TEMPLATE_NAME}_1Warp.nii.gz'
    inv_warp = tdir / f'{subject}_{session}_{TEMPLATE_NAME}_1InverseWarp.nii.gz'
    if not affine.exists():
        raise FileNotFoundError(f'{affine} not found: run register_anat_to_atlas_template() first')
    # ANTs moves points with the inverse of the image list (see transform_points_mm):
    # subject (moving) -> atlas (fixed) takes the fixed->moving image list, and the reverse.
    to_atlas = [f'[{affine},1]'] + ([str(inv_warp)] if inv_warp.exists() else [])
    to_subject = ([str(warp)] if warp.exists() else []) + [str(affine)]

    def subject_to_atlas(p):
        return transform_points_mm(np.asarray(p, float) * scale, to_atlas, work / 'points') / scale

    def atlas_to_subject(p):
        return transform_points_mm(np.asarray(p, float) * scale, to_subject, work / 'points') / scale

    return subject_to_atlas, atlas_to_subject, {'affine': str(affine), 'warp': str(warp),
                                                'inverse_warp': str(inv_warp)}


def propagate_skull_frame(
    config: Dict[str, Any],
    subject: str,
    session: str,
    study_root: Path,
    work_dir: Path = None,
) -> Dict[str, Any]:
    """Bregma and a rigid skull frame (ML, AP, up; mm from bregma) in the subject's T2w space.

    Carries the atlas's skull-derived bregma and frame (``atlas.stereotaxic_frame``; mouse:
    Perens et al. 2023 micro-CT bregma in the Antwerp hub) through ``T2w_to_template``, the
    registration func and dwi already compose through, and fits the frame rigidly
    (:func:`neurofaune.atlas.stereotaxic.fit_subject_skull_frame`). Needs
    :func:`register_anat_to_atlas_template` first. An atlas without a skull frame (rat/SIGMA,
    for now) raises ``ValueError``.

    Writes ``anat/<sub>_<ses>_skullframe.json``: ``world_to_skull`` (true mm), bregma in true and
    scaled world mm and in voxels of the preproc T2w, the fit residuals, and what it came from.
    """
    import json
    import nibabel as nib
    import numpy as np
    from neurofaune.atlas.stereotaxic import load_atlas_skull_frame, fit_subject_skull_frame

    src = get_config_value(config, 'atlas.stereotaxic_frame', default=None)
    if not src:
        raise ValueError('atlas.stereotaxic_frame is not set: this atlas has no skull-derived bregma '
                         '(mouse/Antwerp has one; rat/SIGMA not yet)')
    scale = float(get_config_value(config, 'bids.voxel_scale', default=1.0))
    work = Path(work_dir) if work_dir else Path(study_root) / 'work' / subject / session / 'skullframe'
    work.mkdir(parents=True, exist_ok=True)
    anat = _anat_dir(study_root, subject, session)
    mask_img = nib.load(str(anat / f'{subject}_{session}_desc-brain_mask.nii.gz'))
    a_true = mask_img.affine.copy()
    a_true[:3, :] /= scale
    s2a, a2s, xfm = _template_point_maps(study_root, subject, session, scale, work)
    atlas_frame = load_atlas_skull_frame(src)
    frame = fit_subject_skull_frame(np.asanyarray(mask_img.dataobj) > 0, a_true, s2a, a2s, atlas_frame)
    b = frame['bregma_world_mm']
    record = {
        'description': 'Rigid skull frame: subject world (true mm, RAS) -> (ML + right, AP + rostral, up) mm '
                       'from bregma. Up has no reliable origin; measure heights on the image.',
        'world_to_skull': frame['world_to_skull'].tolist(),
        'bregma_world_true_mm': b.tolist(),
        'bregma_world_scaled_mm': (b * scale).tolist(),
        'bregma_voxel': (np.linalg.inv(a_true) @ np.r_[b, 1.0])[:3].tolist(),
        'bregma_in_rigid_fit_mm': frame['bregma_in_fit_mm'].tolist(),
        'fit_residual_mm': frame['residual_mm'],
        'n_points': frame['n_points'],
        'region': frame['region'],
        'atlas_frame': {'path': atlas_frame['path'], 'source': atlas_frame['source']},
        'registration': xfm,
        'voxel_scale': scale,
    }
    out = skullframe_path(study_root, subject, session)
    out.write_text(json.dumps(record, indent=2))
    return {**frame, 'path': out}


def load_skull_frame(path: Path) -> Dict[str, Any]:
    """A frame written by :func:`propagate_skull_frame`, in the form the electrode functions take."""
    import json
    import numpy as np

    rec = json.loads(Path(path).read_text())
    return {'world_to_skull': np.asarray(rec['world_to_skull'], float),
            'bregma_world_mm': np.asarray(rec['bregma_world_true_mm'], float), 'record': rec}


def compute_skull_electrodes(
    config: Dict[str, Any],
    subject: str,
    session: str,
    study_root: Path,
    layout,
    t2w_unstripped: Path,
    label: str = 'array',
    skull_mm: float = 0.25,
) -> Dict[str, Any]:
    """Place an electrode layout (skull mm from bregma) on the subject's outer skull.

    ``layout``: a list of ``{label, ml, ap}`` or a path read by
    :func:`neurofaune.atlas.electrodes.read_layout`. ``t2w_unstripped``: the subject's T2w before
    skull stripping (the BIDS input is fine), on any grid in the same world. Uses the frame from
    :func:`propagate_skull_frame` (run first) and the brain mask the registration used. See
    :func:`neurofaune.atlas.electrodes.place_on_skull` for the method.

    Writes ``anat/<sub>_<ses>_desc-<label>skull_electrodes.tsv`` (world positions in true mm,
    skull-frame positions, checks) and a ``.json`` beside it (surface, film strain, settings).
    """
    import json
    import nibabel as nib
    import numpy as np
    from neurofaune.atlas.electrodes import place_on_skull, read_layout, write_rows

    if not isinstance(layout, list):
        layout = read_layout(Path(layout))
    fpath = skullframe_path(study_root, subject, session)
    if not fpath.exists():
        raise FileNotFoundError(f'{fpath} not found: run propagate_skull_frame() first')
    frame = load_skull_frame(fpath)
    scale = float(get_config_value(config, 'bids.voxel_scale', default=1.0))
    anat = _anat_dir(study_root, subject, session)
    mask_img = nib.load(str(anat / f'{subject}_{session}_desc-brain_mask.nii.gz'))
    t2_img = nib.load(str(t2w_unstripped))
    a_mask, a_t2 = mask_img.affine.copy(), t2_img.affine.copy()
    a_mask[:3, :] /= scale
    a_t2[:3, :] /= scale
    res = place_on_skull(layout, np.asanyarray(t2_img.dataobj, dtype=float), a_t2,
                         np.asanyarray(mask_img.dataobj) > 0, a_mask, frame, skull_mm=skull_mm)
    rows = res['rows']
    for r in rows:
        if r['found']:
            r['x_scaled_mm'], r['y_scaled_mm'], r['z_scaled_mm'] = (r['x_mm'] * scale, r['y_mm'] * scale,
                                                                    r['z_mm'] * scale)
    tsv = anat / f'{subject}_{session}_desc-{label}skull_electrodes.tsv'
    write_rows(rows, tsv)
    side = {'description': f'{label} layout draped on the outer skull surface (brain edge on the unstripped '
                           f'T2w + {skull_mm} mm) from bregma, keeping its mm spacing',
            'coordinates': 'x_mm, y_mm, z_mm: subject world, true mm (RAS); *_scaled_mm: the derivative '
                           'headers (x voxel_scale); skull_*: the skull frame (ML, AP from bregma; up)',
            't2w_unstripped': str(t2w_unstripped), 'skull_frame': str(fpath), 'skull_mm': skull_mm,
            'surface': res['surface'], 'film_strain': res['film_strain'], 'film': res['film'],
            'not_found': [r['label'] for r in rows if not r['found']]}
    tsv.with_suffix('.json').write_text(json.dumps(side, indent=2))
    return {**res, 'tsv': tsv}
