"""
Harmonise radiomics features across scanner manufacturers, outside WORC.

Why this exists
    WORC's built-in ComBat step (General.ComBat = True) currently fails while
    the workflow network is built on the cluster. This script does the same
    harmonisation directly on the feature files, and writes harmonised files
    that WORC can use with features_from_this_directory (no ComBat node).

What it does (same algorithm and settings as WORC's ComBat)
    1. Reads the PREDICT and PyRadiomics feature files of one WORC Features
       folder, and joins them per image.
    2. Gives each image its batch: the manufacturer code of its subject
       (PHILIPS = 0, SIEMENS = 1, GE = 2; see scanner_subset.BATCH_CODES).
    3. Runs neuroCombat (the library WORC calls) over ALL images at once,
       like WORC does (not per cross-validation fold).
       Settings: eb = 1, parametric = 1, no covariates, as in WORC defaults.
    4. Features whose names contain an excluded substring are copied unchanged.
       The default list is WORC's: sf_, of_, semf_, pf_.
    5. Features with a NaN for any image, or zero variance, are removed from
       the harmonised set and from the output (listed in the summary file).
    6. Writes one file per image: <out_dir>/<image_id>/features.hdf5, with
       PREDICT and PyRadiomics features together.

Usage
    python harmonise_features.py \
        --feat_dir /path/to/WORC_cli_T1W_FS_C_v1/Features \
        --out_dir  /path/to/harmonised/T1W_FS_C_v1 \
        --meta     /path/to/preprocessing/meta/merged_output.csv

Notes
    - The correction is estimated on all included images, so the test folds
      influence it, as in WORC's own ComBat step. This is documented, not fixed.
    - GE has only a few patients in most modalities, so that batch is weak.
"""
import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd
from neuroCombat import neuroCombat

from scanner_subset import BATCH_CODES, get_manufacturer_by_subject

# Same substrings as WORC's ComBat.excluded_features default
DEFAULT_EXCLUDE = ['sf_', 'of_', 'semf_', 'pf_']


def image_id_of(path, prefix):
    """features_predict_MRI_0_OS_000001_01_0.hdf5 -> OS_000001_01"""
    name = os.path.basename(path)
    return re.sub(rf'^features_{prefix}_MRI_0_', '', name).replace('_0.hdf5', '')


def subject_of(image_id):
    """OS_000001_01 -> OS_000001"""
    match = re.match(r'(OS_\d+)', image_id)
    return match.group(1) if match else image_id


def load_image_features(feat_dir):
    """Return {image_id: {'predict': Series, 'pyradiomics': Series}}."""
    data = {}
    for prefix in ['predict', 'pyradiomics']:
        pattern = os.path.join(feat_dir, f'features_{prefix}_MRI_0_*_0.hdf5')
        for path in glob.glob(pattern):
            data.setdefault(image_id_of(path, prefix), {})[prefix] = pd.read_hdf(path)
    return data


def combine(parts):
    """Join the PREDICT and PyRadiomics features of one image."""
    labels, values = [], []
    for prefix in ['predict', 'pyradiomics']:
        if prefix in parts:
            labels += list(parts[prefix]['feature_labels'])
            values += list(np.asarray(parts[prefix]['feature_values'], dtype=float))
    return labels, np.asarray(values)


def batch_drift(matrix, batch):
    """Average distance between batch means and the overall mean (per feature)."""
    overall = matrix.mean()
    drift = []
    for b in np.unique(batch):
        drift.append((matrix[batch == b].mean() - overall).abs().mean())
    return float(np.mean(drift))


def main():
    parser = argparse.ArgumentParser(description='Harmonise WORC features with ComBat outside WORC.')
    parser.add_argument('--feat_dir', required=True, help='WORC Features folder with predict and pyradiomics files')
    parser.add_argument('--out_dir', required=True, help='Output folder for harmonised features')
    parser.add_argument('--meta', required=True, help='merged_output.csv with Manufacturer per image')
    parser.add_argument('--exclude', default=','.join(DEFAULT_EXCLUDE),
                        help='Comma-separated feature-name substrings to leave unchanged')
    args = parser.parse_args()
    excluded = [e.strip() for e in args.exclude.split(',') if e.strip()]

    # 1. Load and join features per image
    data = load_image_features(args.feat_dir)
    incomplete = sorted(i for i, parts in data.items() if len(parts) < 2)
    if incomplete:
        raise ValueError(f'Images without both PREDICT and PyRadiomics files: {incomplete[:10]}')
    image_ids = sorted(data)

    labels_ref = None
    rows = {}
    for iid in image_ids:
        labels, values = combine(data[iid])
        if labels_ref is None:
            labels_ref = labels
        if sorted(labels) != sorted(labels_ref):
            raise ValueError(f'Feature labels differ for image {iid}')
        position = {label: i for i, label in enumerate(labels)}
        rows[iid] = values[[position[label] for label in labels_ref]]
    X = pd.DataFrame(rows, index=labels_ref).T          # images x features
    print(f'Images: {len(image_ids)}, features per image: {X.shape[1]}')

    # 2. Batch per image from the subject's manufacturer
    vendors = get_manufacturer_by_subject(args.meta)
    missing = sorted({subject_of(i) for i in image_ids} - set(vendors))
    if missing:
        raise ValueError(f'No manufacturer for subjects: {missing[:10]}')
    unknown = sorted({vendors[subject_of(i)] for i in image_ids} - set(BATCH_CODES))
    if unknown:
        raise ValueError(f'Unknown manufacturer(s): {unknown}. Add them to BATCH_CODES.')
    batch = np.array([BATCH_CODES[vendors[subject_of(i)]] for i in image_ids])
    counts = {int(b): int((batch == b).sum()) for b in np.unique(batch)}
    print(f'Batch sizes (images): {counts}')

    # 3. Choose the features to harmonise
    is_excluded = [any(e in label for e in excluded) for label in labels_ref]
    to_harmonise = [label for label, ex in zip(labels_ref, is_excluded) if not ex]
    H = X[to_harmonise]
    nan_cols = list(H.columns[H.isna().any()])
    H = H.drop(columns=nan_cols)
    const_cols = list(H.columns[H.std() == 0])
    H = H.drop(columns=const_cols)
    dropped = nan_cols + const_cols
    print(f'Harmonised features: {H.shape[1]} (dropped {len(nan_cols)} with NaN, {len(const_cols)} constant)')

    # 4. ComBat (same call as WORC's ComBatPython: features x images)
    before = batch_drift(H, batch)
    result = neuroCombat(dat=H.values.T, covars=pd.DataFrame({'batch': batch}),
                         batch_col='batch', categorical_cols=[],
                         eb=True, parametric=True)
    # neuroCombat returns a dict; the harmonised matrix is under 'data'
    harmonised = result['data'] if isinstance(result, dict) else result
    H_new = pd.DataFrame(np.asarray(harmonised).T, index=H.index, columns=H.columns)
    after = batch_drift(H_new, batch)
    print(f'Batch drift (mean distance of batch means from overall mean): '
          f'before {before:.4g}, after {after:.4g}, ratio {after / before:.3f}')

    # 5. Put harmonised values back, drop removed features
    full = X.copy()
    full[H.columns] = H_new
    # Also remove excluded features that are NaN for any image (e.g. the PREDICT
    # 3D shape features), so the output has no missing values.
    nan_excluded = list(full.columns[full.isna().any()])
    dropped = dropped + nan_excluded
    full = full.drop(columns=dropped)
    print(f'Removed {len(nan_excluded)} excluded features with NaN in the output')

    # 6. Write one file per image, in WORC's format
    for iid in image_ids:
        ref = data[iid]['predict']
        series = pd.Series(
            [ref['image_type'], ref['parameters'],
             list(full.loc[iid].values), list(full.columns)],
            index=['image_type', 'parameters', 'feature_values', 'feature_labels'],
            name=f'{iid}_harmonised')
        out_path = os.path.join(args.out_dir, iid, 'features.hdf5')
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        series.to_hdf(out_path, key='image_features')

    summary = {
        'n_images': len(image_ids),
        'batch_codes': BATCH_CODES,
        'batch_sizes': counts,
        'excluded_substrings': excluded,
        'n_harmonised_features': int(H.shape[1]),
        'dropped_features': dropped,
        'batch_drift_before': before,
        'batch_drift_after': after,
    }
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, 'harmonisation_summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print(f'Wrote {len(image_ids)} files to {args.out_dir}')


if __name__ == '__main__':
    main()
