"""
Segmented tumour volume as a continuous predictor of response (review R2.15).

Shows the AUC of the segmented volume alone, and of the clinical tumour-size
variable, on the same cohort and labels as the WORC runs.

Volume definition (same as PyRadiomics VoxelVolume for this setup):
    number of non-zero mask voxels x voxel size (mm^3), using the mask's own
    spacing. The mask label is 1 (WORC Segmentix default, see WORC.py:
    PyRadiomics label = '1'), and resampling is off, so the mask is used as is.

Subject-level volume: median over all of the subject's masks of that modality.
Image-level volume: each mask on its own, with the subject's label.

Usage (run from src/exp, paths default to the cluster layout):
    python volume_auc.py --modality T1W_FS_C --version v1
    python volume_auc.py --modality T1W_FS_C --version v1 --exp_root /path/to/exp_data

Only the standard library is used (no pandas, no nibabel).
"""
import argparse
import array
import csv
import glob
import gzip
import os
import random
import struct
import statistics

DEFAULT_EXP_ROOT = '/projects/0/prjs1425/Osteosarcoma_WORC/exp_data'

# NIfTI-1 datatype code -> (array typecode, bytes per value)
NIFTI_DTYPES = {2: ('B', 1), 4: ('h', 2), 8: ('i', 4), 16: ('f', 4),
                256: ('b', 1), 512: ('H', 2), 768: ('I', 4), 64: ('d', 8)}


def read_mask(path):
    """Return (voxel_volume_mm3, n_voxels, values) for a NIfTI-1 .nii or .nii.gz file."""
    opener = gzip.open if path.endswith('.gz') else open
    with opener(path, 'rb') as f:
        raw = f.read()
    if struct.unpack('<i', raw[:4])[0] != 348:
        raise ValueError(f'Not a little-endian NIfTI-1 file: {path}')
    dim = struct.unpack('<8h', raw[40:56])
    datatype = struct.unpack('<h', raw[70:72])[0]
    pixdim = struct.unpack('<8f', raw[76:108])
    vox_offset = int(struct.unpack('<f', raw[108:112])[0])
    fmt, size = NIFTI_DTYPES[datatype]
    n = 1
    for d in dim[1:1 + dim[0]]:
        n *= d
    values = array.array(fmt, raw[vox_offset:vox_offset + n * size])
    voxel_mm3 = pixdim[1] * pixdim[2] * pixdim[3]
    return voxel_mm3, values


def mask_volume_mm3(path):
    """Volume of non-zero mask voxels in mm^3, and the set of mask values."""
    voxel_mm3, values = read_mask(path)
    nonzero = len(values) - values.count(0)
    return nonzero * voxel_mm3, sorted(set(values))


def auc(pos, neg):
    """Mann-Whitney AUC: P(score of a positive > score of a negative), ties count 1/2."""
    scored = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    n_pos, n_neg = len(pos), len(neg)
    rank_sum = 0.0
    i = 0
    while i < len(scored):
        j = i
        while j + 1 < len(scored) and scored[j + 1][0] == scored[i][0]:
            j += 1
        avg_rank = (i + j) / 2 + 1
        rank_sum += avg_rank * sum(label for _, label in scored[i:j + 1])
        i = j + 1
    return (rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def bootstrap_auc_ci(scores, labels, n_boot=2000, seed=0):
    """95% percentile bootstrap CI for the AUC (resampling subjects)."""
    rng = random.Random(seed)
    idx = list(range(len(scores)))
    values = []
    while len(values) < n_boot:
        sample = [rng.choice(idx) for _ in idx]
        pos = [scores[i] for i in sample if labels[i] == 1]
        neg = [scores[i] for i in sample if labels[i] == 0]
        if pos and neg:
            values.append(auc(pos, neg))
    values.sort()
    return values[int(0.025 * n_boot)], values[int(0.975 * n_boot) - 1]


def read_labels(label_csv):
    """{subject: (Huvosnew, tumor_size)} from clinical_features_with_Huvos.csv."""
    out = {}
    with open(label_csv, newline='', encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            out[r['Patient'].strip()] = (int(float(r['Huvosnew'])), float(r['tumor_size']))
    return out


def subject_of(folder_name):
    """'OS_000001_01' -> 'OS_000001'."""
    return folder_name[:-3] if '_' in folder_name else folder_name


def analyse(modality, version, exp_root):
    folder = os.path.join(exp_root, modality, version)
    labels = read_labels(os.path.join(folder, 'clinical_features_with_Huvos.csv'))

    image_rows = []  # (subject, volume_mm3, label)
    for mask in sorted(glob.glob(os.path.join(folder, 'OS_*', 'mask.nii.gz'))):
        subject = subject_of(os.path.basename(os.path.dirname(mask)))
        if subject not in labels:
            continue
        volume, _ = mask_volume_mm3(mask)
        image_rows.append((subject, volume, labels[subject][0]))

    by_subject = {}
    for subject, volume, label in image_rows:
        by_subject.setdefault(subject, {'volumes': [], 'label': label})['volumes'].append(volume)
    subjects = sorted(by_subject)
    subj_volume = [statistics.median(by_subject[s]['volumes']) for s in subjects]
    subj_label = [by_subject[s]['label'] for s in subjects]
    subj_size = [labels[s][1] for s in subjects]

    print(f'=== {modality} {version}: {len(subjects)} subjects, {len(image_rows)} masks ===')
    print(f'Huvos label in cohort: poor (1) = {sum(subj_label)}, good (0) = {len(subj_label) - sum(subj_label)}')

    def report(name, scores, lab):
        pos = [s for s, y in zip(scores, lab) if y == 1]
        neg = [s for s, y in zip(scores, lab) if y == 0]
        value = auc(pos, neg)
        lo, hi = bootstrap_auc_ci(scores, lab)
        print(f'  {name:<34} AUC {value:.3f}  (95% CI {lo:.3f}-{hi:.3f})')

    report('Subject volume (median, mm3)', subj_volume, subj_label)
    report('Clinical tumour_size (coded)', subj_size, subj_label)

    # Image-level: one row per mask, same subject label
    img_lab = [label for _, _, label in image_rows]
    report('Image volume (per mask, mm3)', [v for _, v, _ in image_rows], img_lab)

    # Direction check: volume and label should go up together for an AUC above 0.5
    med_pos = statistics.median([v for v, y in zip(subj_volume, subj_label) if y == 1])
    med_neg = statistics.median([v for v, y in zip(subj_volume, subj_label) if y == 0])
    print(f'  median subject volume: poor {med_pos:.0f} mm3, good {med_neg:.0f} mm3')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='AUC of segmented volume alone (R2.15).')
    parser.add_argument('--modality', type=str, required=True,
                        help='Image modality folder, e.g. T1W, T1W_FS_C, T2W_FS')
    parser.add_argument('--version', type=str, default='v1')
    parser.add_argument('--exp_root', type=str, default=DEFAULT_EXP_ROOT,
                        help='Folder that contains the modality folders (exp_data)')
    args = parser.parse_args()
    analyse(args.modality, args.version, args.exp_root)
