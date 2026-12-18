"""Find empty or very small segmentation masks.

Usage:
    python find_empty_masks.py <mask_dir> [--min-voxels 10] [--out report.csv]

Walks <mask_dir> recursively for *.nii and *.nii.gz files, counts the
non-zero voxels of each, and lists the masks with fewer than --min-voxels.
Writes all masks with their voxel counts to --out (CSV) if given.
"""
import argparse
import csv
import os

import nibabel as nib
import numpy as np


def find_masks(root, name):
    for dirpath, _, files in os.walk(root):
        for fn in sorted(files):
            if fn == name:
                yield os.path.join(dirpath, fn)


def count_voxels(path):
    img = nib.load(path)
    data = np.asanyarray(img.dataobj)
    return int(np.count_nonzero(data)), data.shape


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mask_dir')
    ap.add_argument('--min-voxels', type=int, default=10,
                    help='masks with fewer non-zero voxels are reported (default 10)')
    ap.add_argument('--out', help='CSV file with counts for all masks')
    ap.add_argument('--name', default='mask.nii.gz',
                    help='file name to look for (default mask.nii.gz)')
    args = ap.parse_args()

    rows = []
    for path in find_masks(args.mask_dir, args.name):
        try:
            n, shape = count_voxels(path)
        except Exception as e:  # unreadable file is also a problem worth seeing
            rows.append((path, -1, '', f'error: {e}'))
            continue
        rows.append((path, n, 'x'.join(map(str, shape)), ''))

    flagged = [r for r in rows if r[1] < args.min_voxels]
    print(f'Masks checked: {len(rows)}')
    print(f'Masks with < {args.min_voxels} non-zero voxels (or unreadable): {len(flagged)}')
    for path, n, shape, err in flagged:
        print(f'  {n:>8}  {shape:>16}  {path}  {err}')

    if args.out:
        with open(args.out, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['mask', 'nonzero_voxels', 'shape', 'error'])
            w.writerows(rows)
        print(f'Wrote {args.out}')


if __name__ == '__main__':
    main()
