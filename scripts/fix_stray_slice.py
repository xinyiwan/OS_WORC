"""Zero the mask voxels on a slice that holds only a few voxels (stray fragment).

Writes a NEW mask file; the input is never modified.

Usage:
    python fix_stray_slice.py <mask.nii.gz> <out_mask.nii.gz> --slice 137 [--max-voxels 5]

Refuses to run if the slice has more than --max-voxels voxels, so a real
tumour slice cannot be erased by mistake.
"""
import argparse
import os

import nibabel as nib
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mask')
    ap.add_argument('out')
    ap.add_argument('--slice', type=int, required=True, help='axial slice index (z)')
    ap.add_argument('--max-voxels', type=int, default=5,
                    help='only zero the slice if it has at most this many voxels')
    args = ap.parse_args()

    if os.path.abspath(args.mask) == os.path.abspath(args.out):
        raise SystemExit('Output must be a different file than the input mask.')
    if os.path.exists(args.out):
        raise SystemExit(f'{args.out} already exists; choose a new name.')

    img = nib.load(args.mask)
    data = np.asanyarray(img.dataobj)
    if not 0 <= args.slice < data.shape[2]:
        raise SystemExit(f'Slice {args.slice} out of range (0..{data.shape[2] - 1}).')

    sl = data[:, :, args.slice]
    n = int(np.count_nonzero(sl))
    if n > args.max_voxels:
        raise SystemExit(f'Slice {args.slice} has {n} voxels (> {args.max_voxels}); not zeroed.')

    new = data.copy()
    new[:, :, args.slice] = 0
    nib.save(nib.Nifti1Image(new, img.affine, img.header), args.out)
    print(f'Zeroed {n} voxels on slice {args.slice}; total voxels '
          f'{int(np.count_nonzero(data))} -> {int(np.count_nonzero(new))}')
    print(f'Wrote {args.out}')


if __name__ == '__main__':
    main()
