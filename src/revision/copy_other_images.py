"""Copy image.nii.gz for the QC subset from exp_data (T2W_FS and T1W_FS_C) into one folder.

Run on the server. Layout expected (from the cluster):
    <exp_data>/<MOD>/<version>/<Subject>_<NN>/image.nii.gz

Every <Subject>_* folder for a subject in the subset is copied (one per session/acquisition),
so a subject with several sessions gets several files. A manifest CSV lists what was copied.

Usage: python copy_other_images.py --exp_data /projects/0/prjs1425/Osteosarcoma_WORC/exp_data \
           --subset qc_subset.csv --out qc_subset_T2W_FS_T1W_FS_C --version v1
"""
import argparse
import csv
import os
import shutil

MODALITIES = ['T2W_FS', 'T1W_FS_C']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp_data', required=True)
    ap.add_argument('--subset', required=True, help='CSV with a Subject column (e.g. out/qc_subset.csv)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--version', default='v1', help='exp_data version folder to read (e.g. v0, v1, v9)')
    args = ap.parse_args()

    subjects = []
    with open(args.subset, newline='') as f:
        for row in csv.DictReader(f):
            subjects.append(row['Subject'])

    os.makedirs(args.out, exist_ok=True)
    manifest = []
    missing = []
    for sid in subjects:
        for mod in MODALITIES:
            vdir = os.path.join(args.exp_data, mod, args.version)
            if not os.path.isdir(vdir):
                raise SystemExit(f'missing folder: {vdir}')
            folders = sorted(d for d in os.listdir(vdir) if d.startswith(sid + '_') and
                             os.path.isdir(os.path.join(vdir, d)))
            if not folders:
                missing.append((sid, mod))
                continue
            for folder in folders:
                src = os.path.join(vdir, folder, 'image.nii.gz')
                if not os.path.exists(src):
                    missing.append((sid, mod, folder))
                    continue
                dst_name = f'{sid}_{mod}_{folder}.nii.gz'
                shutil.copy2(src, os.path.join(args.out, dst_name))
                manifest.append(dict(Subject=sid, modality=mod, version=args.version,
                                     source_folder=folder, file=dst_name))
                print('copied', dst_name, flush=True)

    with open(os.path.join(args.out, 'manifest.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['Subject', 'modality', 'version', 'source_folder', 'file'])
        w.writeheader()
        w.writerows(manifest)
    print(f'wrote {len(manifest)} images to {args.out}; manifest.csv written')
    if missing:
        print('no image found for:')
        for m in missing:
            print('  ', m)


if __name__ == '__main__':
    main()
