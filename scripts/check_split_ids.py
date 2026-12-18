"""Check that patient IDs match across patient_splits.csv, clinical CSV and the WORC feature table.

Usage:
    python check_split_ids.py --splits patient_splits.csv \
        --clinical clinical_features_with_Huvos.csv \
        --features-dir <folder of features_predict_MRI_0_*.hdf5> \
        --modalities T1W T2W_FS

The features dir is optional. Image IDs are patient_NN (e.g. OS_000022_02);
patient IDs are the part before the _NN suffix, as in src/exp/helper.py.
"""
import argparse
import os
import re

import pandas as pd


def base_id(x):
    """Strip a trailing _NN image suffix, mirroring helper.py (image_id[:-3])."""
    x = str(x).strip()
    return re.sub(r"_\d{2}$", "", x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", required=True)
    ap.add_argument("--clinical", required=True)
    ap.add_argument("--features-dir",
                    help="folder with features_predict_MRI_0_*.hdf5 files")
    ap.add_argument("--modalities", nargs="+",
                    help="modalities each split image must have, e.g. T1W T2W_FS")
    ap.add_argument("--label", default="Huvosnew")
    ap.add_argument("--fold-cols", type=int, default=None,
                    help="only check the first N folds")
    args = ap.parse_args()

    splits = pd.read_csv(args.splits)
    clin = pd.read_csv(args.clinical)
    clin_ids = set(clin["Patient"].astype(str).str.strip())
    lab = clin.set_index(clin["Patient"].astype(str).str.strip())[args.label]

    print(f"Clinical: {len(clin_ids)} unique patients "
          f"(rows={len(clin)}, duplicates={clin['Patient'].duplicated().sum()})")
    print(f"Clinical label '{args.label}' missing: {lab.isna().sum()}")

    # All IDs referenced by the splits, raw and base form
    split_cols = [c for c in splits.columns if c.endswith(("_train", "_test"))]
    if args.fold_cols is not None:
        keep = {f"{i}_{s}" for i in range(args.fold_cols) for s in ("train", "test")}
        split_cols = [c for c in split_cols if c in keep]
    all_split_raw = set()
    for c in split_cols:
        all_split_raw |= set(splits[c].dropna().astype(str).str.strip())
    all_split_base = {base_id(x) for x in all_split_raw}

    print(f"\nSplits: {len(split_cols)} columns, {len(all_split_raw)} unique image IDs, "
          f"{len(all_split_base)} unique base patient IDs")
    print("Example split IDs:", sorted(all_split_raw)[:5])
    print("Example clinical IDs:", sorted(clin_ids)[:5])

    in_split_not_clin = sorted(all_split_base - clin_ids)
    in_clin_not_split = sorted(clin_ids - all_split_base)
    print(f"\n[splits -> clinical] base IDs in splits but NOT in clinical: {len(in_split_not_clin)}")
    print("  ", in_split_not_clin[:20])
    print(f"[clinical -> splits] clinical IDs NOT in any split: {len(in_clin_not_split)}")
    print("  ", in_clin_not_split[:20])

    # Per-fold: any test/train ID whose label is missing or whose patient is missing
    problems = 0
    for i in range(len(split_cols) // 2):
        for s in ("train", "test"):
            col = f"{i}_{s}"
            if col not in splits.columns:
                continue
            ids = [base_id(x) for x in splits[col].dropna().astype(str).str.strip()]
            missing = [p for p in ids if p not in clin_ids]
            nolab = [p for p in ids if p in clin_ids and pd.isna(lab.get(p))]
            if missing or nolab:
                problems += 1
                print(f"  fold {i} {s}: missing-in-clinical={len(missing)} "
                      f"missing-label={len(nolab)}")
    print(f"Folds with problems: {problems}")

    if args.features_dir:
        # Files look like features_predict_MRI_0_<PATIENT>_<NN>_<MODALITY>_0.hdf5
        # e.g. features_predict_MRI_0_OS_000022_02_T1W_0.hdf5
        pat = re.compile(r"^features_predict_MRI_0_(OS_\d+)_(\d{2})_(.+)_0\.hdf5$")
        feat_patients, feat_images = set(), {}  # image id -> set of modalities
        unparsed = []
        for fn in os.listdir(args.features_dir):
            if not fn.endswith(".hdf5"):
                continue
            m = pat.match(fn)
            if not m:
                unparsed.append(fn)
                continue
            patient, idx, mod = m.groups()
            feat_patients.add(patient)
            feat_images.setdefault(f"{patient}_{idx}", set()).add(mod)
        print(f"\nFeature dir: {len(feat_images)} images, {len(feat_patients)} patients, "
              f"unparsed files: {len(unparsed)}")
        if unparsed:
            print("  e.g.", unparsed[:5])
        # Image-level: split image IDs (patient_NN) vs feature images
        split_img = set(all_split_raw)
        print(f"[splits -> features] split image IDs NOT in features: "
              f"{len(split_img - set(feat_images))}")
        print("  ", sorted(split_img - set(feat_images))[:20])
        print(f"[features -> splits] feature images NOT in splits: "
              f"{len(set(feat_images) - split_img)}")
        print("  ", sorted(set(feat_images) - split_img)[:20])
        # Patient-level
        print(f"[splits -> features] split patients NOT in features: "
              f"{len(all_split_base - feat_patients)}")
        print(f"[clinical -> features] clinical patients NOT in features: "
              f"{len(clin_ids - feat_patients)}")
        print("  ", sorted(clin_ids - feat_patients)[:20])
        # Modality coverage per image
        if args.modalities:
            need = set(args.modalities)
            incomplete = {k: sorted(need - v) for k, v in feat_images.items()
                          if k in split_img and not need <= v}
            print(f"[modality] split images missing one of {sorted(need)}: {len(incomplete)}")
            for k in sorted(incomplete)[:20]:
                print(f"   {k} missing {incomplete[k]}")


if __name__ == "__main__":
    main()
