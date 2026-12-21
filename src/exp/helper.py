import os, glob, csv
import pandas as pd
import shutil
from collections import Counter
from clinical_feature import generate_clinical_features_bylist, modify_split_bypids
from scanner_subset import get_pids_by_scanner
# Image metadata with Manufacturer and Tesla per image.
# NOTE: cluster path assumed to mirror the local copy; check it before running.
MERGED_META = '/projects/0/prjs1425/shark/preprocessing/meta/merged_output.csv'
# Mapped labels with study_description (used to flag external images).
# NOTE: cluster path is a guess that mirrors the local copy; check it before running.
MAPPED_LABELS = '/projects/0/prjs1425/shark/image_records/Osteo_Sarcoma_xnatsort_20250319_0707_0922_mapped_labels.csv'
CLINI_INFO = '/projects/0/prjs1425/Osteosarcoma_WORC/image_records/WORC_clinical_input.csv'
# include location information
CLINI_INFO_LOC = '/projects/0/prjs1425/Osteosarcoma_WORC/image_records/WORC_clinical_input_loc.csv'

DEFAULT_SPLITS = f'/projects/0/prjs1425/Osteosarcoma_WORC/image_records/balance_datasplit/patient_splits.csv'
DATA_C = pd.read_csv(CLINI_INFO)
DATA_C_LOC = pd.read_csv(CLINI_INFO_LOC)

# STIR is excluded from the T2W_FS group in every analysis (decided). simple_worc
# sets this from --exclude_stir (default 1). The segmentations are listed in
# excluded_T2W_FS_STIR.csv (next to this file).
EXCLUDE_STIR = True
EXCLUDED_T2W_FS_STIR = "/projects/0/prjs1425/Osteosarcoma_WORC/OS_WORC/src/exp/excluded_T2W_FS_STIR.csv"
_excluded_cache = None


def excluded_segmentations():
    """Set of T2W_FS segmentation folder names excluded as STIR (empty if EXCLUDE_STIR is off)."""
    global _excluded_cache
    if _excluded_cache is None:
        with open(EXCLUDED_T2W_FS_STIR, newline='') as f:
            _excluded_cache = {r['segmentation'].strip() for r in csv.DictReader(f)}
    return _excluded_cache if EXCLUDE_STIR else set()


# (modality, image folder) pairs to leave out, set with simple_worc --exclude_image
# (e.g. T1W:OS_000056_03). Empty by default.
EXCLUDED_IMAGES = set()


def is_excluded_image(modality, folder_name):
    """True if this image is excluded by --exclude_image or is an excluded STIR scan of T2W_FS."""
    if (modality, folder_name) in EXCLUDED_IMAGES:
        return True
    return modality == 'T2W_FS' and folder_name in excluded_segmentations()


def drop_subjects_without_images(modality, version, pids):
    """
    With STIR excluded from T2W_FS, drop subjects whose only T2W_FS images are
    STIR: they would be in the labels and splits with no image, and WORC fails
    at classification. Returns the remaining IDs in the original order.
    """
    if not (modality == 'T2W_FS' and EXCLUDE_STIR):
        return pids
    kept = set()
    for img in glob.glob(os.path.join(EXP_DATA_ROOT, modality, version, '*', 'image.nii.gz')):
        folder = os.path.basename(os.path.dirname(img))
        if not is_excluded_image(modality, folder):
            kept.add(folder[:-3] if '_' in folder else folder)
    dropped = sorted(set(pids) - kept)
    if dropped:
        print(f'Dropped {len(dropped)} subjects with no image left after STIR exclusion: {dropped}')
    return [p for p in pids if p in kept]

def get_imgs_by_agegroup(modality, version, age_group, exp_name):
    """
    age_group = Children: age < 16 
    age_group = AYA: age >=16, age < 40 
    age_group = Older_adults: age >= 40
    """
    DATA_C['Age_Start'] = DATA_C['Age_Start'].replace(',','.', regex=True).astype(float)
    DATA_C['Age_group'] = DATA_C['Age_Start'].apply(categorize_age)
    included_pids = DATA_C[DATA_C['Age_group'] == age_group]['Patient'].tolist()
    included_pids = drop_subjects_without_images(modality, version, included_pids)

    exp_data_dir = os.path.join('/projects/0/prjs1425/Osteosarcoma_WORC/exp_data', exp_name, modality, version)
    os.makedirs(exp_data_dir, exist_ok=True)

    image_file_name = 'image.nii.gz'
    segmentation_file_name = 'mask.nii.gz'

    imagedatadir = f'/projects/0/prjs1425/Osteosarcoma_WORC/exp_data/{modality}/{version}'
    images = [p for p in glob.glob(os.path.join(imagedatadir, "*", image_file_name))
              if not is_excluded_image(modality, os.path.basename(os.path.dirname(p)))]

    # Filter images and segmentations to only include patients in the specified age group
    filtered_images = []
    filtered_segs = []
    
    for img_path in images:
        # Extract patient ID from the path 
        patient_id = os.path.basename(os.path.dirname(img_path))[:-3]
        if patient_id in included_pids:
            filtered_images.append(img_path)
            seg_path = img_path.replace(image_file_name, segmentation_file_name)
            if os.path.exists(seg_path):
                filtered_segs.append(seg_path)
    
    images_dict = {f"{os.path.basename(os.path.dirname(image))}_0": image for image in filtered_images}
    segs_dict = {f"{os.path.basename(os.path.dirname(seg))}_0": seg for seg in filtered_segs}
    
    # Generate CSV files with clinical features based on existing ones
    cli_csv = os.path.join(imagedatadir, 'clinical_features.csv')
    cli_csv_huvos = os.path.join(imagedatadir, 'clinical_features_with_Huvos.csv')
    patient_splits = os.path.join(imagedatadir, 'patient_splits.csv')
    
    def filter_csv_by_pids(csv_path, included_pids, is_splits_file=False):
        """Filter CSV files to only include specified patient IDs"""
        if not os.path.exists(csv_path):
            print(f"Warning: CSV file not found: {csv_path}")
            return None
        
        df = pd.read_csv(csv_path)
        
        if is_splits_file:
            # For splits files, filter each column to only include image IDs from our age group
            # First pass: find the maximum length needed for any column
            max_length = 0
            filtered_columns = {}
            
            for column in df.columns:
                original_ids = df[column].dropna().tolist()
                filtered_ids = []
                
                for image_id in original_ids:
                    # Extract base patient ID from image ID (remove _01, _02 suffix)
                    if pd.isna(image_id) or image_id == '':
                        continue
                    base_patient_id = image_id[:-3] if isinstance(image_id, str) and len(image_id) > 10 and '_' in image_id else image_id
                    if base_patient_id in included_pids:
                        filtered_ids.append(image_id)
                
                # Update maximum length
                max_length = max(max_length, len(filtered_ids))
                filtered_columns[column] = filtered_ids
            
            # Second pass: build the DataFrame with consistent length
            filtered_df = pd.DataFrame()
            for column, filtered_ids in filtered_columns.items():
                # Pad with empty strings to match the maximum length
                padded_ids = filtered_ids + [''] * (max_length - len(filtered_ids))
                filtered_df[column] = padded_ids
            
            print(f"Splits file: original shape {df.shape}, filtered shape {filtered_df.shape}")
            return filtered_df
        else:
            # For clinical feature files, filter rows based on Patient column
            if 'Patient' in df.columns:
                # Handle both subject-level and image-level patient IDs
                def get_base_patient_id(patient_id):
                    if isinstance(patient_id, str) and len(patient_id) > 10 and '_' in patient_id:
                        return patient_id[:-3]
                    return patient_id
                
                if df['Patient'].dtype == 'object':  # String type
                    df['base_patient'] = df['Patient'].apply(get_base_patient_id)
                    filtered_df = df[df['base_patient'].isin(included_pids)].copy()
                    filtered_df.drop('base_patient', axis=1, inplace=True)
                else:
                    filtered_df = df[df['Patient'].isin(included_pids)].copy()
                print(f"Clinical file: original shape {df.shape}, filtered shape {filtered_df.shape}")
                return filtered_df
            else:
                print(f"Warning: No 'Patient' column found in {csv_path}")
                return df
    
    # Filter and save all CSV files
    csv_files_to_filter = [
        (cli_csv, False),
        (cli_csv_huvos, False),
        (patient_splits, True),
    ]
    
    for csv_path, is_splits in csv_files_to_filter:
        if os.path.exists(csv_path):
            filtered_data = filter_csv_by_pids(csv_path, included_pids, is_splits)
            if filtered_data is not None:
                output_path = os.path.join(exp_data_dir, os.path.basename(csv_path))
                filtered_data.to_csv(output_path, index=False)
                print(f"Saved filtered {os.path.basename(csv_path)} to {output_path}")
    
    # Make label distribution based on image level from patient_splits
    def create_label_distribution(data_path, iter=20):
        """Create label distribution CSV based on patient splits and clinical features"""
        clinical_file = os.path.join(data_path, 'clinical_features_with_Huvos.csv')
        data_splits = os.path.join(data_path, 'patient_splits.csv')
        
        if not os.path.exists(clinical_file) or not os.path.exists(data_splits):
            print("Warning: Required files not found for label distribution")
            return None
        
        clinical_data = pd.read_csv(clinical_file)
        splits = pd.read_csv(data_splits)

        # Create a DataFrame to store all distribution information
        distribution_data = []
        
        for i in range(iter):
            train_col = f'{i}_train'
            test_col = f'{i}_test'
            
            if train_col not in splits.columns or test_col not in splits.columns:
                continue
                
            train_ids = splits[train_col].dropna().tolist()
            test_ids = splits[test_col].dropna().tolist()

            # Get labels for train and test sets
            train_labels = []
            for pid in train_ids:
                if pid and pid in clinical_data['Patient'].values:
                    label = clinical_data[clinical_data['Patient'] == pid]['Huvosnew'].values[0]
                    if pd.notna(label):
                        train_labels.append(label)
            
            test_labels = []
            for pid in test_ids:
                if pid and pid in clinical_data['Patient'].values:
                    label = clinical_data[clinical_data['Patient'] == pid]['Huvosnew'].values[0]
                    if pd.notna(label):
                        test_labels.append(label)

            # Calculate distributions
            train_total = len(train_labels)
            test_total = len(test_labels)
            
            train_0_count = train_labels.count(0)
            train_1_count = train_labels.count(1)
            test_0_count = test_labels.count(0)
            test_1_count = test_labels.count(1)
            
            train_0_pct = round(train_0_count/train_total, 3) if train_total > 0 else 0
            train_1_pct = round(train_1_count/train_total, 3) if train_total > 0 else 0
            test_0_pct = round(test_0_count/test_total, 3) if test_total > 0 else 0
            test_1_pct = round(test_1_count/test_total, 3) if test_total > 0 else 0

            # Store distribution data
            distribution_data.append({
                'iteration': i,
                'train_total': train_total,
                'train_label_0': train_0_count,
                'train_label_1': train_1_count,
                'train_pct_0': train_0_pct,
                'train_pct_1': train_1_pct,
                'test_total': test_total,
                'test_label_0': test_0_count,
                'test_label_1': test_1_count,
                'test_pct_0': test_0_pct,
                'test_pct_1': test_1_pct
            })

            print(f"Iteration {i}:")
            print(f"  Train set - Total: {train_total}, 0: {train_0_pct}, 1: {train_1_pct}")
            print(f"  Test set - Total: {test_total}, 0: {test_0_pct}, 1: {test_1_pct}")
        
        # Convert to DataFrame and save to CSV
        if distribution_data:
            distribution_df = pd.DataFrame(distribution_data)
            output_file = os.path.join(data_path, 'label_distributions.csv')
            distribution_df.to_csv(output_file, index=False)
            print(f"Label distributions saved to: {output_file}")
            return distribution_df
        else:
            print("No distribution data generated")
            return None
    
    # Create label distribution
    print("Creating label distributions...")
    distribution_df = create_label_distribution(exp_data_dir)
    
    return images_dict, segs_dict, exp_data_dir

def get_imgs_by_scanner(modality, version, exp_name, manufacturer='PHILIPS', tesla='1.5',
                       exclude_external=False):
    """
    Homogeneous sensitivity analysis: keep only patients whose images of
    `modality` were acquired on `manufacturer` at `tesla` Tesla.
    With exclude_external=True, external images (study description, see
    scanner_subset.EXTERNAL_STUDY_DESCRIPTION) also count as non-matching.

    Patient selection is done in scanner_subset.get_pids_by_scanner; the
    image and clinical files are then built the same way as the subtype
    analyses (see get_imgs_by_subtype).

    Returns the same tuple as get_imgs_by_subtype:
        (images_dict, segs_dict, exp_data_dir)
    """
    included_pids = get_pids_by_scanner(modality, MERGED_META,
                                        manufacturer=manufacturer, tesla=tesla,
                                        labels_csv=MAPPED_LABELS,
                                        exclude_external=exclude_external,
                                        exclude_stir=EXCLUDE_STIR)
    label = ' and not external' if exclude_external else ''
    print(f"{len(included_pids)} patients with {modality} on {manufacturer} at {tesla}T{label}")
    return get_imgs_by_subtype(modality, version, exp_name,
                               subtype=None, included_pids=included_pids)

# CTX_pre_op_new in WORC_clinical_input.csv is a LabelEncoder code (clean.py
# categorize). Codes follow the alphabetical order of the text values, checked
# against included_pid_full_cli_info_loc.csv (105 patients):
#   0 '1 MAP or 2 AP' (4), 1 '2 MAP or 3 AP' (89), 2 '<1 MAP or <2 AP' (2),
#   3 '>2 MAP or >3 AP' (6), 4 unknown/blank (4)
CTX_PRE_OP_CODES = {'1 MAP or 2 AP': 0, '2 MAP or 3 AP': 1, '<1 MAP or <2 AP': 2,
                    '>2 MAP or >3 AP': 3, 'unknown': 4}


def get_imgs_by_chemo(modality, version, exp_name, regimen='2 MAP or 3 AP'):
    """
    Keep only patients whose pre-operative chemotherapy is `regimen`
    (a text category from CTX_PRE_OP_CODES). The label file stores the code,
    so the regimen is selected by its code.
    Returns the same tuple as get_imgs_by_subtype.
    """
    if regimen not in CTX_PRE_OP_CODES:
        raise ValueError(f"Unknown regimen '{regimen}'. Known: {sorted(CTX_PRE_OP_CODES)}")
    code = CTX_PRE_OP_CODES[regimen]
    included_pids = DATA_C.loc[DATA_C['CTX_pre_op_new'] == code, 'Patient'].tolist()
    if not included_pids:
        raise ValueError(f"No patients with CTX_pre_op_new code {code} ({regimen}).")
    print(f"{len(included_pids)} patients with CTX_pre_op_new = {code} ({regimen})")
    return get_imgs_by_subtype(modality, version, exp_name, subtype=None, included_pids=included_pids)


EXCLUDED_T2W_FS_STIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'excluded_T2W_FS_STIR.csv')


def get_imgs_excluding_segmentations(modality, version, exp_name, excluded_csv=EXCLUDED_T2W_FS_STIR):
    """
    Images of `modality` without the segmentations listed in excluded_csv
    (column 'segmentation', e.g. OS_000014_02). Used for T2W_FS without STIR.

    Exclusion is per segmentation, not per subject: a subject keeps its other
    images. A subject is in the clinical file only if at least one image remains.
    Returns the same tuple as get_imgs_by_subtype.
    """
    with open(excluded_csv, newline='') as f:
        excluded = {r['segmentation'].strip() for r in csv.DictReader(f)}

    image_dir = os.path.join(EXP_DATA_ROOT, modality, version)
    all_segs = [os.path.basename(os.path.dirname(p))
                for p in glob.glob(os.path.join(image_dir, '*', 'image.nii.gz'))]
    missing = sorted(excluded - set(all_segs))
    if missing:
        raise ValueError(f'Excluded segmentations not found in {image_dir}: {missing}')

    kept = [s for s in all_segs if s not in excluded]
    included_pids = sorted({s[:-3] if '_' in s else s for s in kept})
    print(f'{len(excluded)} segmentations excluded; {len(kept)} kept from {len(included_pids)} subjects')

    images_dict, segs_dict, exp_data_dir = get_imgs_by_subtype(
        modality, version, exp_name, subtype=None, included_pids=included_pids)

    # get_imgs_by_subtype takes every image of an included subject; drop the excluded ones.
    # Keys are '<segmentation>_0'.
    images_dict = {k: v for k, v in images_dict.items() if k[:-2] not in excluded}
    segs_dict = {k: v for k, v in segs_dict.items() if k[:-2] not in excluded}
    print(f'{len(images_dict)} images after exclusion')
    return images_dict, segs_dict, exp_data_dir


def get_imgs_by_subtype(modality, version, exp_name, subtype=None, col_name='Diagnosis_high', included_pids=None):
    """
    Filter images by diagnosis subtype, or by an explicit list of patients.

    subtype = 'conventional': Diagnosis_high = 1 (conventional osteosarcoma)
    included_pids: if given, these patient IDs are used directly and
                   `subtype` is ignored (used by get_imgs_by_scanner).
    """
    # Filter patients based on Diagnosis_high column, unless a list is given
    if included_pids is not None:
        print(f"Using {len(included_pids)} patients given directly")
    elif subtype == 'conventional':
        included_pids = DATA_C[DATA_C[col_name] == 1]['Patient'].tolist()
    elif subtype == 'loc_prim_code':
        included_pids = DATA_C_LOC[DATA_C_LOC[col_name] == 2]['Patient'].tolist()
    else:
        raise ValueError(f"Invalid subtype: {subtype}. Must be 'conventional' or 'loc_prim_code' for now")

    included_pids = drop_subjects_without_images(modality, version, included_pids)
    print(f"Found {len(included_pids)} patients with {col_name} = {1 if subtype == 'high' else 0}")

    exp_data_dir = os.path.join('/projects/0/prjs1425/Osteosarcoma_WORC/exp_data', exp_name, modality, version)
    os.makedirs(exp_data_dir, exist_ok=True)

    image_file_name = 'image.nii.gz'
    segmentation_file_name = 'mask.nii.gz'

    imagedatadir = f'/projects/0/prjs1425/Osteosarcoma_WORC/exp_data/{modality}/{version}/'
    images = [p for p in glob.glob(os.path.join(imagedatadir, "*", image_file_name))
              if not is_excluded_image(modality, os.path.basename(os.path.dirname(p)))]

    # Filter images and segmentations to only include patients with the specified subtype
    filtered_images = []
    filtered_segs = []

    for img_path in images:
        # Extract patient ID from the path
        patient_id = os.path.basename(os.path.dirname(img_path))[:-3]
        if patient_id in included_pids:
            filtered_images.append(img_path)
            seg_path = img_path.replace(image_file_name, segmentation_file_name)
            if os.path.exists(seg_path):
                filtered_segs.append(seg_path)

    print(f"Filtered to {len(filtered_images)} images and {len(filtered_segs)} segmentations")

    images_dict = {f"{os.path.basename(os.path.dirname(image))}_0": image for image in filtered_images}
    segs_dict = {f"{os.path.basename(os.path.dirname(seg))}_0": seg for seg in filtered_segs}

    # Generate CSV files with clinical features based on existing ones
    cli_csv = os.path.join(imagedatadir, 'clinical_features.csv')
    cli_csv_huvos = os.path.join(imagedatadir, 'clinical_features_with_Huvos.csv')
    patient_splits = os.path.join(imagedatadir, 'patient_splits.csv')

    def filter_csv_by_pids(csv_path, included_pids, is_splits_file=False):
        """Filter CSV files to only include specified patient IDs"""
        if not os.path.exists(csv_path):
            print(f"Warning: CSV file not found: {csv_path}")
            return None

        df = pd.read_csv(csv_path)

        if is_splits_file:
            # For splits files, filter each column to only include image IDs from our subtype
            max_length = 0
            filtered_columns = {}

            for column in df.columns:
                original_ids = df[column].dropna().tolist()
                filtered_ids = []

                for image_id in original_ids:
                    # Extract base patient ID from image ID (remove _01, _02 suffix)
                    if pd.isna(image_id) or image_id == '':
                        continue
                    base_patient_id = image_id[:-3] if isinstance(image_id, str) and len(image_id) > 10 and '_' in image_id else image_id
                    if base_patient_id in included_pids:
                        filtered_ids.append(image_id)

                # Update maximum length
                max_length = max(max_length, len(filtered_ids))
                filtered_columns[column] = filtered_ids

            # Build the DataFrame with consistent length
            filtered_df = pd.DataFrame()
            for column, filtered_ids in filtered_columns.items():
                # Pad with empty strings to match the maximum length
                padded_ids = filtered_ids + [''] * (max_length - len(filtered_ids))
                filtered_df[column] = padded_ids

            print(f"Splits file: original shape {df.shape}, filtered shape {filtered_df.shape}")
            return filtered_df
        else:
            # For clinical feature files, filter rows based on Patient column
            if 'Patient' in df.columns:
                # Handle both subject-level and image-level patient IDs
                def get_base_patient_id(patient_id):
                    if isinstance(patient_id, str) and len(patient_id) > 10 and '_' in patient_id:
                        return patient_id[:-3]
                    return patient_id

                if df['Patient'].dtype == 'object':  # String type
                    df['base_patient'] = df['Patient'].apply(get_base_patient_id)
                    filtered_df = df[df['base_patient'].isin(included_pids)].copy()
                    filtered_df.drop('base_patient', axis=1, inplace=True)
                else:
                    filtered_df = df[df['Patient'].isin(included_pids)].copy()
                print(f"Clinical file: original shape {df.shape}, filtered shape {filtered_df.shape}")
                return filtered_df
            else:
                print(f"Warning: No 'Patient' column found in {csv_path}")
                return df

    # Filter and save all CSV files
    csv_files_to_filter = [
        (cli_csv, False),
        (cli_csv_huvos, False),
        (patient_splits, True),
    ]

    for csv_path, is_splits in csv_files_to_filter:
        if os.path.exists(csv_path):
            filtered_data = filter_csv_by_pids(csv_path, included_pids, is_splits)
            if filtered_data is not None:
                output_path = os.path.join(exp_data_dir, os.path.basename(csv_path))
                filtered_data.to_csv(output_path, index=False)
                print(f"Saved filtered {os.path.basename(csv_path)} to {output_path}")

    # Create label distribution based on image level from patient_splits
    def create_label_distribution(data_path, iter=20):
        """Create label distribution CSV based on patient splits and clinical features"""
        clinical_file = os.path.join(data_path, 'clinical_features_with_Huvos.csv')
        data_splits = os.path.join(data_path, 'patient_splits.csv')

        if not os.path.exists(clinical_file) or not os.path.exists(data_splits):
            print("Warning: Required files not found for label distribution")
            return None

        clinical_data = pd.read_csv(clinical_file)
        splits = pd.read_csv(data_splits)

        # Create a DataFrame to store all distribution information
        distribution_data = []

        for i in range(iter):
            train_col = f'{i}_train'
            test_col = f'{i}_test'

            if train_col not in splits.columns or test_col not in splits.columns:
                continue

            train_ids = splits[train_col].dropna().tolist()
            test_ids = splits[test_col].dropna().tolist()

            # Get labels for train and test sets
            train_labels = []
            for pid in train_ids:
                if pid and pid in clinical_data['Patient'].values:
                    label = clinical_data[clinical_data['Patient'] == pid]['Huvosnew'].values[0]
                    if pd.notna(label):
                        train_labels.append(label)

            test_labels = []
            for pid in test_ids:
                if pid and pid in clinical_data['Patient'].values:
                    label = clinical_data[clinical_data['Patient'] == pid]['Huvosnew'].values[0]
                    if pd.notna(label):
                        test_labels.append(label)

            # Calculate distributions
            train_total = len(train_labels)
            test_total = len(test_labels)

            train_0_count = train_labels.count(0)
            train_1_count = train_labels.count(1)
            test_0_count = test_labels.count(0)
            test_1_count = test_labels.count(1)

            train_0_pct = round(train_0_count/train_total, 3) if train_total > 0 else 0
            train_1_pct = round(train_1_count/train_total, 3) if train_total > 0 else 0
            test_0_pct = round(test_0_count/test_total, 3) if test_total > 0 else 0
            test_1_pct = round(test_1_count/test_total, 3) if test_total > 0 else 0

            # Store distribution data
            distribution_data.append({
                'iteration': i,
                'train_total': train_total,
                'train_label_0': train_0_count,
                'train_label_1': train_1_count,
                'train_pct_0': train_0_pct,
                'train_pct_1': train_1_pct,
                'test_total': test_total,
                'test_label_0': test_0_count,
                'test_label_1': test_1_count,
                'test_pct_0': test_0_pct,
                'test_pct_1': test_1_pct
            })

            print(f"Iteration {i}:")
            print(f"  Train set - Total: {train_total}, 0: {train_0_pct}, 1: {train_1_pct}")
            print(f"  Test set - Total: {test_total}, 0: {test_0_pct}, 1: {test_1_pct}")

        # Convert to DataFrame and save to CSV
        if distribution_data:
            distribution_df = pd.DataFrame(distribution_data)
            output_file = os.path.join(data_path, 'label_distributions.csv')
            distribution_df.to_csv(output_file, index=False)
            print(f"Label distributions saved to: {output_file}")
            return distribution_df
        else:
            print("No distribution data generated")
            return None

    # Create label distribution
    print("Creating label distributions...")
    distribution_df = create_label_distribution(exp_data_dir)

    return images_dict, segs_dict, exp_data_dir


def get_imgs_by_mrigroup(modalities, version, exp_name):
    """
    modalities: List, e.g., ['T1W', 'T1W_FS_C']
    version: str
    exp_name: str
    """
    # Create experiment directory (combined for all modalities)
    exp_data_dir = os.path.join('/projects/0/prjs1425/Osteosarcoma_WORC/exp_data', exp_name, version)
    os.makedirs(exp_data_dir, exist_ok=True)

    image_file_name = 'image.nii.gz'
    segmentation_file_name = 'mask.nii.gz'

    # Collect all images and segmentations across modalities
    all_images = []
    all_segmentations = []
    
    for modality in modalities:
        imagedatadir = f'/projects/0/prjs1425/Osteosarcoma_WORC/exp_data/{modality}/{version}'
        images = [p for p in glob.glob(os.path.join(imagedatadir, "*", image_file_name))
              if not is_excluded_image(modality, os.path.basename(os.path.dirname(p)))]
        
        for img_path in images:
            seg_path = img_path.replace(image_file_name, segmentation_file_name)
            if os.path.exists(seg_path):
                all_images.append((modality, img_path))
                all_segmentations.append((modality, seg_path))
    
    # Extract unique patient IDs across all modalities
    patient_to_modalities = {}
    for modality, img_path in all_images:
        # Extract patient ID from path (assuming format: .../PatientID_01/image.nii.gz)
        patient_dir = os.path.basename(os.path.dirname(img_path))
        # Remove the trailing _01, _02, etc. to get base patient ID
        if '_' in patient_dir:
            base_patient_id = patient_dir[:-3]
        else:
            base_patient_id = patient_dir
        
        if base_patient_id not in patient_to_modalities:
            patient_to_modalities[base_patient_id] = []
        
        if modality not in patient_to_modalities[base_patient_id]:
            patient_to_modalities[base_patient_id].append(modality)
    
    # Create dictionaries with unique IDs (modality prefix approach)
    images_dict = {}
    segs_dict = {}
    
    # Also track which patients have all requested modalities
    patients_with_all_modalities = []
    for patient_id, patient_modalities in patient_to_modalities.items():
        # Check if patient has all requested modalities
        if all(modality in patient_modalities for modality in modalities):
            patients_with_all_modalities.append(patient_id)
    
    print(f"Total patients with all modalities ({modalities}): {len(patients_with_all_modalities)}")
    print(f"Total images across all modalities: {len(all_images)}")
    
    # Process images and create unique IDs
    for modality, img_path in all_images:
        patient_dir = os.path.basename(os.path.dirname(img_path))
        
        # Extract patient ID without the suffix
        if '_' in patient_dir:
            base_patient_id = patient_dir[:-3]
            suffix = patient_dir[-3:]  # Keep _01, _02, etc.
        else:
            base_patient_id = patient_dir
            suffix = "_0"
        
        # Only include patients that have all requested modalities
        if base_patient_id not in patients_with_all_modalities:
            continue
        
        # Create unique ID with modality prefix
        unique_id = f"{base_patient_id}{suffix}_{modality}"
        
        # Check for duplicates (shouldn't happen with modality prefix)
        if unique_id in images_dict:
            print(f"Warning: Duplicate ID found: {unique_id}")
            # Add a counter if needed
            counter = 1
            while f"{unique_id}_{counter}" in images_dict:
                counter += 1
            unique_id = f"{unique_id}_{counter}"
        
        images_dict[unique_id] = img_path
        
        # Add corresponding segmentation
        seg_path = img_path.replace(image_file_name, segmentation_file_name)
        if os.path.exists(seg_path):
            segs_dict[unique_id] = seg_path
    
    # Filter CSV files to include only patients with all modalities
    # Use the first modality directory to find CSV files
    generate_clinical_features_bylist(pid_list=patients_with_all_modalities, save_path=exp_data_dir)
    modify_split_bypids(pid_list=patients_with_all_modalities, excel_file_path=DEFAULT_SPLITS, save_path=exp_data_dir, level='subject')

    # Create label distribution (reusing the function from get_imgs_by_agegroup)
    def create_label_distribution(data_path, iter=20):
        """Create label distribution CSV based on patient splits and clinical features"""
        clinical_file = os.path.join(data_path, 'clinical_features_with_Huvos.csv')
        data_splits = os.path.join(data_path, 'patient_splits.csv')
        
        if not os.path.exists(clinical_file) or not os.path.exists(data_splits):
            print("Warning: Required files not found for label distribution")
            return None
        
        clinical_data = pd.read_csv(clinical_file)
        splits = pd.read_csv(data_splits)

        distribution_data = []
        
        for i in range(iter):
            train_col = f'{i}_train'
            test_col = f'{i}_test'
            
            if train_col not in splits.columns or test_col not in splits.columns:
                continue
                
            train_ids = splits[train_col].dropna().tolist()
            test_ids = splits[test_col].dropna().tolist()

            # Get base patient IDs for label lookup
            train_base_ids = []
            for pid in train_ids:
                train_base_ids.append(pid)
            
            test_base_ids = []
            for pid in test_ids:
                test_base_ids.append(pid)

            # Get labels from clinical data
            train_labels = []
            for base_id in train_base_ids:
                # Look up in clinical data (Patient column might have full IDs or base IDs)
                matching_rows = clinical_data[
                    clinical_data['Patient'].apply(
                        lambda x: (isinstance(x, str) and '_' in x and x[-3:].isdigit() and x[:-3] == base_id) 
                        or (x == base_id)
                    )
                ]
                if not matching_rows.empty:
                    label = matching_rows.iloc[0]['Huvosnew']
                    if pd.notna(label):
                        train_labels.append(label)
            
            test_labels = []
            for base_id in test_base_ids:
                matching_rows = clinical_data[
                    clinical_data['Patient'].apply(
                        lambda x: (isinstance(x, str) and '_' in x and x[-3:].isdigit() and x[:-3] == base_id) 
                        or (x == base_id)
                    )
                ]
                if not matching_rows.empty:
                    label = matching_rows.iloc[0]['Huvosnew']
                    if pd.notna(label):
                        test_labels.append(label)

            # Calculate distributions
            train_total = len(train_labels)
            test_total = len(test_labels)
            
            train_0_count = train_labels.count(0)
            train_1_count = train_labels.count(1)
            test_0_count = test_labels.count(0)
            test_1_count = test_labels.count(1)
            
            train_0_pct = round(train_0_count/train_total, 3) if train_total > 0 else 0
            train_1_pct = round(train_1_count/train_total, 3) if train_total > 0 else 0
            test_0_pct = round(test_0_count/test_total, 3) if test_total > 0 else 0
            test_1_pct = round(test_1_count/test_total, 3) if test_total > 0 else 0

            distribution_data.append({
                'iteration': i,
                'train_total': train_total,
                'train_label_0': train_0_count,
                'train_label_1': train_1_count,
                'train_pct_0': train_0_pct,
                'train_pct_1': train_1_pct,
                'test_total': test_total,
                'test_label_0': test_0_count,
                'test_label_1': test_1_count,
                'test_pct_0': test_0_pct,
                'test_pct_1': test_1_pct
            })

            print(f"Iteration {i}:")
            print(f"  Train set - Total: {train_total}, 0: {train_0_pct}, 1: {train_1_pct}")
            print(f"  Test set - Total: {test_total}, 0: {test_0_pct}, 1: {test_1_pct}")
        
        if distribution_data:
            distribution_df = pd.DataFrame(distribution_data)
            output_file = os.path.join(data_path, 'label_distributions.csv')
            distribution_df.to_csv(output_file, index=False)
            print(f"Label distributions saved to: {output_file}")
            return distribution_df
        else:
            print("No distribution data generated")
            return None
    
    # Create label distribution
    print("Creating label distributions...")
    distribution_df = create_label_distribution(exp_data_dir)
    
    return images_dict, segs_dict, exp_data_dir



EXP_DATA_ROOT = '/projects/0/prjs1425/Osteosarcoma_WORC/exp_data'
DUMMY_DATA_ROOT = os.path.join(EXP_DATA_ROOT, 'dummy')


def get_subjects_by_modality(modality, version):
    """Subject IDs with a complete image + mask in one modality and version."""
    image_file_name = 'image.nii.gz'
    segmentation_file_name = 'mask.nii.gz'
    source_dir = os.path.join(EXP_DATA_ROOT, modality, version)
    pids = set()
    for img_path in glob.glob(os.path.join(source_dir, '*', image_file_name)):
        if not os.path.exists(img_path.replace(image_file_name, segmentation_file_name)):
            continue
        patient_dir = os.path.basename(os.path.dirname(img_path))
        if is_excluded_image(modality, patient_dir):
            continue
        # Remove the trailing _01, _02, etc. to get the subject ID
        pids.add(patient_dir[:-3] if '_' in patient_dir else patient_dir)
    return pids


def get_dummy_imgs_by_modality(source_modality, version, exp_name):
    """
    Clinical-only baseline on the dummy images, restricted to the subjects
    that have source_modality in this version. source_modality can be one
    modality ('T1W') or several joined by '+' ('T1W+T1W_FS_C'); then only
    subjects with all of them are used, as in get_imgs_by_mrigroup.

    Every subject has one dummy image and mask (the same files for all),
    so each subject appears once no matter how many images it has.
    The clinical and split files are written to exp_data/<exp_name>/<version>;
    the shared dummy folder is not modified.
    """
    image_file_name = 'image.nii.gz'
    segmentation_file_name = 'mask.nii.gz'

    modalities = source_modality.split('+')
    per_modality = {m: get_subjects_by_modality(m, version) for m in modalities}
    for m, pids in per_modality.items():
        print(f"Subjects with {m} ({version}): {len(pids)}")
    source_pids = set.intersection(*per_modality.values())

    # Keep only subjects that also have a dummy image. The dummy images are
    # the same for every version, so they are read from dummy/v0 (the only
    # dummy folder); the output folder below still uses the requested version.
    dummy_dir = os.path.join(DUMMY_DATA_ROOT, 'v0')
    dummy_pids = sorted(pid for pid in source_pids
                        if os.path.exists(os.path.join(dummy_dir, pid, image_file_name)))
    skipped = sorted(source_pids - set(dummy_pids))

    print(f"Subjects with all of {source_modality} ({version}): {len(source_pids)}; "
          f"with a dummy image: {len(dummy_pids)}")
    if skipped:
        print(f"Warning: {len(skipped)} subjects have no dummy image and are skipped: {skipped}")
    if not dummy_pids:
        raise ValueError(f'No dummy images found for the subjects of {source_modality} ({version}).')

    images_dict = {}
    segs_dict = {}
    for pid in dummy_pids:
        images_dict[pid] = os.path.join(dummy_dir, pid, image_file_name)
        segs_dict[pid] = os.path.join(dummy_dir, pid, segmentation_file_name)

    # Same clinical and split files as the other subgroups, for these subjects only
    exp_data_dir = os.path.join(EXP_DATA_ROOT, exp_name, version)
    os.makedirs(exp_data_dir, exist_ok=True)
    generate_clinical_features_bylist(pid_list=dummy_pids, save_path=exp_data_dir)
    modify_split_bypids(pid_list=dummy_pids, excel_file_path=DEFAULT_SPLITS,
                        save_path=exp_data_dir, level='subject')

    return images_dict, segs_dict, exp_data_dir


# Categorize ages into groups
def categorize_age(age):
    if age < 16:
        return "Children"
    elif 16 <= age < 40:
        return "AYA"
    else:
        return "Older_adults"

if __name__ == '__main__':

    # modalities = ['T1W', 'T1W_FS_C', 'T2W_FS']
    # versions = ['v0', 'v1', 'v9']
    # age_groups = ['Children', 'AYA', 'Older_adults']

    # for m in modalities:
    #     for v in versions:
    #         for group in age_groups:
    #             get_imgs_by_agegroup(modality=m, version=v, age_group=group, exp_name=group)


    # test for mri group
    combos = ['T1W+T1W_FS_C+T2W_FS',  'T1W+T1W_FS_C', 'T1W_FS_C+T2W_FS', 'T1W+T2W_FS']
    for combo in combos:
        modalities = combo.split('+')
        images_dict, segs_dict, exp_data_dir = get_imgs_by_mrigroup(modalities, 'v0', combo)

def create_overfit_splits(data_path, n_splits=20):
    """Create overfit splits where all data is in training set"""
    data_splits = os.path.join(data_path, 'patient_splits.csv')
    
    if not os.path.exists(data_splits):
        print("Warning: patient_splits.csv not found for overfit splits")
        return None
    
    splits = pd.read_csv(data_splits)
    all_image_ids = []
    
    # Collect all image IDs from all iterations
    for i in range(n_splits):
        train_col = f'{i}_train'
        test_col = f'{i}_test'
        
        if train_col in splits.columns:
            all_image_ids.extend(splits[train_col].dropna().tolist())
        if test_col in splits.columns:
            all_image_ids.extend(splits[test_col].dropna().tolist())
    
    all_image_ids = list(set(all_image_ids))  # Unique IDs
    max_length = len(all_image_ids)
    
    # Create new splits DataFrame and keep the test sets to be same as given splits
    overfit_splits = pd.DataFrame()
    for i in range(n_splits):
        overfit_splits[f'{i}_train'] = all_image_ids
        overfit_splits[f'{i}_test'] = splits[f'{i}_test']
    
    output_file = os.path.join(data_path, 'patient_overfit_splits.csv')
    overfit_splits.to_csv(output_file, index=False)
    print(f"Overfit splits saved to: {output_file}")
    return overfit_splits

