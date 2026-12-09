"""
Select patients by scanner manufacturer and field strength.

Used for the homogeneous sensitivity analysis: keep only the patients whose
images of one MRI modality were acquired on a Philips scanner at 1.5 T.

Source file: preprocessing/meta/merged_output.csv
    One row per image, with the DICOM metadata columns `Manufacturer`
    and `Tesla`, plus `Subject` (the patient ID) and `included` ('yes'/'no').

Homogeneity rule (per patient and modality):
    A patient is kept only if ALL of their included images of that modality
    match the manufacturer and the field strength. In the current data this
    gives the same result as "ANY image matches", because every patient has
    either only matching or only non-matching images per modality.
"""
import csv
import os
import re


# Numeric codes for the ComBat batch column. WORC requires numeric label
# columns, so the vendor name cannot be written as text.
BATCH_CODES = {'PHILIPS': 0, 'SIEMENS': 1, 'GE': 2}


def vendor_of(manufacturer_text):
    """
    Map a raw DICOM Manufacturer string to a vendor name.
    'PHILIPS MEDICAL SYSTEMS' and 'PHILIPS HEALTHCARE' -> 'PHILIPS'
    'SIEMENS' -> 'SIEMENS', 'GE MEDICAL SYSTEMS' -> 'GE'
    Anything else is returned upper-cased with spaces replaced by '_'.
    """
    text = manufacturer_text.strip().upper()
    if 'PHILIPS' in text:
        return 'PHILIPS'
    if 'SIEMENS' in text:
        return 'SIEMENS'
    if re.match(r'^GE\b', text):
        return 'GE'
    return text.replace(' ', '_')


def get_manufacturer_by_subject(meta_csv):
    """
    Return {Subject: vendor} for all included images in merged_output.csv.

    Raises ValueError if a subject has images from more than one vendor,
    because the batch label for ComBat must be one value per patient.
    """
    with open(meta_csv, newline='', encoding='utf-8-sig', errors='replace') as f:
        rows = [r for r in csv.DictReader(f) if r['included'].strip().lower() == 'yes']

    vendors = {}
    for r in rows:
        vendors.setdefault(r['Subject'].strip(), set()).add(vendor_of(r['Manufacturer']))

    conflicts = {s: v for s, v in vendors.items() if len(v) > 1}
    if conflicts:
        raise ValueError(f'Subjects with more than one manufacturer: {conflicts}')
    return {s: next(iter(v)) for s, v in vendors.items()}


def add_batch_column(label_csv, meta_csv, column='Manufacturer'):
    """
    Add (or replace) a per-patient batch column in a label file, so that
    WORC's ComBat step can use it as the batch variable.

    label_csv : the file used as labels, e.g. clinical_features_with_Huvos.csv.
                Must have a 'Patient' column. Patient IDs may be subject IDs
                (OS_000001) or image-level IDs (OS_000001_01); the _NN suffix
                is removed before matching.
    meta_csv  : merged_output.csv with Manufacturer per image.

    The batch is written as a number (see BATCH_CODES: PHILIPS=0, SIEMENS=1,
    GE=2), because WORC reads all label columns as numbers. The file is
    rewritten in place. Raises ValueError if any patient in
    label_csv has no manufacturer, because ComBat cannot handle missing batches.
    """
    import pandas as pd

    labels = pd.read_csv(label_csv)
    manufacturers = get_manufacturer_by_subject(meta_csv)

    def subject_of(patient):
        # 'OS_000001_01' -> 'OS_000001'. Keep only the OS_<digits> prefix,
        # because subject IDs also end in digits.
        text = str(patient).strip()
        match = re.match(r'(OS_\d+)', text)
        return match.group(1) if match else text

    batch = labels['Patient'].map(lambda p: manufacturers.get(subject_of(p)))
    missing = sorted(set(labels.loc[batch.isna(), 'Patient'].map(subject_of)))
    if missing:
        raise ValueError(f'No manufacturer found for: {missing}')

    unknown = sorted(set(batch.dropna()) - set(BATCH_CODES))
    if unknown:
        raise ValueError(f'Unknown manufacturer(s): {unknown}. Add them to BATCH_CODES.')
    # WORC reads every label column as a number, so store the numeric code
    labels[column] = batch.map(BATCH_CODES)
    tmp = label_csv + '.tmp'
    labels.to_csv(tmp, index=False)
    os.replace(tmp, label_csv)

    counts = labels[column].value_counts().to_dict()
    print(f'Added {column} to {label_csv}: {counts}')
    return labels


# Study description that marks an image as external (received from another
# centre). Applies to every vendor, so Philips and Siemens external images
# are both external.
EXTERNAL_STUDY_DESCRIPTION = 'Fotomateriaal van extern'


def get_external_flags(labels_csv):
    """
    Return {(Experiment, Scan): is_external} from the mapped labels file.

    An image is external when its study_description is
    EXTERNAL_STUDY_DESCRIPTION. Keys match the Experiment and Scan columns of
    merged_output.csv, so the flag can be looked up per image.
    """
    with open(labels_csv, newline='', encoding='utf-8-sig', errors='replace') as f:
        return {(r['Experiment'].strip(), r['Scan'].strip()):
                r['study_description'].strip() == EXTERNAL_STUDY_DESCRIPTION
                for r in csv.DictReader(f)}


def get_stir_keys(labels_csv):
    """{(Experiment, Scan)} of scans with Level_4 == 'STIR' in the mapped labels file."""
    with open(labels_csv, newline='', encoding='utf-8-sig', errors='replace') as f:
        return {(r['Experiment'].strip(), r['Scan'].strip())
                for r in csv.DictReader(f) if r['Level_4'].strip() == 'STIR'}


def get_pids_by_scanner(modality, meta_csv, manufacturer='PHILIPS', tesla='1.5',
                        labels_csv=None, exclude_external=False, exclude_stir=False):
    """
    Return the patient IDs whose images of `modality` are all acquired on
    `manufacturer` at `tesla` Tesla.

    Parameters
    ----------
    modality : str
        MRI modality, e.g. 'T1W_FS_C' or 'T2W_FS'.
    meta_csv : str
        Path to merged_output.csv.
    manufacturer : str
        Text to look for in the Manufacturer column (case-insensitive).
        'PHILIPS' matches both 'PHILIPS MEDICAL SYSTEMS' and 'PHILIPS HEALTHCARE'.
    tesla : str
        Field strength as written in the file, e.g. '1.5'.
    labels_csv : str
        Path to the mapped labels file (study_description). Needed when
        exclude_external is True.
    exclude_external : bool
        If True, an image counts as a match only when it is not external.
        A patient is kept only if all of their images match (so one external
        image removes the patient).

    Returns
    -------
    list of str
        Sorted patient IDs (Subject column). Patients without any included
        image of this modality are not returned.
    """
    if exclude_external and labels_csv is None:
        raise ValueError('exclude_external=True needs labels_csv.')
    external = get_external_flags(labels_csv) if exclude_external else {}

    with open(meta_csv, newline='', encoding='utf-8-sig', errors='replace') as f:
        rows = list(csv.DictReader(f))

    # Keep only included images of this modality
    rows = [r for r in rows
            if r['included'].strip().lower() == 'yes'
            and r['modality'].strip() == modality]

    # STIR scans of T2W_FS are not part of the analysis, so they do not decide
    # whether a patient is kept
    if exclude_stir and modality == 'T2W_FS':
        if labels_csv is None:
            raise ValueError('exclude_stir=True needs labels_csv.')
        stir = get_stir_keys(labels_csv)
        rows = [r for r in rows if (r['Experiment'].strip(), r['Scan'].strip()) not in stir]

    # For each patient: True only if every image matches
    all_match = {}
    for r in rows:
        subject = r['Subject'].strip()
        matches = (manufacturer.upper() in r['Manufacturer'].upper()
                   and r['Tesla'].strip() == tesla)
        if exclude_external:
            key = (r['Experiment'].strip(), r['Scan'].strip())
            if key not in external:
                raise ValueError(f'No label row for {key}; check the mapped labels file.')
            matches = matches and not external[key]
        all_match[subject] = all_match.get(subject, True) and matches

    return sorted(pid for pid, ok in all_match.items() if ok)
