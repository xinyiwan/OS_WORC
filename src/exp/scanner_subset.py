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


def get_pids_by_scanner(modality, meta_csv, manufacturer='PHILIPS', tesla='1.5'):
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

    Returns
    -------
    list of str
        Sorted patient IDs (Subject column). Patients without any included
        image of this modality are not returned.
    """
    with open(meta_csv, newline='', encoding='utf-8-sig', errors='replace') as f:
        rows = list(csv.DictReader(f))

    # Keep only included images of this modality
    rows = [r for r in rows
            if r['included'].strip().lower() == 'yes'
            and r['modality'].strip() == modality]

    # For each patient: True only if every image matches
    all_match = {}
    for r in rows:
        subject = r['Subject'].strip()
        matches = (manufacturer.upper() in r['Manufacturer'].upper()
                   and r['Tesla'].strip() == tesla)
        all_match[subject] = all_match.get(subject, True) and matches

    return sorted(pid for pid, ok in all_match.items() if ok)
