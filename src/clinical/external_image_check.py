"""
Flag which included images (and subjects) come from an external source.

An image is external when its study_description in the image records is
"Fotomateriaal van extern". Included images are the rows of
included_images_app.csv (included == 'yes'), matched to the image records on
(Subject, session == Experiment, scan == Scan).

Outputs (written next to the clinical analysis files):
  - included_images_external_flag.csv   one row per included image
  - included_subjects_external_flag.csv one row per included subject

Usage:
    python src/clinical/external_image_check.py
"""
import csv
import os
from collections import Counter, defaultdict

BASE = "/Volumes/SanDisk/Osteosarcoma/shark_data/shark/"
IMAGE_RECORDS = os.path.join(BASE, "image_records",
                             "Osteo_Sarcoma_xnatsort_20250319_0707_0922_mapped_labels.csv")
INCLUDED_IMAGES = os.path.join(BASE, "preprocessing", "modality", "included_images_app.csv")
SCAN_CENTER = os.path.join(BASE, "preprocessing", "clinical_analysis",
                           "included_pid_full_cli_info_loc_scancenter.csv")
OUT_DIR = os.path.join(BASE, "preprocessing", "clinical_analysis")

EXTERNAL_LABEL = "Fotomateriaal van extern"


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig", errors="replace") as f:
        return list(csv.DictReader(f))


def main():
    image_records = read_csv(IMAGE_RECORDS)
    included_images = [r for r in read_csv(INCLUDED_IMAGES)
                       if r["included"].strip().lower() == "yes"]
    scan_center = {r["Subject"].strip(): r["scan_center"].strip()
                   for r in read_csv(SCAN_CENTER)}

    # (Subject, Experiment, Scan) -> set of study_description values
    descriptions = defaultdict(set)
    for r in image_records:
        key = (r["Subject"].strip(), r["Experiment"].strip(), r["Scan"].strip())
        descriptions[key].add(r["study_description"].strip())

    # Image-level flags
    image_rows = []
    unmatched = 0
    for r in included_images:
        subject = r["Subject"].strip()
        key = (subject, r["session"].strip(), r["scan"].strip())
        if key not in descriptions:
            unmatched += 1
        is_external = EXTERNAL_LABEL in descriptions.get(key, set())
        image_rows.append({
            "Subject": subject,
            "session": r["session"].strip(),
            "scan": r["scan"].strip(),
            "image_name": r["image_name"].strip(),
            "modality": r["modality"].strip(),
            "scan_center": scan_center.get(subject, ""),
            "is_external": "yes" if is_external else "no",
        })

    # Subject-level flags
    per_subject = defaultdict(lambda: {"total": 0, "external": 0})
    for row in image_rows:
        per_subject[row["Subject"]]["total"] += 1
        if row["is_external"] == "yes":
            per_subject[row["Subject"]]["external"] += 1

    subject_rows = []
    for subject in sorted(per_subject):
        counts = per_subject[subject]
        subject_rows.append({
            "Subject": subject,
            "scan_center": scan_center.get(subject, ""),
            "n_included_images": counts["total"],
            "n_external_images": counts["external"],
            "has_external": "yes" if counts["external"] > 0 else "no",
        })

    os.makedirs(OUT_DIR, exist_ok=True)
    image_out = os.path.join(OUT_DIR, "included_images_external_flag.csv")
    subject_out = os.path.join(OUT_DIR, "included_subjects_external_flag.csv")
    write_csv(image_out, image_rows)
    write_csv(subject_out, subject_rows)

    # Summary
    n_ext_img = sum(r["is_external"] == "yes" for r in image_rows)
    n_ext_subj = sum(r["has_external"] == "yes" for r in subject_rows)
    print(f"Included images: {len(image_rows)} (unmatched to image records: {unmatched})")
    print(f"External images: {n_ext_img} ({n_ext_img / len(image_rows) * 100:.1f}%)")
    print(f"Included subjects: {len(subject_rows)}")
    print(f"Subjects with >=1 external image: {n_ext_subj}")
    by_center = Counter((r["scan_center"], r["has_external"]) for r in subject_rows)
    for center in sorted({r["scan_center"] for r in subject_rows}):
        print(f"  {center}: with external={by_center[(center, 'yes')]}, "
              f"without={by_center[(center, 'no')]}")
    print(f"Wrote {image_out}")
    print(f"Wrote {subject_out}")


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
