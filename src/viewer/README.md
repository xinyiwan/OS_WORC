# OSViewer

3D Slicer scripted module to browse the osteosarcoma dataset: type a subject id,
see its MRI series and the segmentation versions side by side. Read-only.
Modelled on BTViewer.

## Run

```bash
/Applications/Slicer.app/Contents/MacOS/Slicer \
  --additional-module-paths /Users/xinyi/Documents/github/OS_WORC/src/viewer/OSViewer
```

Then open **Examples ▸ OSViewer** (or add the folder under *Edit ▸ Application Settings ▸ Modules*).

## Use

1. **Subject** – type `12`, `000012` or `OS_000012` (Enter loads). Tags show whether images / segmentations exist. Clinical info comes from `src/revision/out/subject_table.csv` if present.
2. **Images** – pick the study; all series are listed with a guessed modality/plane. Series on the same grid as the segmentation are tagged `[seg grid]` and pre-checked.
   Check several (max 6) for side-by-side views (each in its own plane), or double-click one for four-up + 3D.
3. **Segmentation versions** – toggle v0 / v1 / v2 live (colours: blue / orange / green). Outline-only 2D and 3D surfaces are optional.

| Version | Definition |
| --- | --- |
| v0 | last prompt-based mask before FINAL (`segmentation_history/history.json`) |
| v1 | annotator `FINAL_*` in `segmentation_history` |
| v2 | expert `FINAL_*` in `review_correction` (else `review_redo`) |

## Segmentation source

The **Segmentation versions** panel has a source switch:

- **Native** – masks as annotated (unsmoothed), one grid per study, overlaid on any image in world space.
- **Resampled + smoothed (`gau_aff`)** – per-image masks from `shark_data/shark/OS_seg_resample/<subject>/<study>/gau_aff/`, the ones used for radiomics (listed in `preprocessing/dataloader/*_df.csv`). Each image shows only its own mask; in side-by-side mode each view shows its own image's masks. `aff_gau` and `nearest` variants (v0/v1 only) are also selectable.

Resampled file numbering differs from the v0/v1/v2 names above. Checked by Dice against the native masks, the viewer maps them by content so a version means the same in both modes:

| Viewer | Resampled file | Evidence |
| --- | --- | --- |
| v0 prompt-based | `SEG_9_*` | closest native mask (inferred; no unsmoothed copy exists) |
| v1 annotator FINAL | `SEG_0_*` | `nearest` copy is identical to native v1 (Dice 1.0) |
| v2 expert-reviewed | `SEG_1_*` | `nearest` copy is identical to native v2 (Dice 1.0) |

In the dataloader CSVs `seg_v0_path`/`seg_v1_path`/`seg_v9_path` point at `SEG_0`/`SEG_1`/`SEG_9`, i.e. their "v0" is the annotator FINAL and "v1" the expert-reviewed mask.

"Only included images" uses `preprocessing/modality/included_images_app.csv`.

Paths (image root, segmentation root, info CSV) are editable under **Paths** and remembered.
Defaults: `/Volumes/SanDisk/Osteosarcoma/os_data_tmp/reorg_DCM2NII` and `/Volumes/SanDisk/Osteosarcoma/OS_seg`.

## Notes
- **Align views to image** puts every slice view in its image's own acquisition plane/tilt and centres on the lesion. Loading does this automatically; use the button if you have moved the views. Masks and images are always in the same world coordinates; in a plane other than the image's own (e.g. axial cut of a coronal scan with 4.8 mm slices) the outline looks blocky, which is expected.
- Masks carry no link to their source image, so they are matched to images by grid; all versions are overlaid in world space on whichever image you view.
- If a study has several `FINAL_*` files in one folder, the latest by name is used (differs from `select_v1_seg`, which takes the first).
- Studies without segmentation still show images.
