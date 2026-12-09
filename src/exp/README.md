# simple_worc.py: how to run

Runs WORC (radiomics + clinical classifier) for one modality, with the
options set by `--mode`, `--label_type` and `--combat`.

## Command

```
python simple_worc.py --exp_name NAME --modality T1W_FS_C --version v1 \
    --mode 7 --label_type Huvos --combat 0
```

| Argument | Default | Meaning |
|---|---|---|
| `--exp_name` | `test` | Name of the run. Output goes to `WORC_<exp_name>`. |
| `--modality` | `T1W` | MRI modality: `T1W`, `T1W_FS_C`, `T2W_FS`, ... |
| `--version` | `v0` | Segmentation version folder. |
| `--mode` | (none) | Feature and model setting, see below. |
| `--label_type` | `Huvos` | Outcome: `Huvos` (poor vs good response) is the main one. Also `WIR`, `Children`, `AYA`, `Older_adults`, `Conventional_OS`, `femur`, `Philips_1.5T`. |
| `--overfit` | `0` | `1` creates overfit-check splits. |
| `--combat` | `0` | `1` adds ComBat harmonisation over the `Manufacturer` batch. Works with any mode. |
| `--exclude_stir` | `1` | `1` removes the 12 STIR scans from the T2W_FS group in every analysis (baseline, subgroups, combined models). `0` keeps them, to reproduce older runs. The list is `excluded_T2W_FS_STIR.csv`. |

## Modes

| Mode | What it uses |
|---|---|
| 0 | Default WORC search, no semantic features |
| 1 | As 0, plus semantic (clinical) features |
| 2 | Semantic features only |
| 3 | Histogram + semantic features |
| 4 | Wavelet and log features, plus semantic |
| 5 | Wavelet features only |
| 6 | Small model: penalised logistic regression (L2) only, 100 iterations |
| 7 | Mode 6 + only shape, histogram and original features |
| 9 | Mode 7 restricted to PyRadiomics features (shape only, since PyRadiomics here has no histogram features) |
| 10 | Mode 6 search (LR only), shape features only from both PREDICT and PyRadiomics (toolbox `All`) |

Modes 6 to 9 are the reviewer-requested sanity checks. Use them with `--label_type Huvos`.

## ComBat (`--combat 1`)

- Harmonises features across the `Manufacturer` batch: `PHILIPS` = 0, `SIEMENS` = 1, `GE` = 2 (numeric, since WORC requires numeric label columns).
- Before the run, `scanner_subset.add_batch_column` writes a `Manufacturer` column into
  `clinical_features_with_Huvos.csv` for the modality folder, from `merged_output.csv`.
- Shape features (`sf_`), other (`of_`), semantic (`semf_`) and phase (`pf_`) features are not harmonised.
- Compare `--combat 0` and `--combat 1` with the same `--mode` to see the effect of harmonisation.

## Files

- `simple_worc.py`: entry point and mode settings (`editconfig`).
- `helper.py`: builds the image and label folders for each subgroup.
- `scanner_subset.py`: Philips 1.5T patient selection, manufacturer mapping, batch column.
- Paths to the cluster data are set at the top of `helper.py` (`MERGED_META`, `CLINI_INFO`).
  Check them before running on a new machine.

## Clinical-only baseline on the dummy images (`--dummy_subjects_from`)

The clinical-only baseline uses the shared `dummy` folder (one dummy image and
mask per subject). To compare it with an imaging model, it can be run on the
same subjects as that modality:

```
python simple_worc.py --exp_name baseline_T1W --modality dummy --version v0 \
    --mode 1 --label_type Huvos --dummy_subjects_from T1W
```

- Subjects are those with a complete image + mask in `exp_data/<MOD>/<version>`
  (T1W: 101, T2W_FS: 86, T1W_FS_C: 78 locally), restricted to those with a dummy image.
- The clinical and split files are written to `exp_data/dummy_<MOD>/<version>`.
  The shared `exp_data/dummy/<version>` folder is not changed.
- Only with `--label_type Huvos`; not with `--combat 1` or `--features_dir`.

## Results

Results are in `WORC_<exp_name>` under the WORC output folder:
`performance_all_0.json` (AUC and other statistics), `Features/` (per-image features) and
`config_all_0.ini` (the exact settings used for the run).

## ComBat without WORC's ComBat node (current workaround)

WORC's built-in ComBat (`--combat 1`) fails while building the network on the
cluster, so the harmonisation is done before WORC instead:

1. Harmonise the feature files of a finished WORC run (all included images, as WORC does):
   ```
   python harmonise_features.py \
       --feat_dir /projects/0/prjs1425/Osteosarcoma_WORC/OS_WORC_res/WORC_cli_T1W_FS_C_v1/Features \
       --out_dir  /projects/0/prjs1425/Osteosarcoma_WORC/harmonised/T1W_FS_C_v1 \
       --meta     /projects/0/prjs1425/shark/preprocessing/meta/merged_output.csv
   ```
   The output folder gets one `features.hdf5` per image and a `harmonisation_summary.json`.
2. Run WORC on the harmonised features, with no `--combat` flag:
   ```
   python simple_worc.py --exp_name LR_combat_pre --modality T1W_FS_C --version v1 \
       --mode 1 --label_type Huvos --features_dir /projects/0/prjs1425/Osteosarcoma_WORC/harmonised/T1W_FS_C_v1
   ```

`--features_dir` and `--combat 1` cannot be used together.

Notes:
- The harmonisation uses the same algorithm and settings as WORC's ComBat, but the
  step itself is outside WORC. It is tested on local feature files only.
- Features with NaN, and the excluded shape/semantic/phase features with NaN, are
  removed from the output. The summary lists them.
- The feature-only run has not been tested on the cluster yet. Check that WORC
  finds all the images and that the labels match.
