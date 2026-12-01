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

## Results

Results are in `WORC_<exp_name>` under the WORC output folder:
`performance_all_0.json` (AUC and other statistics), `Features/` (per-image features) and
`config_all_0.ini` (the exact settings used for the run).
