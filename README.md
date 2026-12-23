# K-LDCT: analysis code and de-identified case-level metrics

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25557607.svg)](https://doi.org/10.5281/zenodo.25557607)

Code and a per-case table behind the manuscript

> Size-dependent noise, noise texture, and Noise2Void and BM3D denoising in a clinical low-dose chest CT dataset of 2100 patients from a lung cancer screening program in Vietnam (submitted to the Journal of Applied Clinical Medical Physics; DOI: to be added when assigned).

K-LDCT holds one chest low-dose CT examination from each of 2100 patients, acquired on one scanner (GE Discovery RT, 120 kVp, pitch 1.75, LUNG kernel). This repository releases **source code** and a **de-identified table with one row per examination**. It contains **no CT images** (no DICOM, no NIfTI).

## What is released, and under which licence

| Part | Content | Licence |
|---|---|---|
| `code/` | Python scripts that produced the numbers, figures and denoising results of the paper | MIT |
| `data/case_level_metrics.csv`, `data/data_dictionary.md` | 2100 rows x 113 columns: dose, Dw, SSDE, truncation flags, CNR and HU-based SNR, NPS, values before and after BM3D / N2V | CC BY 4.0 |

See `LICENSE` and `data/LICENSE-DATA.txt`.

**Images are not public.** The CT images cannot be released because of the ethics approval and patient privacy. They can be shared for non-commercial academic research on formal request to the corresponding author, after ethics committee review and a data use agreement (see the Data Availability statement of the paper).

## De-identification of the table

- `case_id` (C0001 to C2100) was assigned by a random permutation. No key linking it to the source records is part of this release, and none was written to the package.
- Removed: original case code and folder number, examination date or month, exact age and birth year, hospital and patient identifiers, DICOM UIDs, pixel hashes, folder names, batch labels.
- Kept: age as a 5-year band, sex (M/F), and coarse acquisition parameters (pixel spacing to 0.05 mm, slice count to the nearest 10, DLP to 10 mGy*cm, tube current). Removed because they repeat exact scan geometry: display field of view (`DFOV_mm`), reconstructed range in mm, percentage of truncated slices and the case Nyquist frequency. With age band, sex, rounded slice count and rounded pixel spacing, 147 of 2100 rows are unique (before: 524 of 2100 using age band, sex, exact slice count and DFOV). Please do not try to re-identify anyone.
- Lung-RADS and cancer labels are not in the table (they come from the screening program report cited in the paper).

## Quick start (no images needed)

```powershell
conda env create -f environment.yml        # or use any Python >= 3.10 with numpy, pandas, scipy
conda activate kldct-table
python -I code/reproduce_headline_numbers.py data/case_level_metrics.csv
```

The script recomputes 19 values printed in the paper (for example CTDIvol 2.83 +/- 0.20 mGy, SSDE 4.25 +/- 0.41 mGy, SD of SSDE(Dw,carina) = 0.416 mGy, r(Dw,carina; SSDE) = -0.675, CNR before and after BM3D and N2V) and exits with code 1 if one differs beyond rounding.

## Layout

```
README.md  LICENSE  CITATION.cff  .zenodo.json  environment.yml  requirements-pipeline.txt
data/    case_level_metrics.csv   data_dictionary.md   LICENSE-DATA.txt
code/
  reproduce_headline_numbers.py   runs on the CSV only
  deid_convert/        DICOM de-identification and DICOM to NIfTI conversion          (need DICOM, not released)
  dose_size/           Dw (AAPM Report 220), carina search, apex rule, SSDE, pooled statistics   (need NIfTI / masks, not released)
  noise_nps_denoise/   ROI and NPS measurement, BM3D and N2V inference, Table 3 re-runs         (need NIfTI, not released)
  training/            Noise2Void training and evaluation code, pd2 variant                      (need training images, not released)
  revision_analyses/   noise vs Dw, breakpoint tests, NPS band, short-scan sensitivity          (read internal per-case tables)
  figures_tables/      figure and table scripts                                                  (read internal per-case tables)
```

### Which scripts need unreleased data

| Folder | Needs | Notes |
|---|---|---|
| `deid_convert/` | DICOM | `01_dicom_anonymize_hipaa.py` writes a crosswalk (`--mapping_csv`); keep it offline. |
| `dose_size/21_dw_tg220.py`, `22_carina.py`, `20_run_totalseg.sh`, `03_apex_fix_all.py` | NIfTI, TotalSegmentator masks | TotalSegmentator 2.18.0 `total` task. |
| `dose_size/23_collect.py`, `03_replace2_*.py`, `03_apex_*`, `dose_dw_pooled.py` | Internal intermediate tables (per-case Dw, dose, apex lists) | Column names differ from the release CSV. The release CSV is the merge of these tables with renamed columns. |
| `noise_nps_denoise/02c_denoise.py`, `02c_nps_run.py`, `02c_phantom.py`, `02c_table3_*.py` | NIfTI, DICOM (phantom), model checkpoints, public Mayo and TCIA test sets | Model weights are not part of this release. |
| `training/` | training images | N2V standard and pd2 training, evaluation against BM3D. |
| `revision_analyses/`, `figures_tables/` | Internal per-case tables (some also masks / NIfTI) | Statistical tests (hinge regression with wild bootstrap, HC3 regressions, bootstrap CIs). |

### Path placeholders

Every private absolute path was replaced by a placeholder in capitals (`KLDCT_ROOT`, `NIFTI_DIR`, `WORK_DIR`, `RAW_DICOM_DIR`, `PHANTOM_DIR`, `TRAIN_ROOT`, `DATA_DIR`, `WORKSPACE_DIR`, ...) and a note at the top of each script says so. The scripts were run in the author's directory layout and are **not** runnable as they stand: set the placeholders to your own folders (or pass them as arguments where the script already takes arguments). Server names, user names and credentials were removed.

### Provenance of the CSV columns

| Column group | Produced by (internal table) |
|---|---|
| `CTDIvol_mGy`, `DLP_mGycm`, `ED_*` | Dose Report images, read per case (see Methods 2.4) |
| `Dw_*`, `SSDE_*`, `trunc_*`, `carina_*` | `dose_size/21_dw_tg220.py`, `22_carina.py`, `23_collect.py` and the apex/replace scripts |
| `full_*`, `blk_*` | ROI, CNR and HU-based SNR step (Methods 2.6), `02c_denoise.py` outputs |
| `nps_single_*`, `nps_diff4_*`, `nps_band_*`, `nps_blk_*` | `02c_nps_core.py`, `02c_nps_run.py`, `revision_analyses/R1_nps_band.py` |

## Known gaps (stated for transparency)

1. **Scripts not recovered** and therefore not in this package: the DICOM to NIfTI builder used for the final 2100 volumes (versions 3 and 4 of the pipeline), the z-resampling script for the 32 series reconstructed at 0.625 mm (the only copy found hard-coded a patient folder name and was withheld), the Dose Report reading step, the CNR/SNR computation of the main phase, and the script that created `nps_blk_nps_total_*`. `deid_convert/02_dicom_to_nifti_bids.py` is an earlier general conversion script, not necessarily the one used for every volume.
2. **Withheld on purpose:** scripts that read the screening-program workbook or any file with names or the old-to-new ID maps (data audit, case table, name-based duplicate checks, split lists that use the hospital's patient codes). The column `n2v_patient_not_in_training` is their result and is provided as a flag.
3. **Age is empty for 10 cases** (no age at the source) and sex for 121 (tag not recorded); sex M/F in the CSV is 1900/79, as in Table 1 of the paper. The mean and SD of age in the paper cannot be reproduced from 5-year bands. Columns removed or rounded to limit re-identification (DFOV, reconstructed range, percent truncated slices, Nyquist frequency; pixel spacing, slice count and DLP rounded) are listed in `data/data_dictionary.md`; analyses that need the exact values cannot be repeated from the CSV.
4. `blk_*` and `nps_blk_*` columns use a 21-slice block and differ from the full-length values by design.
5. SSDE and effective dose are estimates (about 20% method uncertainty for SSDE, Report 204).
6. Python package versions: `environment.yml` is the environment where the CSV check ran; `requirements-pipeline.txt` lists the server versions found in the project notes, with `?` where no version was logged.

## Citation

Please cite the paper (DOI pending) and this record (Zenodo version 1.0.0 DOI: [10.5281/zenodo.25557608](https://doi.org/10.5281/zenodo.25557608); concept DOI for all versions: [10.5281/zenodo.25557607](https://doi.org/10.5281/zenodo.25557607)). See `CITATION.cff`.

## Contact

Corresponding author: Ha Ngoc Bui, Hanoi University of Science and Technology, Hanoi, Vietnam (the e-mail address is listed in the paper).
