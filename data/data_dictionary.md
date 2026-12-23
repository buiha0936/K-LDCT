# Data dictionary: `case_level_metrics.csv`

One row per examination (one per patient), n = 2100, 113 columns. Empty cell = missing / not applicable. Decimal point; UTF-8; comma separated.
Constant for all cases and therefore not a column: scanner GE Discovery RT, 120 kVp, pitch 1.75, kernel LUNG, series description 1.25 mm lung (see manuscript Methods 2.1).
Denoising comparisons (`blk_*`, `nps_blk_*`) use a 21-slice block per case; "original" there is the same block before denoising and differs from the full-length values (`full_*`, `nps_single_*`).
NPS frequency unit is cycles/mm; NPS magnitude unit is HU^2 mm^2. The `n2v_patient_not_in_training` column is about the N2V training split.

| Column | Type | Unit | Description |
|---|---|---|---|
| `case_id` | string | - | Random case code (C0001 to C2100). Assigned by a random permutation. The key linking it to any source record is not published and does not exist in this package. |
| `age_group_5y` | category | years | Age at examination in 5-year bands (for example 60-64). Empty for 10 cases (age not recorded at the source). Age comes from the source folder year of birth (error up to 1 year) or the DICOM age tag. |
| `sex` | category | - | M or F from the DICOM PatientSex tag. Empty for 121 cases (tag not recorded, not imputed). M 1900, F 79. |
| `slice_spacing_mm` | float | mm | Median z spacing of the analysed series (1.25 mm; the 32 series reconstructed at 0.625 mm were resampled to 1.25 mm). |
| `pixel_spacing_mm` | float | mm | In-plane pixel spacing of the analysed series, **rounded to the nearest 0.05 mm** (de-identification; exact values removed). |
| `n_slices_round10` | int | count | Number of axial slices of the analysed series, **rounded to the nearest 10** (de-identification). The z-range in mm is about 1.25 x this value. |
| `tube_current_mA` | float | mA | Tube current from the DICOM header (median over slices). |
| `mA_group` | category | - | A_89-95mA (2057 cases) or B_45-60mA (43 cases); header tube-current group. |
| `CTDIvol_mGy` | float | mGy | Volume CT dose index read from the scanner Dose Report image (32 cm body phantom), first Helical row. |
| `DLP_mGycm` | float | mGy*cm | **Rounded to the nearest 10 mGy*cm** (de-identification). Dose-length product of the first Helical row of the Dose Report (not the examination total in the 34 multi-row cases). |
| `ED_mSv_k0p014` | float | mSv | Effective dose estimate = DLP x 0.014 mSv/(mGy*cm), computed from the unrounded DLP and then rounded to 0.1 mSv. An estimate. |
| `ED_mSv_k0p017` | float | mSv | Effective dose estimate = DLP x 0.017 mSv/(mGy*cm), rounded to 0.1 mSv. Sensitivity check only. |
| `resampled_from_0p625mm` | bool | - | True for the 32 series reconstructed at 0.625 mm and resampled to 1.25 mm along z. |
| `Dw_avg_cm` | float | cm | Water-equivalent diameter (AAPM Report 220 method), mean of Dw(z) over the reconstructed range. |
| `Dw_center_cm` | float | cm | Dw at the central slice. |
| `Dw_carina_cm` | float | cm | Dw at the carina slice (from TotalSegmentator trachea mask). |
| `Dw_min_cm` | float | cm | Minimum of Dw(z) over the range. |
| `Dw_max_cm` | float | cm | Maximum of Dw(z) over the range. |
| `Dw_avg_corr_cm` | float | cm | Dw,avg with truncated slices completed by an ellipse fit (sensitivity analysis, not validated). |
| `Dw_carina_corr_cm` | float | cm | Dw,carina with the same ellipse completion (sensitivity analysis). |
| `carina_qc` | category | - | ok, or check_position when the carina lies outside 63.1 to 115.0 mm below the lung apex (QC marker; cases stay in the statistics). |
| `carina_below_lung_top_mm` | float | mm | Distance of the carina slice below the lung apex. |
| `slice_carina` | int | index | Index of the carina slice along the NIfTI z axis of the analysed volume. |
| `f_size_32` | float | - | Report 204 size conversion factor for the 32 cm phantom at Dw,avg: 3.704369*exp(-0.03671937*Dw). |
| `SSDE_meanz_mGy` | float | mGy | Primary SSDE: mean over slices of CTDIvol x f_size(Dw(z)). An estimate (about 20% method uncertainty, Report 204). |
| `SSDE_sdz_mGy` | float | mGy | SD over slices of SSDE(z) within the case. |
| `SSDE_minz_mGy` | float | mGy | Minimum over slices of SSDE(z). |
| `SSDE_maxz_mGy` | float | mGy | Maximum over slices of SSDE(z). |
| `SSDE_Dwavg_mGy` | float | mGy | SSDE with a single Dw = Dw,avg. |
| `SSDE_Dwcenter_mGy` | float | mGy | SSDE with a single Dw = Dw,center. |
| `SSDE_Dwcarina_mGy` | float | mGy | SSDE with a single Dw = Dw,carina. |
| `SSDE_meanz_corr_mGy` | float | mGy | SSDE_meanz with ellipse-completed Dw(z) (sensitivity analysis). |
| `SSDE_Dwavg_corr_mGy` | float | mGy | SSDE with Dw,avg,corr (sensitivity analysis). |
| `trunc_flag` | 0/1 | - | FOV truncation: at least 10% of slices truncated (a slice is truncated if >= 2% of the body perimeter lies within 3 pixels of the FOV edge). |
| `trunc_flag_severe` | 0/1 | - | Severe truncation: at least 10% of slices have >= 10% of the perimeter truncated. |
| `n_trunc_slices` | int | count | Number of truncated slices. |
| `n_corrected_slices` | int | count | Number of slices completed by the ellipse fit. |
| `any_trunc_slice` | 0/1 | - | At least one truncated slice. |
| `trunc_max_perim_frac` | float | fraction | Maximum over slices of the truncated fraction of the body perimeter. |
| `trunc_perim_frac_center` | float | fraction | Truncated perimeter fraction at the central slice. |
| `trunc_perim_frac_carina` | float | fraction | Truncated perimeter fraction at the carina slice. |
| `Dw_avg_untrunc_slices_cm` | float | cm | Dw,avg over non-truncated slices only. Empty if every slice is truncated (10 cases). |
| `full_n_vox_aorta_roi` | int | voxels | Voxels in the aortic ROI (aorta mask eroded by 2 voxels), full length of the original series. |
| `full_n_vox_lung_roi` | int | voxels | Voxels in the lung ROI (five lobe masks, eroded 2 voxels, restricted as in Methods 2.6). |
| `full_n_aorta_slices` | int | count | Slices that hold aortic ROI voxels. |
| `full_mu_aorta_HU` | float | HU | Mean HU of the aortic ROI (full length). |
| `full_sd_aorta_HU` | float | HU | Sample SD of the aortic ROI (contains anatomy as well as noise). |
| `full_mu_lung_HU` | float | HU | Mean HU of the lung ROI (full length). |
| `full_sd_lung_HU` | float | HU | Sample SD of the lung ROI. |
| `full_cnr` | float | - | CNR = |mu_aorta - mu_lung| / sqrt((sd_aorta^2 + sd_lung^2)/2), full length. |
| `full_tissue_snr_aorta` | float | - | HU-based SNR |mu|/sd of the aortic ROI (descriptive index, not a classic SNR). |
| `full_tissue_snr_lung` | float | - | HU-based |mu|/sd of the lung ROI. |
| `blk_n_common` | int | count | Slices in the 21-slice block shared by original and denoised volumes. |
| `blk_mu_aorta_pre` | float | HU | Block: mean HU of aortic ROI, original. |
| `blk_sd_aorta_pre` | float | HU | Block: SD of aortic ROI, original. |
| `blk_mu_lung_pre` | float | HU | Block: mean HU of lung ROI, original. |
| `blk_sd_lung_pre` | float | HU | Block: SD of lung ROI, original. |
| `blk_cnr_pre` | float | - | Block: CNR, original. |
| `blk_snr_aorta_pre` | float | - | Block: HU-based SNR |mu|/sd, aorta, original. |
| `blk_snr_lung_abs_pre` | float | - | Block: HU-based SNR |mu|/sd, lung, original. |
| `blk_mu_aorta_n2v_std` | float | HU | Block: mean HU of aortic ROI, N2V standard. |
| `blk_sd_aorta_n2v_std` | float | HU | Block: SD of aortic ROI, N2V standard. |
| `blk_mu_lung_n2v_std` | float | HU | Block: mean HU of lung ROI, N2V standard. |
| `blk_sd_lung_n2v_std` | float | HU | Block: SD of lung ROI, N2V standard. |
| `blk_cnr_n2v_std` | float | - | Block: CNR, N2V standard. |
| `blk_snr_aorta_n2v_std` | float | - | Block: HU-based SNR |mu|/sd, aorta, N2V standard. |
| `blk_snr_lung_abs_n2v_std` | float | - | Block: HU-based SNR |mu|/sd, lung, N2V standard. |
| `blk_mu_aorta_n2v_pd2` | float | HU | Block: mean HU of aortic ROI, N2V pd2. |
| `blk_sd_aorta_n2v_pd2` | float | HU | Block: SD of aortic ROI, N2V pd2. |
| `blk_mu_lung_n2v_pd2` | float | HU | Block: mean HU of lung ROI, N2V pd2. |
| `blk_sd_lung_n2v_pd2` | float | HU | Block: SD of lung ROI, N2V pd2. |
| `blk_cnr_n2v_pd2` | float | - | Block: CNR, N2V pd2. |
| `blk_snr_aorta_n2v_pd2` | float | - | Block: HU-based SNR |mu|/sd, aorta, N2V pd2. |
| `blk_snr_lung_abs_n2v_pd2` | float | - | Block: HU-based SNR |mu|/sd, lung, N2V pd2. |
| `blk_cnr_post_bm3d` | float | - | Block: CNR, BM3D. |
| `blk_snr_aorta_post_bm3d` | float | - | Block: HU-based SNR |mu|/sd, aorta, BM3D. |
| `blk_snr_lung_abs_post_bm3d` | float | - | Block: HU-based SNR |mu|/sd, lung, BM3D. |
| `blk_sd_aorta_post_bm3d` | float | HU | Block: SD of aortic ROI, BM3D. |
| `blk_sd_lung_post_bm3d` | float | HU | Block: SD of lung ROI, BM3D. |
| `blk_mu_aorta_post_bm3d` | float | HU | Block: mean HU of aortic ROI, BM3D. |
| `blk_mu_lung_post_bm3d` | float | HU | Block: mean HU of lung ROI, BM3D. |
| `n2v_patient_not_in_training` | bool | - | True if the patient was not in the N2V training or validation list; empty if it could not be classified (109 cases). |
| `lung_mean_implausible_flag` | 0/1 | - | 1 for the one case whose mean lung HU lies outside -950 to -500 HU; left out of CNR, SNR, N2V and Dw-model analyses (n = 2099). |
| `nps_single_n_rois` | int | count | Valid 32x32 ROIs used (single-slice estimator, original images, full length). |
| `nps_single_f_peak` | float | cycles/mm | Peak frequency of the 1D NPS (single-slice estimator). |
| `nps_single_f_mean` | float | cycles/mm | Mean frequency sum(f*NPS)/sum(NPS), up to the case Nyquist frequency (single-slice estimator). |
| `nps_single_sigma_resid` | float | HU | Residual SD of the detrended ROIs (noise index). |
| `nps_single_mean_hu` | float | HU | Mean HU over the NPS ROIs. |
| `nps_diff4_n_rois` | int | count | Valid ROIs (difference estimator, slices 5.0 mm apart). |
| `nps_diff4_f_peak` | float | cycles/mm | Peak frequency, difference estimator. |
| `nps_diff4_f_mean` | float | cycles/mm | Mean frequency, difference estimator. |
| `nps_diff4_sigma_noise` | float | HU | Noise SD from the difference estimator. |
| `nps_band_f_mean_0_nyq` | float | cycles/mm | f_mean over 0 to Nyquist. |
| `nps_band_f_mean_0_0p5` | float | cycles/mm | f_mean over the fixed band 0 to 0.5 cycles/mm (sensitivity analysis, Table S2). |
| `nps_band_power_frac_below_0p5` | float | fraction | Fraction of NPS power below 0.5 cycles/mm. |
| `nps_blk_n_roi` | int | count | ROIs in the 21-slice block (single-slice estimator, original). |
| `nps_blk_f_mean_pre` | float | cycles/mm | Block NPS, original: mean frequency. |
| `nps_blk_f_peak_pre` | float | cycles/mm | Block NPS, original: peak frequency. |
| `nps_blk_sigma_pre` | float | HU | Block NPS, original: residual SD of the ROIs. |
| `nps_blk_nps_total_pre` | float | see note | Block NPS, original: integrated NPS power (HU^2-type scale; definition taken from the producing script, which is not in this package, see README known gaps). |
| `nps_blk_f_mean_n2v_std` | float | cycles/mm | Block NPS, N2V standard: mean frequency. |
| `nps_blk_f_peak_n2v_std` | float | cycles/mm | Block NPS, N2V standard: peak frequency. |
| `nps_blk_sigma_n2v_std` | float | HU | Block NPS, N2V standard: residual SD of the ROIs. |
| `nps_blk_nps_total_n2v_std` | float | see note | Block NPS, N2V standard: integrated NPS power (HU^2-type scale; definition taken from the producing script, which is not in this package, see README known gaps). |
| `nps_blk_f_mean_n2v_pd2` | float | cycles/mm | Block NPS, N2V pd2: mean frequency. |
| `nps_blk_f_peak_n2v_pd2` | float | cycles/mm | Block NPS, N2V pd2: peak frequency. |
| `nps_blk_sigma_n2v_pd2` | float | HU | Block NPS, N2V pd2: residual SD of the ROIs. |
| `nps_blk_nps_total_n2v_pd2` | float | see note | Block NPS, N2V pd2: integrated NPS power (HU^2-type scale; definition taken from the producing script, which is not in this package, see README known gaps). |
| `nps_blk_f_mean_bm3d` | float | cycles/mm | Block NPS, bm3d: mean frequency. |
| `nps_blk_f_peak_bm3d` | float | cycles/mm | Block NPS, bm3d: peak frequency. |
| `nps_blk_sigma_bm3d` | float | HU | Block NPS, bm3d: residual SD of the ROIs. |
| `nps_blk_nps_total_bm3d` | float | see note | Block NPS, bm3d: integrated NPS power (HU^2-type scale; definition taken from the producing script, which is not in this package, see README known gaps). |
| `has_bm3d_block` | bool | - | BM3D output available for the NPS block comparison (2098 cases). |

## Columns removed to limit re-identification risk

Original case code and folder number (order of the screening program list), examination month, exact age, year of birth, hospital and patient identifiers, DICOM UIDs, pixel-data hashes, source folder names, replacement-batch labels, the DICOM series number and file names.
Age is kept only as a 5-year band and sex as M/F.
Removed or coarsened on 23/12/2026 in a second de-identification step (the cohort of 2100 was re-checked for uniqueness of the combination age band, sex, slice count and pixel spacing):

- `DFOV_mm` removed (equal to 512 x pixel spacing, so it repeated the pixel spacing at full precision).
- `recon_range_mm` removed (equal to 1.25 mm x the exact slice count).
- `pct_trunc_slices` removed (together with `n_trunc_slices` it gives the exact slice count).
- `nps_band_nyquist` removed (equal to 0.5 / exact pixel spacing; recompute it from the rounded `pixel_spacing_mm` if an approximate value is needed).
- `pixel_spacing_mm`, `n_slices` (now `n_slices_round10`), `DLP_mGycm` and the two `ED_*` columns rounded as described above.
- Dw, SSDE, CNR, SNR and NPS values stay at full precision: they are image measurements that cannot be matched to a person without the unreleased images.
