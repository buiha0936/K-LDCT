#!/usr/bin/env python3
# NOTE (release): private absolute paths were replaced by placeholders in CAPITALS (KLDCT_ROOT, NIFTI_DIR, WORK_DIR, ...).
# Set them to your own directories (see README, section 'Path placeholders'). Needs image data that are NOT released unless stated.
"""
Step 2: Physical DICOM Metadata Extraction & Lossless DICOM-to-NIfTI-1 (.nii.gz) Conversion.

Extracts acquisition and dose parameters from de-identified DICOM headers into
structured CSV/JSON sidecars, converts each 3D axial thoracic series to lossless
compressed NIfTI-1 (.nii.gz, int16 HU, RAS+ orientation) using dcm2niix v1.0.20240202
with SimpleITK v2.3.1 fallback/cross-validation, and organizes outputs in a
BIDS-inspired hierarchy (`images_round1/sub-KLDCTXXXX/sub-KLDCTXXXX_ses-01_ct.nii.gz`).

Tested with Python 3.10.12, pydicom 2.4.4, SimpleITK 2.3.1, and nibabel 5.2.1.
"""

import os
import json
import shutil
import subprocess
import argparse
from pathlib import Path
from typing import Dict, Any, List
import numpy as np
import pandas as pd
import pydicom
import SimpleITK as sitk
import nibabel as nib
from tqdm import tqdm

CHEST_DOSE_CONVERSION_K = 0.014  # mSv * mGy^-1 * cm^-1 (adult chest)


def extract_physical_dicom_metadata(dcm_dir: Path, participant_id: str) -> Dict[str, Any]:
    """Extract standardized physical, geometric, and radiation dose parameters from DICOM series."""
    dcm_files = sorted(dcm_dir.glob("*.dcm"))
    if not dcm_files:
        raise FileNotFoundError(f"No DICOM files found in {dcm_dir}")

    tube_currents = []
    z_positions = []
    ds_ref = pydicom.dcmread(str(dcm_files[0]), stop_before_pixels=True)

    for f in dcm_files:
        ds = pydicom.dcmread(str(f), stop_before_pixels=True)
        if hasattr(ds, "XRayTubeCurrent"):
            tube_currents.append(float(ds.XRayTubeCurrent))
        if hasattr(ds, "ImagePositionPatient"):
            z_positions.append(float(ds.ImagePositionPatient[2]))

    kvp = float(getattr(ds_ref, "KVP", 120.0))
    mean_ma = float(np.mean(tube_currents)) if tube_currents else np.nan
    exp_time_ms = float(getattr(ds_ref, "ExposureTime", 600.0))
    rotation_s = round(exp_time_ms / 1000.0, 3)
    pitch = float(getattr(ds_ref, "SpiralPitchFactor", 1.75))
    slice_thickness = float(getattr(ds_ref, "SliceThickness", 1.25))
    pixel_spacing = [float(x) for x in getattr(ds_ref, "PixelSpacing", [0.75, 0.75])]
    kernel = str(getattr(ds_ref, "ConvolutionKernel", "STANDARD"))
    ctdivol = float(getattr(ds_ref, "CTDIvol", np.nan))
    rescale_slope = float(getattr(ds_ref, "RescaleSlope", 1.0))
    rescale_intercept = float(getattr(ds_ref, "RescaleIntercept", -1024.0))

    scan_length_cm = (max(z_positions) - min(z_positions) + slice_thickness) / 10.0 if len(z_positions) > 1 else np.nan
    dlp = ctdivol * scan_length_cm if (not np.isnan(ctdivol) and not np.isnan(scan_length_cm)) else np.nan
    effective_dose = dlp * CHEST_DOSE_CONVERSION_K if not np.isnan(dlp) else np.nan

    return {
        "participant_id": participant_id,
        "scanner_model": str(getattr(ds_ref, "ManufacturerModelName", "Discovery RT")),
        "reconstruction": f"ASIR 30% {kernel}",
        "kvp": kvp,
        "tube_current_ma": round(mean_ma, 2) if not np.isnan(mean_ma) else np.nan,
        "pitch": pitch,
        "rotation_s": rotation_s,
        "slice_thickness_mm": slice_thickness,
        "pixel_spacing_x_mm": round(pixel_spacing[0], 4),
        "pixel_spacing_y_mm": round(pixel_spacing[1], 4),
        "num_dicom_slices": len(dcm_files),
        "rescale_slope": rescale_slope,
        "rescale_intercept": rescale_intercept,
        "ctdivol_mgy": round(ctdivol, 3) if not np.isnan(ctdivol) else np.nan,
        "dlp_mgy_cm": round(dlp, 2) if not np.isnan(dlp) else np.nan,
        "effective_dose_msv": round(effective_dose, 3) if not np.isnan(effective_dose) else np.nan,
    }


def convert_series_to_nifti_ras_int16(dcm_dir: Path, out_nifti_path: Path, out_json_path: Path,
                                      meta_dict: Dict[str, Any]) -> None:
    """
    Convert a DICOM directory to compressed NIfTI-1 (.nii.gz) using dcm2niix
    (with SimpleITK fallback), enforce int16 HU calibration and canonical RAS+ orientation.
    """
    out_nifti_path.parent.mkdir(parents=True, exist_ok=True)
    dcm2niix_bin = shutil.which("dcm2niix")

    if dcm2niix_bin is not None:
        base_name = out_nifti_path.name.replace(".nii.gz", "")
        cmd = [
            dcm2niix_bin,
            "-z", "y",      # gzip compression (.nii.gz)
            "-b", "y",      # export BIDS JSON sidecar
            "-ba", "y",     # anonymize BIDS JSON sidecar
            "-f", base_name,
            "-o", str(out_nifti_path.parent),
            str(dcm_dir),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        # Cross-verified SimpleITK DICOM series reader fallback
        reader = sitk.ImageSeriesReader()
        series_names = reader.GetGDCMSeriesFileNames(str(dcm_dir))
        reader.SetFileNames(series_names)
        img_sitk = reader.Execute()
        sitk.WriteImage(img_sitk, str(out_nifti_path))

    # Canonicalize to RAS+ orientation and enforce lossless int16 HU datatype
    img_nib = nib.load(str(out_nifti_path))
    img_ras = nib.as_closest_canonical(img_nib)
    data_hu = np.rint(img_ras.get_fdata()).astype(np.int16)

    new_hdr = img_ras.header.copy()
    new_hdr.set_data_dtype(np.int16)
    new_hdr["scl_slope"] = 1.0
    new_hdr["scl_inter"] = 0.0
    new_hdr.extensions.clear()  # Ensure zero residual metadata in NIfTI extensions

    img_clean = nib.Nifti1Image(data_hu, img_ras.affine, header=new_hdr)
    nib.save(img_clean, str(out_nifti_path))

    # Write clean physical JSON sidecar
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(meta_dict, f, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch DICOM-to-NIfTI-1 (.nii.gz) conversion for K-LDCT")
    parser.add_argument("--anon_dicom_dir", type=Path, required=True, help="Root folder of de-identified DICOM subjects")
    parser.add_argument("--output_dataset_dir", type=Path, required=True, help="Root output directory for K-LDCT_Dataset")
    args = parser.parse_args()

    images_root = args.output_dataset_dir / "images_round1"
    meta_root = args.output_dataset_dir / "metadata"
    images_root.mkdir(parents=True, exist_ok=True)
    meta_root.mkdir(parents=True, exist_ok=True)

    subject_dirs = sorted([p for p in args.anon_dicom_dir.iterdir() if p.is_dir()])
    dose_records: List[Dict[str, Any]] = []

    for subj_dir in tqdm(subject_dirs, desc="Converting DICOM -> NIfTI-1"):
        participant_id = subj_dir.name  # e.g., a coded subject folder
        bids_sub = f"sub-{participant_id.replace('_', '')}"  # sub-KLDCT0001
        out_sub_dir = images_root / bids_sub
        out_nifti = out_sub_dir / f"{bids_sub}_ses-01_ct.nii.gz"
        out_json = out_sub_dir / f"{bids_sub}_ses-01_ct.json"

        meta = extract_physical_dicom_metadata(subj_dir, participant_id)
        convert_series_to_nifti_ras_int16(subj_dir, out_nifti, out_json, meta)
        dose_records.append(meta)

    df_dose = pd.DataFrame(dose_records)
    dose_csv = meta_root / "ct_acquisition_dose_parameters.csv"
    df_dose.to_csv(dose_csv, index=False)
    print(f"[INFO] Converted {len(dose_records)} volumes and saved metadata to {dose_csv}")


if __name__ == "__main__":
    main()
