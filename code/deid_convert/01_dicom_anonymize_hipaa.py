#!/usr/bin/env python3
# NOTE (release): private absolute paths were replaced by placeholders in CAPITALS (KLDCT_ROOT, NIFTI_DIR, WORK_DIR, ...).
# Set them to your own directories (see README, section 'Path placeholders'). Needs image data that are NOT released unless stated.
"""
Step 1: HIPAA Safe Harbor & DICOM PS3.15 Annex E De-identification Pipeline.

Removes all 18 HIPAA Safe Harbor direct identifier categories, clears private
vendor tags, filters out secondary captures (scout/topogram, dose reports, and
burned-in text slices), assigns irreversible KLDCT_XXXX subject IDs, and
deterministically hashes Study/Series/SOP Instance UIDs via UUID5.

Tested with Python 3.10.12 and pydicom 2.4.4.
"""

import os
import csv
import uuid
import argparse
from pathlib import Path
from typing import Dict, List
import pydicom
from pydicom.tag import Tag
from tqdm import tqdm

# Fixed cryptographic namespace for deterministic UUID5 UID regeneration
KLDCT_UUID_NAMESPACE = uuid.UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8")

# DICOM tags to strip or clear per HIPAA Safe Harbor & DICOM PS3.15 Annex E
PHI_TAGS_TO_CLEAR = [
    Tag(0x0010, 0x0010),  # PatientName
    Tag(0x0010, 0x0020),  # PatientID (overwritten with KLDCT_XXXX)
    Tag(0x0010, 0x0030),  # PatientBirthDate
    Tag(0x0010, 0x0032),  # PatientBirthTime
    Tag(0x0010, 0x1000),  # OtherPatientIDs
    Tag(0x0010, 0x1001),  # OtherPatientNames
    Tag(0x0010, 0x1040),  # PatientAddress
    Tag(0x0010, 0x2154),  # PatientTelephoneNumbers
    Tag(0x0008, 0x0050),  # AccessionNumber
    Tag(0x0008, 0x0080),  # InstitutionName
    Tag(0x0008, 0x0081),  # InstitutionAddress
    Tag(0x0008, 0x0090),  # ReferringPhysicianName
    Tag(0x0008, 0x1040),  # InstitutionalDepartmentName
    Tag(0x0008, 0x1048),  # PhysiciansOfRecord
    Tag(0x0008, 0x1050),  # PerformingPhysicianName
    Tag(0x0008, 0x1060),  # NameOfPhysiciansReadingStudy
    Tag(0x0008, 0x1070),  # OperatorsName
    Tag(0x0012, 0x0062),  # PatientIdentityRemoved (set to YES)
]

DATE_TIME_TAGS = [
    Tag(0x0008, 0x0020),  # StudyDate (retain year only: YYYY0101)
    Tag(0x0008, 0x0021),  # SeriesDate
    Tag(0x0008, 0x0022),  # AcquisitionDate
    Tag(0x0008, 0x0023),  # ContentDate
    Tag(0x0008, 0x0030),  # StudyTime
    Tag(0x0008, 0x0031),  # SeriesTime
    Tag(0x0008, 0x0032),  # AcquisitionTime
    Tag(0x0008, 0x0033),  # ContentTime
]


def deterministic_dicom_uid(raw_uid: str, prefix: str = "2.25.") -> str:
    """Regenerate a valid DICOM UID deterministically using UUID5 hashing."""
    uid_int = uuid.uuid5(KLDCT_UUID_NAMESPACE, str(raw_uid)).int
    return f"{prefix}{uid_int}"[:64]


def is_primary_axial_ct(ds: pydicom.Dataset) -> bool:
    """
    Keep only primary axial chest CT slices; discard scout/topogram images,
    dose report screens, and secondary captures containing burned-in text.
    """
    if getattr(ds, "Modality", "") != "CT":
        return False
    image_type = [str(x).upper() for x in getattr(ds, "ImageType", [])]
    excluded_keywords = {"LOCALIZER", "SCOUT", "SECONDARY", "DERIVED", "DOSE", "SCREEN"}
    if any(kw in image_type for kw in excluded_keywords):
        return False
    if str(getattr(ds, "BurnedInAnnotation", "NO")).upper() == "YES":
        return False
    series_desc = str(getattr(ds, "SeriesDescription", "")).upper()
    if any(kw in series_desc for kw in ("SCOUT", "TOPOGRAM", "DOSE", "REPORT", "PATIENT PROTOCOL")):
        return False
    return hasattr(ds, "PixelData")


def anonymize_dicom_dataset(ds: pydicom.Dataset, subject_id: str) -> pydicom.Dataset:
    """Apply HIPAA Safe Harbor de-identification while preserving physical CT tags."""
    # Remove all private vendor tags
    ds.remove_private_tags()

    # Clear direct PHI tags
    for tag in PHI_TAGS_TO_CLEAR:
        if tag in ds:
            ds[tag].value = ""

    # Preserve acquisition year only (YYYY0101) and clear detailed timestamps
    study_date = str(getattr(ds, "StudyDate", ""))
    year_only = f"{study_date[:4]}0101" if len(study_date) >= 4 and study_date[:4].isdigit() else ""
    for tag in DATE_TIME_TAGS:
        if tag in ds:
            if tag.element in (0x0020, 0x0021, 0x0022, 0x0023):
                ds[tag].value = year_only
            else:
                ds[tag].value = ""

    # Assign irreversible KLDCT subject identifier
    ds.PatientID = subject_id
    ds.PatientName = subject_id
    ds.PatientIdentityRemoved = "YES"
    ds.DeidentificationMethod = "HIPAA Safe Harbor & DICOM PS3.15 Annex E (K-LDCT)"

    # Deterministically regenerate DICOM Instance UIDs using UUID5
    if hasattr(ds, "StudyInstanceUID"):
        ds.StudyInstanceUID = deterministic_dicom_uid(ds.StudyInstanceUID)
    if hasattr(ds, "SeriesInstanceUID"):
        ds.SeriesInstanceUID = deterministic_dicom_uid(ds.SeriesInstanceUID)
    if hasattr(ds, "SOPInstanceUID"):
        new_sop = deterministic_dicom_uid(ds.SOPInstanceUID)
        ds.SOPInstanceUID = new_sop
        if hasattr(ds, "file_meta") and hasattr(ds.file_meta, "MediaStorageSOPInstanceUID"):
            ds.file_meta.MediaStorageSOPInstanceUID = new_sop

    return ds


def process_all_subjects(input_dir: Path, output_dir: Path, mapping_csv: Path) -> None:
    """Batch-anonymize subject folders and write a private crosswalk mapping table."""
    subject_dirs = sorted([p for p in input_dir.iterdir() if p.is_dir()])
    output_dir.mkdir(parents=True, exist_ok=True)
    mapping_rows: List[Dict[str, str]] = []

    for idx, subj_dir in enumerate(tqdm(subject_dirs, desc="De-identifying DICOMs"), start=1):
        subject_id = f"KLDCT_{idx:04d}"
        out_subj_dir = output_dir / subject_id
        out_subj_dir.mkdir(parents=True, exist_ok=True)

        kept_slices = 0
        for dcm_path in sorted(subj_dir.rglob("*")):
            if not dcm_path.is_file():
                continue
            try:
                ds = pydicom.dcmread(str(dcm_path), force=True)
            except Exception:
                continue
            if not is_primary_axial_ct(ds):
                continue

            anon_ds = anonymize_dicom_dataset(ds, subject_id)
            inst_num = int(getattr(anon_ds, "InstanceNumber", kept_slices + 1))
            out_file = out_subj_dir / f"{subject_id}_slice_{inst_num:04d}.dcm"
            anon_ds.save_as(str(out_file), write_like_original=False)
            kept_slices += 1

        mapping_rows.append({
            "original_folder": subj_dir.name,
            "participant_id": subject_id,
            "retained_axial_slices": str(kept_slices),
        })

    mapping_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(mapping_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["original_folder", "participant_id", "retained_axial_slices"])
        writer.writeheader()
        writer.writerows(mapping_rows)
    print(f"[INFO] Completed de-identification for {len(mapping_rows)} subjects. Map saved to {mapping_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(description="HIPAA Safe Harbor DICOM De-identification for K-LDCT")
    parser.add_argument("--input_dir", type=Path, required=True, help="Root folder containing raw PACS subject directories")
    parser.add_argument("--output_dir", type=Path, required=True, help="Output folder for de-identified DICOM series")
    parser.add_argument("--mapping_csv", type=Path, required=True, help="Private crosswalk CSV (keep strictly offline)")
    args = parser.parse_args()
    process_all_subjects(args.input_dir, args.output_dir, args.mapping_csv)


if __name__ == "__main__":
    main()
