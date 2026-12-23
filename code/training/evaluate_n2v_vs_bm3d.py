#!/usr/bin/env python3
# NOTE (release): private absolute paths were replaced by placeholders in CAPITALS (KLDCT_ROOT, NIFTI_DIR, WORK_DIR, ...).
# Set them to your own directories (see README, section 'Path placeholders'). Needs image data that are NOT released unless stated.
"""
Paired Full-Reference Evaluation: Noise2Void vs. BM3D on Clinical CT Benchmarks.

Evaluates BM3D (all stages, blind FOV-masked Donoho-Johnstone wavelet MAD noise
estimation) on the EXACT same patients, interior slices, HU clipping [-1024, 1200],
HU windows (Full, Soft-Tissue, Lung), and Gaussian-window SSIM / PSNR / RMSE metrics
as the Noise2Void (run_012_n2v) reference evaluations:
  1. TCIA LDCT-and-Projection-data (Chest): n = 50 patients, 5,745 slices
     Reference image: Registered Full-Dose (100% dose) Clinical Chest CT
  2. Mayo-2016 Low-Dose CT Grand Challenge (Abdomen): n = 10 patients, 1,976 slices
     Reference image: Registered Full-Dose (100% dose) Clinical Abdominal CT

Outputs:
  - psnr_ssim_n2v_vs_bm3d_summary.csv      (separated summary table)
  - psnr_ssim_n2v_vs_bm3d_per_patient.csv  (per-patient paired metrics)
  - bm3d_eval_results.json                 (full BM3D evaluation JSON)
"""

from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import bm3d
import nibabel as nib
import numpy as np
import pandas as pd
import pywt
import torch
import torch.nn.functional as F
from scipy.stats import wilcoxon

HU_CLIP_LOW = -1024.0
HU_CLIP_HIGH = 1200.0
SLICE_STRIDE = 3
BODY_MIN_FRACTION = 0.05

WINDOWS: Dict[str, Tuple[float, float, float]] = {
    "full": (HU_CLIP_LOW, HU_CLIP_HIGH, HU_CLIP_HIGH - HU_CLIP_LOW),  # 2224 HU
    "soft": (-160.0, 240.0, 400.0),                                   # WL 40 / WW 400
    "lung": (-1350.0, 150.0, 1500.0),                                 # WL -600 / WW 1500
}

DATASETS = [
    {
        "dataset_id": "TCIA_Chest",
        "dataset_name": "TCIA LDCT-and-Projection-data (Chest)",
        "root": "TCIA_NIFTI_DIR",
        "n2v_json": "TRAIN_ROOT/eval_n2v_v1/run_012/chest/reference_eval.json",
        "reference_image": "Registered Full-Dose (100%) Clinical Chest CT (FD.nii.gz, clipped [-1024, 1200] HU)",
        "input_image": "Simulated Low-Dose (10% dose) Clinical Chest CT (QD.nii.gz)",
    },
    {
        "dataset_id": "Mayo_2016_Abdomen",
        "dataset_name": "Mayo-2016 LDCT Grand Challenge (Abdomen)",
        "root": "MAYO_NIFTI_DIR",
        "n2v_json": "TRAIN_ROOT/eval_n2v_v1/run_012/reference_eval.json",
        "reference_image": "Registered Full-Dose (100%) Clinical Abdominal CT (FD.nii.gz, clipped [-1024, 1200] HU)",
        "input_image": "Quarter-Dose (25% dose) Clinical Abdominal CT (QD.nii.gz)",
    },
]


def _gaussian_window(size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    coords = torch.arange(size, dtype=torch.float32) - size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    w = g[:, None] * g[None, :]
    return w.view(1, 1, size, size)


def _ssim_batch(a: torch.Tensor, b: torch.Tensor, win: torch.Tensor, data_range: float) -> torch.Tensor:
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    pad = win.shape[-1] // 2
    mu_a = F.conv2d(a, win, padding=pad)
    mu_b = F.conv2d(b, win, padding=pad)
    mu_a2, mu_b2, mu_ab = mu_a * mu_a, mu_b * mu_b, mu_a * mu_b
    va = F.conv2d(a * a, win, padding=pad) - mu_a2
    vb = F.conv2d(b * b, win, padding=pad) - mu_b2
    vab = F.conv2d(a * b, win, padding=pad) - mu_ab
    smap = ((2 * mu_ab + c1) * (2 * vab + c2)) / ((mu_a2 + mu_b2 + c1) * (va + vb + c2))
    return smap.flatten(1).mean(dim=1)


def _psnr_batch(mse: torch.Tensor, data_range: float) -> torch.Tensor:
    return 10.0 * torch.log10((data_range ** 2) / torch.clamp(mse, min=1e-8))


def _metrics_batch(pred_hu: torch.Tensor, ref_hu: torch.Tensor, win: torch.Tensor,
                   data_range: float, clip: Tuple[float, float]) -> Dict[str, np.ndarray]:
    lo, hi = clip
    p = pred_hu.clamp(lo, hi)
    r = ref_hu.clamp(lo, hi)
    mse = ((p - r) ** 2).flatten(1).mean(dim=1)
    return {
        "rmse": torch.sqrt(mse).numpy(),
        "psnr": _psnr_batch(mse, data_range).numpy(),
        "ssim": _ssim_batch(p, r, win, data_range).numpy(),
    }


def estimate_sigma_fov(img_hu: np.ndarray) -> float:
    """
    Blind per-slice noise standard deviation estimate in HU using Donoho-Johnstone
    MAD on finest diagonal Haar wavelet subband (HH), restricted to interior of
    scanner FOV (HU > -1000) to avoid zero-variance padding bias.
    """
    _, (_, _, hh) = pywt.dwt2(img_hu, "db1")
    h, w = hh.shape
    m = (img_hu[: 2 * h : 2, : 2 * w : 2] > -1000.0) & (img_hu[1 : 2 * h : 2, 1 : 2 * w : 2] > -1000.0)
    vals = np.abs(hh[m]) if m.sum() > 100 else np.abs(hh.ravel())
    sig = float(np.median(vals) / 0.67448975)
    return max(sig, 1.0)


def _get_patient_slices(root_str: str, pid: str) -> List[int]:
    pdir = Path(root_str) / pid
    fd_raw = np.asanyarray(nib.load(str(pdir / "FD.nii.gz")).dataobj).astype(np.float32)
    fd = np.clip(np.transpose(fd_raw, (2, 0, 1)), HU_CLIP_LOW, HU_CLIP_HIGH)
    nz = fd.shape[0]
    return [
        z for z in range(1, nz - 1, SLICE_STRIDE)
        if float((fd[z] > -500.0).mean()) >= BODY_MIN_FRACTION
    ]


def _process_chunk(args: Tuple[str, str, List[int]]) -> dict:
    """Process a chunk of slices for one patient with single-threaded BM3D."""
    root_str, pid, zs = args
    t0 = time.time()
    torch.set_num_threads(1)

    pdir = Path(root_str) / pid
    qd_nii = nib.load(str(pdir / "QD.nii.gz"))
    fd_nii = nib.load(str(pdir / "FD.nii.gz"))
    z0, z1 = zs[0], zs[-1] + 1
    rel_zs = [z - z0 for z in zs]
    qd_slab = np.asarray(qd_nii.dataobj[:, :, z0:z1], dtype=np.float32)[:, :, rel_zs]
    fd_slab = np.asarray(fd_nii.dataobj[:, :, z0:z1], dtype=np.float32)[:, :, rel_zs]
    qd_sub = np.clip(np.transpose(qd_slab, (2, 0, 1)), HU_CLIP_LOW, HU_CLIP_HIGH)
    fd_sub = np.clip(np.transpose(fd_slab, (2, 0, 1)), HU_CLIP_LOW, HU_CLIP_HIGH)

    bm3d_profile = bm3d.BM3DProfileLC()
    bm3d_profile.num_threads = 1

    bm3d_slices = np.empty_like(qd_sub, dtype=np.float32)
    sigmas = []
    for idx in range(len(zs)):
        q = qd_sub[idx]
        sig = estimate_sigma_fov(q)
        sigmas.append(sig)
        den = bm3d.bm3d(q, sigma_psd=sig, profile=bm3d_profile, stage_arg=bm3d.BM3DStages.ALL_STAGES)
        bm3d_slices[idx] = np.clip(den.astype(np.float32), HU_CLIP_LOW, HU_CLIP_HIGH)

    win = _gaussian_window()
    q_t = torch.from_numpy(qd_sub).unsqueeze(1)
    f_t = torch.from_numpy(fd_sub).unsqueeze(1)
    b_t = torch.from_numpy(bm3d_slices).unsqueeze(1)

    out = {
        "pid": pid,
        "n_slices": len(zs),
        "sigma_sum": float(np.sum(sigmas)),
        "elapsed_s": round(time.time() - t0, 1),
        "windows": {},
    }
    for wname, (lo, hi, dr) in WINDOWS.items():
        m_in = _metrics_batch(q_t, f_t, win, dr, (lo, hi))
        m_bm = _metrics_batch(b_t, f_t, win, dr, (lo, hi))
        out["windows"][wname] = {
            "input": {k: float(v.sum()) for k, v in m_in.items()},
            "bm3d": {k: float(v.sum()) for k, v in m_bm.items()},
        }
    return out


def _paired_stats(a: np.ndarray, b: np.ndarray) -> dict:
    d = a - b
    rng = np.random.default_rng(0)
    boot = np.array([rng.choice(d, size=len(d), replace=True).mean() for _ in range(10000)])
    ci = [round(float(np.percentile(boot, 2.5)), 4), round(float(np.percentile(boot, 97.5)), 4)]
    pval = None
    if len(d) > 1 and np.any(d != 0):
        pval = round(float(wilcoxon(a, b).pvalue), 6)
    return {
        "mean_diff": round(float(d.mean()), 4),
        "ci95_lo": ci[0],
        "ci95_hi": ci[1],
        "wilcoxon_p": pval,
    }


def main():
    out_dir = Path("WORK_DIR/LDCT_Dataset")
    max_workers = min(30, max(1, (os.cpu_count() or 4) - 2))
    chunk_size = 16
    print(f"[INFO] Running paired single-threaded BM3D (LC profile, num_threads=1) with {max_workers} CPU workers (chunk_size={chunk_size})...", flush=True)

    all_bm3d_json = {}
    summary_rows = []
    per_patient_rows = []
    ctx = mp.get_context("spawn")

    for ds in DATASETS:
        t_ds = time.time()
        with open(ds["n2v_json"]) as f:
            n2v = json.load(f)
        patients: List[str] = n2v["patients"]
        print(f"\n=== {ds['dataset_name']} | n_patients={len(patients)} | expected_slices={n2v['slices_scored']} ===", flush=True)

        # Build slice chunks across all patients for balanced 28-core utilization
        tasks: List[Tuple[str, str, List[int]]] = []
        for pid in patients:
            zs = _get_patient_slices(ds["root"], pid)
            for i in range(0, len(zs), chunk_size):
                tasks.append((ds["root"], pid, zs[i : i + chunk_size]))
        print(f"  Scheduled {len(tasks)} chunks across {len(patients)} patients...", flush=True)

        # Accumulate sums per patient
        acc = {
            pid: {
                "n_slices": 0,
                "sigma_sum": 0.0,
                "windows": {w: {"input": {k: 0.0 for k in ("rmse", "psnr", "ssim")},
                                "bm3d": {k: 0.0 for k in ("rmse", "psnr", "ssim")}} for w in WINDOWS},
            }
            for pid in patients
        }

        done_chunks = 0
        done_slices = 0
        with ProcessPoolExecutor(max_workers=max_workers, mp_context=ctx) as ex:
            futs = [ex.submit(_process_chunk, t) for t in tasks]
            for fut in as_completed(futs):
                r = fut.result()
                a = acc[r["pid"]]
                a["n_slices"] += r["n_slices"]
                a["sigma_sum"] += r["sigma_sum"]
                for w in WINDOWS:
                    for m in ("input", "bm3d"):
                        for k in ("rmse", "psnr", "ssim"):
                            a["windows"][w][m][k] += r["windows"][w][m][k]
                done_chunks += 1
                done_slices += r["n_slices"]
                if done_chunks % 20 == 0 or done_chunks == len(tasks):
                    print(
                        f"  [{done_chunks:3d}/{len(tasks)} chunks | {done_slices:4d}/{n2v['slices_scored']} slices | {time.time() - t_ds:5.1f}s]",
                        flush=True,
                    )

        bm3d_per_patient: Dict[str, dict] = {}
        for pid in patients:
            a = acc[pid]
            ns = a["n_slices"]
            bm3d_per_patient[pid] = {
                "pid": pid,
                "n_slices": ns,
                "sigma_est_mean_hu": round(a["sigma_sum"] / ns, 2),
                "windows": {
                    w: {
                        m: {k: round(a["windows"][w][m][k] / ns, 4) for k in ("rmse", "psnr", "ssim")}
                        for m in ("input", "bm3d")
                    }
                    for w in WINDOWS
                },
            }

        total_slices = sum(bm3d_per_patient[p]["n_slices"] for p in patients)
        mean_sigma_est = float(np.mean([bm3d_per_patient[p]["sigma_est_mean_hu"] for p in patients]))
        print(
            f"[DONE {ds['dataset_id']}] {len(patients)} patients, {total_slices} slices "
            f"(N2V slices: {n2v['slices_scored']}), mean σ_est={mean_sigma_est:.1f} HU, "
            f"elapsed={time.time() - t_ds:.1f}s",
            flush=True,
        )

        # Verify exact input match between BM3D run and N2V JSON
        in_psnr_bm = np.mean([bm3d_per_patient[p]["windows"]["soft"]["input"]["psnr"] for p in patients])
        in_psnr_n2v = n2v["overall"]["soft"]["input"]["psnr"]["mean"]
        print(f"  [CHECK] Soft-window Input PSNR: BM3D-script={in_psnr_bm:.4f} vs N2V-JSON={in_psnr_n2v:.4f}", flush=True)

        all_bm3d_json[ds["dataset_id"]] = {
            "dataset_name": ds["dataset_name"],
            "n_patients": len(patients),
            "slices_scored": total_slices,
            "slice_stride": SLICE_STRIDE,
            "mean_blind_sigma_hu": round(mean_sigma_est, 2),
            "reference_image": ds["reference_image"],
            "input_image": ds["input_image"],
            "per_patient": bm3d_per_patient,
        }

        # Build per-patient paired table and summary table for all 3 windows
        for wname, (lo, hi, dr) in WINDOWS.items():
            win_label = f"{wname} [{int(lo)}, {int(hi)}] HU (range={int(dr)})"
            arr = {
                m: {k: np.array([], dtype=np.float64) for k in ("psnr", "ssim", "rmse")}
                for m in ("input", "n2v", "bm3d")
            }
            for pid in patients:
                n2v_p = n2v["per_patient"][pid][wname]
                bm_p = bm3d_per_patient[pid]["windows"][wname]
                n_sl = bm3d_per_patient[pid]["n_slices"]
                for m_name, m_dict in [("Low-Dose Input", n2v_p["input"]),
                                       ("Noise2Void", n2v_p["model"]),
                                       ("BM3D", bm_p["bm3d"])]:
                    per_patient_rows.append({
                        "dataset_id": ds["dataset_id"],
                        "dataset_name": ds["dataset_name"],
                        "patient_id": pid,
                        "n_slices": n_sl,
                        "window": wname,
                        "window_hu": win_label,
                        "method": m_name,
                        "psnr_db": m_dict["psnr"],
                        "ssim": m_dict["ssim"],
                        "rmse_hu": m_dict["rmse"],
                        "reference_image": ds["reference_image"],
                    })
                for k in ("psnr", "ssim", "rmse"):
                    arr["input"][k] = np.append(arr["input"][k], n2v_p["input"][k])
                    arr["n2v"][k] = np.append(arr["n2v"][k], n2v_p["model"][k])
                    arr["bm3d"][k] = np.append(arr["bm3d"][k], bm_p["bm3d"][k])

            for m_key, m_label, notes in [
                ("input", "Low-Dose Input (No Denoising)", ds["input_image"]),
                ("n2v", "Noise2Void (run_012_n2v, trained on K-LDCT, 8x TTA)",
                 "Blind-spot self-supervised CNN (epoch 45, mask=2%, window=5x5)"),
                ("bm3d", "BM3D (LC Profile, All Stages, Blind FOV-MAD σ)",
                 f"Classical 3D collaborative filtering bm3d v4.0.3 (LC profile, num_threads=1, mean blind σ_est={mean_sigma_est:.1f} HU)"),
            ]:
                p_psnr = arr[m_key]["psnr"]
                p_ssim = arr[m_key]["ssim"]
                p_rmse = arr[m_key]["rmse"]
                st_psnr = _paired_stats(p_psnr, arr["input"]["psnr"]) if m_key != "input" else None
                st_ssim = _paired_stats(p_ssim, arr["input"]["ssim"]) if m_key != "input" else None
                st_rmse = _paired_stats(p_rmse, arr["input"]["rmse"]) if m_key != "input" else None

                summary_rows.append({
                    "dataset_id": ds["dataset_id"],
                    "dataset_name": ds["dataset_name"],
                    "n_patients": len(patients),
                    "n_slices": total_slices,
                    "reference_image": ds["reference_image"],
                    "window": wname,
                    "window_hu": win_label,
                    "method": m_label,
                    "psnr_mean_db": round(float(p_psnr.mean()), 4),
                    "psnr_std_db": round(float(p_psnr.std(ddof=1)), 4),
                    "delta_psnr_vs_input_db": st_psnr["mean_diff"] if st_psnr else 0.0,
                    "psnr_wilcoxon_p": st_psnr["wilcoxon_p"] if st_psnr else np.nan,
                    "ssim_mean": round(float(p_ssim.mean()), 4),
                    "ssim_std": round(float(p_ssim.std(ddof=1)), 4),
                    "delta_ssim_vs_input": st_ssim["mean_diff"] if st_ssim else 0.0,
                    "ssim_wilcoxon_p": st_ssim["wilcoxon_p"] if st_ssim else np.nan,
                    "rmse_mean_hu": round(float(p_rmse.mean()), 4),
                    "rmse_std_hu": round(float(p_rmse.std(ddof=1)), 4),
                    "delta_rmse_vs_input_hu": st_rmse["mean_diff"] if st_rmse else 0.0,
                    "method_details": notes,
                })

            # Print head-to-head Noise2Void vs BM3D paired test
            h2h_psnr = _paired_stats(arr["bm3d"]["psnr"], arr["n2v"]["psnr"])
            h2h_ssim = _paired_stats(arr["bm3d"]["ssim"], arr["n2v"]["ssim"])
            print(
                f"  [{wname:4s}] BM3D - N2V: ΔPSNR={h2h_psnr['mean_diff']:+.4f} dB (p={h2h_psnr['wilcoxon_p']}), "
                f"ΔSSIM={h2h_ssim['mean_diff']:+.4f} (p={h2h_ssim['wilcoxon_p']})",
                flush=True,
            )

    summary_csv = out_dir / "psnr_ssim_n2v_vs_bm3d_summary.csv"
    per_patient_csv = out_dir / "psnr_ssim_n2v_vs_bm3d_per_patient.csv"
    bm3d_json = out_dir / "bm3d_eval_results.json"

    pd.DataFrame(summary_rows).to_csv(summary_csv, index=False)
    pd.DataFrame(per_patient_rows).to_csv(per_patient_csv, index=False)
    bm3d_json.write_text(json.dumps(all_bm3d_json, indent=2))

    print(f"\n[SAVED] {summary_csv}", flush=True)
    print(f"[SAVED] {per_patient_csv}", flush=True)
    print(f"[SAVED] {bm3d_json}", flush=True)


if __name__ == "__main__":
    main()
