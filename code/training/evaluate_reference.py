# NOTE (release): private absolute paths were replaced by placeholders in CAPITALS (KLDCT_ROOT, NIFTI_DIR, WORK_DIR, ...).
# Set them to your own directories (see README, section 'Path placeholders'). Needs image data that are NOT released unless stated.
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from .dataset import HU_CLIP_HIGH, HU_CLIP_LOW, hu_to_norm, norm_to_hu
from .model import ConvN2NBaseline, tta_denoise
from .tta import film_tta_adapt

_DATA_RANGE = HU_CLIP_HIGH - HU_CLIP_LOW  # 2224 HU, the model's representable span


def _log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def _gaussian_window(size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    coords = torch.arange(size, dtype=torch.float32) - size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    w = g[:, None] * g[None, :]
    return w.view(1, 1, size, size)


def _ssim(a: torch.Tensor, b: torch.Tensor, win: torch.Tensor, data_range: float) -> torch.Tensor:
    """Per-sample Gaussian-window SSIM for (B,1,H,W) images in HU."""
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


def _psnr(mse: torch.Tensor, data_range: float) -> torch.Tensor:
    return 10.0 * torch.log10((data_range ** 2) / torch.clamp(mse, min=1e-8))


# name -> (clip_lo_HU, clip_hi_HU, data_range_HU). Windowed metrics avoid the
# air/full-range inflation of PSNR/SSIM and match clinical reading windows;
# "full" keeps the model's whole representable span for a range-wide number.
WINDOWS = {
    "full": (HU_CLIP_LOW, HU_CLIP_HIGH, HU_CLIP_HIGH - HU_CLIP_LOW),
    "soft": (-160.0, 240.0, 400.0),    # WL 40 / WW 400 (soft tissue / abdomen)
    "lung": (-1350.0, 150.0, 1500.0),  # WL -600 / WW 1500 (lung)
}
_PRIMARY_WINDOW = "soft"
_METRICS = ("rmse", "psnr", "ssim")


def _metrics(pred_hu: torch.Tensor, ref_hu: torch.Tensor, win: torch.Tensor,
             data_range: float, clip) -> Dict[str, torch.Tensor]:
    """Per-sample RMSE/PSNR/SSIM after clamping both images to ``clip`` (HU)."""
    lo, hi = clip
    p = pred_hu.clamp(lo, hi)
    r = ref_hu.clamp(lo, hi)
    mse = ((p - r) ** 2).flatten(1).mean(dim=1)
    return dict(rmse=torch.sqrt(mse), psnr=_psnr(mse, data_range), ssim=_ssim(p, r, win, data_range))


def _save_panel(
    cur, avg, model, fd, out_path: Path, pid: str, z: int,
    window, ssim_in: float, ssim_model: float, rmse_in: float, rmse_model: float,
) -> None:
    """QD input | model | full-dose reference | error-vs-truth | removed, in HU."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    wl, ww = window
    vmin, vmax = wl - ww / 2, wl + ww / 2

    def hu(t):
        return norm_to_hu(t).squeeze().detach().cpu().numpy()

    ci, mi, fi = hu(cur), hu(model), hu(fd)
    err, removed = mi - fi, ci - mi
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 5, figsize=(20, 4.4))
    for a, img, title in (
        (ax[0], ci, f"Low-dose input\nSSIM {ssim_in:.3f}  RMSE {rmse_in:.1f}"),
        (ax[1], mi, f"Model denoised\nSSIM {ssim_model:.3f}  RMSE {rmse_model:.1f}"),
        (ax[2], fi, "Full-dose reference\n(ground truth)"),
    ):
        a.imshow(img, cmap="gray", vmin=vmin, vmax=vmax)
        a.set_title(title, fontsize=10)
        a.axis("off")
    for a, img, title in (
        (ax[3], err, "Model − reference\n(error vs truth)"),
        (ax[4], removed, "Input − model\n(removed)"),
    ):
        a.imshow(img, cmap="seismic", vmin=-150, vmax=150)
        a.set_title(title, fontsize=10)
        a.axis("off")
    fig.suptitle(f"{pid}  z={z}  |  display WL{int(wl)}/WW{int(ww)} HU  |  diff maps ±150 HU", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def _load_norm_volume(path: str) -> np.ndarray:
    """Load a NIfTI as (Z, H, W) float32 normalized to [-1,1] (HU clipped)."""
    import nibabel as nib

    v = nib.load(path)
    arr = np.asanyarray(v.dataobj).astype(np.float32)  # (H, W, Z) HU
    arr = np.transpose(arr, (2, 0, 1))                 # (Z, H, W)
    return hu_to_norm(arr)


def evaluate_reference(
    checkpoint: str,
    mayo_root: str,
    patients: Optional[List[str]] = None,
    slice_stride: int = 3,
    body_min_fraction: float = 0.05,
    batch_size: int = 16,
    out_dir: Optional[str] = None,
    device: Optional[str] = None,
    save_figures: int = 0,
    fig_dir: Optional[str] = None,
    fig_window=(40.0, 400.0),
    tta: bool = False,
    film_tta: bool = False,
    color_kernel: Optional[np.ndarray] = None,
    film_steps: int = 30,
    film_lr: float = 1e-3,
    film_patch: int = 160,
    film_alpha: float = 1.0,
    film_batch: int = 4,
    film_seed: int = 0,
) -> dict:
    """
    Clean-reference denoising-quality eval against paired full-dose CT.

    Unlike the N2N training metric (which scores against a NOISY target and so
    cannot separate denoising from blurring), this compares the model's output
    to the registered FULL-DOSE reference with full-reference metrics (RMSE,
    PSNR, SSIM in HU). For each interior slice z of the low-dose (QD) volume it
    scores three predictors against FD[z]:

      * ``input``  — the raw low-dose slice (no denoising; the floor to beat),
      * ``skip``   — the plain neighbor-average (the zero-parameter denoiser),
      * ``model``  — model([QD[z-1], QD[z+1]]).

    The FD reference is passed through the same ``hu_to_norm`` clip [-1024,1200]
    the model was trained under, so the model is not penalized for bone/contrast
    voxels beyond its tanh-bounded output range.

    NOTE: the classic Mayo-2016 pairs are ABDOMINAL; a chest-trained model is
    out-of-domain here, so treat these numbers as cross-domain generalization,
    not in-domain quality.

    When ``film_tta`` is set, a 4th predictor ``model_film`` is added: for
    EACH patient, a ``FiLMAdapter`` (see ``model.py``) is fit per-volume via
    ``tta.film_tta_adapt`` — a handful of gradient steps against the
    covariance-matched R2R self-supervised loss computed on patches sampled
    from that patient's own QD volume, no ground truth involved — before the
    (frozen backbone + adapter) is scored. This composes with ``tta`` (the
    existing 8-fold dihedral self-ensembling): with ``tta=False`` this is a
    frozen-vs-per-volume-adapted comparison; with ``tta=True`` it is a
    frozen+dihedral-vs-frozen+dihedral+adapted comparison. Only supported for
    single-slice (block_z=1) R2R/supervised checkpoints.
    """
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    _log(f"device: {dev}")

    ckpt = torch.load(checkpoint, map_location=dev)
    cfg = ckpt.get("config", {}) or {}
    context_radius = cfg.get("context_radius", 1)
    num_blocks = cfg.get("num_blocks", 8)
    bound_output = cfg.get("bound_output", True)
    # Supervised teacher and R2R share the same single-slice inference path
    # (in_channels=1, skip_mode="center", model(cur)=denoised) — only the training
    # objective differs. Treat both as "direct current-slice denoisers" here.
    is_supervised = cfg.get("objective") == "supervised"
    is_r2r = bool(cfg.get("r2r")) or cfg.get("objective") == "r2r" or is_supervised
    block_z = cfg.get("r2r_block_z", 1) if is_r2r else 1
    _obj = "supervised" if is_supervised else ("R2R (denoises current slice directly)" if is_r2r else "z-axis N2N")
    _log(f"objective: {_obj}"
         + (f", block_z={block_z}" if is_r2r and not is_supervised else "")
         + (" | TTA 8-fold self-ensembling ON" if tta else "")
         + (" | FiLM per-volume TTA ON" if film_tta else ""))
    if film_tta:
        if block_z != 1:
            raise ValueError(f"film_tta only supports block_z=1 (single-slice) checkpoints; got {block_z}")
        if color_kernel is None:
            raise ValueError("film_tta=True requires color_kernel (see build_color_kernel / "
                              "build_domain_shift_eval.build_mismatched_color_kernel)")

    model = ConvN2NBaseline(
        context_radius=context_radius, num_blocks=num_blocks, bound_output=bound_output,
        in_channels=block_z if is_r2r else None,
        skip_mode="center" if is_r2r else "mean",
    ).to(dev)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    win = _gaussian_window().to(dev)

    root = Path(mayo_root)
    if not patients:
        patients = sorted(p.name for p in root.iterdir() if (p / "QD.nii.gz").exists())
    _log(f"checkpoint epoch {ckpt.get('epoch','?')} | patients: {patients} | stride {slice_stride}")

    preds = ("input", "skip", "model", "model_film") if film_tta else ("input", "skip", "model")
    # Patient-level aggregation: score every slice, average to ONE value per
    # patient, and treat patients as the statistical unit. Pooling slices (as an
    # earlier version did) is pseudo-replication — slices within a patient are
    # highly correlated, so slice-level CIs/tests are anticonservative.
    per_patient: Dict[str, dict] = {}
    patient_means = {w: {p: {m: [] for m in _METRICS} for p in preds} for w in WINDOWS}
    total_slices = 0

    figs_saved = 0
    if save_figures and not fig_dir:
        fig_dir = str(Path(out_dir) / "reference_figures") if out_dir else "reference_figures"
    per_patient_figs = max(1, save_figures // max(1, len(patients))) if save_figures else 0

    for pi, pid in enumerate(patients):
        qd = _load_norm_volume(str(root / pid / "QD.nii.gz"))
        fd = _load_norm_volume(str(root / pid / "FD.nii.gz"))
        if qd.shape != fd.shape:
            _log(f"  {pid}: SHAPE MISMATCH qd{qd.shape} fd{fd.shape} — skipping")
            continue
        nz = qd.shape[0]
        rr = max(1, block_z // 2)  # z-margin so the block [z-rr..z+rr] stays in-volume
        body_thr = hu_to_norm(np.array([-500.0], dtype=np.float32))[0]
        zs = [
            z for z in range(rr, nz - rr, slice_stride)
            if float((fd[z] > body_thr).mean()) >= body_min_fraction
        ]

        adapter = None
        if film_tta:
            # Fit ONE FiLM adapter per patient from THAT patient's own QD volume —
            # no ground truth, no other patients — then reuse it for every slice
            # scored below.
            adapter = film_tta_adapt(
                model, qd, zs, color_kernel, dev,
                patch_size=film_patch, steps=film_steps, lr=film_lr,
                alpha=film_alpha, batch_size=film_batch, seed=film_seed + pi,
            )
            model.eval()  # film_tta_adapt leaves the backbone in eval mode; re-assert

        p_acc = {w: {p: {m: [] for m in _METRICS} for p in preds} for w in WINDOWS}

        fig_targets = set()
        if save_figures and figs_saved < save_figures and zs:
            # Sample interior slices (avoid the scan-edge slices, which are the
            # least representative) spread across the mid 25-75% of the volume.
            fracs = np.linspace(0.25, 0.75, per_patient_figs)
            idxs = (fracs * (len(zs) - 1)).astype(int)
            fig_targets = {zs[j] for j in idxs}

        for i in range(0, len(zs), batch_size):
            zb = zs[i:i + batch_size]
            prev = torch.from_numpy(np.stack([qd[z - 1] for z in zb])).unsqueeze(1)
            nxt = torch.from_numpy(np.stack([qd[z + 1] for z in zb])).unsqueeze(1)
            cur = torch.from_numpy(np.stack([qd[z] for z in zb])).unsqueeze(1).to(dev)
            ref = torch.from_numpy(np.stack([fd[z] for z in zb])).unsqueeze(1).to(dev)
            context = torch.cat([prev, nxt], dim=1).to(dev)  # (B, 2, H, W)
            with torch.no_grad():
                # z-N2N maps the two neighbors to the center. 2D R2R denoises the
                # current slice; 3D R2R feeds the real z-block [z-rr..z+rr] (no
                # recorruption at inference). skip stays the z±1 neighbor-average.
                if not is_r2r:
                    model_in = context
                elif block_z == 1:
                    model_in = cur
                else:
                    model_in = torch.from_numpy(
                        np.stack([np.stack([qd[z + off] for off in range(-rr, rr + 1)]) for z in zb])
                    ).to(dev)  # (B, block_z, H, W)
                model_out = tta_denoise(model, model_in) if tta else model(model_in)
                if film_tta:
                    model_out_film = (
                        tta_denoise(lambda t: model(t, adapter=adapter), model_in) if tta
                        else model(model_in, adapter=adapter)
                    )
            skip = context.mean(dim=1, keepdim=True)
            pred_hu = {"input": norm_to_hu(cur), "skip": norm_to_hu(skip), "model": norm_to_hu(model_out)}
            if film_tta:
                pred_hu["model_film"] = norm_to_hu(model_out_film)
            ref_hu = norm_to_hu(ref)
            fig_ss: Dict[str, dict] = {}
            for w, (lo, hi, dr) in WINDOWS.items():
                for p in preds:
                    m = _metrics(pred_hu[p], ref_hu, win, dr, (lo, hi))
                    for k, v in m.items():
                        p_acc[w][p][k].append(v.cpu())
                    if w == _PRIMARY_WINDOW:
                        fig_ss[p] = m

            if fig_targets:
                for li, z in enumerate(zb):
                    if z in fig_targets and figs_saved < save_figures:
                        _save_panel(
                            cur[li], skip[li], model_out[li], ref[li],
                            Path(fig_dir) / f"{pid}_z{z:04d}.png", pid, z, fig_window,
                            float(fig_ss["input"]["ssim"][li]), float(fig_ss["model"]["ssim"][li]),
                            float(fig_ss["input"]["rmse"][li]), float(fig_ss["model"]["rmse"][li]),
                        )
                        figs_saved += 1
                        fig_targets.discard(z)
        total_slices += len(zs)

        per_patient[pid] = {}
        for w in WINDOWS:
            per_patient[pid][w] = {}
            for p in preds:
                per_patient[pid][w][p] = {}
                for k in _METRICS:
                    val = torch.cat(p_acc[w][p][k]).mean().item()
                    per_patient[pid][w][p][k] = round(val, 4)
                    patient_means[w][p][k].append(val)
        pp = per_patient[pid][_PRIMARY_WINDOW]
        _log(f"  {pid}: {len(zs)} slices | soft-window SSIM "
             f"input {pp['input']['ssim']:.3f} → model {pp['model']['ssim']:.3f} "
             f"(skip {pp['skip']['ssim']:.3f})"
             + (f" | model_film {pp['model_film']['ssim']:.3f}" if film_tta else ""))

    n_patients = len(patient_means[_PRIMARY_WINDOW]["model"]["ssim"])
    if n_patients == 0:
        raise RuntimeError("no patients scored")

    def _agg(w: str, p: str, k: str) -> Dict[str, float]:
        x = np.array(patient_means[w][p][k], dtype=np.float64)
        return dict(mean=round(float(x.mean()), 4),
                    std=round(float(x.std(ddof=1)) if len(x) > 1 else 0.0, 4))

    overall = {w: {p: {k: _agg(w, p, k) for k in _METRICS} for p in preds} for w in WINDOWS}

    def _paired(w: str, a: str, b: str, k: str) -> Dict[str, object]:
        """Patient-level paired (a - b) comparison for metric k in window w."""
        A = np.array(patient_means[w][a][k], dtype=np.float64)
        B = np.array(patient_means[w][b][k], dtype=np.float64)
        d = A - B
        rng = np.random.default_rng(0)
        boot = np.array([rng.choice(d, size=len(d), replace=True).mean() for _ in range(10000)])
        ci = [round(float(np.percentile(boot, 2.5)), 4), round(float(np.percentile(boot, 97.5)), 4)]
        pval = None
        if len(d) > 1 and np.any(d != 0):
            try:
                from scipy.stats import wilcoxon
                pval = round(float(wilcoxon(A, B).pvalue), 5)
            except Exception:
                pval = None
        return dict(mean_diff=round(float(d.mean()), 4), ci95=ci, wilcoxon_p=pval, n=int(len(d)))

    primary_stats = dict(
        window=_PRIMARY_WINDOW,
        unit="patient (paired)",
        note="rmse: negative diff = model better; psnr/ssim: positive = model better",
        model_vs_skip={k: _paired(_PRIMARY_WINDOW, "model", "skip", k) for k in _METRICS},
        model_vs_input={k: _paired(_PRIMARY_WINDOW, "model", "input", k) for k in _METRICS},
    )
    if film_tta:
        # The go/no-go comparison: does per-volume FiLM adaptation beat the
        # frozen (optionally dihedral-TTA'd) model it was grafted onto?
        primary_stats["model_film_vs_model"] = {
            k: _paired(_PRIMARY_WINDOW, "model_film", "model", k) for k in _METRICS
        }
        primary_stats["model_film_vs_skip"] = {
            k: _paired(_PRIMARY_WINDOW, "model_film", "skip", k) for k in _METRICS
        }

    summary = dict(
        checkpoint=str(checkpoint),
        checkpoint_epoch=ckpt.get("epoch", None),
        objective="supervised" if is_supervised else ("r2r" if is_r2r else "z_axis_n2n"),
        r2r_block_z=block_z,
        tta=tta,
        film_tta=film_tta,
        film_tta_params=(dict(steps=film_steps, lr=film_lr, patch=film_patch,
                               alpha=film_alpha, batch=film_batch, seed=film_seed)
                          if film_tta else None),
        mayo_root=str(root),
        patients=patients,
        n_patients=n_patients,
        slices_scored=total_slices,
        slice_stride=slice_stride,
        clip_hu=[HU_CLIP_LOW, HU_CLIP_HIGH],
        windows={w: dict(clip_hu=[lo, hi], data_range=dr) for w, (lo, hi, dr) in WINDOWS.items()},
        aggregation="per-patient mean, then mean/std over patients",
        domain_note="Mayo-2016 pairs are ABDOMINAL; chest-trained model is out-of-domain here.",
        overall=overall,
        primary_stats=primary_stats,
        per_patient=per_patient,
    )

    if save_figures:
        summary["figures_dir"] = str(fig_dir)
        summary["figures_saved"] = figs_saved
        _log(f"saved {figs_saved} comparison panels to {fig_dir}")

    if out_dir:
        outp = Path(out_dir)
        outp.mkdir(parents=True, exist_ok=True)
        (outp / "reference_eval.json").write_text(json.dumps(summary, indent=2))
        _log(f"wrote {outp / 'reference_eval.json'}")

    _print_table(summary)
    return summary


def _print_table(s: dict) -> None:
    _log("============== CLEAN-REFERENCE (FULL-DOSE) EVAL ==============")
    _log(f" {s['slices_scored']} slices, {s['n_patients']} patients "
         f"(patient-level aggregation) | {s['domain_note']}")
    for w in ("full", "soft", "lung"):
        o = s["overall"][w]
        _log(f" [{w:4s} window]   {'RMSE↓(HU)':>10s} {'PSNR↑(dB)':>10s} {'SSIM↑':>9s}   (mean over patients)")
        for p in ("input", "skip", "model", "model_film") if s.get("film_tta") else ("input", "skip", "model"):
            _log(f"   {p:10s} {o[p]['rmse']['mean']:10.2f} {o[p]['psnr']['mean']:10.2f} {o[p]['ssim']['mean']:9.4f}")
    st = s["primary_stats"]
    _log(f" PAIRED, patient-level [{st['window']} window, n={s['n_patients']}] "
         f"(rmse-: better; ssim/psnr+: better):")
    labels = [("model vs plain-average", "model_vs_skip"), ("model vs low-dose input", "model_vs_input")]
    if s.get("film_tta"):
        labels += [("model_film vs model (GO/NO-GO)", "model_film_vs_model"),
                   ("model_film vs plain-average", "model_film_vs_skip")]
    for label, key in labels:
        _log(f"   {label}:")
        for k in ("ssim", "rmse", "psnr"):
            e = st[key][k]
            _log(f"     {k:4s} Δ{e['mean_diff']:+.4f}  CI95[{e['ci95'][0]:+.4f},{e['ci95'][1]:+.4f}]  p={e['wilcoxon_p']}")
    _log("=============================================================")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Clean-reference (full-dose paired) denoising-quality eval for a Z-axis N2N model."
    )
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--mayo-root", default="MAYO_NIFTI_DIR",
                   help="dir of <patient>/QD.nii.gz + FD.nii.gz pairs")
    p.add_argument("--patients", default=None, help="comma-separated ids (default: all in root)")
    p.add_argument("--slice-stride", type=int, default=3, help="score every Nth interior slice")
    p.add_argument("--body-min-fraction", type=float, default=0.05,
                   help="skip slices with less than this fraction of >-500HU voxels")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--save-figures", type=int, default=0,
                   help="save this many input/model/full-dose comparison panels (spread across patients)")
    p.add_argument("--fig-dir", default=None, help="dir for panels (default: <out-dir>/reference_figures)")
    p.add_argument("--tta", action="store_true",
                   help="8-fold dihedral test-time self-ensembling (free variance reduction, no retrain)")
    p.add_argument("--film-tta", action="store_true",
                   help="per-volume FiLM test-time adaptation (adds a 4th 'model_film' predictor)")
    p.add_argument("--color-kernel", default=None,
                   help="in-plane coloring kernel .npy (patch_size, patch_size) for the film-tta "
                        "self-supervised loss; required with --film-tta")
    p.add_argument("--film-steps", type=int, default=30)
    p.add_argument("--film-lr", type=float, default=1e-3)
    p.add_argument("--film-patch", type=int, default=160)
    p.add_argument("--film-alpha", type=float, default=1.0)
    p.add_argument("--film-batch", type=int, default=4)
    p.add_argument("--film-seed", type=int, default=0)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    patients = [x.strip() for x in args.patients.split(",")] if args.patients else None
    color_kernel = np.load(args.color_kernel) if args.film_tta else None
    evaluate_reference(
        checkpoint=args.checkpoint,
        mayo_root=args.mayo_root,
        patients=patients,
        slice_stride=args.slice_stride,
        body_min_fraction=args.body_min_fraction,
        batch_size=args.batch_size,
        out_dir=args.out_dir,
        save_figures=args.save_figures,
        fig_dir=args.fig_dir,
        tta=args.tta,
        film_tta=args.film_tta,
        color_kernel=color_kernel,
        film_steps=args.film_steps,
        film_lr=args.film_lr,
        film_patch=args.film_patch,
        film_alpha=args.film_alpha,
        film_batch=args.film_batch,
        film_seed=args.film_seed,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
