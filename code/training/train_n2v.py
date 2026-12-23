# NOTE (release): private absolute paths were replaced by placeholders in CAPITALS (KLDCT_ROOT, NIFTI_DIR, WORK_DIR, ...).
# Set them to your own directories (see README, section 'Path placeholders'). Needs image data that are NOT released unless stated.
"""Noise2Void (blind-spot) external baseline for the LDCT comparison table.

A faithful, published self-supervised comparator [Krull19] that makes NO
through-plane assumption: it denoises a single 2D slice from an in-plane
blind-spot receptive field. This is the head-to-head external accuracy number the
covariance-matched R2R is measured against on the identical clean-reference eval
sets (n=50 chest, n=10 Mayo), isolating "our objective vs a standard
self-supervised objective on the same backbone".

Mechanism: for each noisy slice y, a random subset of pixels is *masked* by
replacing each with a random neighbor's value (uniform pixel selection in a small
window); the network — the same ConvN2NBaseline(in_channels=1, skip_mode="center")
— predicts the slice, and the loss is computed ONLY at the masked locations
(y_masked → y). Because the true value at a masked pixel is hidden from the input
there, the network cannot learn identity and instead predicts the pixel from its
neighborhood — which is unbiased only if the noise is spatially independent. On
FBP CT (in-plane colored noise, §3.1) N2V is therefore expected to under-denoise;
the point is a fair, published baseline, not a strawman.

Checkpoints carry objective="supervised" so evaluate_reference scores model(y)
directly (single-slice inference), identical to the teacher/distilled path.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Optional

import mlflow
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .dataset import ZAxisN2NDataset
from .loss import hu_mae
from .model import ConvN2NBaseline
from .preview import save_before_after_grid


def _log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def _save_ckpt(path: Path, epoch, model, optimizer, val_loss, config) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(epoch=epoch, model_state=model.state_dict(),
                    optimizer_state=optimizer.state_dict(),
                    val_loss=val_loss, config=config), path)


def n2v_mask(y: torch.Tensor, ratio: float, window: int, gen: torch.Generator):
    """Blind-spot masking (uniform pixel selection).

    For a (B,1,H,W) batch, select ``ratio`` of pixels uniformly at random and
    replace each with the value of a random neighbor within a ±(window//2) window
    (the masked input); returns (masked_input, mask) where mask is 1 at replaced
    pixels. The loss is later computed only where mask==1, so the network never
    sees the true value at a supervised location.
    """
    B, _, H, W = y.shape
    dev = y.device
    mask = (torch.rand(B, 1, H, W, generator=gen, device=dev) < ratio).float()
    r = window // 2
    # random neighbor offsets per pixel (clamped to bounds)
    yy, xx = torch.meshgrid(torch.arange(H, device=dev), torch.arange(W, device=dev), indexing="ij")
    dy = torch.randint(-r, r + 1, (B, 1, H, W), generator=gen, device=dev)
    dx = torch.randint(-r, r + 1, (B, 1, H, W), generator=gen, device=dev)
    sy = (yy[None, None] + dy).clamp(0, H - 1)
    sx = (xx[None, None] + dx).clamp(0, W - 1)
    flat = (sy * W + sx).reshape(B, 1, -1)
    neigh = torch.gather(y.reshape(B, 1, -1), 2, flat).reshape(B, 1, H, W)
    masked = y * (1 - mask) + neigh * mask
    return masked, mask


def run_n2v(
    index_jsonl: str,
    output_dir: str,
    npy_dir: Optional[str] = None,
    patch_size: int = 160,
    batch_size: int = 16,
    num_workers: int = 4,
    epochs: int = 50,
    lr: float = 1e-4,
    samples_per_epoch: int = 10_000,
    val_fraction: float = 0.1,
    split_seed: int = 12345,
    seed: int = 42,
    num_blocks: int = 8,
    bound_output: bool = True,
    mask_ratio: float = 0.02,
    mask_window: int = 5,
    cache_size: int = 16,
    preview_samples: int = 4,
    preview_window: str = "lung",
    experiment_name: str = "ldct-n2v",
    mlflow_uri: Optional[str] = None,
) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _log(f"device: {device} | N2V mask ratio {mask_ratio} window {mask_window}")

    config = dict(
        index_jsonl=index_jsonl, patch_size=patch_size, batch_size=batch_size, epochs=epochs, lr=lr,
        samples_per_epoch=samples_per_epoch, val_fraction=val_fraction, split_seed=split_seed,
        seed=seed, num_blocks=num_blocks, bound_output=bound_output, npy_dir=npy_dir,
        mask_ratio=mask_ratio, mask_window=mask_window, context_radius=1, r2r_block_z=1,
        objective="supervised", method="noise2void",
    )
    (out / "config.json").write_text(json.dumps(config, indent=2))

    def mk(split, spe, sd):
        return ZAxisN2NDataset(index_jsonl=index_jsonl, patch_size=patch_size, context_radius=1,
                               samples_per_epoch=spe, cache_size=cache_size, seed=sd, npy_dir=npy_dir,
                               val_fraction=val_fraction, split=split, split_seed=split_seed)
    train_ds = mk("train", samples_per_epoch, seed)
    val_ds = mk("val", max(1, int(samples_per_epoch * val_fraction)), seed + 1)
    _log(f"case split: {len(train_ds.cases)} train / {len(val_ds.cases)} val (disjoint)")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers,
                              pin_memory=device.type == "cuda", persistent_workers=num_workers > 0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                            pin_memory=device.type == "cuda", persistent_workers=num_workers > 0)

    model = ConvN2NBaseline(context_radius=1, num_blocks=num_blocks, bound_output=bound_output,
                            in_channels=1, skip_mode="center").to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr / 100)

    # fixed preview: use the center noisy slice (target) as the 1-ch input
    pv, have = [], 0
    for _ctx, tgt in val_loader:
        pv.append(tgt); have += tgt.shape[0]
        if have >= preview_samples:
            break
    preview_target = torch.cat(pv)[:preview_samples].to(device)

    n_params = sum(p.numel() for p in model.parameters())
    _log(f"model params: {n_params:,}")
    gen = torch.Generator(device=device).manual_seed(seed)

    if mlflow_uri:
        mlflow.set_tracking_uri(mlflow_uri)
    mlflow.set_experiment(experiment_name)
    best = float("inf")

    with mlflow.start_run():
        mlflow.log_params({**config, "n_parameters": n_params})
        for epoch in range(epochs):
            model.train(); tr = trm = 0.0; nb = 0
            t0 = time.time()
            for _ctx, y in train_loader:
                y = y.to(device, non_blocking=True)
                masked, mask = n2v_mask(y, mask_ratio, mask_window, gen)
                pred = model(masked)
                # masked MSE (only at blind-spot pixels)
                loss = ((pred - y) ** 2 * mask).sum() / mask.sum().clamp(min=1.0)
                optimizer.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
                tr += loss.item()
                with torch.no_grad():
                    trm += hu_mae(pred, y).item()
                nb += 1
            scheduler.step(); tr /= nb; trm /= nb

            model.eval(); va = vam = 0.0; vb = 0
            with torch.no_grad():
                for _ctx, y in val_loader:
                    y = y.to(device, non_blocking=True)
                    masked, mask = n2v_mask(y, mask_ratio, mask_window, gen)
                    pred = model(masked)
                    va += (((pred - y) ** 2 * mask).sum() / mask.sum().clamp(min=1.0)).item()
                    vam += hu_mae(pred, y).item(); vb += 1
            va /= vb; vam /= vb
            el = time.time() - t0; cur_lr = scheduler.get_last_lr()[0]
            row = dict(epoch=epoch, train_loss=round(tr, 6), train_mae_hu=round(trm, 3),
                       val_loss=round(va, 6), val_mae_hu=round(vam, 3), lr=round(cur_lr, 8),
                       elapsed_s=round(el, 1))
            _log(f"epoch {epoch:04d} | train {tr:.5f} ({trm:.1f} HU) | val {va:.5f} ({vam:.1f} HU) | {el:.0f}s")
            with open(out / "history.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")
            mlflow.log_metrics(dict(train_loss=tr, val_loss=va, train_mae_hu=trm, val_mae_hu=vam, lr=cur_lr), step=epoch)

            preview_png = save_before_after_grid(
                model=model, context=preview_target, target=preview_target, epoch=epoch,
                out_png=out / "previews" / f"epoch_{epoch:04d}.png",
                params=dict(lr=round(cur_lr, 8), mask_ratio=mask_ratio, val_mae_hu=round(vam, 2)),
                window=preview_window)
            mlflow.log_artifact(str(preview_png), artifact_path="previews")

            _save_ckpt(out / "last.pt", epoch, model, optimizer, va, config)
            if va < best:
                best = va; _save_ckpt(out / "best.pt", epoch, model, optimizer, va, config)
                _log(f"  → new best val {best:.6f}")
        mlflow.log_artifact(str(out / "history.jsonl")); mlflow.log_artifact(str(out / "config.json"))
        if (out / "best.pt").exists():
            mlflow.log_artifact(str(out / "best.pt"), artifact_path="checkpoints")
    _log("N2V training complete")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", required=True, dest="index_jsonl")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--npy-dir", default=None)
    p.add_argument("--patch-size", type=int, default=160)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--workers", type=int, default=4, dest="num_workers")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--samples-per-epoch", type=int, default=10_000)
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--split-seed", type=int, default=12345)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-blocks", type=int, default=8)
    p.add_argument("--no-bound-output", dest="bound_output", action="store_false")
    p.add_argument("--mask-ratio", type=float, default=0.02)
    p.add_argument("--mask-window", type=int, default=5)
    p.add_argument("--experiment-name", default="ldct-n2v")
    p.add_argument("--mlflow-uri", default=None)
    return p.parse_args()


def main() -> int:
    a = parse_args()
    run_n2v(index_jsonl=a.index_jsonl, output_dir=a.output_dir, npy_dir=a.npy_dir,
            patch_size=a.patch_size, batch_size=a.batch_size, num_workers=a.num_workers,
            epochs=a.epochs, lr=a.lr, samples_per_epoch=a.samples_per_epoch,
            val_fraction=a.val_fraction, split_seed=a.split_seed, seed=a.seed,
            num_blocks=a.num_blocks, bound_output=a.bound_output, mask_ratio=a.mask_ratio,
            mask_window=a.mask_window, experiment_name=a.experiment_name, mlflow_uri=a.mlflow_uri)
    return 0


if __name__ == "__main__":
    sys.exit(main())
