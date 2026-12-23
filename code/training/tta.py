# NOTE (release): private absolute paths were replaced by placeholders in CAPITALS (KLDCT_ROOT, NIFTI_DIR, WORK_DIR, ...).
# Set them to your own directories (see README, section 'Path placeholders'). Needs image data that are NOT released unless stated.
from __future__ import annotations

from typing import List, Sequence

import numpy as np
import torch

from .loss import n2n_loss
from .model import ConvN2NBaseline, FiLMAdapter


def _estimate_sigma_norm(y: np.ndarray, block: int = 8) -> float:
    """Per-slice noise sigma (normalized units) from flat local blocks.

    Identical construction to ``ZAxisN2NDataset._estimate_sigma_norm`` (10th
    percentile of block stds — the flattest tiles are ~pure noise) so a TTA
    volume is scaled by the same convention the R2R mechanism ablation used.
    """
    h_b, w_b = y.shape[0] // block, y.shape[1] // block
    if h_b == 0 or w_b == 0:
        return float(y.std())
    yc = y[: h_b * block, : w_b * block]
    tiles = yc.reshape(h_b, block, w_b, block).transpose(0, 2, 1, 3).reshape(-1, block * block)
    return float(np.percentile(tiles.std(axis=1), 10))


def _color_slice(color_kernel: np.ndarray, shape: Sequence[int], rng: np.random.Generator) -> np.ndarray:
    """One unit-variance in-plane-colored noise slice: ifft2(C * fft2(white))."""
    white = rng.standard_normal(shape)
    return np.fft.ifft2(color_kernel * np.fft.fft2(white)).real


def film_tta_adapt(
    model: ConvN2NBaseline,
    volume_norm: np.ndarray,
    zs: List[int],
    color_kernel: np.ndarray,
    device: torch.device,
    patch_size: int = 160,
    steps: int = 30,
    lr: float = 1e-3,
    alpha: float = 1.0,
    batch_size: int = 4,
    seed: int = 0,
) -> FiLMAdapter:
    """Per-volume test-time adaptation: fit a small FiLM adapter with the SAME
    covariance-matched R2R self-supervised loss the mechanism ablation proved
    causally correlated with clean-image quality on this noise structure
    (A0 matched > A2 zindep > A1 white), using ONLY this single test volume —
    no ground truth, no other patients. The frozen backbone (weights + BN
    running stats, via ``model.eval()``) is never touched; only the adapter's
    (gamma, beta) are optimized.

    ``color_kernel`` is a (patch_size, patch_size) in-plane coloring kernel
    (DC at [0,0], see ``measure_noise_structure.build_color_kernel`` or a
    deliberately mismatched variant — the adapter has no oracle access to the
    true test-time noise structure, it only ever sees whatever kernel the
    caller supplies, exactly as at real deployment time).
    """
    rng = np.random.default_rng(seed)
    channels = model.stem[0].out_channels
    num_blocks = len(model.body)
    adapter = FiLMAdapter(channels, num_blocks).to(device)
    opt = torch.optim.Adam(adapter.parameters(), lr=lr)

    _, H, W = volume_norm.shape
    if H < patch_size or W < patch_size or not zs:
        return adapter  # volume too small / no usable slices — identity adapter

    model.eval()  # backbone frozen: BN stays in eval mode, only FiLM trains
    # Backbone weights are excluded from the optimizer already, but disabling
    # their grad tracking too avoids wasted backward-pass compute on every
    # per-volume adaptation call — only the adapter's ~2*C*L params need it.
    for p in model.parameters():
        p.requires_grad_(False)
    for _ in range(steps):
        inps, tgts = [], []
        for _ in range(batch_size):
            z = int(rng.choice(zs))
            x0 = int(rng.integers(0, H - patch_size + 1))
            y0 = int(rng.integers(0, W - patch_size + 1))
            y = volume_norm[z, x0:x0 + patch_size, y0:y0 + patch_size].astype(np.float32)
            sigma = _estimate_sigma_norm(y)
            eps = (sigma * _color_slice(color_kernel, y.shape, rng)).astype(np.float32)
            inps.append(y + alpha * eps)
            tgts.append(y - eps / alpha)
        inp = torch.from_numpy(np.stack(inps)[:, None]).to(device)
        tgt = torch.from_numpy(np.stack(tgts)[:, None]).to(device)
        pred = model(inp, adapter=adapter)
        loss = n2n_loss(pred, tgt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return adapter
