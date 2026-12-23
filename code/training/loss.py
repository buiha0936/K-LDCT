# NOTE (release): private absolute paths were replaced by placeholders in CAPITALS (KLDCT_ROOT, NIFTI_DIR, WORK_DIR, ...).
# Set them to your own directories (see README, section 'Path placeholders'). Needs image data that are NOT released unless stated.
from __future__ import annotations

import torch
import torch.nn.functional as F


def n2n_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Z-axis Noise2Noise MSE loss.

    Both pred and target are in normalized [-1, 1] space.
    Minimizing E[MSE(f(context), noisy_target)] converges to
    f* = E[target | anatomy] = clean anatomy when per-slice noise is
    z-incoherent (independent FBP noise realizations per slice).
    """
    return F.mse_loss(pred, target)


def hu_mae(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Mean absolute error in HU units (diagnostic metric, not training loss).

    Converts from normalized [-1, 1] space back to HU before computing MAE.
    Use this for monitoring — not for backprop.
    """
    HU_SPAN = 2224.0  # 1200 - (-1024)
    pred_hu = (pred + 1.0) / 2.0 * HU_SPAN - 1024.0
    target_hu = (target + 1.0) / 2.0 * HU_SPAN - 1024.0
    return (pred_hu - target_hu).abs().mean()
