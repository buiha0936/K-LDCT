# NOTE (release): private absolute paths were replaced by placeholders in CAPITALS (KLDCT_ROOT, NIFTI_DIR, WORK_DIR, ...).
# Set them to your own directories (see README, section 'Path placeholders'). Needs image data that are NOT released unless stated.
from __future__ import annotations

from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

# Dihedral group D4: (rot90 count, horizontal-flip) — 8 symmetry transforms.
_D4 = [(k, flip) for k in range(4) for flip in (False, True)]


@torch.no_grad()
def tta_denoise(forward: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor) -> torch.Tensor:
    """8-fold dihedral test-time self-ensembling (free, never hurts RMSE).

    Applies each D4 symmetry to the spatial dims of the input, denoises, inverts
    the symmetry on the output, and averages. Variance-reduces the estimate at
    inference with no retraining. ``forward`` maps an input tensor (B, C, H, W) —
    z-neighbors, the noisy slice, or a z-block — to a (B, 1, H, W) denoised slice;
    the spatial transforms act identically across input channels, so the recovered
    center slice is consistent for z-N2N and 2D/3D R2R alike.
    """
    outs = []
    for k, flip in _D4:
        xt = torch.flip(x, dims=[-1]) if flip else x
        xt = torch.rot90(xt, k, dims=(-2, -1))
        yt = torch.rot90(forward(xt), -k, dims=(-2, -1))
        if flip:
            yt = torch.flip(yt, dims=[-1])
        outs.append(yt)
    return torch.stack(outs, dim=0).mean(dim=0)


class _ResBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor, film: Optional[tuple] = None) -> torch.Tensor:
        r = F.relu(self.bn1(self.conv1(x)), inplace=True)
        r = self.bn2(self.conv2(r))
        if film is not None:
            gamma, beta = film
            r = r * gamma.view(1, -1, 1, 1) + beta.view(1, -1, 1, 1)
        return F.relu(x + r, inplace=True)


class FiLMAdapter(nn.Module):
    """Per-volume test-time-adaptation adapter for ``ConvN2NBaseline``.

    One identity-initialized channel-affine (gamma, beta) pair per residual
    block, held as raw parameters with no conditioning input — there is only
    ever one test volume to adapt to, so a tiny generator network would just
    be learning a constant. A handful of gradient steps against a self-
    supervised, single-volume loss (see ``tta.py``) then corrects a domain
    shift without touching the frozen backbone weights: only these ~2*C*L
    parameters are optimized, everything else stays fixed.
    """

    def __init__(self, channels: int, num_blocks: int) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(num_blocks, channels))
        self.beta = nn.Parameter(torch.zeros(num_blocks, channels))

    def film(self, block_idx: int) -> tuple:
        return self.gamma[block_idx], self.beta[block_idx]


class ConvN2NBaseline(nn.Module):
    """
    Residual 2D CNN for z-axis Noise2Noise LDCT denoising.

    Input:  (B, 2*context_radius, H, W)  — context slices normalized to [-1, 1]
    Output: (B, 1, H, W)                  — predicted center slice in [-1, 1]

    The skip connection uses the channel-mean of the context (the naive
    z-interpolation of adjacent slices), which already suppresses some
    incoherent noise. The residual branch learns to refine that estimate.
    This is a placeholder for the BACON-based RSO-Field architecture.

    Physical-limit bounding: when ``bound_output`` is True the final output is
    passed through ``tanh``, which constrains predictions to the normalized
    ``[-1, 1]`` range. Because the dataset maps HU ``[-1024, 1200]`` onto
    ``[-1, 1]``, this guarantees no predicted voxel can fall outside the CT's
    physically representable HU window. (Network depth does not enforce this;
    the output activation does.)
    """

    def __init__(
        self,
        context_radius: int = 1,
        channels: int = 64,
        num_blocks: int = 8,
        bound_output: bool = True,
        in_channels: Optional[int] = None,
        skip_mode: str = "mean",
    ) -> None:
        super().__init__()
        # Default: 2*radius z-neighbor channels (z-axis N2N). For single-image
        # R2R pass in_channels=1 — then skip = context.mean(dim=1) == the input
        # itself, so out = tanh(input + residual) is a standard residual denoiser.
        in_ch = in_channels if in_channels is not None else 2 * context_radius
        # skip_mode selects the residual base:
        #   "mean"   — channel-mean (z-axis N2N: naive neighbor interpolation).
        #   "center" — the middle input channel (R2R: residual around the noisy
        #              slice being denoised). For a z-block input the center is the
        #              slice whose recorrupted copy is the target; for 1 channel it
        #              equals "mean" (mean of one channel), so 2D R2R is unaffected.
        if skip_mode not in ("mean", "center"):
            raise ValueError(f"skip_mode must be 'mean' or 'center'; got {skip_mode!r}")
        self.skip_mode = skip_mode
        self.bound_output = bound_output

        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        # ModuleList (not Sequential) so a per-block FiLM adapter can be threaded
        # through the loop in forward(); state_dict keys ("body.0.conv1.weight", …)
        # are identical to nn.Sequential's, so existing checkpoints load unchanged.
        self.body = nn.ModuleList([_ResBlock(channels) for _ in range(num_blocks)])
        self.head = nn.Conv2d(channels, 1, 3, padding=1)

    def forward(self, context: torch.Tensor, adapter: Optional["FiLMAdapter"] = None) -> torch.Tensor:
        # context: (B, C, H, W)
        if self.skip_mode == "center":
            c = context.shape[1] // 2
            skip = context[:, c:c + 1]                  # (B, 1, H, W) — the denoised slice's base
        else:
            skip = context.mean(dim=1, keepdim=True)    # (B, 1, H, W) — naive interpolation
        feat = self.stem(context)
        for i, block in enumerate(self.body):
            feat = block(feat, film=adapter.film(i) if adapter is not None else None)
        residual = self.head(feat)
        out = skip + residual                           # residual learning around the mean
        if self.bound_output:
            # Clamp to the physical HU limits of the CT by construction.
            out = torch.tanh(out)
        return out
