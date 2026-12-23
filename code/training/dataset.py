# NOTE (release): private absolute paths were replaced by placeholders in CAPITALS (KLDCT_ROOT, NIFTI_DIR, WORK_DIR, ...).
# Set them to your own directories (see README, section 'Path placeholders'). Needs image data that are NOT released unless stated.
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from ldct_preprocessing.io_nifti import load_volume, parse_header

HU_CLIP_LOW = -1024.0
HU_CLIP_HIGH = 1200.0


def hu_to_norm(x: np.ndarray) -> np.ndarray:
    """Clip HU and scale to [-1, 1]."""
    return (np.clip(x, HU_CLIP_LOW, HU_CLIP_HIGH) - HU_CLIP_LOW) / (HU_CLIP_HIGH - HU_CLIP_LOW) * 2.0 - 1.0


def norm_to_hu(x: np.ndarray) -> np.ndarray:
    """Inverse of hu_to_norm."""
    return (x + 1.0) / 2.0 * (HU_CLIP_HIGH - HU_CLIP_LOW) + HU_CLIP_LOW


class _VolumeCache:
    """Bounded LRU cache for loaded NIfTI volumes."""

    def __init__(self, max_size: int) -> None:
        self.max_size = max_size
        self._data: Dict[str, np.ndarray] = {}
        self._order: List[str] = []

    def get(self, key: str) -> Optional[np.ndarray]:
        return self._data.get(key)

    def put(self, key: str, vol: np.ndarray) -> None:
        if key in self._data:
            self._order.remove(key)
        elif len(self._data) >= self.max_size:
            evict = self._order.pop(0)
            del self._data[evict]
        self._data[key] = vol
        self._order.append(key)


def npy_name(src_path: str) -> str:
    """Map a source ``.nii.gz`` crop/mask path to its ``.npy`` filename."""
    return Path(src_path).name.replace(".nii.gz", ".npy")


def load_nifti_zxy_native(path: str, shape: Tuple[int, int, int]) -> np.ndarray:
    """
    Load a NIfTI crop and return it in its **native dtype**, shaped (sz, sx, sy).

    Crops are int16 and masks are uint8; keeping the native dtype (instead of
    upcasting to float32) halves/quarters the cache footprint. Normalization to
    float happens per-patch in ``hu_to_norm``, so nothing downstream needs the
    volume itself to be float.

    The preprocessing pipeline stores the flat buffer with indexing
    flat[z * sx * sy + x * sy + y], so C-order reshape to (sz, sx, sy)
    gives arr[z, x, y] = voxel at (x, y, z).
    """
    p = Path(path)
    header = parse_header(p)
    raw = load_volume(p, header)
    sx, sy, sz = shape
    # Use buffer protocol (frombuffer) rather than np.array() element iteration —
    # the latter copies via Python scalars and is 50–100x slower.
    # Infer dtype from the array.array typecode (e.g. "h"=int16, "B"=uint8)
    # so this works for both crop volumes (int16) and mask volumes (uint8).
    arr = np.frombuffer(raw, dtype=np.dtype(raw.typecode))
    return arr.reshape(sz, sx, sy)


class ZAxisN2NDataset(Dataset):
    """
    Z-axis Noise2Noise dataset for amortized LDCT denoising.

    Each sample provides:
      context : FloatTensor (2*radius, patch_size, patch_size)
                noisy slices surrounding the target z, in order
                [z-radius, ..., z-1, z+1, ..., z+radius]
      target  : FloatTensor (1, patch_size, patch_size)
                noisy center slice z (the training label)

    All values are normalized to [-1, 1] via hu_to_norm.

    The N2N guarantee: E[MSE(f(context), target)] is minimised by
    f* = E[target | anatomy], which equals the clean anatomy when the
    per-slice FBP noise is z-incoherent (independent across slices).
    """

    def __init__(
        self,
        index_jsonl: str,
        patch_size: int = 160,
        context_radius: int = 1,
        samples_per_epoch: int = 10_000,
        min_body_fraction: float = 0.1,
        cache_size: int = 16,
        seed: Optional[int] = None,
        npy_dir: Optional[str] = None,
        val_fraction: float = 0.0,
        split: str = "all",
        split_seed: int = 12345,
        r2r: bool = False,
        color_kernel: Optional[np.ndarray] = None,
        r2r_alpha: float = 1.0,
        r2r_sigma: Optional[float] = None,
        r2r_block_z: int = 1,
        z_chol: Optional[np.ndarray] = None,
        r2r_noise_mode: str = "matched",
        color_kernel_3d: Optional[np.ndarray] = None,
    ) -> None:
        self.patch_size = patch_size
        self.context_radius = context_radius
        self.samples_per_epoch = samples_per_epoch
        self.min_body_fraction = min_body_fraction
        # --- Recorrupted-to-Recorrupted (R2R) mode ---------------------------
        # When r2r is on the dataset abandons the z-neighbor N2N supervision and
        # instead SELF-recorrupts a single noisy slice y:
        #     input  = y + alpha * eps      target = y - eps / alpha
        # with eps ~ N(0, Sigma_eps) drawn independently of the real noise via the
        # measured coloring kernel. Cov(input_noise, target_noise) = Sigma_n -
        # Sigma_eps, which is ZERO (⇒ noises independent, E[target|x]=x) when the
        # injected covariance matches the measured noise covariance. This sidesteps
        # the empirically-false z-incoherence premise (z lag-1 corr ≈ +0.60): the
        # supervision uses no z-neighbors at all.
        self.r2r = r2r
        self.r2r_alpha = float(r2r_alpha)
        self.r2r_sigma = r2r_sigma
        self.r2r_block_z = int(r2r_block_z)
        self._color_kernel = None
        self._z_chol = None
        self._color_kernel_3d = None
        if r2r:
            if color_kernel is None:
                raise ValueError("r2r=True requires color_kernel (see build_color_kernel)")
            ck = np.asarray(color_kernel, dtype=np.float64)
            if ck.shape != (patch_size, patch_size):
                raise ValueError(
                    f"color_kernel shape {ck.shape} must match patch_size "
                    f"({patch_size}, {patch_size}); rebuild it for this patch"
                )
            self._color_kernel = ck
            # r2r_noise_mode selects the injected-noise covariance Σ_ε — the ONLY
            # thing varied in the mechanism ablation (architecture/block stay fixed):
            #   "matched" — measured in-plane NPS color + z-correlation (the method).
            #   "zindep"  — SAME in-plane color, but z-INDEPENDENT (no z_chol mixing):
            #               the surgical control that removes only the z-matching.
            #   "white"   — white noise per slice (no in-plane color, no z-corr).
            if r2r_noise_mode not in ("matched", "zindep", "white"):
                raise ValueError(f"r2r_noise_mode must be matched|zindep|white; got {r2r_noise_mode!r}")
            self.r2r_noise_mode = r2r_noise_mode
            # 3D NPS-matched R2R: recorrupt a z-block with a single 3D colored
            # noise field whose z-correlation matches the measured z-autocorrelation
            # (z_chol = Cholesky of the block z-covariance). block_z=1 ⇒ plain 2D R2R.
            if self.r2r_block_z > 1:
                if self.r2r_block_z % 2 == 0:
                    raise ValueError(f"r2r_block_z must be odd; got {self.r2r_block_z}")
                if r2r_noise_mode == "matched":
                    # Two matched constructions for the injected z-block covariance:
                    #   full 3D  (color_kernel_3d given) — non-separable Σ_ε straight
                    #     from the measured 3D NPS (Step1); supersedes z_chol.
                    #   separable (z_chol given) — Σ_inplane ⊗ R_z, the run_004 method.
                    if color_kernel_3d is not None:
                        ck3 = np.asarray(color_kernel_3d, dtype=np.float64)
                        if ck3.shape != (self.r2r_block_z, patch_size, patch_size):
                            raise ValueError(
                                f"color_kernel_3d shape {ck3.shape} must be "
                                f"(block_z, patch, patch) = "
                                f"({self.r2r_block_z}, {patch_size}, {patch_size})"
                            )
                        self._color_kernel_3d = ck3
                    else:
                        if z_chol is None:
                            raise ValueError(
                                "r2r_block_z>1 matched needs color_kernel_3d OR z_chol")
                        zc = np.asarray(z_chol, dtype=np.float64)
                        if zc.shape != (self.r2r_block_z, self.r2r_block_z):
                            raise ValueError(
                                f"z_chol shape {zc.shape} must be (block_z, block_z) = "
                                f"({self.r2r_block_z}, {self.r2r_block_z})"
                            )
                        self._z_chol = zc
        self._seed = seed
        self._np_rng: Optional[np.random.Generator] = None
        self._worker_inited = False
        # When npy_dir holds pre-converted .npy volumes we memory-map them:
        # decompression is gone and the OS page cache is shared across all
        # DataLoader workers (one physical copy, not one per worker). The LRU
        # then only holds cheap mmap handles, so cache_size can be large.
        self.npy_dir = Path(npy_dir) if npy_dir else None
        self._crop_cache = _VolumeCache(cache_size)
        self._mask_cache = _VolumeCache(cache_size)
        self._rng = random.Random(seed)

        self.cases = self._load_index(index_jsonl)
        if not self.cases:
            raise ValueError(f"no usable cases found in {index_jsonl}")

        # Case-level (patient-level) train/val split. This must happen on the
        # POOL OF CASES, not on the virtual sample indices: __getitem__ ignores
        # its index and redraws a random case every call, so splitting the
        # 10k virtual samples (e.g. via torch random_split) leaves train and
        # val drawing from the *same* patients — the resulting val loss then
        # measures in-distribution reconstruction, not generalization to unseen
        # patients. Partitioning the case list here makes the pools disjoint.
        self.split = split
        self.cases = self._apply_case_split(self.cases, split, val_fraction, split_seed)
        if not self.cases:
            raise ValueError(
                f"no cases left after split={split!r} (val_fraction={val_fraction}) "
                f"in {index_jsonl}"
            )

    @staticmethod
    def _apply_case_split(
        cases: List[Dict],
        split: str,
        val_fraction: float,
        split_seed: int,
    ) -> List[Dict]:
        """
        Deterministically partition the case list into disjoint train/val pools.

        Both a ``split="train"`` and a ``split="val"`` instance built from the
        same index, ``val_fraction`` and ``split_seed`` see the same case order
        and the same permutation, so their pools are complementary and never
        overlap — a real held-out-patient split. ``split="all"`` (or
        ``val_fraction<=0``) keeps every case, preserving the old behavior.
        """
        if split == "all" or val_fraction <= 0.0:
            return cases
        if split not in ("train", "val"):
            raise ValueError(f"split must be 'train', 'val', or 'all'; got {split!r}")
        order = list(range(len(cases)))
        random.Random(split_seed).shuffle(order)
        n_val = max(1, int(len(cases) * val_fraction))
        val_positions = set(order[:n_val])
        if split == "val":
            keep = [i for i in range(len(cases)) if i in val_positions]
        else:
            keep = [i for i in range(len(cases)) if i not in val_positions]
        return [cases[i] for i in keep]

    def _resolve_npy(self, src_path: str) -> Optional[Path]:
        """Return the pre-converted .npy path for a source volume, if present."""
        if self.npy_dir is None:
            return None
        cand = self.npy_dir / npy_name(src_path)
        return cand if cand.exists() else None

    def _load_index(self, path: str) -> List[Dict]:
        cases = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if rec.get("status") != "completed":
                    continue
                if not rec.get("materialized_crop_path") or not rec.get("threshold_mask_path"):
                    continue
                sx, sy, sz = rec["cropped_shape"]
                if sz < 2 * self.context_radius + 1:
                    continue
                if min(sx, sy) < self.patch_size:
                    continue
                cases.append(rec)
        return cases

    def __len__(self) -> int:
        return self.samples_per_epoch

    def _load_volume(self, src_path: str, shape: Tuple[int, int, int]) -> np.ndarray:
        npy = self._resolve_npy(src_path)
        if npy is not None:
            # Memory-mapped: no decompression, shared page cache across workers.
            return np.load(npy, mmap_mode="r")
        return load_nifti_zxy_native(src_path, shape)

    def _get_crop(self, rec: Dict) -> np.ndarray:
        key = rec["materialized_crop_path"]
        vol = self._crop_cache.get(key)
        if vol is None:
            vol = self._load_volume(key, tuple(rec["cropped_shape"]))
            self._crop_cache.put(key, vol)
        return vol

    def _get_mask(self, rec: Dict) -> np.ndarray:
        key = rec["threshold_mask_path"]
        vol = self._mask_cache.get(key)
        if vol is None:
            vol = self._load_volume(key, tuple(rec["cropped_shape"]))
            self._mask_cache.put(key, vol)
        return vol

    def _sample_patch_center(
        self,
        mask: np.ndarray,
        z: int,
        max_tries: int = 64,
    ) -> Tuple[int, int]:
        _, sx, sy = mask.shape
        ph = pw = self.patch_size
        x_lo = ph // 2
        x_hi = sx - (ph - ph // 2)
        y_lo = pw // 2
        y_hi = sy - (pw - pw // 2)

        for _ in range(max_tries):
            cx = self._rng.randint(x_lo, x_hi - 1)
            cy = self._rng.randint(y_lo, y_hi - 1)
            if mask[z, cx, cy] > 0:
                return cx, cy

        # Fallback: return any valid position (may be outside body for thin slices)
        return self._rng.randint(x_lo, x_hi - 1), self._rng.randint(y_lo, y_hi - 1)

    def _extract_patch(self, vol: np.ndarray, z: int, cx: int, cy: int) -> np.ndarray:
        ph = pw = self.patch_size
        x0 = cx - ph // 2
        x1 = x0 + ph
        y0 = cy - pw // 2
        y1 = y0 + pw
        return vol[z, x0:x1, y0:y1].copy()

    def _lazy_worker_init(self) -> None:
        """Give each DataLoader worker a distinct case + noise stream (R2R only).

        The dataset holds its OWN ``random.Random``/``Generator`` instances, which
        torch's per-worker reseeding of the *global* RNGs does not touch — so
        without this every worker would draw identical cases and identical noise
        fields. Called lazily on first sample because worker fork happens after
        ``__init__``.
        """
        if self._worker_inited:
            return
        info = torch.utils.data.get_worker_info()
        wid = info.id if info is not None else 0
        base = self._seed if self._seed is not None else 0
        self._np_rng = np.random.default_rng([base, wid, 0x5232522])  # "R2R" salt
        if info is not None:
            self._rng = random.Random((base + 1) * 100003 + wid)
        self._worker_inited = True

    def _estimate_sigma_norm(self, y: np.ndarray, block: int = 8) -> float:
        """Per-slice noise σ (in normalized units) from flat local blocks.

        Splits the patch into ``block×block`` tiles, takes each tile's std, and
        returns the 10th percentile — the flattest tiles are ~pure noise, so a low
        percentile rejects anatomy edges that would inflate the estimate. This is
        the amplitude that scales the unit-variance colored noise so that Σ_eps
        matches the measured noise covariance for THIS slice.
        """
        h_b = y.shape[0] // block
        w_b = y.shape[1] // block
        if h_b == 0 or w_b == 0:
            return float(y.std())
        yc = y[: h_b * block, : w_b * block]
        tiles = yc.reshape(h_b, block, w_b, block).transpose(0, 2, 1, 3).reshape(-1, block * block)
        return float(np.percentile(tiles.std(axis=1), 10))

    def _color_slice(self, shape: Tuple[int, int]) -> np.ndarray:
        """One unit-variance in-plane-colored noise slice: ifft2(C ⊙ fft2(white))."""
        white = self._np_rng.standard_normal(shape)
        return np.fft.ifft2(self._color_kernel * np.fft.fft2(white)).real

    def _sample_colored_noise(self, sigma: float, shape: Tuple[int, int]) -> np.ndarray:
        """2D: eps ~ N(0, Sigma_eps) — unit-variance colored field scaled by sigma."""
        return (sigma * self._color_slice(shape)).astype(np.float32)

    def _sample_colored_noise_3d(self, sigma: float, shape: Tuple[int, int]) -> np.ndarray:
        """3D injected eps for the z-block, per r2r_noise_mode (ablation switch).

        matched: FULL 3D — if color_kernel_3d is set, one 3D colored field
                 E=ifftn(C_3D·fftn(white)) whose 3D NPS matches the measured
                 non-separable Σ_n (Step1). Otherwise SEPARABLE — block_z
                 in-plane-colored slices mixed along z by L_z so
                 Cov(eps[i],eps[j])=ρ_{|i-j|} (Σ_inplane ⊗ R_z), the run_004 method.
        zindep:  same in-plane color, but NO z-mixing (independent field per slice).
        white:   white noise per slice (no in-plane color, no z-correlation).
        All keep unit per-slice variance; scaled by sigma.
        """
        bz = self.r2r_block_z
        mode = self.r2r_noise_mode
        if mode == "white":
            e = self._np_rng.standard_normal((bz,) + tuple(shape))
        elif mode == "matched" and self._color_kernel_3d is not None:
            white = self._np_rng.standard_normal((bz,) + tuple(shape))
            e = np.fft.ifftn(self._color_kernel_3d * np.fft.fftn(white)).real
        else:
            w2d = np.stack([self._color_slice(shape) for _ in range(bz)], axis=0)  # (bz,H,W) unit-var
            e = np.einsum("ij,jhw->ihw", self._z_chol, w2d) if mode == "matched" else w2d
        return (sigma * e).astype(np.float32)

    def _r2r_sample(self, crop: np.ndarray, z: int, cx: int, cy: int):
        """Build one (input, target) R2R pair.

        2D (block_z=1): input = y+αε, target = y-ε/α on a single slice.
        3D (block_z>1): recorrupt the whole z-block with ONE 3D colored field E,
        input = block+αE (block_z channels), target = center_slice - E_center/α.
        Because E carries the measured z-correlation, every cross-covariance
        (including neighbor→center) cancels, so the model gets z-context to denoise
        but cannot exploit z-correlated noise.
        """
        bz = self.r2r_block_z
        a = self.r2r_alpha
        if bz == 1:
            y = hu_to_norm(self._extract_patch(crop, z, cx, cy)).astype(np.float32)
            sigma = self.r2r_sigma if self.r2r_sigma is not None else self._estimate_sigma_norm(y)
            eps = self._sample_colored_noise(sigma, y.shape)
            inp = (y + a * eps)[np.newaxis].astype(np.float32)    # (1, H, W)
            tgt = (y - eps / a)[np.newaxis].astype(np.float32)    # (1, H, W)
            return torch.from_numpy(inp), torch.from_numpy(tgt)

        r = bz // 2
        block = np.stack(
            [hu_to_norm(self._extract_patch(crop, z + off, cx, cy)) for off in range(-r, r + 1)],
            axis=0,
        ).astype(np.float32)                                       # (bz, H, W)
        sigma = self.r2r_sigma if self.r2r_sigma is not None else self._estimate_sigma_norm(block[r])
        E = self._sample_colored_noise_3d(sigma, block.shape[1:])  # (bz, H, W)
        inp = (block + a * E).astype(np.float32)                   # (bz, H, W)
        tgt = (block[r] - E[r] / a)[np.newaxis].astype(np.float32)  # (1, H, W)
        return torch.from_numpy(inp), torch.from_numpy(tgt)

    def __getitem__(self, _idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.r2r and not self._worker_inited:
            self._lazy_worker_init()
        for _ in range(16):
            rec = self._rng.choice(self.cases)
            sx, sy, sz = rec["cropped_shape"]
            r = self.context_radius
            z = self._rng.randint(r, sz - r - 1)

            mask = self._get_mask(rec)
            mask_slice = mask[z]
            body_frac = float(mask_slice.mean())
            if body_frac < self.min_body_fraction:
                continue

            cx, cy = self._sample_patch_center(mask, z, max_tries=64)
            crop = self._get_crop(rec)

            if self.r2r:
                # Single-image recorruption — no z-neighbors used.
                return self._r2r_sample(crop, z, cx, cy)

            context_slices = [
                hu_to_norm(self._extract_patch(crop, z + offset, cx, cy))
                for offset in range(-r, r + 1)
                if offset != 0
            ]
            target_patch = hu_to_norm(self._extract_patch(crop, z, cx, cy))

            context = np.stack(context_slices, axis=0).astype(np.float32)
            target = target_patch[np.newaxis].astype(np.float32)

            return torch.from_numpy(context), torch.from_numpy(target)

        # Should not reach here; defensive fallback uses first case
        rec = self.cases[0]
        sx, sy, sz = rec["cropped_shape"]
        r = self.context_radius
        z = sz // 2
        cx, cy = sx // 2, sy // 2
        crop = self._get_crop(rec)
        if self.r2r:
            return self._r2r_sample(crop, z, cx, cy)
        context_slices = [
            hu_to_norm(self._extract_patch(crop, z + offset, cx, cy))
            for offset in range(-r, r + 1)
            if offset != 0
        ]
        target_patch = hu_to_norm(self._extract_patch(crop, z, cx, cy))
        return (
            torch.from_numpy(np.stack(context_slices, axis=0).astype(np.float32)),
            torch.from_numpy(target_patch[np.newaxis].astype(np.float32)),
        )
