# NOTE (release): private absolute paths were replaced by placeholders in CAPITALS (KLDCT_ROOT, NIFTI_DIR, WORK_DIR, ...).
# Set them to your own directories (see README, section 'Path placeholders'). Needs image data that are NOT released unless stated.
"""N2V variants with REAL spatial decorrelation, for the stride-2 ablation (K-LDCT).

Measured in-plane noise autocorrelation of K-LDCT: lag-1 ~0.2 (x), lag>=2 ~0.
Standard N2V (run_012) replaces a masked pixel by a random neighbour in a 5x5 window,
which includes the correlated lag-1 neighbours, and leaves the masked pixel's lag-1
neighbours visible to the network. Two fixes tested here (same backbone, data, split, schedule):

  struct3 : footprint (StructN2V-style) mask. Each selected centre pixel AND its 8 neighbours
            (the lag-1 correlation support) are replaced by values taken from pixels at
            Chebyshev distance 2-3 from the centre (decorrelated, lag>=2). Loss at centre only.
  pd2     : stride-2 pixel-shuffle downsampling (AP-BSN style). The patch is split into the four
            stride-2 sub-lattices (adjacent samples are 2 px apart => decorrelated); a standard
            N2V mask (5x5 window, in sub-lattice coordinates) is applied on each sub-image.
            Inference: unshuffle -> denoise 4 sub-images -> pixel-shuffle back.

Baseline for comparison: standard N2V = TRAIN_ROOT/run_012_n2v (unchanged).
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader
sys.path.insert(0, 'WORK_DIR/kiennguyen/LDCT-Research/src')
from ldct_training.dataset import ZAxisN2NDataset
from ldct_training.loss import hu_mae
from ldct_training.model import ConvN2NBaseline
from ldct_training.train_n2v import n2v_mask

def log(m): print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {m}", flush=True)

_RING = [(dy, dx) for dy in range(-3, 4) for dx in range(-3, 4) if max(abs(dy), abs(dx)) in (2, 3)]

def struct_mask(y, ratio, gen):
    """footprint 3x3 mask; returns (masked_input, centre_mask)."""
    B, _, H, W = y.shape; dev = y.device
    centre = (torch.rand(B, 1, H, W, generator=gen, device=dev) < ratio)
    ring = torch.tensor(_RING, device=dev)
    k = torch.randint(0, len(_RING), (B, 1, H, W), generator=gen, device=dev)
    dy = ring[k, 0]; dx = ring[k, 1]
    yy, xx = torch.meshgrid(torch.arange(H, device=dev), torch.arange(W, device=dev), indexing='ij')
    sy = (yy[None, None] + dy).clamp(0, H - 1); sx = (xx[None, None] + dx).clamp(0, W - 1)
    repl = torch.gather(y.reshape(B, 1, -1), 2, (sy * W + sx).reshape(B, 1, -1)).reshape(B, 1, H, W)
    masked = y.clone()
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            m = torch.roll(centre, shifts=(a, b), dims=(2, 3)); r = torch.roll(repl, shifts=(a, b), dims=(2, 3))
            masked = torch.where(m, r, masked)
    return masked, centre.float()

def pd_split(y):   # (B,1,H,W) -> (B*4,1,H/2,W/2)
    B, _, H, W = y.shape
    return F.pixel_unshuffle(y, 2).reshape(B * 4, 1, H // 2, W // 2)

def pd_merge(z, B):  # (B*4,1,h,w) -> (B,1,2h,2w)
    return F.pixel_shuffle(z.reshape(B, 4, z.shape[-2], z.shape[-1]), 2)

def step_batch(model, y, variant, ratio, gen):
    if variant == 'struct3':
        masked, mask = struct_mask(y, ratio, gen); pred = model(masked); tgt = y
    else:  # pd2
        ys = pd_split(y); masked, mask = n2v_mask(ys, ratio, 5, gen); pred = model(masked); tgt = ys
    loss = ((pred - tgt) ** 2 * mask).sum() / mask.sum().clamp(min=1.0)
    return loss, pred, tgt

def run(a):
    out = Path(a.output_dir); out.mkdir(parents=True, exist_ok=True); dev = torch.device('cuda')
    cfg = dict(vars(a)); cfg.update(context_radius=1, r2r_block_z=1, objective='supervised', method=f'noise2void_{a.variant}', bound_output=True)
    (out / 'config.json').write_text(json.dumps(cfg, indent=2))
    mk = lambda split, spe, sd: ZAxisN2NDataset(index_jsonl=a.index, patch_size=a.patch_size, context_radius=1, samples_per_epoch=spe, cache_size=16, seed=sd, npy_dir=a.npy_dir, val_fraction=0.1, split=split, split_seed=12345)
    tr_ds, va_ds = mk('train', a.samples_per_epoch, 42), mk('val', a.samples_per_epoch // 10, 43)
    log(f"variant {a.variant} | split {len(tr_ds.cases)} train / {len(va_ds.cases)} val")
    tl = DataLoader(tr_ds, batch_size=a.batch_size, shuffle=True, num_workers=a.workers, pin_memory=True, persistent_workers=True)
    vl = DataLoader(va_ds, batch_size=a.batch_size, shuffle=False, num_workers=a.workers, pin_memory=True, persistent_workers=True)
    model = ConvN2NBaseline(context_radius=1, num_blocks=8, bound_output=True, in_channels=1, skip_mode='center').to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs, eta_min=1e-6)
    gen = torch.Generator(device=dev).manual_seed(42); best = 1e9
    for ep in range(a.epochs):
        t0 = time.time(); model.train(); tr = 0; nb = 0
        for _c, y in tl:
            y = y.to(dev, non_blocking=True); loss, _, _ = step_batch(model, y, a.variant, a.mask_ratio, gen)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); tr += loss.item(); nb += 1
        sch.step(); tr /= nb; model.eval(); va = 0; vb = 0
        with torch.no_grad():
            for _c, y in vl:
                y = y.to(dev); loss, _, _ = step_batch(model, y, a.variant, a.mask_ratio, gen); va += loss.item(); vb += 1
        va /= vb; log(f"epoch {ep:04d} | train {tr:.5f} | val {va:.5f} | {time.time()-t0:.0f}s")
        torch.save(dict(epoch=ep, model_state=model.state_dict(), val_loss=va, config=cfg), out / 'last.pt')
        with open(out / 'history.jsonl', 'a') as f: f.write(json.dumps(dict(epoch=ep, train=tr, val=va)) + '\n')
        if va < best: best = va; torch.save(dict(epoch=ep, model_state=model.state_dict(), val_loss=va, config=cfg), out / 'best.pt'); log('  -> new best')
    log('training complete')

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--variant', choices=['struct3', 'pd2'], required=True); p.add_argument('--output-dir', required=True)
    p.add_argument('--index', default='PREPROC_DIR/materialized_run_001_full_v1/dataset_index.jsonl')
    p.add_argument('--npy-dir', default='PREPROC_DIR/npy_cache_run_001_full_v1')
    p.add_argument('--patch-size', type=int, default=160); p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--workers', type=int, default=4); p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--samples-per-epoch', type=int, default=10000); p.add_argument('--mask-ratio', type=float, default=0.02)
    run(p.parse_args())
