# NOTE (release): private absolute paths were replaced by placeholders in CAPITALS (KLDCT_ROOT, NIFTI_DIR, WORK_DIR, ...).
# Set them to your own directories (see README, section 'Path placeholders'). Needs image data that are NOT released unless stated.
# -*- coding: utf-8 -*-
"""Hình kiểm tra lát carina: coronal (đường ngang = lát carina), axial tại carina và lát liền dưới (3 lát) có mặt nạ khí quản."""
import warnings; warnings.filterwarnings('ignore')
import sys, json, numpy as np, nibabel as nib
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
B = 'KLDCT_ROOT/b2b_size'
IN = 'NIFTI_DIR'
out = sys.argv[1]; codes = sys.argv[2:]
fig, ax = plt.subplots(len(codes), 4, figsize=(16, 4*len(codes)))
for i, c in enumerate(codes):
    j = json.load(open(f'{B}/carina/{c}.json')); zc = j['slice_carina']
    d = np.asarray(nib.load(f'{IN}/KLDCT_{c}.nii.gz').dataobj)
    m = np.asarray(nib.load(f'{B}/masks/{c}/trachea.nii.gz').dataobj) > 0
    zz = j['zz']; xs, ys, _ = np.nonzero(m); cx, cy = int(xs.mean()), int(ys.mean())
    zlo = max(zc-60, 0); zhi = min(zc+80, d.shape[2]-1)
    cor = d[:, cy, zlo:zhi+1].T; cm = m[:, cy, zlo:zhi+1].T
    ext = [0, d.shape[0], zlo, zhi+1]
    ax[i,0].imshow(cor, cmap='gray', vmin=-1000, vmax=400, origin='lower', extent=ext, aspect=zz/0.7)
    ax[i,0].contour(np.arange(d.shape[0])+0.5, np.arange(zlo, zhi+1)+0.5, cm, [0.5], colors='r', linewidths=0.6)
    ax[i,0].axhline(zc+0.5, color='yellow', lw=0.8); ax[i,0].set_title(f'{c} coronal, carina slice {zc}/{d.shape[2]}')
    for k, (dz, lab) in enumerate([(0, 'carina slice'), (-3, 'carina -3 slices (caudal)'), (+3, 'carina +3 slices (cranial)')]):
        z = zc + dz; ax[i,1+k].imshow(np.rot90(d[cx-60:cx+60, cy-60:cy+60, z]), cmap='gray', vmin=-1000, vmax=400)
        ax[i,1+k].contour(np.rot90(m[cx-60:cx+60, cy-60:cy+60, z]), [0.5], colors='r', linewidths=0.8)
        ax[i,1+k].set_title(f'axial {lab} (z={z})')
    for a in ax[i]: a.axis('off')
plt.tight_layout(); plt.savefig(out, dpi=300)
