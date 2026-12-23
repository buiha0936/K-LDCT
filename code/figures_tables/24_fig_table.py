# NOTE (release): private absolute paths were replaced by placeholders in CAPITALS (KLDCT_ROOT, NIFTI_DIR, WORK_DIR, ...).
# Set them to your own directories (see README, section 'Path placeholders'). Needs image data that are NOT released unless stated.
# -*- coding: utf-8 -*-
"""Hình kiểm tra: mặt nạ cơ thể trước/sau loại bàn trên các ca chỉ định (lát giữa + lát ở 25%)."""
import sys, importlib.util, numpy as np, nibabel as nib
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
spec = importlib.util.spec_from_file_location('dw', 'KLDCT_ROOT/b2b_size/scripts/21_dw_tg220.py')
dw = importlib.util.module_from_spec(spec); spec.loader.exec_module(dw)
codes = sys.argv[2:]; out = sys.argv[1]
fig, ax = plt.subplots(len(codes), 3, figsize=(12, 4*len(codes)))
ax = np.atleast_2d(ax)
for i, c in enumerate(codes):
    code, frac = c.split(':'); frac = float(frac)
    im = nib.load(f'{dw.IN}/KLDCT_{code}.nii.gz'); d = np.asarray(im.dataobj)
    zx = float(im.header.get_zooms()[0]); k = int(d.shape[2]*frac)
    s = d[:, :, k].astype(np.float32)
    st = dw.disk(dw.OPEN_R_MM/zx); sr = dw.disk(dw.REST_R_MM/zx)
    b0 = dw.body_mask(s, st, sr, False); b1 = dw.body_mask(s, st, sr, True)
    disp = lambda a: np.rot90(a)
    ax[i,0].imshow(disp(s), cmap='gray', vmin=-1000, vmax=500); ax[i,0].set_title(f'{code} slice {k}/{d.shape[2]}: CT')
    ax[i,1].imshow(disp(s), cmap='gray', vmin=-1000, vmax=500); ax[i,1].contour(disp(b0), [0.5], colors='r', linewidths=0.8)
    ax[i,1].set_title(f'Before table removal (A={b0.sum()*zx*zx/100:.0f} cm2)')
    ax[i,2].imshow(disp(s), cmap='gray', vmin=-1000, vmax=500); ax[i,2].contour(disp(b1), [0.5], colors='yellow', linewidths=0.8)
    ax[i,2].set_title(f'After table removal (A={b1.sum()*zx*zx/100:.0f} cm2)')
    for a in ax[i]: a.axis('off')
plt.tight_layout(); plt.savefig(out, dpi=300)
