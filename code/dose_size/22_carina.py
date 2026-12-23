# NOTE (release): private absolute paths were replaced by placeholders in CAPITALS (KLDCT_ROOT, NIFTI_DIR, WORK_DIR, ...).
# Set them to your own directories (see README, section 'Path placeholders'). Needs image data that are NOT released unless stated.
# -*- coding: utf-8 -*-
"""B2b: dò lát carina từ mặt nạ khí quản TotalSegmentator. Ghi JSON theo ca (checkpoint).
Quy tắc: giữ thành phần liên thông 3D lớn nhất của mặt nạ trachea; đi từ đầu về chân (z giảm, trục RAS),
tìm lát đầu tiên có >= 2 thành phần 2D (mỗi thành phần >= MIN_COMP_PX điểm ảnh) kéo dài >= PERSIST lát liên tiếp;
slice_carina = lát liền trước lát đó (lát cuối cùng còn 1 thành phần)."""
import warnings; warnings.filterwarnings("ignore")
import os, glob, json, sys
import numpy as np, nibabel as nib
from scipy import ndimage as ndi
M = 'KLDCT_ROOT/b2b_size/masks'
OUT = 'KLDCT_ROOT/b2b_size/carina'
MIN_COMP_MM2 = 10.0
PERSIST = 3
def run(code):
    o = f'{OUT}/{code}.json'
    if os.path.exists(o): return
    f = f'{M}/{code}/trachea.nii.gz'
    im = nib.load(f); m = np.asarray(im.dataobj) > 0
    zx, zy, zz = [float(v) for v in im.header.get_zooms()[:3]]
    nz = m.shape[2]; r = dict(code=code, nz=nz, zz=zz)
    if m.sum() == 0:
        r['status'] = 'no_trachea'; json.dump(r, open(o, 'w')); return
    lab, n = ndi.label(m, structure=np.ones((3,3,3)))
    sz = np.bincount(lab.ravel()); sz[0] = 0
    m = lab == sz.argmax()
    zs = np.nonzero(m.any(axis=(0, 1)))[0]
    ztop, zbot = int(zs.max()), int(zs.min())
    minpx = max(3, int(round(MIN_COMP_MM2/(zx*zy))))
    ncomp = {}
    for z in range(ztop, zbot-1, -1):
        l2, n2 = ndi.label(m[:, :, z])
        s2 = np.bincount(l2.ravel())[1:] if n2 else np.array([])
        ncomp[z] = int((s2 >= minpx).sum())
    split = None
    z = ztop
    while z - PERSIST + 1 >= zbot:
        if all(ncomp[z-i] >= 2 for i in range(PERSIST)):
            split = z; break
        z -= 1
    r.update(trachea_top=ztop, trachea_bottom=zbot, trachea_vox=int(m.sum()),
             trachea_vol_ml=float(m.sum()*zx*zy*zz/1000.0))
    if split is None:
        r['status'] = 'no_split'; r['slice_carina'] = zbot   # lát thấp nhất của khí quản (ước lượng cận dưới, đánh dấu)
    else:
        r['status'] = 'split'; r['slice_carina'] = int(split + 1)
        # lát split là lát ĐẦU TIÊN có >=2 thành phần; lát carina = lát ngay phía trên (z+1)
        # kiểm tra ncomp[z+1] == 1 (nếu không, tiếp tục lên trên)
        c = split + 1
        while c < ztop and ncomp.get(c, 1) >= 2: c += 1
        r['slice_carina'] = int(c)
    r['frac_from_head'] = float((nz-1-r['slice_carina'])/(nz-1))
    r['dist_from_head_mm'] = float((nz-1-r['slice_carina'])*zz)
    json.dump(r, open(o, 'w'))
if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    done = sorted(os.path.basename(os.path.dirname(f)) for f in glob.glob(f'{M}/*/DONE'))
    k = 0
    for c in done:
        try: run(c); k += 1
        except Exception as e: print(c, 'ERR', repr(e), flush=True)
    print('processed', k, 'of', len(done))
