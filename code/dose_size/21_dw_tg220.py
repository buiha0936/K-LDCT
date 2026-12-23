# NOTE (release): private absolute paths were replaced by placeholders in CAPITALS (KLDCT_ROOT, NIFTI_DIR, WORK_DIR, ...).
# Set them to your own directories (see README, section 'Path placeholders'). Needs image data that are NOT released unless stated.
# -*- coding: utf-8 -*-
import warnings; warnings.filterwarnings("ignore")
"""B2b: Dw theo AAPM TG-220 cho từng lát, từ NIfTI (HU), loại bàn bệnh nhân, đánh giá cắt cụt FOV.
Dữ liệu đầu vào chỉ đọc. Mỗi ca ghi 1 file npz (checkpoint theo ca).
Dùng: python 21_dw_tg220.py [--workers 8] [--cases 0001 0002 ...] [--force]
"""
import os, sys, glob, argparse, json
import numpy as np, nibabel as nib
from scipy import ndimage as ndi
from multiprocessing import Pool

IN = 'NIFTI_DIR'
OUT = 'KLDCT_ROOT/b2b_size/dw_z'
HU_THR = -400.0          # ngưỡng mặt nạ cơ thể (HU)
OPEN_R_MM = 5.0          # bán kính đĩa mở (mm) để tách bàn mỏng khỏi thân
REST_R_MM = 2.0          # bán kính giãn có điều kiện khôi phục viền sau khi mở (mm)
MIN_AREA_CM2 = 50.0      # lát có thân < 50 cm2 không đưa vào trung bình (đầu mút)
EDGE_PX = 3              # thân cách biên FOV <= 3 px coi là chạm biên
TRUNC_SLICE_FRAC = 0.02  # lát cắt cụt nếu >= 2% chu vi thân chạm biên FOV

def disk(r):
    r = int(round(r)); y, x = np.ogrid[-r:r+1, -r:r+1]
    return (x*x + y*y) <= r*r

def largest_cc(m):
    lab, n = ndi.label(m)
    if n == 0: return None
    sz = np.bincount(lab.ravel()); sz[0] = 0
    return lab == sz.argmax()

def body_mask(s, st_open, st_rest, remove_table=True):
    t = s > HU_THR
    f = ndi.binary_fill_holes(t)
    if remove_table:
        f = ndi.binary_opening(f, structure=st_open)
    b = largest_cc(f)
    if b is None: return None
    if remove_table:
        # khôi phục viền bị bào mòn do mở: giãn có điều kiện trong mặt nạ ngưỡng, tối đa REST_R_MM
        b = ndi.binary_dilation(b, structure=st_rest) & ndi.binary_fill_holes(t)
        b = largest_cc(b)
        b = ndi.binary_fill_holes(b)
    return b

def ellipse_correct(b, hu, dist_fov, px, py):
    """Ước lượng phần thân bị cắt: khớp elip vào các điểm biên KHÔNG chạm biên FOV.
    Trả (A_corr_mm2, meanHU_corr) hoặc None. Phương pháp gần đúng (không dùng scout)."""
    from skimage.measure import EllipseModel
    er = ndi.binary_erosion(b, structure=np.ones((3,3)))
    edge = b & ~er
    free = edge & (dist_fov > EDGE_PX)
    ys, xs = np.nonzero(free)
    if len(xs) < 50: return None
    pts = np.column_stack([xs*px, ys*py])
    em = EllipseModel()
    if not em.estimate(pts): return None
    xc, yc, a, bb, th = em.params
    A_ell = np.pi*a*bb
    A = b.sum()*px*py
    if not np.isfinite(A_ell) or A_ell <= A or A_ell > 3*A: return None
    # HU của phần bù: lấy bằng trung bình HU của vành ngoài 10 mm của phần thân quan sát
    rim = b & ~ndi.binary_erosion(b, structure=disk(10/px))
    hu_rim = float(hu[rim].mean()) if rim.any() else float(hu[b].mean())
    mean_obs = float(hu[b].mean())
    mean_corr = (mean_obs*A + hu_rim*(A_ell-A))/A_ell
    return A_ell, mean_corr

def process(code, force=False):
    outp = f'{OUT}/{code}.npz'
    if os.path.exists(outp) and not force: return code, 'skip'
    try:
        im = nib.load(f'{IN}/KLDCT_{code}.nii.gz')
        d = np.asarray(im.dataobj)                       # (x, y, z), RAS; chỉ đọc
        zx, zy, zz = [float(v) for v in im.header.get_zooms()[:3]]
        nz = d.shape[2]
        st_open = disk(OPEN_R_MM/zx); st_rest = disk(REST_R_MM/zx)
        res = {k: np.full(nz, np.nan) for k in
               ['dw_cm','area_cm2','mean_hu','trunc_frac','dw_corr_cm','area_nt_cm2','mean_hu_nt','dw_nt_cm']}
        for k in range(nz):
            s = d[:, :, k].astype(np.float32)
            fov = s > -2500
            dist = ndi.distance_transform_edt(np.pad(fov, 1, constant_values=False))[1:-1, 1:-1]
            b = body_mask(s, st_open, st_rest, True)
            if b is None: continue
            A = b.sum()*zx*zy                              # mm2, pixel spacing thực của ca
            if A/100.0 < MIN_AREA_CM2: continue
            m = float(s[b].mean())
            dw = 2*np.sqrt((m/1000.0 + 1.0)*A/np.pi)       # mm
            res['dw_cm'][k] = dw/10; res['area_cm2'][k] = A/100; res['mean_hu'][k] = m
            # không loại bàn (để so sánh/hình): chỉ ngưỡng + thành phần lớn nhất + lấp lỗ
            bn = body_mask(s, st_open, st_rest, False)
            An = bn.sum()*zx*zy; mn = float(s[bn].mean())
            res['area_nt_cm2'][k] = An/100; res['mean_hu_nt'][k] = mn
            res['dw_nt_cm'][k] = 2*np.sqrt((mn/1000.0+1.0)*An/np.pi)/10
            # cắt cụt FOV
            er = ndi.binary_erosion(b, structure=np.ones((3,3)))
            edge = b & ~er
            tf = float(((dist <= EDGE_PX) & edge).sum()/max(edge.sum(), 1))
            res['trunc_frac'][k] = tf
            res['dw_corr_cm'][k] = dw/10
            if tf >= TRUNC_SLICE_FRAC:
                c = ellipse_correct(b, s, dist, zx, zy)
                if c is not None:
                    A2, m2 = c
                    res['dw_corr_cm'][k] = 2*np.sqrt((m2/1000.0+1.0)*A2/np.pi)/10
        np.savez_compressed(outp + '.tmp.npz', zx=zx, zy=zy, zz=zz, nx=d.shape[0], ny=d.shape[1], nz=nz, **res)
        os.replace(outp + '.tmp.npz', outp)
        return code, 'ok'
    except Exception as e:
        return code, 'ERR ' + repr(e)

def _w(a): return process(*a)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--cases', nargs='*')
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    codes = a.cases or sorted(os.path.basename(f)[6:10] for f in glob.glob(f'{IN}/KLDCT_*.nii.gz'))
    n = 0
    with Pool(a.workers) as p:
        for code, st in p.imap_unordered(_w, [(c, a.force) for c in codes]):
            n += 1
            print(n, len(codes), code, st, flush=True)
