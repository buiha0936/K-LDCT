# NOTE (release): private absolute paths were replaced by placeholders in CAPITALS (KLDCT_ROOT, NIFTI_DIR, WORK_DIR, ...).
# Set them to your own directories (see README, section 'Path placeholders'). Needs image data that are NOT released unless stated.
"""NPS / autocorrelation core (B2c). Derived from measure_noise_structure.py (ROI 32 px, polynomial
detrend order 2, soft tissue -150..150 HU, edge rejection) with documented changes:
  * proper NPS normalisation  NPS(u,v) = (dx*dy / (Nx*Ny)) * |FFT(roi)|^2   [HU^2 mm^2]
  * zero-padding 32 -> 64 only to refine the radial grid (normalisation uses the 32x32 ROI size)
  * radial binning in physical frequency (cycles/mm), bin width = 1/(64*pixel)
  * ROI must lie inside an eroded body mask, all pixels in [-300, 300] HU (rejects lung/bone/air voxels)
  * edge rejection = original test (95th pct |resid| <= 4 x median, sigma <= 120 HU) + block-mean test
    (8x8 block means of the detrended ROI must have SD <= 0.5 x sigma_resid)
  * autocorrelation: direct estimator on the detrended residual, lag 0..4 along axis0 (x) and axis1 (y)
Axis convention: array axis 0 = x, axis 1 = y (RAS+ NIfTI of K-LDCT; DICOM column/row directions).
"""
import numpy as np
from scipy import ndimage

ROI = 32
PAD = 64
LAGS = 5
SOFT = (-150.0, 150.0)
SOFT_NARROW = (0.0, 100.0)


def poly_basis(k=ROI):
    yy, xx = np.mgrid[0:k, 0:k].astype(np.float64)
    xx = (xx - (k - 1) / 2) / k
    yy = (yy - (k - 1) / 2) / k
    return np.stack([np.ones_like(xx), xx, yy, xx * xx, yy * yy, xx * yy], axis=-1).reshape(-1, 6)


A = poly_basis()
AINV = np.linalg.pinv(A)


def detrend(patch):
    coef = AINV @ patch.reshape(-1)
    return patch - (A @ coef).reshape(patch.shape)


def is_flat(resid, sig_max=120.0):
    a = np.abs(resid)
    med = np.median(a) + 1e-6
    if np.percentile(a, 95) > 4.0 * med:
        return False
    sig = resid.std()
    if sig > sig_max:
        return False
    bm = resid.reshape(4, 8, 4, 8).mean(axis=(1, 3))
    return bm.std() <= 0.5 * sig


def body_mask(img, erode=8):
    m = img > -300
    m = ndimage.binary_opening(m, iterations=3)
    lab, n = ndimage.label(m)
    if n == 0:
        return np.zeros_like(m)
    sizes = ndimage.sum(m, lab, range(1, n + 1))
    m = lab == (1 + int(np.argmax(sizes)))
    m = ndimage.binary_fill_holes(m)
    return ndimage.binary_erosion(m, iterations=erode)


def candidate_positions(img, bmask, lim=300.0):
    """Top-left (x, y) of all 32x32 windows entirely inside bmask, all pixels in [-300,300],
    window mean within SOFT. Array axis0 = x, axis1 = y."""
    k = ROI
    bad = ((img < -lim) | (img > lim) | (~bmask)).astype(np.float64)

    def box(a):
        c = np.pad(a.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        return c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]
    nb = box(bad)
    mean = box(img.astype(np.float64)) / (k * k)
    ok = (nb < 0.5) & (mean >= SOFT[0]) & (mean <= SOFT[1])
    return np.argwhere(ok)


def noise_est(img, bmask):
    """robust pixel-noise estimate (HU) from horizontal neighbour differences in soft-tissue-range pixels inside the body"""
    a, b = img[:, 1:], img[:, :-1]
    m = bmask[:, 1:] & bmask[:, :-1] & (a > -200) & (a < 200) & (b > -200) & (b < 200)
    if m.sum() < 1000:
        return 80.0
    return float(np.median(np.abs((a - b)[m])) / 0.6745 / np.sqrt(2.0))


def pick_rois(img, rng, max_rois, lim=300.0, sig_max=120.0, adaptive=False):
    bmask = body_mask(img)
    if adaptive:                      # pixel-range limit = 300 HU + 4 x local noise SD (a fixed +-300 rejects noisy slices)
        lim = 300.0 + 4.0 * noise_est(img, bmask)
    cand = candidate_positions(img, bmask, lim)
    if len(cand) == 0:
        return []
    order = rng.permutation(len(cand))
    chosen = []
    tries = 0
    for i in order:
        x, y = cand[i]
        if any(abs(x - cx) < ROI and abs(y - cy) < ROI for cx, cy, _ in chosen):
            continue
        tries += 1
        if tries > 60:
            break
        p = np.asarray(img[x:x + ROI, y:y + ROI], dtype=np.float64)
        r = detrend(p)
        if not is_flat(r, sig_max):
            continue
        chosen.append((int(x), int(y), r))
        if len(chosen) >= max_rois:
            break
    return chosen


def roi_psd(r, px, py):
    f = np.fft.fftshift(np.fft.fft2(r, s=(PAD, PAD)))
    return (np.abs(f) ** 2) * (px * py) / (ROI * ROI)


def roi_acov(r):
    """unnormalised mean cross-product for lags dx,dy in 0..4 (axis0=dx, axis1=dy)."""
    c = np.zeros((LAGS, LAGS))
    for dx in range(LAGS):
        for dy in range(LAGS):
            a = r[: ROI - dx, : ROI - dy]
            b = r[dx:, dy:]
            c[dx, dy] = (a * b).mean()
    return c


class Acc:
    """accumulates per-case sums for one ROI class"""

    def __init__(self):
        self.n = 0
        self.psd = np.zeros((PAD, PAD))
        self.acov = np.zeros((LAGS, LAGS))
        self.var = 0.0
        self.ratio_sum = 0.0   # sum over ROIs of  integral(NPS)/var(ROI)
        self.mean_hu = []
        self.sigma = []

    def add(self, r, mean_hu, px, py):
        psd = roi_psd(r, px, py)
        df2 = 1.0 / (PAD * px) * 1.0 / (PAD * py)
        v = float((r ** 2).mean())
        self.n += 1
        self.psd += psd
        self.acov += roi_acov(r)
        self.var += v
        self.ratio_sum += float(psd.sum() * df2 / v)
        self.mean_hu.append(float(mean_hu))
        self.sigma.append(float(np.sqrt(v)))

    def dump(self):
        return dict(n=self.n, psd=self.psd, acov=self.acov, var=self.var, ratio_sum=self.ratio_sum,
                    mean_hu=self.mean_hu, sigma=self.sigma)


def radial_profile(psd2d, px):
    """psd2d: PADxPAD DC-centred. returns f (cycles/mm), nps1d (bins k=0..PAD/2)."""
    df = 1.0 / (PAD * px)
    c = PAD // 2
    yy, xx = np.indices((PAD, PAD))
    r = np.round(np.sqrt((xx - c) ** 2 + (yy - c) ** 2)).astype(int)
    kmax = PAD // 2
    sel = r <= kmax
    tb = np.bincount(r[sel], psd2d[sel], minlength=kmax + 1)
    nb = np.bincount(r[sel], minlength=kmax + 1)
    return np.arange(kmax + 1) * df, tb / np.maximum(nb, 1)


def peak_mean_freq(f, nps):
    """f_peak (parabolic refinement on bins f>0) and f_mean (power-weighted, f>0)."""
    ff, nn = f[1:], nps[1:]
    k = int(np.argmax(nn))
    fp = ff[k]
    if 0 < k < len(nn) - 1:
        y0, y1, y2 = nn[k - 1], nn[k], nn[k + 1]
        den = (y0 - 2 * y1 + y2)
        if den != 0:
            fp = ff[k] + 0.5 * (y0 - y2) / den * (ff[1] - ff[0])
    fm = float((ff * nn).sum() / nn.sum())
    return float(fp), fm


def pick_diff_rois(a, b, rng, max_rois, sig_max=250.0):
    """Difference method. a = slice z, b = slice z+dz (same x,y grid). D = (a-b)/sqrt(2) cancels static anatomy and keeps the
    noise (variance of one slice if noise is uncorrelated between the slices). ROI position: inside the eroded body mask of a,
    mean of a in SOFT, all pixels of a and b within +-(300+4 sigma) HU; accepted if the detrended D passes the flatness test."""
    bmask = body_mask(a)
    lim = 300.0 + 4.0 * noise_est(a, bmask)
    k = ROI
    bad = ((a < -lim) | (a > lim) | (b < -lim) | (b > lim) | (~bmask)).astype(np.float64)

    def box(x):
        c = np.pad(x.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        return c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]
    mean = box(a.astype(np.float64)) / (k * k)
    ok = (box(bad) < 0.5) & (mean >= SOFT[0]) & (mean <= SOFT[1])
    cand = np.argwhere(ok)
    if len(cand) == 0:
        return []
    chosen, tries = [], 0
    for i in rng.permutation(len(cand)):
        x, y = cand[i]
        if any(abs(x - cx) < ROI and abs(y - cy) < ROI for cx, cy, _, _ in chosen):
            continue
        tries += 1
        if tries > 60:
            break
        d = (np.asarray(a[x:x + k, y:y + k], np.float64) - np.asarray(b[x:x + k, y:y + k], np.float64)) / np.sqrt(2.0)
        r = detrend(d)
        if not is_flat(r, sig_max):
            continue
        chosen.append((int(x), int(y), r, float(mean[x, y])))
        if len(chosen) >= max_rois:
            break
    return chosen


def geom(img):
    """body centre (axis0, axis1) and half-extents of the (eroded) body mask, in pixels"""
    m = body_mask(img)
    idx = np.argwhere(m)
    if len(idx) == 0:
        return None
    return idx.mean(0), (idx.max(0) - idx.min(0)) / 2.0 + 1e-6


def region_of(x, y, g):
    """AP position of the ROI centre relative to the body mask: posterior (< -0.2), central, anterior (> 0.2).
    axis1 = anterior-posterior (RAS+): small index = posterior."""
    if g is None:
        return None
    ap = (y + ROI / 2 - g[0][1]) / g[1][1]
    return "post" if ap < -0.2 else ("cen" if ap <= 0.2 else "ant")
