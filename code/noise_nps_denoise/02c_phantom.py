# NOTE (release): private absolute paths were replaced by placeholders in CAPITALS (KLDCT_ROOT, NIFTI_DIR, WORK_DIR, ...).
# Set them to your own directories (see README, section 'Path placeholders'). Needs image data that are NOT released unless stated.
"""B2c: phantom NPS/ACF (Phantom LDCT, GE Discovery RT, LUNG kernel, 1.25 mm, 120 kVp) with the same ROI protocol.
FBP series = description contains 'None' (ASIR 0%), ASIR30 series = 'ASIR30'. Parallel over series; <= MAXSL slices per series."""
import os, sys, json, time, collections
os.environ["OMP_NUM_THREADS"] = "1"
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pydicom, importlib
from multiprocessing import get_context
core = importlib.import_module("02c_nps_core")
BASE = "PHANTOM_DIR LDCT/A"
OUT = "KLDCT_ROOT/b2c_noise/nps"
SEED = 20261211
MAXSL = 100


def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def index():
    cache = f"{OUT}/phantom_index.json"
    if os.path.exists(cache):
        return json.load(open(cache))
    ser = collections.defaultdict(list)
    for f in sorted(os.listdir(BASE)):
        try:
            d = pydicom.dcmread(os.path.join(BASE, f), stop_before_pixels=True)
            ser[str(d.SeriesInstanceUID)].append(dict(f=f, z=float(d.ImagePositionPatient[2]), desc=str(d.get("SeriesDescription", "")),
                                                      kern=str(d.get("ConvolutionKernel", "")), th=float(d.SliceThickness),
                                                      ma=float(d.get("XRayTubeCurrent", 0)), kvp=float(d.get("KVP", 0))))
        except Exception:
            continue
    json.dump(ser, open(cache, "w"))
    return ser


def work(item):
    uid, rows = item
    r0 = rows[0]
    recon = "ASIR30" if "ASIR30" in r0["desc"] else ("FBP" if "None" in r0["desc"] else "other")
    rows = sorted(rows, key=lambda r: r["z"])
    rng = np.random.default_rng(SEED + int(r0["ma"]) * 7 + len(rows))
    sel = rows if len(rows) <= 2 * MAXSL else [rows[i] for i in sorted(rng.choice(len(rows), 2 * MAXSL, replace=False))]
    acc = core.Acc(); nsl = 0; px = None
    for r in sel:
        if nsl >= MAXSL:
            break
        d = pydicom.dcmread(os.path.join(BASE, r["f"]))
        sl = d.pixel_array.astype(np.float32) * float(d.RescaleSlope) + float(d.RescaleIntercept)
        if (sl > -300).sum() < 40000:
            continue
        px = float(d.PixelSpacing[0]); py = float(d.PixelSpacing[1]); nsl += 1
        t = sl.T.copy()
        for (x, y, res) in core.pick_rois(t, rng, 10, sig_max=600.0, adaptive=True):
            acc.add(res, float(t[x:x + core.ROI, y:y + core.ROI].mean()), px, py)
    if acc.n < 10:
        return None
    psd = acc.psd / acc.n
    f, nps = core.radial_profile(psd, px)
    fp, fm = core.peak_mean_freq(f, nps)
    acf = acc.acov / acc.acov[0, 0]
    return dict(series_uid_tail=uid[-8:], desc=r0["desc"], recon=recon, mA=r0["ma"], kVp=r0["kvp"], n_slices_available=len(rows),
                n_slices=nsl, n_rois=acc.n, pixel_mm=px, f=f.tolist(), nps=nps.tolist(), f_peak=fp, f_mean=fm,
                acf_x=[float(acf[k, 0]) for k in range(1, 5)], acf_y=[float(acf[0, k]) for k in range(1, 5)],
                sigma_resid=float(np.sqrt(acc.var / acc.n)), mean_hu=float(np.mean(acc.mean_hu)),
                integral_ratio=acc.ratio_sum / acc.n)


if __name__ == "__main__":
    nw = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    t0 = time.time()
    ser = index()
    log(f"{len(ser)} series indexed in {time.time()-t0:.0f}s")
    items = [(u, r) for u, r in ser.items() if r and r[0]["kern"] == "LUNG" and abs(r[0]["th"] - 1.25) < 1e-6]
    log(f"{len(items)} LUNG 1.25 mm series")
    res = []
    with get_context("fork").Pool(nw) as pool:
        for r in pool.imap_unordered(work, items):
            if r:
                res.append(r)
                log(f"{r['recon']} mA{r['mA']:.0f}: {r['n_rois']} ROIs / {r['n_slices']} slices | f_peak {r['f_peak']:.3f} lag1x {r['acf_x'][0]:.3f}")
    res.sort(key=lambda r: (r["recon"], r["mA"]))
    json.dump(res, open(f"{OUT}/phantom_summary.json", "w"), indent=1)
    log("done")
