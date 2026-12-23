# NOTE (release): private absolute paths were replaced by placeholders in CAPITALS (KLDCT_ROOT, NIFTI_DIR, WORK_DIR, ...).
# Set them to your own directories (see README, section 'Path placeholders'). Needs image data that are NOT released unless stated.
"""B2c step 1: NPS + autocorrelation on K-LDCT (stratified random sample), phantom, and white-noise control.
Run:  python 02c_nps_run.py --n-cases 400 --workers 8
Outputs in OUT/nps/: sample_list.csv, case_raw.npz, phantom_raw.npz, nps_summary.json, roi_table.csv
"""
import os, sys, json, time, argparse
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd
import nibabel as nib
from multiprocessing import get_context
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib
core = importlib.import_module("02c_nps_core")

REV = "KLDCT_ROOT"
NII = "NIFTI_DIR"
PHANTOM = "PHANTOM_DIR LDCT/A"
SEED = 20261211
N_SLICES = 20
ROIS_PER_SLICE = 3
MAX_ROIS_CASE = 60


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def select_cases(n_total, out_dir):
    """Stratified random sample. mA is 95 in 2087/2097 cases (fixed-mA protocol), so mA cannot stratify.
    Strata = pixel spacing (DFOV chosen per patient size) classes: proxy of body size. Allocation:
    proportional with a floor of 30 cases per stratum (small-FOV and large-FOV tails oversampled);
    sampling weights N_h/n_h are stored for a weighted sensitivity analysis."""
    ct = pd.read_csv(f"{REV}/01_case_table.csv")
    ct = ct[(ct.has_nifti == True) & (ct.nifti_status.astype(str).str.startswith("OK"))].copy()
    sp = ct.pixel_spacing_mm.astype(float)
    ct["stratum"] = pd.cut(sp, [0, 0.7, 0.7032, 0.76, 0.82, 2.0],
                           labels=["S1_<0.700", "S2_0.7031", "S3_0.703-0.760", "S4_0.760-0.820", "S5_>0.820"]).astype(str)
    N = len(ct)
    rng = np.random.default_rng(SEED)
    picks = []
    for s, g in ct.groupby("stratum"):
        k = max(30, int(round(n_total * len(g) / N)))
        k = min(k, len(g))
        d = g.sample(n=k, random_state=int(rng.integers(1 << 31)))
        d = d.assign(weight=len(g) / k, stratum_N=len(g), stratum_n=k)
        picks.append(d)
    sel = pd.concat(picks).sort_values("subject_id")
    cols = ["subject_id", "stratum", "stratum_N", "stratum_n", "weight", "pixel_spacing_mm", "mA_slice_mean", "kernel", "DFOV_mm", "n_slices_dicom"]
    sel[cols].to_csv(f"{out_dir}/sample_list.csv", index=False)
    log(f"eligible {N}; sampled {len(sel)}; " + str(sel.stratum.value_counts().to_dict()))
    return sel


def process_case(sid):
    t0 = time.time()
    rng = np.random.default_rng(abs(hash(sid)) % (1 << 31) if False else int(sid.split("_")[1]) + SEED)
    img = nib.load(f"{NII}/{sid}.nii.gz")
    px, py = [float(z) for z in img.header.get_zooms()[:2]]
    arr = np.asanyarray(img.dataobj)
    nz = arr.shape[2]
    zlo, zhi = int(0.25 * nz), int(0.85 * nz)
    zs = rng.choice(np.arange(zlo, zhi), size=min(N_SLICES, zhi - zlo), replace=False)
    accs = {"all": core.Acc(), "soft": core.Acc(), "diff3": core.Acc(), "diff4": core.Acc()}
    for b in ("all", "diff4"):
        for rg in ("post", "cen", "ant"):
            accs[f"{b}_{rg}"] = core.Acc()
    zc_list = []
    rows = []
    for z in sorted(zs):
        sl = arr[:, :, z].astype(np.float32)
        rois = core.pick_rois(sl, rng, ROIS_PER_SLICE, sig_max=250.0, adaptive=True)
        g = core.geom(sl)
        for (x, y, r) in rois:
            if sum(a.n for a in [accs["all"]]) >= MAX_ROIS_CASE:
                break
            m = float(sl[x:x + core.ROI, y:y + core.ROI].mean())
            accs["all"].add(r, m, px, py)
            rg = core.region_of(x, y, g)
            if rg:
                accs[f"all_{rg}"].add(r, m, px, py)
            if core.SOFT_NARROW[0] <= m <= core.SOFT_NARROW[1]:
                accs["soft"].add(r, m, px, py)
            rows.append((sid, int(z), x, y, m, float(r.std())))
            zc = []
            for k in range(1, 6):
                if z + k < nz:
                    p2 = arr[x:x + core.ROI, y:y + core.ROI, z + k].astype(np.float64)
                    if p2.min() >= -600 and p2.max() <= 600:
                        r2 = core.detrend(p2)
                        a_, b_ = r.ravel() - r.mean(), r2.ravel() - r2.mean()
                        zc.append(float((a_ * b_).sum() / np.sqrt((a_ * a_).sum() * (b_ * b_).sum())))
                        continue
                zc.append(np.nan)
            zc_list.append(zc)
    for dz, key in ((3, "diff3"), (4, "diff4")):
        for z in sorted(zs):
            if z + dz < nz:
                sl = arr[:, :, z].astype(np.float32); sl2 = arr[:, :, z + dz].astype(np.float32)
                g = core.geom(sl)
                for (x, y, r, m) in core.pick_diff_rois(sl, sl2, rng, ROIS_PER_SLICE):
                    accs[key].add(r, m, px, py)
                    rg = core.region_of(x, y, g)
                    if key == "diff4" and rg:
                        accs[f"diff4_{rg}"].add(r, m, px, py)
    zc_mean = np.nanmean(np.array(zc_list), axis=0).tolist() if zc_list else [float("nan")] * 5
    return dict(sid=sid, px=px, py=py, nz=nz, accs={k: a.dump() for k, a in accs.items()}, rows=rows, zcorr=zc_mean,
                sec=time.time() - t0)


def run_klctd(n_cases, workers, out_dir):
    sel = select_cases(n_cases, out_dir)
    ids = list(sel.subject_id)
    res = []
    ctx = get_context("fork")
    with ctx.Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(process_case, ids)):
            res.append(r)
            if (i + 1) % 25 == 0:
                log(f"  {i+1}/{len(ids)} cases | last {r['sec']:.1f}s | ROIs so far "
                    f"{sum(x['accs']['all']['n'] for x in res)}")
    res.sort(key=lambda r: r["sid"])
    return sel, res


def case_curves(res, key, wmap=None):
    """Per-case mean 2D PSD -> radial 1D, acf ratio, f_peak/f_mean"""
    out = []
    for r in res:
        a = r["accs"][key]
        if a["n"] < 5:
            continue
        psd = a["psd"] / a["n"]
        f, nps = core.radial_profile(psd, r["px"])
        fp, fm = core.peak_mean_freq(f, nps)
        acf = a["acov"] / a["var"] * 1.0  # sum acov / sum var(0,0 approx) -> normalise by lag-0
        acf = a["acov"] / a["acov"][0, 0]
        out.append(dict(sid=r["sid"], n=a["n"], px=r["px"], f=f, nps=nps, fpeak=fp, fmean=fm, acf=acf,
                        ratio=a["ratio_sum"] / a["n"], var=a["var"] / a["n"],
                        psd=psd, mean_hu=np.mean(a["mean_hu"]), w=(wmap or {}).get(r["sid"], 1.0)))
    return out


def boot_ci(x, rng, B=4000):
    x = np.asarray(x, float)
    idx = rng.integers(0, len(x), size=(B, len(x)))
    m = x[idx].mean(axis=1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def summarize(curves, label, rng):
    wts = np.array([c['w'] for c in curves], float)
    if not curves:
        return dict(label=label, n_cases=0)
    nyq = min(0.5 / c["px"] for c in curves)
    fgrid = np.round(np.arange(0.0, np.floor(nyq * 50) / 50 + 1e-9, 0.02), 4)
    M = np.stack([np.interp(fgrid, c["f"], c["nps"]) for c in curves])
    mean = M.mean(0)
    lo = np.empty_like(mean); hi = np.empty_like(mean)
    for j in range(M.shape[1]):
        lo[j], hi[j] = boot_ci(M[:, j], rng, 1500)
    fp = np.array([c["fpeak"] for c in curves]); fm = np.array([c["fmean"] for c in curves])
    A = np.stack([c["acf"] for c in curves])
    acf_mean = A.mean(0)
    acf_lo = np.empty_like(acf_mean); acf_hi = np.empty_like(acf_mean)
    for i in range(A.shape[1]):
        for j in range(A.shape[2]):
            acf_lo[i, j], acf_hi[i, j] = boot_ci(A[:, i, j], rng, 1500)
    fpk_mean_curve, fmean_mean_curve = core.peak_mean_freq(fgrid, mean)
    nps_peak_val = float(mean[1:].max())
    ratio = np.array([c["ratio"] for c in curves])
    sig = np.sqrt(np.array([c["var"] for c in curves]))
    n_roi = int(sum(c["n"] for c in curves))
    wavg = lambda v: float((np.asarray(v) * wts).sum() / wts.sum())
    d = dict(
        label=label, n_cases=len(curves), n_rois=n_roi,
        weighted_sensitivity=dict(f_peak=wavg(fp), f_mean=wavg(fm), lag1_x=wavg(A[:, 1, 0]), lag1_y=wavg(A[:, 0, 1]), lag2_x=wavg(A[:, 2, 0]), lag2_y=wavg(A[:, 0, 2])),
        rois_per_case_median=float(np.median([c["n"] for c in curves])),
        pixel_spacing_mm=dict(median=float(np.median([c["px"] for c in curves])),
                              min=float(min(c["px"] for c in curves)), max=float(max(c["px"] for c in curves))),
        roi_size_mm=dict(median=float(np.median([c["px"] for c in curves]) * core.ROI)),
        roi_mean_hu_case_median=float(np.median([c["mean_hu"] for c in curves])),
        sigma_resid_hu=dict(mean=float(sig.mean()), sd=float(sig.std(ddof=1)),
                            ci95=boot_ci(sig, rng)),
        integral_check_ratio_int_nps_over_var=dict(mean=float(ratio.mean()), min=float(ratio.min()), max=float(ratio.max())),
        f_grid_cycles_per_mm=fgrid.tolist(), nps1d_mean=mean.tolist(), nps1d_ci95_lo=lo.tolist(), nps1d_ci95_hi=hi.tolist(),
        nps_peak_value_hu2mm2=nps_peak_val,
        f_peak_cycles_per_mm=dict(mean=float(fp.mean()), sd=float(fp.std(ddof=1)), median=float(np.median(fp)),
                                  ci95=boot_ci(fp, rng), of_mean_curve=fpk_mean_curve),
        f_mean_cycles_per_mm=dict(mean=float(fm.mean()), sd=float(fm.std(ddof=1)), median=float(np.median(fm)),
                                  ci95=boot_ci(fm, rng), of_mean_curve=fmean_mean_curve),
        acf_lag0_4_mean=acf_mean.tolist(), acf_ci95_lo=acf_lo.tolist(), acf_ci95_hi=acf_hi.tolist(),
        acf_axes="rows = lag along axis0 (x), cols = lag along axis1 (y), lag 0..4 pixels",
        lag_x=dict(
            **{f"lag{k}": dict(mean=float(acf_mean[k, 0]), ci95=[float(acf_lo[k, 0]), float(acf_hi[k, 0])]) for k in range(1, 5)}),
        lag_y=dict(
            **{f"lag{k}": dict(mean=float(acf_mean[0, k]), ci95=[float(acf_lo[0, k]), float(acf_hi[0, k])]) for k in range(1, 5)}),
    )
    return d, M, A, np.stack([c["psd"] for c in curves])


def white_noise_control(rng, px=0.703125, n=3000, sigma=30.0, a=0.0):
    """pass simulated noise through the same detrend/NPS/ACF pipeline."""
    acc = core.Acc()
    for _ in range(n):
        w = rng.standard_normal((core.ROI + 4, core.ROI + 4)) * sigma
        if a != 0.0:  # separable 3-tap kernel [a,1,a] -> known correlation
            k = np.array([a, 1.0, a])
            w = np.apply_along_axis(lambda v: np.convolve(v, k, "valid"), 0, w)
            w = np.apply_along_axis(lambda v: np.convolve(v, k, "valid"), 1, w)
            w = w[:core.ROI, :core.ROI]
        else:
            w = w[:core.ROI, :core.ROI]
        r = core.detrend(w)
        acc.add(r, 0.0, px, px)
    psd = acc.psd / acc.n
    f, nps = core.radial_profile(psd, px)
    fp, fm = core.peak_mean_freq(f, nps)
    acf = acc.acov / acc.acov[0, 0]
    true_var = sigma ** 2 * ((1 + 2 * a * a) ** 2 if a else 1.0)
    # theoretical lag-1 corr of separable [a,1,a] filter along one axis: 2a/(1+2a^2)
    th1 = 2 * a / (1 + 2 * a * a) if a else 0.0
    return dict(a=a, n_roi=acc.n, sigma_in=sigma, var_true=true_var,
                var_resid_mean=acc.var / acc.n, ratio_var_resid_over_true=acc.var / acc.n / true_var,
                ratio_int_nps_over_var=acc.ratio_sum / acc.n,
                nps_mean_over_f_gt0=float(nps[1:].mean()), nps_expected_white=true_var * px * px,
                acf_lag1_x=float(acf[1, 0]), acf_lag1_y=float(acf[0, 1]), acf_lag2_x=float(acf[2, 0]),
                theoretical_lag1=th1, f_peak=fp, f_mean=fm)


def run_phantom(out_dir, rng_seed=SEED):
    import pydicom, collections
    fs = sorted(os.listdir(PHANTOM))
    # index headers (cheap): group by series
    ser = collections.defaultdict(list)
    for f in fs:
        d = pydicom.dcmread(os.path.join(PHANTOM, f), stop_before_pixels=True)
        if "SliceThickness" not in d or "ImagePositionPatient" not in d:
            continue
        key = (str(d.SeriesInstanceUID), str(d.get("SeriesDescription", "")), str(d.get("ConvolutionKernel", "")),
               float(d.SliceThickness), float(d.get("XRayTubeCurrent", 0)), float(d.get("KVP", 0)))
        ser[key].append((float(d.ImagePositionPatient[2]), f))
    res = []
    for key, items in ser.items():
        uid, desc, kern, th, ma, kvp = key
        if kern != "LUNG" or abs(th - 1.25) > 1e-6:
            continue
        recon = "ASIR30" if "ASIR30" in desc else ("FBP" if "None" in desc else "other")
        items.sort()
        rng = np.random.default_rng(rng_seed + int(ma) * 7 + len(items))
        accs = core.Acc()
        px = None
        nsl = 0
        for _, f in items:
            d = pydicom.dcmread(os.path.join(PHANTOM, f))
            sl = d.pixel_array.astype(np.float32) * float(d.RescaleSlope) + float(d.RescaleIntercept)
            px = float(d.PixelSpacing[0]); py = float(d.PixelSpacing[1])
            if (sl > -300).sum() < 40000:
                continue
            nsl += 1
            for (x, y, r) in core.pick_rois(sl.T.copy(), rng, 6):
                m = float(sl.T[x:x + core.ROI, y:y + core.ROI].mean())
                accs.add(r, m, px, py)
        if accs.n < 10:
            continue
        psd = accs.psd / accs.n
        f, nps = core.radial_profile(psd, px)
        fp, fm = core.peak_mean_freq(f, nps)
        acf = accs.acov / accs.acov[0, 0]
        res.append(dict(series_uid_tail=uid[-8:], desc=desc, recon=recon, mA=ma, kVp=kvp, n_slices=nsl, n_rois=accs.n,
                        pixel_mm=px, f=f.tolist(), nps=nps.tolist(), f_peak=fp, f_mean=fm,
                        acf_x=[float(acf[k, 0]) for k in range(1, 5)], acf_y=[float(acf[0, k]) for k in range(1, 5)],
                        sigma_resid=float(np.sqrt(accs.var / accs.n)), mean_hu=float(np.mean(accs.mean_hu)),
                        integral_ratio=accs.ratio_sum / accs.n))
        log(f"phantom {recon} mA{ma:.0f}: {accs.n} ROIs / {nsl} slices | f_peak {fp:.3f} lag1x {acf[1,0]:.3f}")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-cases", type=int, default=400)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=f"{REV}/b2c_noise/nps")
    ap.add_argument("--with-phantom", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(SEED)
    t0 = time.time()
    sel, res = run_klctd(a.n_cases, a.workers, a.out)
    log(f"K-LDCT done in {time.time()-t0:.0f}s")
    pd.DataFrame([dict(sid=r[0], z=r[1], x=r[2], y=r[3], mean_hu=r[4], sigma=r[5]) for q in res for r in q["rows"]]
                 ).to_csv(f"{a.out}/roi_table.csv", index=False)
    wmap = dict(zip(sel.subject_id, sel.weight))
    summ = {}
    raw = {}
    for key, label in (("all", "ROI mean HU -150..150 (original criterion), single-slice detrended"),
                       ("soft", "ROI mean HU 0..100 (muscle/blood-like subset), single-slice detrended"),
                       ("diff3", "difference of slices z and z+3 (3.75 mm), /sqrt2, ROI mean -150..150"),
                       ("diff4", "difference of slices z and z+4 (5.0 mm), /sqrt2, ROI mean -150..150"),
                       ("all_post", "single-slice, ROIs in the posterior part of the body (AP position < -0.2)"),
                       ("all_cen", "single-slice, ROIs in the central part (|AP position| <= 0.2)"),
                       ("all_ant", "single-slice, ROIs in the anterior part (AP position > 0.2)"),
                       ("diff4_post", "difference z/z+4, posterior ROIs"),
                       ("diff4_cen", "difference z/z+4, central ROIs"),
                       ("diff4_ant", "difference z/z+4, anterior ROIs")):
        cur = case_curves(res, key, wmap)
        out = summarize(cur, label, rng)
        if isinstance(out, tuple):
            d, M, A_, P = out
            summ[key] = d
            raw[f"{key}_nps_cases"] = M; raw[f"{key}_acf_cases"] = A_; raw[f"{key}_sid"] = np.array([c["sid"] for c in cur])
            raw[f"{key}_psd2d_cases"] = P
            raw[f"{key}_px"] = np.array([c["px"] for c in cur])
        else:
            summ[key] = out
        if "_" in key and key.split("_")[1] in ("post", "cen", "ant"):
            continue
        sub = [c for c in cur if abs(c["px"] - 0.703125) < 1e-3]
        o2 = summarize(sub, label + " | only cases with pixel 0.7031 mm", rng)
        summ[key + "_px0703"] = o2[0] if isinstance(o2, tuple) else o2
    cc = case_curves(res, 'all', wmap)
    pd.DataFrame([dict(subject_id=c['sid'], n_rois=c['n'], pixel_mm=c['px'], f_peak=c['fpeak'], f_mean=c['fmean'],
                       lag1_x=c['acf'][1, 0], lag1_y=c['acf'][0, 1], lag2_x=c['acf'][2, 0], lag2_y=c['acf'][0, 2],
                       sigma_resid=float(np.sqrt(c['var'])), mean_hu=c['mean_hu'], weight=c['w']) for c in cc]
                 ).to_csv(f"{a.out}/case_table_nps.csv", index=False)
    np.savez_compressed(f"{a.out}/case_raw.npz", **raw)
    zcs = np.array([r["zcorr"] for r in res], float)
    summ["z_corr_detrended_roi_lag1_5"] = dict(mean=np.nanmean(zcs, 0).tolist(), n_cases=int(np.isfinite(zcs).any(1).sum()),
                                               ci95=[[float(np.nanpercentile(np.array([np.nanmean(zcs[rng.integers(0, len(zcs), len(zcs))][:, k]) for _ in range(500)]), q)) for q in (2.5, 97.5)] for k in range(5)],
                                               note="Pearson r of detrended ROI residuals between slice z and z+k (includes residual anatomy, so an upper bound for noise z-correlation)")
    summ["control_white"] = white_noise_control(np.random.default_rng(SEED + 1))
    summ["control_correlated_a0.25"] = white_noise_control(np.random.default_rng(SEED + 2), a=0.25)
    if a.with_phantom:
        log("phantom ...")
        summ["phantom"] = run_phantom(a.out)
    summ["meta"] = dict(seed=SEED, roi_px=core.ROI, pad=core.PAD, detrend="2nd-order 2D polynomial (6 coefficients)",
                        slices_per_case=N_SLICES, rois_per_slice=ROIS_PER_SLICE, max_rois_per_case=MAX_ROIS_CASE,
                        z_range_fraction=[0.25, 0.85], soft_hu=list(core.SOFT), narrow_hu=list(core.SOFT_NARROW),
                        n_sample=len(sel), runtime_s=time.time() - t0)
    json.dump(summ, open(f"{a.out}/nps_summary.json", "w"), indent=1)
    log("wrote nps_summary.json")
