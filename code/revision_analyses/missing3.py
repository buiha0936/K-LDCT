# NOTE (release): private absolute paths were replaced by placeholders in CAPITALS (KLDCT_ROOT, NIFTI_DIR, WORK_DIR, ...).
# Set them to your own directories (see README, section 'Path placeholders'). Needs image data that are NOT released unless stated.
"""v9 missing3: lag-1 CI, CTDIvol coefficient at 95 mA, BM3D bootstrap CI, denoised NPS 1D figure.
Usage: python -I -X utf8 missing3.py WS NPS_JSONL OUT_JSON.  CPU only, numpy.  Seed 20261222 (fresh rng per quantity)."""
import sys, json, numpy as np, pandas as pd
sys.dont_write_bytecode = True
WS, JL, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
SEED = 20261222; Z = 1.959964; B = 5000
rd = lambda f: pd.read_csv(f"{WS}/{f}", dtype={"code": str, "folder_code": str})
def boot_mean(v, rng, B=B):
    n = len(v); out = np.empty(B)
    for s in range(0, B, 500):
        idx = rng.integers(0, n, (min(500, B - s), n)); out[s:s+500] = v[idx].mean(1)
    return out
def ci(a): return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
res = dict(created="2026-12-22", seed=SEED, B=B, bootstrap="percentile, resampling cases (one scan per patient), 2100-case cohort state 20261222")

# ---- 1. lag-1 CI
lag = {}
for tag, f in [("single_slice", "02c_nps_case_table_20261222.csv")]:
    t = rd(f); t = t[t.lag1_x.notna() & t.lag1_y.notna()]
    x = t.lag1_x.values; y = t.lag1_y.values; n = len(x)
    rng = np.random.default_rng(SEED); idx_all = None
    bx = np.empty(B); by = np.empty(B); bd = np.empty(B)
    for s in range(0, B, 500):
        idx = rng.integers(0, n, (min(500, B - s), n)); bx[s:s+500] = x[idx].mean(1); by[s:s+500] = y[idx].mean(1); bd[s:s+500] = (x[idx] - y[idx]).mean(1)
    lag[tag] = dict(n=int(n), x_mean=float(x.mean()), x_sd=float(x.std(ddof=1)), x_ci95=ci(bx), y_mean=float(y.mean()), y_sd=float(y.std(ddof=1)), y_ci95=ci(by),
                    diff_x_minus_y_mean=float((x - y).mean()), diff_ci95=ci(bd), n_cases_x_gt_y=int((x > y).sum()), frac_x_gt_y=float((x > y).mean()))
res["item1_lag1"] = lag

# ---- 2. CTDIvol coefficient
def hc3(X, y):
    n, k = X.shape; XtXi = np.linalg.inv(X.T @ X); b = XtXi @ X.T @ y; e = y - X @ b
    h = np.einsum('ij,jk,ik->i', X, XtXi, X); w = (e / (1 - h)) ** 2
    V = XtXi @ (X.T * w) @ X @ XtXi; se = np.sqrt(np.diag(V)); r2 = 1 - (e**2).sum() / ((y - y.mean())**2).sum()
    return b, se, float(r2), float(1 - (1 - r2) * (n - 1) / (n - k))
def fit(dw, y, c):
    m = np.isfinite(dw) & np.isfinite(y) & (y > 0) & np.isfinite(c); dw, y, c = dw[m], y[m], c[m]; n = len(dw)
    b, se, r2, r2a = hc3(np.c_[np.ones(n), np.log(dw), np.log(c)], np.log(y))
    return dict(n=int(n), n_distinct_ctdivol=int(len(np.unique(c))), ctdi_coef=float(b[2]), ctdi_ci95_hc3=[float(b[2]-Z*se[2]), float(b[2]+Z*se[2])], ctdi_se=float(se[2]),
                dw_coef=float(b[1]), dw_ci95_hc3=[float(b[1]-Z*se[1]), float(b[1]+Z*se[1])], r2=r2, adj_r2=r2a, corr_lnDw_lnCTDI=float(np.corrcoef(np.log(dw), np.log(c))[0, 1]))
D = rd("03_dose_dw_per_case_20261222.csv")[["code", "Dw_avg_cm", "CTDIvol_mGy", "mA"]]
P = rd("03_phase2_cnr_per_case_20261222.csv").rename(columns={"folder_code": "code"})[["code", "sd_aorta_HU"]]
Fl = rd("03_phase2_cnr_postbm3d_per_case_20261222.csv").rename(columns={"folder_code": "code"})[["code", "flags"]]
T = rd("02c_nps_case_table_20261222.csv")[["code", "sigma_resid"]]
d = D.merge(P, on="code").merge(Fl, on="code", how="left").merge(T, on="code", how="left"); assert len(d) == 2100
flag = d["flags"].fillna("").str.contains("LUNG_MEAN_IMPLAUSIBLE").values
res["item2_ctdivol_coef"] = dict(n_flagged_excluded=int(flag.sum()),
    mA_levels=d.groupby(["mA", "CTDIvol_mGy"]).size().reset_index(name="n").assign(mA=lambda z: z.mA.astype(float), CTDIvol_mGy=lambda z: z.CTDIvol_mGy.astype(float)).to_dict("records"))
for nm, col in [("aorta_sigma", "sd_aorta_HU"), ("nps_resid_sd", "sigma_resid")]:
    A = lambda c: d[c].values.astype(float)
    ok = ~flag
    allr = fit(A("Dw_avg_cm")[ok], A(col)[ok], A("CTDIvol_mGy")[ok])
    m95 = ok & (A("mA") == 95)
    r95 = fit(A("Dw_avg_cm")[m95], A(col)[m95], A("CTDIvol_mGy")[m95])
    # also with 95 mA, flagged included (sensitivity) not needed; add level-specific counts and ratio of mean sigma between the two levels
    lv = {}
    for L in (2.77, 2.98):
        mm = m95 & np.isclose(A("CTDIvol_mGy"), L); lv[str(L)] = dict(n=int(mm.sum()), mean_sigma=float(A(col)[mm & np.isfinite(A(col))].mean()), mean_Dw=float(A("Dw_avg_cm")[mm].mean()))
    res["item2_ctdivol_coef"][nm] = dict(all_cases=allr, only_95mA=r95, levels_in_95mA=lv)
res["item2_ctdivol_coef"]["note_ctdivol_ratio_95mA_levels"] = float(np.log(2.98 / 2.77))

# ---- 3. BM3D bootstrap CI
C = rd("03_n2v_cnr_per_case_20261222.csv")
fl = C["flags"].fillna("").str.contains("LUNG_MEAN_IMPLAUSIBLE").values
Np = rd("03_n2v_nps_per_case_20261222.csv")
flag_codes = set(C.code[fl]); Np = Np[~Np.code.isin(flag_codes)].reset_index(drop=True)  # 2097 cases, as in Table 3
bm = {}
def paired(a, b, name, rel=False, seed_off=0):
    m = np.isfinite(a) & np.isfinite(b); a = a[m]; b = b[m]; dif = b - a
    bs = boot_mean(dif, np.random.default_rng(SEED + seed_off))
    r = dict(n=int(m.sum()), pre_mean=float(a.mean()), pre_sd=float(a.std(ddof=1)), post_mean=float(b.mean()), post_sd=float(b.std(ddof=1)),
             diff_mean=float(dif.mean()), diff_sd=float(dif.std(ddof=1)), diff_ci95_boot=ci(bs), diff_ci95_normal_sd_over_sqrt_n=[float(dif.mean()-Z*dif.std(ddof=1)/np.sqrt(len(dif))), float(dif.mean()+Z*dif.std(ddof=1)/np.sqrt(len(dif)))])
    if rel:
        rt = b / a; rr = np.isfinite(rt); r["ratio_mean"] = float(rt[rr].mean()); r["ratio_sd"] = float(rt[rr].std(ddof=1)); r["ratio_ci95_boot"] = ci(boot_mean(rt[rr], np.random.default_rng(SEED + seed_off + 1)))
    bm[name] = r
cp = C.cnr_pre_bm3d.values.astype(float); cb = C.cnr_post_bm3d.values.astype(float)
paired(cp, cb, "cnr_bm3d_minus_original_all", rel=True, seed_off=10)
paired(np.where(fl, np.nan, cp), np.where(fl, np.nan, cb), "cnr_bm3d_minus_original_excl_flag", rel=True, seed_off=20)
paired(Np.f_mean_pre.values.astype(float), Np.f_mean_bm3d.values.astype(float), "f_mean_bm3d_minus_original", seed_off=30)
paired(Np.f_mean_pre.values.astype(float), Np.f_mean_n2v_std.values.astype(float), "f_mean_n2v_std_minus_original", seed_off=40)
paired(Np.f_mean_pre.values.astype(float), Np.f_mean_n2v_pd2.values.astype(float), "f_mean_n2v_pd2_minus_original", seed_off=50)
paired(C.mu_aorta_pre.values.astype(float), C.mu_aorta_n2v_pd2.values.astype(float), "aortic_mean_HU_pd2_minus_original", seed_off=60)
paired(C.mu_aorta_pre.values.astype(float), C.mu_aorta_n2v_std.values.astype(float), "aortic_mean_HU_n2v_std_minus_original", seed_off=70)
paired(C.mu_aorta_pre_bm3d.values.astype(float) if "mu_aorta_pre_bm3d" in C else C.mu_aorta_pre.values.astype(float), C.mu_aorta_post_bm3d.values.astype(float), "aortic_mean_HU_bm3d_minus_original", seed_off=80)
res["item3_bm3d"] = bm

# ---- 4. NPS 1D curves from stored per-case 1D NPS (same ROI coordinates, single-slice estimator)
FG = np.linspace(0, 0.5, 23); cur = {k: [] for k in ("pre", "n2v_std", "n2v_pd2", "bm3d")}; px = []
for l in open(JL):
    r = json.loads(l)
    if "error" in r: continue
    if any(k in r and "nps1d" not in r[k] for k in cur): continue
    ok_all = all(k in r and "nps1d" in r[k] for k in cur)
    for k in cur:
        if k in r and "nps1d" in r[k]: cur[k].append((r["code"], r[k]["nps1d"]))
codes_bm = set(c for c, _ in cur["bm3d"])
rng = np.random.default_rng(SEED + 100); curves = {}
common = sorted(set(c for c, _ in cur["pre"]) - flag_codes & set.intersection(*[set(c for c, _ in v) for v in cur.values()]))
for k, v in cur.items():
    dct = dict(v); M = np.array([dct[c] for c in common]); n = len(M)
    bs = np.empty((2000, M.shape[1]))
    for i in range(2000): bs[i] = M[rng.integers(0, n, n)].mean(0)
    curves[k] = dict(n=int(n), f=FG.tolist(), mean=M.mean(0).tolist(), lo=np.percentile(bs, 2.5, axis=0).tolist(), hi=np.percentile(bs, 97.5, axis=0).tolist(),
                     f_peak_of_mean_curve=float(FG[1:][np.argmax(M.mean(0)[1:])]), value_at_peak=float(M.mean(0)[1:].max()),
                     value_at_0p5=float(M.mean(0)[-1]), area_ratio_to_pre=None)
for k in curves: curves[k]["area_ratio_to_pre"] = float(np.sum(curves[k]["mean"]) / np.sum(curves["pre"]["mean"]))
res["item4_nps1d"] = dict(n_common_cases=len(common), grid_cycles_per_mm=FG.tolist(), curves=curves,
    ratio_at_f={k: {f"{FG[i]:.3f}": float(curves[k]["mean"][i] / curves["pre"]["mean"][i]) for i in (3, 6, 10, 16, 22)} for k in ("n2v_std", "n2v_pd2", "bm3d")},
    note="mean over cases of per-case radial 1D NPS (HU^2 mm^2), 23 points 0..0.5 cycles/mm; only cases with all four methods; grid stops at 0.5 (Nyquist 0.485-0.883, median 0.711)")
json.dump(res, open(OUT, "w"), indent=1)
print("ok")
