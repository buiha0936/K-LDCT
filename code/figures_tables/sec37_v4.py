# NOTE (release): private absolute paths were replaced by placeholders in CAPITALS (KLDCT_ROOT, NIFTI_DIR, WORK_DIR, ...).
# Set them to your own directories (see README, section 'Path placeholders'). Needs image data that are NOT released unless stated.
"""Section 3.7 / Table 5 / %per cm / block dependence, run for two states (20261221 = old, 20261222 = new, n = 2100 after replacing 2 cases).
Usage: python -I sec37_v4.py WS OUT_JSON.   Same code for both states, so differences are data only. No case codes in outputs.
OLS + HC3 written in numpy (statsmodels not in env). Seed 20261221; Spearman CI bootstrap B = 1000 (fresh rng per model, R1_common.spearman_ci logic);
%/cm: ln y ~ Dw (cm), CI = HC3 b +/- 1.959964 SE, bootstrap B = 2000 (R2_pctcm logic)."""
import sys, json, numpy as np, pandas as pd
from scipy import stats
sys.dont_write_bytecode = True
WS, OUT = sys.argv[1], sys.argv[2]
SEED = 20261221; Z = 1.959964

def hc3(X, y):
    n, k = X.shape; XtXi = np.linalg.inv(X.T @ X); b = XtXi @ X.T @ y; e = y - X @ b
    h = np.einsum('ij,jk,ik->i', X, XtXi, X); w = (e / (1 - h)) ** 2
    V = XtXi @ (X.T * w) @ X @ XtXi; se = np.sqrt(np.diag(V))
    ss_res = (e ** 2).sum(); ss_tot = ((y - y.mean()) ** 2).sum(); r2 = 1 - ss_res / ss_tot
    return b, se, float(r2), float(1 - (1 - r2) * (n - 1) / (n - k))
def spearman_ci(x, y, rng, B=1000):
    n = len(x); rho, p = stats.spearmanr(x, y); out = np.empty(B)
    for s in range(0, B, 100):
        idx = rng.integers(0, n, (min(100, B - s), n))
        xr = stats.rankdata(x[idx], axis=1); yr = stats.rankdata(y[idx], axis=1)
        xr -= xr.mean(1, keepdims=True); yr -= yr.mean(1, keepdims=True)
        out[s:s + 100] = (xr * yr).sum(1) / np.sqrt((xr ** 2).sum(1) * (yr ** 2).sum(1))
    return float(rho), [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]
def model(x, y, c):
    """x = Dw (cm), y > 0, c = CTDIvol."""
    m = np.isfinite(x) & np.isfinite(y) & (y > 0) & np.isfinite(c); x = x[m]; y = y[m]; c = c[m]; n = len(x)
    rng = np.random.default_rng(SEED); rho, ci = spearman_ci(x, y, rng)
    lx, ly, lc = np.log(x), np.log(y), np.log(c)
    b, se, r2, _ = hc3(np.c_[np.ones(n), lx], ly)
    ba, sea, r2a, r2adj = hc3(np.c_[np.ones(n), lx, lc], ly)
    return dict(n=int(n), spearman_rho=rho, spearman_ci95=ci, loglog_slope=[float(b[1]), float(b[1] - Z * se[1]), float(b[1] + Z * se[1])], loglog_r2=r2,
                adj_dw=[float(ba[1]), float(ba[1] - Z * sea[1]), float(ba[1] + Z * sea[1])], adj_ctdi=[float(ba[2]), float(ba[2] - Z * sea[2]), float(ba[2] + Z * sea[2])],
                adj_r2=r2a, adj_r2_adjusted=r2adj, corr_lnDw_lnCTDI=float(np.corrcoef(lx, lc)[0, 1]))
def semilog(x, y, B=2000):
    m = np.isfinite(x) & np.isfinite(y) & (y > 0); x = x[m]; ly = np.log(y[m]); n = len(x)
    b, se, r2, _ = hc3(np.c_[np.ones(n), x], ly); b = b[1]; se = se[1]; pc = lambda v: float((np.exp(v) - 1) * 100)
    rng = np.random.default_rng(SEED); bs = np.empty(B)
    for i in range(B):
        k = rng.integers(0, n, n); bs[i] = np.polyfit(x[k], ly[k], 1)[0]
    return dict(n=int(n), b=float(b), r2=r2, pct_per_cm=pc(b), ci_hc3=[pc(b - Z * se), pc(b + Z * se)], ci_boot=[pc(np.percentile(bs, 2.5)), pc(np.percentile(bs, 97.5))],
                mu_eff_2b_cm1=float(2 * b), mu_eff_2b_ci_hc3=[float(2 * (b - Z * se)), float(2 * (b + Z * se))], mu_eff_2ln1p=float(2 * np.log1p(pc(b) / 100)))
def loglog_only(x, y):
    m = np.isfinite(x) & np.isfinite(y) & (y > 0); x = x[m]; y = y[m]; n = len(x)
    b, se, r2, _ = hc3(np.c_[np.ones(n), np.log(x)], np.log(y)); return dict(n=int(n), slope=float(b[1]), ci95=[float(b[1] - Z * se[1]), float(b[1] + Z * se[1])], r2=r2)

def run_state(sfx):
    r = lambda f, **k: pd.read_csv(f"{WS}/{f}", dtype={"code": str, "folder_code": str}, **k)
    D = r(f"03_dose_dw_per_case_{sfx}.csv")[["code", "Dw_avg_cm", "Dw_center_cm", "CTDIvol_mGy"]]
    P = r(f"03_phase2_cnr_per_case_{sfx}.csv").rename(columns={"folder_code": "code"})[["code", "sd_aorta_HU", "sd_lung_HU", "cnr", "tissue_snr_aorta", "tissue_snr_lung"]]
    Fl = r(f"03_phase2_cnr_postbm3d_per_case_{sfx}.csv").rename(columns={"folder_code": "code"})[["code", "flags"]]
    T = r(f"02c_nps_case_table_{sfx}.csv")[["code", "sigma_resid"]]
    Nn = r(f"03_n2v_cnr_per_case_{sfx}.csv"); Np = r(f"03_n2v_nps_per_case_{sfx}.csv")[["code", "sigma_pre", "sigma_bm3d", "sigma_n2v_std", "sigma_n2v_pd2"]]
    d = D.merge(P, on="code").merge(Fl, on="code", how="left").merge(T, on="code", how="left").merge(Nn.drop(columns=["flags"]), on="code", how="left").merge(Np, on="code", how="left")
    assert len(d) == 2100 and d.code.is_unique
    d["snr_aorta_abs"] = d.tissue_snr_aorta.abs(); d["snr_lung_abs"] = d.tissue_snr_lung.abs()
    flag = d["flags"].fillna("").str.contains("LUNG_MEAN_IMPLAUSIBLE").values
    A = lambda c: d[c].values.astype(float)
    out = dict(n_flagged=int(flag.sum()), n_cases=int(len(d)))
    # (1) section 3.7: aorta sigma, NPS sigma (full length) x Dw x {all, excl}
    full = {"aorta_sigma": A("sd_aorta_HU"), "nps_resid_sd": A("sigma_resid")}
    sec = {}
    for nm, y in full.items():
        for xn in ["Dw_avg_cm", "Dw_center_cm"]:
            for tag, mk in [("old_all", np.ones(len(d), bool)), ("new_excl_flag", ~flag)]:
                sec[f"{nm}|{xn}|{tag}"] = model(A(xn)[mk], y[mk], A("CTDIvol_mGy")[mk])
    out["sec37"] = sec
    # (2) Table 5 rows (Dw_avg, flagged case excluded; NPS also excluded here, as in the manuscript n = 2098)
    t5 = {}
    rows = {"sigma_aorta_full": A("sd_aorta_HU"), "sigma_lung_full": A("sd_lung_HU"), "cnr_full": A("cnr"), "snr_aorta_abs_full": A("snr_aorta_abs"), "snr_lung_abs_full": A("snr_lung_abs"), "nps_resid_sd_full": A("sigma_resid")}
    for nm, y in rows.items():
        for xn in ["Dw_avg_cm", "Dw_center_cm"]:
            if nm == "cnr_full" or "snr" in nm:   # CNR negative? keep as stored; log requires y>0
                pass
            mk = ~flag
            if nm in ("cnr_full",):
                yy = y.copy(); yy[~(yy > 0)] = np.nan
            else: yy = y
            e = model(A(xn)[mk], yy[mk], A("CTDIvol_mGy")[mk]); e["rho_check_with_spearman_on_raw"] = None
            t5[f"{nm}|{xn}"] = e
    out["table5_excl_flag"] = t5
    # (3) % per cm and mu_eff
    pc = {}
    for nm, y in full.items():
        for xn in ["Dw_avg_cm", "Dw_center_cm"]:
            for tag, mk in [("all_n2100", np.ones(len(d), bool)), ("excl_flag", ~flag)]:
                pc[f"{nm}|{xn}|{tag}"] = semilog(A(xn)[mk], y[mk])
    out["pct_per_cm"] = pc
    # (4) 21-slice block (flag excluded): original / BM3D / N2V std / pd2
    blk = {"sd_aorta": ["sd_aorta_pre", "sd_aorta_post_bm3d", "sd_aorta_n2v_std", "sd_aorta_n2v_pd2"], "sd_lung": ["sd_lung_pre", "sd_lung_post_bm3d", "sd_lung_n2v_std", "sd_lung_n2v_pd2"],
           "cnr": ["cnr_pre", "cnr_post_bm3d", "cnr_n2v_std", "cnr_n2v_pd2"], "nps_sigma": ["sigma_pre", "sigma_bm3d", "sigma_n2v_std", "sigma_n2v_pd2"],
           "snr_aorta_abs": ["snr_aorta_pre", "snr_aorta_post_bm3d", "snr_aorta_n2v_std", "snr_aorta_n2v_pd2"], "snr_lung_abs": ["snr_lung_abs_pre", "snr_lung_abs_post_bm3d", "snr_lung_abs_n2v_std", "snr_lung_abs_n2v_pd2"]}
    tags = ["original", "bm3d", "n2v_std", "n2v_pd2"]; bl = {}; mk = ~flag; x = A("Dw_avg_cm")
    for mn, cols in blk.items():
        for tg, c in zip(tags, cols):
            y = np.abs(A(c)) if mn.startswith("snr") else A(c).copy()
            if mn == "cnr": y = np.where(y > 0, y, np.nan)
            e = model(x[mk], y[mk], A("CTDIvol_mGy")[mk]); bl[f"{mn}|{tg}"] = e
    out["block21_excl_flag"] = bl
    # (5) ratio sigma after / before: per-case summary, regression of ln(ratio) on ln Dw
    rt = {}
    for mn, cols in [("sd_aorta", blk["sd_aorta"]), ("sd_lung", blk["sd_lung"]), ("nps_sigma", blk["nps_sigma"])]:
        pre = A(cols[0])
        for tg, c in zip(tags[1:], cols[1:]):
            ratio = A(c) / pre; m = mk & np.isfinite(ratio) & (ratio > 0)
            ll = loglog_only(x[m], ratio[m]); rt[f"{mn}|{tg}"] = dict(n=int(m.sum()), mean=float(ratio[m].mean()), sd=float(ratio[m].std(ddof=1)), median=float(np.median(ratio[m])), loglog_slope_of_ratio=ll["slope"], ci95=ll["ci95"], r2=ll["r2"])
    out["ratio_after_over_before_block21"] = rt
    # (5b) Table 3 style descriptives of the 21-slice block (flag excluded): mean, SD
    t3 = {}
    for mn, cols in [("sigma_aorta", blk["sd_aorta"]), ("sigma_lung", blk["sd_lung"]), ("cnr", blk["cnr"]), ("nps_sigma", blk["nps_sigma"]),
                     ("mu_aorta", ["mu_aorta_pre", "mu_aorta_post_bm3d", "mu_aorta_n2v_std", "mu_aorta_n2v_pd2"]), ("mu_lung", ["mu_lung_pre", "mu_lung_post_bm3d", "mu_lung_n2v_std", "mu_lung_n2v_pd2"])]:
        for tg, c in zip(tags, cols):
            v = A(c)[mk]; v = v[np.isfinite(v)]; t3[f"{mn}|{tg}"] = dict(n=int(v.size), mean=float(v.mean()), sd=float(v.std(ddof=1)))
    out["table3_block21_excl_flag"] = t3
    # (6) effective mu: also for block metrics? no. Dw & CTDIvol summary
    out["ctdivol_dwavg_pearson_r"] = float(np.corrcoef(A("CTDIvol_mGy"), A("Dw_avg_cm"))[0, 1])
    return out

R = dict(created="2026-12-22", seed=SEED, spearman_boot_B=1000, pctcm_boot_B=2000, ols="HC3 (numpy), CI = coef +/- 1.959964 SE; semilog CI via exp", wild_bootstrap="not used in Section 3.7 (see 03_replace2_recompute_20261222.json wild_new, B = 1999 seed 20261221 for the Section 3.6 breakpoint tests)")
R["state_20261221_old"] = run_state("20261221"); R["state_20261222_new"] = run_state("20261222")
json.dump(R, open(OUT, "w"), indent=1, ensure_ascii=False)
print("done")
