# NOTE (release): private absolute paths were replaced by placeholders in CAPITALS (KLDCT_ROOT, NIFTI_DIR, WORK_DIR, ...).
# Set them to your own directories (see README, section 'Path placeholders'). Needs image data that are NOT released unless stated.
"""Recompute Dw,carina-dependent numbers after apex rule AB (case 1 changes carina slice 205 -> 163, status split -> no_split).
Usage: python -I 03_apex_AB_recompute.py WS PRIVATE_DIR CASECODE DW163 [--quick]
 WS = research_workspace; PRIVATE_DIR holds apex_all.csv (not in WS); CASECODE = internal code of case 1 (never written to outputs).
Baseline (old data) is re-run with the same code/seed and the RNG state before each carina-related bootstrap is stored, then the
new data are run from the same RNG state, so differences are due to the data only (other tests keep their stored values)."""
import sys, json, numpy as np, pandas as pd
from scipy import stats
WS, PRIV, CODE, DW163 = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
QUICK = '--quick' in sys.argv
A_, B_ = 3.704369, 0.03671937
D0 = pd.read_csv(WS + "/03_dose_dw_per_case_20261221.csv", dtype={"code": str})
assert len(D0) == 2100 and D0.code.is_unique
i1 = int(np.where(D0.code == CODE)[0][0])
# ---- scenario data
D_new = D0.copy(); D_new.loc[i1, ["Dw_carina_cm", "SSDE_Dwcarina_mGy"]] = np.nan            # S1: no_split excluded (as the other no_split case)
D_inc = D0.copy(); D_inc.loc[i1, "Dw_carina_cm"] = DW163
D_inc.loc[i1, "SSDE_Dwcarina_mGy"] = D0.loc[i1, "CTDIvol_mGy"] * A_ * np.exp(-B_ * DW163)    # S2: lower-bound value kept
ssde163 = float(D0.loc[i1, "CTDIvol_mGy"] * A_ * np.exp(-B_ * DW163))
def desc(a):
    a = np.asarray(a, float); a = a[~np.isnan(a)]; q = np.percentile(a, [25, 50, 75])
    return dict(n=int(a.size), mean=float(a.mean()), sd=float(a.std(ddof=1)), median=float(q[1]), q1=float(q[0]), q3=float(q[2]), min=float(a.min()), max=float(a.max()))
def ba(D, comp):
    m = D[comp].notna(); d = (D.SSDE_meanz_mGy - D[comp])[m]; n = len(d); b = d.mean(); sd = d.std(ddof=1); se = sd / np.sqrt(n)
    return dict(n=int(n), bias=float(b), ci95=[float(b - 1.96 * se), float(b + 1.96 * se)], sd=float(sd), loa=[float(b - 1.96 * sd), float(b + 1.96 * sd)], pct_bias=float(b / D.loc[m, comp].mean() * 100), max_abs=float(d.abs().max()))
# ---- stats helpers (same definitions as scripts/dose_dw_pooled.py; HC3 implemented directly because statsmodels is not in env)
def ols(x, y):
    m = ~(np.isnan(x) | np.isnan(y)); x = x[m]; y = y[m]; n = len(x); X = np.c_[np.ones(n), x]
    XtXi = np.linalg.inv(X.T @ X); b = XtXi @ X.T @ y; e = y - X @ b; h = np.einsum('ij,jk,ik->i', X, XtXi, X)
    S = (X * (e / (1 - h))[:, None] ** 2).T @ X; V = XtXi @ S @ XtXi; se = np.sqrt(np.diag(V))
    r2 = 1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum(); sc = (e ** 2).sum() / (n - 2)
    return dict(n=int(n), intercept=float(b[0]), slope=float(b[1]), slope_ci95=[float(b[1] - 1.959964 * se[1]), float(b[1] + 1.959964 * se[1])], r2=float(r2), resid_sd=float(np.sqrt(sc)))
def reg(x, y):
    lin = ols(x, y); ll = ols(x, np.log(y)); s = ll["slope"]; c = ll["slope_ci95"]
    ll["pct_per_cm"] = float((np.exp(s) - 1) * 100); ll["pct_per_cm_ci95"] = [float((np.exp(c[0]) - 1) * 100), float((np.exp(c[1]) - 1) * 100)]
    return dict(linear=lin, loglinear=ll)
def corr(x, y, rng, B=2000):
    m = ~(np.isnan(x) | np.isnan(y)); x = x[m]; y = y[m]; n = len(x)
    r, p = stats.pearsonr(x, y); z = np.arctanh(r); se = 1 / np.sqrt(n - 3); rho, ps = stats.spearmanr(x, y); bs = []
    if not QUICK:
        for _ in range(B):
            i = rng.integers(0, n, n); bs.append(stats.spearmanr(x[i], y[i])[0])
    return dict(n=int(n), pearson_r=float(r), pearson_ci95=[float(np.tanh(z - 1.96 * se)), float(np.tanh(z + 1.96 * se))], spearman_rho=float(rho), spearman_ci95_boot=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))] if bs else None)
def hinge_fit(x, Ymat, grid):
    n = len(x); A0 = np.c_[np.ones(n), x]; P0 = A0 @ np.linalg.pinv(A0); rss0 = ((Ymat - P0 @ Ymat) ** 2).sum(0)
    best = np.full(Ymat.shape[1], np.inf); bc = np.zeros(Ymat.shape[1])
    for c in grid:
        A = np.c_[A0, np.maximum(x - c, 0)]; Q, _ = np.linalg.qr(A); R = Ymat - Q @ (Q.T @ Ymat); rss = (R ** 2).sum(0); u = rss < best; best[u] = rss[u]; bc[u] = c
    return rss0, best, bc
def bp(x, y, rng, B=999):
    m = ~(np.isnan(x) | np.isnan(y)); x = x[m]; y = y[m]; n = len(x); grid = np.quantile(x, np.linspace(0.1, 0.9, 81))
    rss0, rss1, c = hinge_fit(x, y[:, None], grid); rss0 = rss0[0]; rss1 = rss1[0]; c = c[0]; supF = (rss0 - rss1) / (rss1 / (n - 3))
    A0 = np.c_[np.ones(n), x]; b0 = np.linalg.lstsq(A0, y, rcond=None)[0]; fit0 = A0 @ b0; res0 = y - fit0
    idx = rng.integers(0, n, (B, n)); Yb = fit0[:, None] + res0[idx.T]; r0, r1, _ = hinge_fit(x, Yb, grid); sf = (r0 - r1) / (r1 / (n - 3))
    p = (1 + np.sum(sf >= supF)) / (B + 1); A = np.c_[A0, np.maximum(x - c, 0)]; b = np.linalg.lstsq(A, y, rcond=None)[0]; dbic = n * np.log(rss1 / rss0) + 2 * np.log(n)
    out = dict(n=int(n), supF=float(supF), breakpoint=float(c), p_boot=float(p), delta_BIC_seg_minus_lin=float(dbic), slope_left=float(b[1]), slope_right=float(b[1] + b[2]))
    if p < 0.05:
        fit1 = A @ b; res1 = y - fit1; i2 = rng.integers(0, n, (B, n)); Yb2 = fit1[:, None] + res1[i2.T]; _, _, cb = hinge_fit(x, Yb2, grid)
        out["breakpoint_ci95_boot"] = [float(np.percentile(cb, 2.5)), float(np.percentile(cb, 97.5))]
    return out
# ---- pooled script replay (seed 20261220, loop order avg, center, carina)
Y = ["CTDIvol_mGy", "DLP_mGycm", "SSDE_meanz_mGy", "ED_mSv"]; X = ["Dw_avg_cm", "Dw_center_cm", "Dw_carina_cm"]
def pooled(D, snaps=None, record=None):
    rng = np.random.default_rng(20261220); out = {}
    for xn in X:
        if snaps is not None and xn != "Dw_carina_cm": continue
        for yn in Y:
            key = f"{yn}~{xn}"
            if snaps is not None: rng.bit_generator.state = snaps[key]
            if record is not None: record[key] = rng.bit_generator.state
            o = dict(corr=corr(D[xn].values, D[yn].values, rng))
            if yn != "ED_mSv":
                o["reg"] = reg(D[xn].values, D[yn].values)
                if not QUICK: o["bp"] = bp(D[xn].values, D[yn].values, rng)
            out[key] = o
    return out
# ---- wild-bootstrap tests (R1_breakpoint_remaining4.py logic, seed 20261221)
def hinge(x, Y, grid):
    n = len(x); A0 = np.c_[np.ones(n), x]; Q0, _ = np.linalg.qr(A0); rss0 = ((Y - Q0 @ (Q0.T @ Y)) ** 2).sum(0)
    best = np.full(Y.shape[1], np.inf); bi = np.zeros(Y.shape[1], int)
    for i, c in enumerate(grid):
        Q, _ = np.linalg.qr(np.c_[A0, np.maximum(x - c, 0)]); r = ((Y - Q @ (Q.T @ Y)) ** 2).sum(0); u = r < best; best[u] = r[u]; bi[u] = i
    return rss0, best, bi
def run(D, xn, yn, rng, Bw=1999, Bi=999):
    m = D[xn].notna() & D[yn].notna(); x = D.loc[m, xn].values.astype(float); y = D.loc[m, yn].values.astype(float); n = len(x)
    grid = np.quantile(x, np.linspace(0.1, 0.9, 81)); r0, r1, bi = hinge(x, y[:, None], grid); F = ((r0 - r1) / (r1 / (n - 3)))[0]; i = int(bi[0]); tau = float(grid[i])
    A0 = np.c_[np.ones(n), x]; b0 = np.linalg.lstsq(A0, y, rcond=None)[0]; fit0 = A0 @ b0; res0 = y - fit0
    def boot(B, kind):
        out = []
        for s in range(0, B, 200):
            k = min(200, B - s)
            e = res0[:, None] * rng.choice([-1.0, 1.0], (n, k)) if kind == "wild" else res0[rng.integers(0, n, (n, k))]
            a0, a1, _ = hinge(x, fit0[:, None] + e, grid); out.append((a0 - a1) / (a1 / (n - 3)))
        return np.concatenate(out)
    pw = (1 + np.sum(boot(Bw, "wild") >= F)) / (Bw + 1); pi = (1 + np.sum(boot(Bi, "iid") >= F)) / (Bi + 1)
    A = np.c_[A0, np.maximum(x - tau, 0)]; b = np.linalg.lstsq(A, y, rcond=None)[0]; dbic = float(n * np.log(r1[0] / r0[0]) + 2 * np.log(n))
    o = dict(test=f"{yn}~{xn}", n=int(n), breakpoint=tau, grid_index=i, supF=float(F), p_wild=float(pw), p_iid=float(pi), delta_BIC_seg_minus_lin=dbic, slope_left=float(b[1]), slope_right=float(b[1] + b[2]),
             in_outer10pct_of_grid=bool(i < 8 or i > 72))
    if min(pw, pi) < 0.05:
        fit1 = A @ b; res1 = y - fit1; cb = []
        for s in range(0, 999, 200):
            k = min(200, 999 - s); _, _, bj = hinge(x, fit1[:, None] + res1[rng.integers(0, n, (n, k))], grid); cb.append(grid[bj])
        cb = np.concatenate(cb); o["breakpoint_ci95_boot"] = [float(np.percentile(cb, 2.5)), float(np.percentile(cb, 97.5))]
    o["supported_primary"] = bool(pw < 0.05 / 15 and dbic < 0 and not o["in_outer10pct_of_grid"]); return o
TESTS = [("SSDE_meanz_mGy", "Dw_avg_cm"), ("SSDE_meanz_mGy", "Dw_center_cm"), ("DLP_mGycm", "Dw_avg_cm"), ("DLP_mGycm", "Dw_carina_cm"), ("CTDIvol_mGy", "Dw_avg_cm"),
         ("CTDIvol_mGy", "Dw_center_cm"), ("CTDIvol_mGy", "Dw_carina_cm"), ("DLP_mGycm", "Dw_center_cm"), ("SSDE_meanz_mGy", "Dw_carina_cm")]
def wild_all(D, snaps=None, record=None):
    rng = np.random.default_rng(20261221); res = {}
    for yn, xn in TESTS:
        if snaps is not None and xn != "Dw_carina_cm": continue
        k = f"{yn}~{xn}"
        if snaps is not None: rng.bit_generator.state = snaps[k]
        if record is not None: record[k] = rng.bit_generator.state
        res[k] = run(D, xn, yn, rng)
    return res
R = {}
R["case1"] = dict(Dw_carina_old_cm=float(D0.loc[i1, "Dw_carina_cm"]), Dw_carina_new_cm=DW163, delta_cm=DW163 - float(D0.loc[i1, "Dw_carina_cm"]),
                  SSDE_Dwcarina_old_mGy=float(D0.loc[i1, "SSDE_Dwcarina_mGy"]), SSDE_Dwcarina_new_mGy=ssde163, CTDIvol_mGy=float(D0.loc[i1, "CTDIvol_mGy"]),
                  SSDE_meanz_mGy=float(D0.loc[i1, "SSDE_meanz_mGy"]), Dw_avg_cm=float(D0.loc[i1, "Dw_avg_cm"]), Dw_center_cm=float(D0.loc[i1, "Dw_center_cm"]))
R["desc"] = {k: {c: desc(D[c]) for c in ["Dw_carina_cm", "SSDE_Dwcarina_mGy"]} for k, D in [("old", D0), ("new_S1_excl", D_new), ("new_S2_incl_lowerbound", D_inc)]}
R["agreement_meanz_minus_Dwcarina"] = {k: ba(D, "SSDE_Dwcarina_mGy") for k, D in [("old", D0), ("new_S1_excl", D_new), ("new_S2_incl_lowerbound", D_inc)]}
snaps = {}; old_p = pooled(D0, record=snaps); new_p = pooled(D_new, snaps=snaps); inc_quick = None
R["pooled_old"] = {k: v for k, v in old_p.items() if k.endswith("Dw_carina_cm")}; R["pooled_new_S1"] = new_p
sv = json.load(open(WS + "/03_dose_dw_stats_20261221.json", encoding="utf8"))
chk = {}
for k in R["pooled_old"]:
    s = sv["correlation"]["all"][k]; o = R["pooled_old"][k]["corr"]
    chk[k] = dict(pearson_diff=abs(s["pearson_r"] - o["pearson_r"]), rho_ci_diff=None if o["spearman_ci95_boot"] is None else max(abs(a - b) for a, b in zip(s["spearman_ci95_boot"], o["spearman_ci95_boot"])))
    if "bp" in R["pooled_old"][k]:
        sb = sv["breakpoint"]["results"]["all"][k]; ob = R["pooled_old"][k]["bp"]; chk[k].update(bp_tau_stored=sb["breakpoint"], bp_tau_rerun=ob["breakpoint"], bp_p_stored=sb["p_boot"], bp_p_rerun=ob["p_boot"])
R["reproduction_check_pooled_vs_stored_20261221"] = chk
# S2 deterministic only (regression/Pearson)
R["pooled_S2_incl_lowerbound_deterministic"] = {f"{yn}~Dw_carina_cm": dict(pearson_r=float(stats.pearsonr(D_inc.Dw_carina_cm, D_inc[yn])[0]), reg=reg(D_inc.Dw_carina_cm.values, D_inc[yn].values)) for yn in Y[:3]}
if not QUICK:
    sn2 = {}; w_old = wild_all(D0, record=sn2); w_new = wild_all(D_new, snaps=sn2)
    st = json.load(open(WS + "/03_breakpoints_remaining4_20261221.json", encoding="utf8"))["tests"]
    R["wild_old_rerun"] = {k: v for k, v in w_old.items() if k.endswith("Dw_carina_cm")}; R["wild_new_S1"] = w_new
    R["reproduction_check_wild_vs_stored"] = {t["test"]: dict(stored_p_wild=t["p_wild"], rerun_p_wild=w_old[t["test"]]["p_wild"], stored_tau=t["breakpoint"], rerun_tau=w_old[t["test"]]["breakpoint"]) for t in st if t["test"] in w_old and t["test"].endswith("Dw_carina_cm")}
# ---- apex/flags from apex_all.csv (private dir)
a = pd.read_csv(PRIV + "/apex_all.csv", dtype={"code": str}); zz = a.zz
a["d_old"] = (a.lt_old - a.cz_old) * zz; a["d_AB"] = (a.lt_AB - a.cz_AB) * zz
sp_old = a.cs_old == "split"; sp_new = a.cs_AB == "split"
chg = a[(a.cz_old != a.cz_AB) | (a.cs_old != a.cs_AB)]
def fl(col, m, lo, hi): return int(((a.loc[m, col] < lo) | (a.loc[m, col] > hi)).sum())
q_old = np.percentile(a.loc[sp_old, "d_old"], [0.5, 99.5]); q_new = np.percentile(a.loc[sp_new, "d_AB"], [0.5, 99.5])
R["flags"] = dict(n_cases=int(len(a)), n_changed_carina_slice_or_status=int(len(chg)), n_split_old=int(sp_old.sum()), n_split_AB=int(sp_new.sum()), n_nosplit_AB=int((a.cs_AB == "no_split").sum()),
    window_old_percentile=[float(q_old[0]), float(q_old[1])], window_AB_percentile=[float(q_new[0]), float(q_new[1])],
    stored_63p1125_115=dict(old=fl("d_old", sp_old, 63.1125, 115.0), AB=fl("d_AB", sp_new, 63.1125, 115.0)),
    ms_62p5_115=dict(old=fl("d_old", sp_old, 62.5, 115.0), AB=fl("d_AB", sp_new, 62.5, 115.0)),
    rederived_AB=dict(AB=fl("d_AB", sp_new, q_new[0], q_new[1])),
    d_AB_summary=dict(median=float(a.loc[sp_new, "d_AB"].median()), q1=float(a.loc[sp_new, "d_AB"].quantile(.25)), q3=float(a.loc[sp_new, "d_AB"].quantile(.75)), min=float(a.loc[sp_new, "d_AB"].min()), max=float(a.loc[sp_new, "d_AB"].max())),
    d_old_summary=dict(median=float(a.loc[sp_old, "d_old"].median()), min=float(a.loc[sp_old, "d_old"].min()), max=float(a.loc[sp_old, "d_old"].max())),
    apex_shift_mm=dict(mean=float(((a.lt_old - a.lt_AB) * zz).mean()), sd=float(((a.lt_old - a.lt_AB) * zz).std(ddof=1)), median=float(((a.lt_old - a.lt_AB) * zz).median())))
R["dw_carina_cases_changed"] = int(len(chg))
R["meta"] = dict(note="case 1 = temporary index of the ten recent cases; no case codes in this file", seed_pooled=20261220, seed_wild=20261221, quick=QUICK,
                 S1="primary: case 1 becomes no_split, excluded from Dw,carina (n 2099 -> 2098), same rule as the other no_split case",
                 S2="sensitivity: case 1 kept with Dw at slice 163 (lower bound), n = 2099")
json.dump(R, open(WS + "/03_apex_AB_recompute.json", "w"), indent=1, ensure_ascii=False)
print("done", R["dw_carina_cases_changed"], R["flags"]["stored_63p1125_115"], R["flags"]["ms_62p5_115"], R["flags"]["rederived_AB"], R["flags"]["window_AB_percentile"])
