# NOTE (release): private absolute paths were replaced by placeholders in CAPITALS (KLDCT_ROOT, NIFTI_DIR, WORK_DIR, ...).
# Set them to your own directories (see README, section 'Path placeholders'). Needs image data that are NOT released unless stated.
"""Assemble WS/02c_nps.json from pulled nps files (local, stdlib only)."""
import json, os, csv, sys
WS = "WORKSPACE_DIR"
P = f"{WS}/_pull/b2c_nps"
S = json.load(open(f"{P}/nps_summary.json"))
ph = json.load(open(f"{P}/phantom_summary.json"))
strict = json.load(open(f"{P}/strict_v2/nps_summary.json")) if os.path.exists(f"{P}/strict_v2/nps_summary.json") else None
samp = list(csv.DictReader(open(f"{P}/sample_list.csv")))
cases = list(csv.DictReader(open(f"{P}/case_table_nps.csv")))
strata = {}
for r in samp:
    strata.setdefault(r["stratum"], dict(N=int(r["stratum_N"]), n_sampled=0, n_with_rois=0))
    strata[r["stratum"]]["n_sampled"] += 1
inc = {c["subject_id"] for c in cases}
for r in samp:
    if r["subject_id"] in inc:
        strata[r["stratum"]]["n_with_rois"] += 1


def head(x):
    g = lambda d: dict(mean=round(d["mean"], 4), ci95=[round(d["ci95"][0], 4), round(d["ci95"][1], 4)])
    return dict(n_cases=x["n_cases"], n_rois=x["n_rois"],
                f_peak_mean_of_cases=dict(mean=round(x["f_peak_cycles_per_mm"]["mean"], 4), sd=round(x["f_peak_cycles_per_mm"]["sd"], 4),
                                          ci95=[round(v, 4) for v in x["f_peak_cycles_per_mm"]["ci95"]],
                                          f_peak_of_cohort_mean_curve=round(x["f_peak_cycles_per_mm"]["of_mean_curve"], 4)),
                f_mean=dict(mean=round(x["f_mean_cycles_per_mm"]["mean"], 4), sd=round(x["f_mean_cycles_per_mm"]["sd"], 4),
                            ci95=[round(v, 4) for v in x["f_mean_cycles_per_mm"]["ci95"]]),
                lag1_x=g(x["lag_x"]["lag1"]), lag2_x=g(x["lag_x"]["lag2"]), lag3_x=g(x["lag_x"]["lag3"]), lag4_x=g(x["lag_x"]["lag4"]),
                lag1_y=g(x["lag_y"]["lag1"]), lag2_y=g(x["lag_y"]["lag2"]), lag3_y=g(x["lag_y"]["lag3"]), lag4_y=g(x["lag_y"]["lag4"]),
                sigma_roi_hu=dict(mean=round(x["sigma_resid_hu"]["mean"], 2), sd=round(x["sigma_resid_hu"]["sd"], 2)),
                integral_nps_over_variance=x["integral_check_ratio_int_nps_over_var"],
                nps_peak_value_hu2mm2=round(x["nps_peak_value_hu2mm2"], 1))


out = dict(
    description="Noise power spectrum and autocorrelation measured on K-LDCT (LUNG kernel, 1.25 mm) soft-tissue ROIs; see 02c_methods.md",
    protocol=S["meta"], axis_convention="x = array axis 0 = left-right (image columns), y = array axis 1 = anterior-posterior (image rows); lag in pixels",
    sample=dict(n_sampled=len(samp), strata=strata, n_cases_with_ge5_rois=len(cases), sample_list_file="02c_nps_sample_list.csv"),
    headline={k: head(S[k]) for k in S if k in ("all", "soft", "diff3", "diff4", "all_px0703", "diff4_px0703", "diff3_px0703", "soft_px0703", "all_post", "all_cen", "all_ant", "diff4_post", "diff4_cen", "diff4_ant")},
    headline_strict_original_limits=({k: head(strict[k]) for k in ("all", "diff3", "diff4") if k in strict} if strict else None),
    full={k: S[k] for k in S if isinstance(S[k], dict) and "nps1d_mean" in S[k]},
    z_corr_detrended_roi_lag1_5=S["z_corr_detrended_roi_lag1_5"],
    controls=dict(white=S["control_white"], correlated_a0_25=S["control_correlated_a0.25"]),
    phantom=ph,
)
json.dump(out, open(f"{WS}/02c_nps.json", "w"), indent=1)
print("wrote 02c_nps.json", {k: v["lag1_x"]["mean"] for k, v in out["headline"].items()})
