# NOTE (release): private absolute paths were replaced by placeholders in CAPITALS (KLDCT_ROOT, NIFTI_DIR, WORK_DIR, ...).
# Set them to your own directories (see README, section 'Path placeholders'). Needs image data that are NOT released unless stated.
"""Build 02_metrics_v3.json, 02b_stats_v3.json (n=2100 after replacing the two carina-failure codes, 22/12/2026) and a rounded old/new table (table_rows json). No case codes."""
import json, sys
WS = sys.argv[1]
L = lambda f: json.load(open(f"{WS}/{f}", encoding="utf8"))
rec = L("03_replace2_recompute_20261222.json"); cmp_ = L("03_replace2_compare_20261222.json"); chg = L("03_replace2_changes_20261222.json")
add = dict(created="2026-12-22", note="n=2100; the two carina-failure codes replaced by the two bosung2 cases (option 1); Dw,carina valid 2100/2100 (rule AB). 'old' = 20261221 state (Dw,carina n=2098). No case codes.",
           dose_dw_stats=L("03_dose_dw_stats_20261222.json"), recompute=rec, compare=cmp_, changes_at_rounding=chg,
           R1_breakpoint=L("R1_breakpoint_20261222.json"), R1_noise_vs_dw=L("R1_noise_vs_dw_20261222.json"), R1_nps_band=L("R1_nps_band_20261222.json"), R1_descr=L("R1_descr_20261222.json"),
           cnr_summary=L("cnr_summary_20261222.json"), cnr_postbm3d_summary=L("cnr_postbm3d_summary_20261222.json"), nps_all2100=L("03_phase2_nps_all2100_20261222.json"), n2v=L("03_n2v_metrics_20261222.json"),
           steps="03_replace2_steps.csv", per_case_anon="03_replace2_per_case.csv", maskqc="03_replace2_maskqc.csv")
m = L("02_metrics_v2.json"); m["meta_v3"] = dict(created="2026-12-22", n=2100, source="03_replace2_build_v3.py", previous="02_metrics_v2.json (kept)"); m["replace2_20261222"] = add
m["apex_AB_v3"] = dict(flags=rec["flags"], desc=rec["desc"]["new_n2100"], agreement=rec["agreement_meanz_minus_Dwcarina"]["new_n2100"])
json.dump(m, open(f"{WS}/02_metrics_v3.json", "w", encoding="utf8"), indent=1, ensure_ascii=False)
s = L("02b_stats_v2.json"); s["meta_v3"] = m["meta_v3"]
s["apex_AB_v3"] = dict(carina_all2100=rec["desc"]["new_n2100"]["Dw_carina_cm"], pooled=rec["pooled_new"], wild=rec["wild_new"], flags=rec["flags"])
s["dose_dw_v3"] = add["dose_dw_stats"]; s["replace2_compare"] = cmp_
json.dump(s, open(f"{WS}/02b_stats_v3.json", "w", encoding="utf8"), indent=1, ensure_ascii=False)
def r(x): return None if x is None else (round(x, 3) if abs(x) < 10 else round(x, 2))
rows = []
for k in ["Dw_carina_cm", "SSDE_Dwcarina_mGy"]:
    for st in ["mean", "sd", "median", "q1", "q3", "min", "max", "n"]:
        rows.append((f"{k}.{st}", r(rec["desc"]["old_S1_n2098"][k][st]), r(rec["desc"]["new_n2100"][k][st])))
for st in ["n", "bias", "sd", "pct_bias"]:
    rows.append((f"BA meanz-Dwcarina.{st}", r(rec["agreement_meanz_minus_Dwcarina"]["old_S1_n2098"][st]), r(rec["agreement_meanz_minus_Dwcarina"]["new_n2100"][st])))
for lo, hi in [("old_S1_n2098", "new_n2100")]:
    pass
for t in ["CTDIvol_mGy~Dw_carina_cm", "DLP_mGycm~Dw_carina_cm", "SSDE_meanz_mGy~Dw_carina_cm", "ED_mSv~Dw_carina_cm"]:
    o, n = rec["pooled_old"][t], rec["pooled_new"][t]
    for nm, f in [("n", lambda d: d["corr"]["n"]), ("pearson_r", lambda d: d["corr"]["pearson_r"]), ("pearson_ci_lo", lambda d: d["corr"]["pearson_ci95"][0]), ("pearson_ci_hi", lambda d: d["corr"]["pearson_ci95"][1]),
                  ("spearman_rho", lambda d: d["corr"]["spearman_rho"]), ("lin_slope", lambda d: d["reg"]["linear"]["slope"]), ("lin_r2", lambda d: d["reg"]["linear"]["r2"]),
                  ("log_pct_per_cm", lambda d: d["reg"]["loglinear"]["pct_per_cm"]), ("bp_cm", lambda d: d["bp"]["breakpoint"]), ("bp_supF", lambda d: d["bp"]["supF"]), ("bp_p_boot_iid", lambda d: d["bp"]["p_boot"]), ("bp_dBIC", lambda d: d["bp"]["delta_BIC_seg_minus_lin"]),
                  ("bp_slope_left", lambda d: d["bp"]["slope_left"]), ("bp_slope_right", lambda d: d["bp"]["slope_right"])]:
        try: rows.append((f"{t}.{nm}", r(f(o)), r(f(n))))
        except Exception as e: pass
for t, o in rec["wild_old"].items():
    n = rec["wild_new"][t]
    for nm in ["n", "breakpoint", "supF", "p_wild", "p_iid", "delta_BIC_seg_minus_lin", "slope_left", "slope_right"]:
        rows.append((f"WILD {t}.{nm}", r(o[nm]), r(n[nm])))
for k in ["n_split_AB", "n_nosplit_AB", "stored_63p1125_115", "ms_62p5_115", "rederived_AB"]:
    rows.append(("flags." + k, "see 03_apex_AB_recompute.json" if False else None, rec["flags"][k]))
json.dump([dict(item=a, old=b, new=c, changed=(b != c)) for a, b, c in rows], open(f"{WS}/03_replace2_table_rows_20261222.json", "w"), indent=1)
print(len(rows), sum(1 for a, b, c in rows if b != c))
for a, b, c in rows:
    if b != c: print(a, b, c)
