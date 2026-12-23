# NOTE (release): private absolute paths were replaced by placeholders in CAPITALS (KLDCT_ROOT, NIFTI_DIR, WORK_DIR, ...).
# Set them to your own directories (see README, section 'Path placeholders'). Needs image data that are NOT released unless stated.
"""List numeric fields that change at manuscript rounding (3 decimals if |x|<10 else 2) between the 20261221 and 20261222 result files. No case codes."""
import json, sys
WS = sys.argv[1]
PAIRS = {"dose_dw_stats": ("03_dose_dw_stats_20261221.json", "03_dose_dw_stats_20261222.json"), "R1_breakpoint": ("R1_breakpoint_20261221.json", "R1_breakpoint_20261222.json"),
         "R1_noise_vs_dw": ("R1_noise_vs_dw_20261221.json", "R1_noise_vs_dw_20261222.json"), "R1_nps_band": ("R1_nps_band_20261221.json", "R1_nps_band_20261222.json"),
         "R1_descr": ("R1_descr_20261221.json", "R1_descr_20261222.json"), "cnr_summary": ("cnr_summary_20261221.json", "cnr_summary_20261222.json"),
         "cnr_postbm3d_summary": ("cnr_postbm3d_summary_20261221.json", "cnr_postbm3d_summary_20261222.json"), "nps_all2100": ("03_phase2_nps_all2100_20261221.json", "03_phase2_nps_all2100_20261222.json"),
         "n2v_metrics": ("03_n2v_metrics_20261221.json", "03_n2v_metrics_20261222.json")}
def flat(d, p=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items(): out.update(flat(v, p + "/" + k))
    elif isinstance(d, list):
        if len(d) <= 12:
            for i, v in enumerate(d): out.update(flat(v, p + "/%d" % i))
    elif isinstance(d, (int, float)) and not isinstance(d, bool): out[p] = d
    return out
SKIP = ("created", "sec", "mean_nps1d", "mean_curve", "nps1d", "f_grid", "p_boot", "supF", "p_iid", "p_wild", "resid", "boot")
res = {}
for nm, (a, b) in PAIRS.items():
    fo = flat(json.load(open(f"{WS}/{a}", encoding="utf8"))); fn = flat(json.load(open(f"{WS}/{b}", encoding="utf8")))
    ch = {}
    for k in fo:
        if k in fn and not any(s in k for s in SKIP):
            x, y = fo[k], fn[k]; pr = 3 if abs(x) < 10 else 2
            if round(x, pr) != round(y, pr): ch[k] = [x, y]
    res[nm] = dict(n_fields=len(fo), n_changed_at_rounding=len(ch), changed=ch)
    print(nm, len(fo), len(ch))
json.dump(res, open(f"{WS}/03_replace2_changes_20261222.json", "w"), indent=1)
