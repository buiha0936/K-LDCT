# NOTE (release): private absolute paths were replaced by placeholders in CAPITALS (KLDCT_ROOT, NIFTI_DIR, WORK_DIR, ...).
# Set them to your own directories (see README, section 'Path placeholders'). Needs image data that are NOT released unless stated.
import json
from decimal import Decimal, ROUND_HALF_UP
R=json.load(open("02b_stats_v4_20261222_raw.json")); N=R["state_20261222_new"]; O=R["state_20261221_old"]
def r(x,d=2): return str(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-d),rounding=ROUND_HALF_UP)).replace("-0.00","0.00") if abs(x)>=0 else ""
def ci(l,d=2): return f"{r(l[0],d)} to {r(l[1],d)}"
def ll(e): s=e["loglog_slope"]; return f"{r(s[0])} ({r(s[1])} to {r(s[2])})"
def rho(e): return f"{r(e['spearman_rho'])} ({ci(e['spearman_ci95'])})"
for S,nm in [(O,"old"),(N,"new")]:
    print("==",nm)
    for k,e in S["table5_excl_flag"].items(): print(k,e["n"],rho(e),ll(e),r(e["loglog_r2"]))
    for k in ["aorta_sigma|Dw_avg_cm|new_excl_flag","nps_resid_sd|Dw_avg_cm|new_excl_flag"]:
        e=S["sec37"][k]; print(k,"adjdw",r(e["adj_dw"][0]),ci(e["adj_dw"][1:]),"ctdi",r(e["adj_ctdi"][0]),ci(e["adj_ctdi"][1:]),"adjR2",r(e["adj_r2"]),r(e["adj_r2_adjusted"]),"ll R2",r(e["loglog_r2"]))
    for k,e in S["pct_per_cm"].items():
        if "excl" in k: print(k,r(e["pct_per_cm"],1),ci(e["ci_hc3"],1),"mu",r(e["mu_eff_2b_cm1"],3),ci(e["mu_eff_2b_ci_hc3"],3))
    for k,e in S["block21_excl_flag"].items():
        if k.split("|")[0] in("sd_aorta","nps_sigma","cnr"): print(k,e["n"],r(e["spearman_rho"]),ll(e))
    for k,e in S["ratio_after_over_before_block21"].items():
        if k.split("|")[0] in("sd_aorta","nps_sigma"): print("ratio",k,r(e["mean"]),r(e["sd"]),r(e["loglog_slope_of_ratio"]),ci(e["ci95"]))
