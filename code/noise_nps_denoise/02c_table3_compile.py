# NOTE (release): private absolute paths were replaced by placeholders in CAPITALS (KLDCT_ROOT, NIFTI_DIR, WORK_DIR, ...).
# Set them to your own directories (see README, section 'Path placeholders'). Needs image data that are NOT released unless stated.
"""Compile the re-run Table 3 (patient-level, same statistics as evaluate_n2v_vs_bm3d._paired_stats) and compare with manuscript."""
import json, os, sys
import numpy as np
from scipy.stats import wilcoxon

T3 = "KLDCT_ROOT/b2c_noise/table3"
MS = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "02c_manuscript_table3.json")))
WINS = ["full", "lung", "soft"]
KEYS = ["psnr", "ssim", "rmse"]


def paired(a, b):
    d = a - b
    rng = np.random.default_rng(0)
    boot = np.array([rng.choice(d, size=len(d), replace=True).mean() for _ in range(10000)])
    p = float(wilcoxon(a, b).pvalue) if len(d) > 1 and np.any(d != 0) else None
    return dict(mean_diff=float(d.mean()), ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                wilcoxon_p=p, n=int(len(d)))


out = {"datasets": {}, "comparison_with_manuscript": [], "notes": []}
for ds in ("chest", "mayo"):
    n2 = {v: json.load(open(f"{T3}/n2v_{v}_{ds}/reference_eval.json")) for v in ("std", "pd2")}
    bm = json.load(open(f"{T3}/bm3d_{ds}.json"))
    pats = n2["std"]["patients"]
    assert n2["pd2"]["patients"] == pats and list(bm["per_patient"]) == pats
    arr = {}
    for w in WINS:
        arr[w] = {}
        for m in ("input", "n2v_std", "n2v_pd2", "bm3d"):
            arr[w][m] = {}
            for k in KEYS:
                if m == "input":
                    v = [n2["std"]["per_patient"][p][w]["input"][k] for p in pats]
                elif m == "n2v_std":
                    v = [n2["std"]["per_patient"][p][w]["model"][k] for p in pats]
                elif m == "n2v_pd2":
                    v = [n2["pd2"]["per_patient"][p][w]["model"][k] for p in pats]
                else:
                    v = [bm["per_patient"][p]["windows"][w]["bm3d"][k] for p in pats]
                arr[w][m][k] = np.array(v, float)
    # consistency of the common Input between the three runs
    chk = max(abs(arr[w]["input"][k] - np.array([bm["per_patient"][p]["windows"][w]["input"][k] for p in pats])).max()
              for w in WINS for k in KEYS)
    chk2 = max(abs(arr[w]["input"][k] - np.array([n2["pd2"]["per_patient"][p][w]["input"][k] for p in pats])).max()
               for w in WINS for k in KEYS)
    d = dict(n_patients=len(pats), slices_scored=dict(n2v_std=n2["std"]["slices_scored"], n2v_pd2=n2["pd2"]["slices_scored"],
                                                    bm3d=bm["slices_scored"]),
             blind_sigma_est_hu_mean=bm["mean_blind_sigma_hu"], max_abs_input_diff_bm3dscript_vs_n2vjson=float(chk),
             max_abs_input_diff_pd2_vs_std=float(chk2), windows={})
    for w in WINS:
        dw = {}
        for m in ("input", "n2v_std", "n2v_pd2", "bm3d"):
            e = {}
            for k in KEYS:
                x = arr[w][m][k]
                e[k] = dict(mean=float(x.mean()), sd=float(x.std(ddof=1)))
                if m != "input":
                    e[k]["delta_vs_input"] = paired(x, arr[w]["input"][k])
            dw[m] = e
        dw["head_to_head"] = {f"{a}_minus_{b}": {k: paired(arr[w][a][k], arr[w][b][k]) for k in KEYS}
                              for a, b in (("bm3d", "n2v_std"), ("n2v_pd2", "n2v_std"), ("bm3d", "n2v_pd2"))}
        d["windows"][w] = dw
        # compare with manuscript
        for m_new, m_old in (("input", "input"), ("n2v_std", "n2v"), ("bm3d", "bm3d")):
            ms = MS[ds][w][m_old]
            e = dw[m_new]
            rows = [("psnr_mean", e["psnr"]["mean"], ms["psnr_mean"], 0.005), ("psnr_sd", e["psnr"]["sd"], ms["psnr_sd"], 0.005),
                    ("ssim_mean", e["ssim"]["mean"], ms["ssim_mean"], 0.0005), ("ssim_sd", e["ssim"]["sd"], ms["ssim_sd"], 0.0005),
                    ("rmse_mean", e["rmse"]["mean"], ms["rmse_mean"], 0.005), ("rmse_sd", e["rmse"]["sd"], ms["rmse_sd"], 0.005)]
            if m_new != "input":
                rows.append(("psnr_delta", e["psnr"]["delta_vs_input"]["mean_diff"], ms["psnr_delta"], 0.005))
            for name, new, old, tol in rows:
                out["comparison_with_manuscript"].append(dict(dataset=ds, window=w, method=m_new, quantity=name,
                                                              rerun=round(new, 4), manuscript=old, diff=round(new - old, 4),
                                                              within_rounding=bool(abs(new - old) <= tol + 1e-9)))
    out["datasets"][ds] = d
cmp_ = out["comparison_with_manuscript"]
out["comparison_summary"] = dict(n_compared=len(cmp_), n_within_rounding=sum(c["within_rounding"] for c in cmp_),
                                 max_abs_diff=max(abs(c["diff"]) for c in cmp_),
                                 mismatches=[c for c in cmp_ if not c["within_rounding"]])
json.dump(out, open(f"{T3}/table3_rerun_compiled.json", "w"), indent=1)
print(json.dumps(out["comparison_summary"], indent=1)[:3000])
