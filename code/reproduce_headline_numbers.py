"""Recompute headline numbers of the manuscript from data/case_level_metrics.csv (no image data needed).

Usage:  python -I code/reproduce_headline_numbers.py data/case_level_metrics.csv
Needs:  numpy, pandas, scipy (versions in environment.yml). Exit code 1 if a value differs from the expected one
beyond the stated tolerance (expected values = values printed in the manuscript).
"""
import sys
import numpy as np
import pandas as pd
from scipy import stats

d = pd.read_csv(sys.argv[1])
ok = d[d.lung_mean_implausible_flag == 0]          # CNR / SNR / N2V analyses use n = 2099 (one case with implausible lung HU left out)
checks = []   # (label, value, expected, tolerance)

def ms(label, x, em, es):
    checks.append((label + " mean", x.mean(), em, 0.006)); checks.append((label + " SD", x.std(ddof=1), es, 0.006))

ms("CTDIvol (mGy), n=2100", d.CTDIvol_mGy, 2.83, 0.20)
ms("Dw,avg (cm)", d.Dw_avg_cm, 24.72, 1.81)
ms("Dw,carina (cm)", d.Dw_carina_cm, 23.61, 1.73)
ms("SSDE mean over slices (mGy)", d.SSDE_meanz_mGy, 4.25, 0.41)
checks.append(("SD of SSDE(Dw,carina) (mGy)", d.SSDE_Dwcarina_mGy.std(ddof=1), 0.416, 0.0006))
checks.append(("Pearson r, CTDIvol vs Dw,avg", stats.pearsonr(d.CTDIvol_mGy, d.Dw_avg_cm)[0], 0.0001, 0.0006))
r, p = stats.pearsonr(d.Dw_carina_cm, d.SSDE_meanz_mGy)
checks.append(("Pearson r, Dw,carina vs SSDE mean over slices", r, -0.675, 0.0006))
for col, lab, em, es in [("blk_cnr_pre", "CNR original (21-slice block, n=2099)", 4.52, 0.79),
                         ("blk_cnr_post_bm3d", "CNR BM3D", 5.07, 0.94),
                         ("blk_cnr_n2v_std", "CNR N2V standard", 4.91, 0.90),
                         ("blk_cnr_n2v_pd2", "CNR N2V pd2", 6.67, 1.55)]:
    ms(lab, ok[col].dropna(), em, es)

bad = 0
for lab, v, e, tol in checks:
    flag = "OK " if abs(v - e) <= tol else "DIFF"
    bad += flag == "DIFF"
    print(f"{flag} {lab:55s} computed {v:9.4f}  manuscript {e:9.4f}")
print(f"{len(checks) - bad}/{len(checks)} values reproduced")
sys.exit(1 if bad else 0)
