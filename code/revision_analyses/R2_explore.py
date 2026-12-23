# NOTE (release): private absolute paths were replaced by placeholders in CAPITALS (KLDCT_ROOT, NIFTI_DIR, WORK_DIR, ...).
# Set them to your own directories (see README, section 'Path placeholders'). Needs image data that are NOT released unless stated.
import pandas as pd
pd.set_option('display.width',250); pd.set_option('display.max_columns',60)
I="KLDCT_ROOT/review2/in/"
rd=lambda f:pd.read_csv(I+f,dtype=str)
c=rd('03_cohort_v4_replacement_20261220.csv'); c['code4']=c.code.str[-4:]
c['z']=c.z_span_mm.astype(float)
sh=c[c.z<250].sort_values('z'); print(sh[['code4','z','n_dcm_selected','short_scan_lt250mm','flag_short_lt250','replaced','dose_scan_range_mm','dlp_mGycm','ctdivol_mGy','dose_rows_all']])
print((c.z<250).sum(), c.z.astype(float).describe())
codes=list(sh.code4)
for f,col in [('03_phase2_cnr_per_case.csv','folder_code'),('03_phase2_cnr_postbm3d_per_case.csv','folder_code'),('03_n2v_cnr_per_case.csv','code'),('03_n2v_nps_per_case.csv','code'),('03_dose_dw_per_case.csv','code')]:
    t=rd(f); print(f,len(t)); print(t[t[col].isin(codes)].T.to_string()[:3500])
