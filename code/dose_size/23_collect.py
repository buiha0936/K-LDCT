# NOTE (release): private absolute paths were replaced by placeholders in CAPITALS (KLDCT_ROOT, NIFTI_DIR, WORK_DIR, ...).
# Set them to your own directories (see README, section 'Path placeholders'). Needs image data that are NOT released unless stated.
# -*- coding: utf-8 -*-
"""Gộp kết quả B2b: Dw (npz theo ca) + carina (json theo ca) -> 02b_size.csv, thống kê, Bland-Altman với Dw cũ, hình."""
import warnings; warnings.filterwarnings('ignore')
import os, glob, json, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = 'KLDCT_ROOT'; B = R + '/b2b_size'
TRUNC_SLICE = 0.02      # lát cắt cụt: >= 2% chu vi chạm biên FOV
TRUNC_CASE = 10.0       # ca cắt cụt: >= 10% số lát cắt cụt
TRUNC_SEVERE = 0.10     # lát cắt cụt nặng: >= 10% chu vi chạm biên FOV
rows = []
for f in sorted(glob.glob(B + '/dw_z/*.npz')):
    code = os.path.basename(f)[:4]; z = np.load(f)
    dw = z['dw_cm']; ok = np.isfinite(dw); nz = int(z['nz']); n_ok = int(ok.sum())
    if n_ok == 0: rows.append(dict(code=code, n_slices=nz, n_slices_used=0)); continue
    tf = z['trunc_frac']; tr = ok & (tf >= TRUNC_SLICE)
    c = nz // 2
    zx = float(z['zx'])
    r = dict(code=code, n_slices=nz, n_slices_used=n_ok, pixel_spacing_mm=round(zx, 6), DFOV_mm=round(zx*int(z['nx']), 1),
             slice_spacing_mm=float(z['zz']),
             Dw_avg_cm=np.nanmean(dw), Dw_center_cm=dw[c] if ok[c] else np.nan,
             Dw_avg_corr_cm=np.nanmean(z['dw_corr_cm']), Dw_avg_untrunc_slices_cm=np.nanmean(np.where(tr, np.nan, dw)) if (ok & ~tr).any() else np.nan,
             Dw_avg_no_table_removal_cm=np.nanmean(z['dw_nt_cm']),
             trunc_pct_slices=100.0*tr.sum()/n_ok, trunc_max_perim_frac=np.nanmax(tf),
             trunc_mean_perim_frac_in_trunc=np.nanmean(tf[tr]) if tr.any() else 0.0)
    r['trunc_flag'] = int(r['trunc_pct_slices'] >= TRUNC_CASE)
    sv = ok & (tf >= TRUNC_SEVERE)
    r['trunc_pct_slices_severe'] = 100.0*sv.sum()/n_ok
    r['trunc_flag_severe'] = int(r['trunc_pct_slices_severe'] >= TRUNC_CASE)
    r['trunc_perim_frac_center'] = tf[c]
    r['Dw_avg_corr_cm_center_slice'] = z['dw_corr_cm'][c] if ok[c] else np.nan
    jf = f'{B}/carina/{code}.json'
    if os.path.exists(jf):
        j = json.load(open(jf)); r['carina_status'] = j['status']
        if 'slice_carina' in j:
            s = j['slice_carina']; r['slice_carina'] = s; r['carina_frac_from_head'] = j['frac_from_head']
            r['carina_dist_from_head_mm'] = j['dist_from_head_mm']
            r['trunc_perim_frac_carina'] = tf[s]
            r['Dw_carina_cm'] = dw[s] if np.isfinite(dw[s]) else np.nan
            r['Dw_carina_corr_cm'] = z['dw_corr_cm'][s]
    rows.append(r)
df = pd.DataFrame(rows)
if 'carina_frac_from_head' in df:
    df['carina_qc'] = np.where(df.carina_status.isna(), 'pending', np.where(df.carina_status != 'split', 'no_split_or_no_trachea', np.where((df.carina_frac_from_head < 0.25) | (df.carina_frac_from_head > 0.50), 'check_position', 'ok')))
df.insert(0, 'folder_code', 'KLDCT_' + df['code'])
df.to_csv(B + '/02b_size.csv', index=False, float_format='%.4f')

st = {'n_cases_dw': int(len(df))}
def ms(x):
    x = x.dropna(); return dict(n=int(len(x)), mean=float(x.mean()), sd=float(x.std(ddof=1)), min=float(x.min()), max=float(x.max()),
                                median=float(x.median()), q1=float(x.quantile(.25)), q3=float(x.quantile(.75)))
for k in ['Dw_avg_cm', 'Dw_center_cm', 'Dw_carina_cm', 'Dw_avg_corr_cm', 'Dw_avg_untrunc_slices_cm', 'Dw_avg_no_table_removal_cm', 'pixel_spacing_mm', 'DFOV_mm']:
    if k in df: st[k] = ms(df[k])
st['trunc'] = dict(n_flag=int(df.trunc_flag.sum()), n_flag_severe=int(df.trunc_flag_severe.sum()), pct_slices_severe=ms(df.trunc_pct_slices_severe),
                   n_center_slice_truncated=int((df.trunc_perim_frac_center >= TRUNC_SLICE).sum()),
                   n_carina_slice_truncated=int((df.get('trunc_perim_frac_carina', pd.Series(dtype=float)) >= TRUNC_SLICE).sum()), n_any_slice=int((df.trunc_pct_slices > 0).sum()),
                   pct_slices_median=float(df.trunc_pct_slices.median()), pct_slices_max=float(df.trunc_pct_slices.max()),
                   thr_slice=TRUNC_SLICE, thr_case_pct=TRUNC_CASE,
                   delta_corr_minus_raw_cm=ms(df.Dw_avg_corr_cm - df.Dw_avg_cm),
                   delta_corr_flagged=ms((df.Dw_avg_corr_cm - df.Dw_avg_cm)[df.trunc_flag == 1]) if df.trunc_flag.sum() else None)
d = df.Dw_avg_no_table_removal_cm - df.Dw_avg_cm
st['table_removal_effect_cm'] = ms(d)
if 'carina_status' in df:
    st['carina'] = df.carina_status.value_counts().to_dict(); st['carina']['qc'] = df.carina_qc.value_counts().to_dict()
    st['carina']['frac_from_head'] = ms(df.loc[df.carina_status == 'split', 'carina_frac_from_head'])
    st['carina']['Dw_carina_minus_avg_cm'] = ms((df.Dw_carina_cm - df.Dw_avg_cm)[df.carina_status == 'split'])


# SSDE = CTDIvol(máy) x f(Dw,avg); TG-204/TG-220, phantom 32 cm: f = 3.704369*exp(-0.03671937*Dw[cm])  (cần kiểm chứng với bản gốc)
try:
    dz = pd.read_csv(R + '/b2a_dose/02a_dose_final.csv')
    dz['code'] = dz.folder_code.str[-4:]
    df = df.merge(dz[['code', 'CTDIvol_mGy_machine', 'exclude_flag']].rename(columns={'CTDIvol_mGy_machine': 'CTDIvol_mGy'}), on='code', how='left')
    df['f_size_32cm'] = 3.704369*np.exp(-0.03671937*df.Dw_avg_cm)
    df['SSDE_mGy'] = df.CTDIvol_mGy*df.f_size_32cm
    df['SSDE_corr_mGy'] = df.CTDIvol_mGy*3.704369*np.exp(-0.03671937*df.Dw_avg_corr_cm)
    ok_ = df.exclude_flag.astype(str).str.lower() != 'true'
    st['ssde'] = dict(n=int((ok_ & df.SSDE_mGy.notna()).sum()), SSDE_mGy=ms(df.loc[ok_, 'SSDE_mGy']), f_size=ms(df.loc[ok_, 'f_size_32cm']),
                      CTDIvol_mGy=ms(df.loc[ok_, 'CTDIvol_mGy']), SSDE_corr_mGy=ms(df.loc[ok_, 'SSDE_corr_mGy']))
except Exception as e:
    st['ssde'] = {'error': repr(e)}

# so sánh Dw cũ (sheet master Final_Master_Dataset_with_SSDE.csv, cột Dw_Mean (cm)); ghép BN_xxxx -> mã thư mục bằng 02a_id_map.csv (B2a)
try:
    m = pd.read_csv('LEGACY_MASTER_CSV', encoding='utf-8-sig', usecols=['Patient_Code', 'Dw_Mean (cm)'])
    m['Dw_Mean (cm)'] = pd.to_numeric(m['Dw_Mean (cm)'], errors='coerce')
    n_rows_master = len(m)
    m = m.dropna().groupby('Patient_Code', as_index=False)['Dw_Mean (cm)'].mean()   # BN trùng dòng: lấy trung bình
    im_ = pd.read_csv(R + '/b2a_dose/02a_id_map.csv')
    im_ = im_[im_.bn_code.notna() & im_.match_basis_same_exam.notna()]
    im_['code'] = im_.folder_code.str[-4:]
    j = im_[['code', 'bn_code']].merge(m, left_on='bn_code', right_on='Patient_Code')
    x = df.merge(j[['code', 'Dw_Mean (cm)']], on='code').rename(columns={'Dw_Mean (cm)': 'Dw_old_cm'})
    st['old_dw'] = dict(n_matched=int(len(x)), n_master_rows=int(n_rows_master), n_idmap_same_exam=int(len(im_)))
    df = df.merge(x[['code', 'Dw_old_cm']], on='code', how='left')
    ba = {}
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    for i, (lab, col, sub) in enumerate([('All matched cases', 'Dw_avg_cm', x), ('Cases without severe FOV truncation', 'Dw_avg_cm', x[x.trunc_flag_severe == 0])]):
        a = sub['Dw_old_cm']; b = sub[col]; diff = b - a; mean = (a + b)/2
        bias = diff.mean(); sd = diff.std(ddof=1); n = len(diff)
        se = sd/np.sqrt(n)
        ba[lab] = dict(n=int(n), bias_new_minus_old_cm=float(bias), bias_ci95=[float(bias - 1.96*se), float(bias + 1.96*se)], sd=float(sd),
                       loa=[float(bias - 1.96*sd), float(bias + 1.96*sd)], pearson_r=float(np.corrcoef(a, b)[0, 1]),
                       median_abs_diff=float(diff.abs().median()), pct_within_0p5cm=float((diff.abs()<=0.5).mean()*100), n_abs_diff_gt_1cm=int((diff.abs()>1).sum()),
                       median_diff=float(diff.median()), robust_loa_p2p5_p97p5=[float(diff.quantile(.025)), float(diff.quantile(.975))])
        if i == 0:
            ax[0].scatter(a, b, s=4, alpha=.4, color='#0072B2'); lim = [min(a.min(), b.min()), max(a.max(), b.max())]
            ax[0].plot(lim, lim, 'k--', lw=.8); ax[0].set_xlabel('Dw, previous master sheet (cm)'); ax[0].set_ylabel('Dw,avg, TG-220 this work (cm)')
            ax[0].set_title(f'n = {n}, r = {ba[lab]["pearson_r"]:.3f}', fontsize=9)
        axx = ax[1 + i]; axx.scatter(mean, diff, s=4, alpha=.4, color='#0072B2')
        axx.axhline(bias, color='k'); axx.axhline(bias - 1.96*sd, color='k', ls='--'); axx.axhline(bias + 1.96*sd, color='k', ls='--')
        axx.set_xlabel('Mean of two methods (cm)'); axx.set_ylabel('New minus old (cm)')
        axx.set_title(f'{lab}\nn={n}, bias {bias:.2f}, LoA {bias-1.96*sd:.2f} to {bias+1.96*sd:.2f} cm', fontsize=9)
    for a_ in ax: a_.spines['top'].set_visible(False); a_.spines['right'].set_visible(False)
    plt.tight_layout(); plt.savefig(B + '/02b_bland_altman_dw.png', dpi=300); plt.close()
    st['old_dw']['bland_altman'] = ba
    x[['folder_code', 'Dw_old_cm', 'Dw_avg_cm']].to_csv(B + '/dw_old_vs_new.csv', index=False)
except Exception as e:
    st['old_dw'] = {'error': repr(e)}

# hình phân bố
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
ax[0].hist(df.Dw_avg_cm.dropna(), bins=50, color='#0072B2'); ax[0].set_xlabel('Dw,avg (cm)'); ax[0].set_ylabel('Cases')
ax[1].hist(df.trunc_pct_slices, bins=50, color='#D55E00'); ax[1].set_xlabel('Truncated slices per case (%)'); ax[1].set_ylabel('Cases'); ax[1].axvline(TRUNC_CASE, color='k', ls='--')
ax[2].scatter(df.Dw_avg_cm, df.Dw_avg_corr_cm - df.Dw_avg_cm, s=4, alpha=.4, color='#009E73'); ax[2].set_xlabel('Dw,avg (cm)'); ax[2].set_ylabel('Corrected minus uncorrected (cm)')
for a_ in ax: a_.spines['top'].set_visible(False); a_.spines['right'].set_visible(False)
plt.tight_layout(); plt.savefig(B + '/02b_dw_distribution.png', dpi=300); plt.close()
df.to_csv(B + '/02b_size.csv', index=False, float_format='%.4f')
json.dump(st, open(B + '/02b_stats.json', 'w'), indent=1, ensure_ascii=False)
print(json.dumps(st, indent=1, ensure_ascii=False)[:6000])
