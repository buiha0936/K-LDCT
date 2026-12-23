# NOTE (release): private absolute paths were replaced by placeholders in CAPITALS (KLDCT_ROOT, NIFTI_DIR, WORK_DIR, ...).
# Set them to your own directories (see README, section 'Path placeholders'). Needs image data that are NOT released unless stated.
"""Review2 item 1: ca dai quet ngan, do nhay khi loai ca < 100 mm. Chi doc, khong PHI, khong sua 02_metrics.json.
Chay: nnunet env, nice 10 ionice idle, 1 luong. seed co dinh (khong dung ngau nhien)."""
import pandas as pd, numpy as np, json
I="KLDCT_ROOT/review2/in/"; O="KLDCT_ROOT/review2/out/"
rd=lambda f:pd.read_csv(I+f,dtype={'code':str,'folder_code':str})
coh=rd('03_cohort_v4_replacement_20261220.csv'); coh['code4']=coh.code.str[-4:]
T=coh[['code4','z_span_mm','n_dcm_selected','replaced','dose_scan_range_mm']].copy()
def add(f,key,cols,ren=None):
    global T
    t=rd(f); t['code4']=t[key].str[-4:]; t=t[['code4']+cols]
    if ren: t=t.rename(columns=ren)
    T=T.merge(t,on='code4',how='left',validate='1:1')
add('02b_size.csv','code',['Dw_avg_cm','Dw_center_cm','Dw_carina_cm','SSDE_mGy','CTDIvol_mGy','carina_status'])
add('03_dose_dw_per_case.csv','code',['DLP_mGycm','SSDE_meanz_mGy'])
add('03_phase2_cnr_postbm3d_per_case.csv','folder_code',['n_common_slices','n_vox_aorta_common','n_vox_lung_common','cnr_pre','cnr_post','tissue_snr_aorta_pre','tissue_snr_aorta_post','tissue_snr_lung_abs_pre','tissue_snr_lung_abs_post','sd_aorta_pre','sd_aorta_post'],{'cnr_pre':'cnr_pre_bm','cnr_post':'cnr_post_bm3d','tissue_snr_aorta_pre':'snr_ao_pre','tissue_snr_aorta_post':'snr_ao_bm3d','tissue_snr_lung_abs_pre':'snr_lu_pre','tissue_snr_lung_abs_post':'snr_lu_bm3d','sd_aorta_pre':'sdao_pre','sd_aorta_post':'sdao_bm3d'})
add('03_phase2_cnr_per_case.csv','folder_code',['n_vox_aorta_roi','n_vox_lung_roi','n_aorta_slices','cnr','flags'],{'cnr':'cnr_fullstack','flags':'cnr_flags'})
add('03_n2v_cnr_per_case.csv','code',['flags','cnr_n2v_std','cnr_n2v_pd2','snr_aorta_n2v_std','snr_lung_abs_n2v_std','snr_aorta_n2v_pd2','snr_lung_abs_n2v_pd2'],{'flags':'n2v_flags','snr_aorta_n2v_std':'snr_ao_n2v_std','snr_lung_abs_n2v_std':'snr_lu_n2v_std','snr_aorta_n2v_pd2':'snr_ao_n2v_pd2','snr_lung_abs_n2v_pd2':'snr_lu_n2v_pd2'})
add('03_n2v_nps_per_case.csv','code',['n_roi','f_mean_pre','sigma_pre','f_mean_n2v_std','sigma_n2v_std','f_mean_n2v_pd2','sigma_n2v_pd2','f_mean_bm3d','sigma_bm3d'],{'n_roi':'nps_n_roi'})
assert len(T)==2100 and T.code4.is_unique
for c in T.columns:
    if c not in('code4','carina_status','cnr_flags','n2v_flags'): T[c]=pd.to_numeric(T[c],errors='coerce')
T['SSDE_main']=T.SSDE_mGy
T['Dw_avg']=T.Dw_avg_cm
T.to_csv(O+'R2_merged_per_case.csv',index=False)
z=T.z_span_mm
S250=z<250; S100=z<100
res={'n_total':int(len(T)),'span_all_mm':dict(mean=float(z.mean()),sd=float(z.std()),median=float(z.median()),min=float(z.min()),max=float(z.max()),q1=float(z.quantile(.25)),q3=float(z.quantile(.75))),
 'n_lt250':int(S250.sum()),'n_lt100':int(S100.sum()),
 'span_lt250_mm':dict(min=float(z[S250].min()),max=float(z[S250].max()),median=float(z[S250].median()),mean=float(z[S250].mean()),values=sorted(z[S250].tolist())),
 'span_lt100_mm':sorted(z[S100].tolist()),'n_lt300':int((z<300).sum()),'n_lt320':int((z<320).sum()),
 'n_lt250_in_replaced25':int(T[S250].replaced.fillna(0).astype(float).sum()),
 'span_ge250_min_mm':float(z[~S250].min()),
 'span_cross_check':{'dose_scan_range_equals_z_span_all':bool(np.allclose(T.dose_scan_range_mm.astype(float),z))}}
V=[('CNR_pre (21 lat chung)','cnr_pre_bm'),('CNR_post BM3D','cnr_post_bm3d'),('CNR toan khoi (phase2 cnr)','cnr_fullstack'),('CNR N2V std','cnr_n2v_std'),('CNR N2V pd2','cnr_n2v_pd2'),
 ('HU-SNR ao pre','snr_ao_pre'),('HU-SNR ao BM3D','snr_ao_bm3d'),('HU-SNR phoi |.| pre','snr_lu_pre'),('HU-SNR phoi BM3D','snr_lu_bm3d'),('HU-SNR ao N2V std','snr_ao_n2v_std'),('HU-SNR ao N2V pd2','snr_ao_n2v_pd2'),
 ('Dw,avg cm','Dw_avg_cm'),('Dw,center cm','Dw_center_cm'),('Dw,carina cm','Dw_carina_cm'),('SSDE (02b, Dw,avg) mGy','SSDE_mGy'),('SSDE(z) trung binh (dose) mGy','SSDE_meanz_mGy'),('CTDIvol mGy','CTDIvol_mGy'),('DLP mGy.cm','DLP_mGycm'),
 ('NPS f_mean pre','f_mean_pre'),('NPS sigma_resid pre HU','sigma_pre'),('NPS f_mean N2V std','f_mean_n2v_std'),('NPS sigma N2V std','sigma_n2v_std'),('NPS f_mean N2V pd2','f_mean_n2v_pd2'),('NPS sigma N2V pd2','sigma_n2v_pd2'),('NPS f_mean BM3D','f_mean_bm3d'),('NPS sigma BM3D','sigma_bm3d')]
def st(x):
    x=x.dropna(); return dict(n=int(len(x)),mean=float(x.mean()),sd=float(x.std(ddof=1)),median=float(x.median()),q1=float(x.quantile(.25)),q3=float(x.quantile(.75)))
rows=[]; stats={}
for lab,c in V:
    a=st(T[c]); b=st(T.loc[~S100,c]); d=st(T.loc[~S250,c])
    stats[c]=dict(label=lab,all=a,excl_lt100=b,excl_lt250=d,diff_mean_excl100=b['mean']-a['mean'],pct_diff_mean_excl100=100*(b['mean']-a['mean'])/a['mean'] if a['mean'] else None,diff_sd_excl100=b['sd']-a['sd'],
        diff_mean_excl250=d['mean']-a['mean'],pct_diff_mean_excl250=100*(d['mean']-a['mean'])/a['mean'] if a['mean'] else None)
    rows.append(dict(variable=lab,col=c,n_all=a['n'],mean_all=a['mean'],sd_all=a['sd'],n_ex100=b['n'],mean_ex100=b['mean'],sd_ex100=b['sd'],diff_mean=b['mean']-a['mean'],pct_diff=stats[c]['pct_diff_mean_excl100'],diff_sd=b['sd']-a['sd'],n_ex250=d['n'],mean_ex250=d['mean'],sd_ex250=d['sd'],pct_diff_ex250=stats[c]['pct_diff_mean_excl250']))
pd.DataFrame(rows).to_csv(O+'R2_sensitivity_main_stats.csv',index=False,float_format='%.5g')
res['stats']=stats
# vi tri cua tung ca ngan so voi phan con lai
out=[]
for _,r in T[S250].sort_values('z_span_mm').iterrows():
    for lab,c in V:
        rest=T.loc[~S250,c].dropna(); v=r[c]
        if pd.isna(v): out.append(dict(code=r.code4,span_mm=r.z_span_mm,variable=lab,value=None,status='NaN')); continue
        lo,hi=rest.quantile(.025),rest.quantile(.975)
        out.append(dict(code=r.code4,span_mm=r.z_span_mm,variable=lab,value=float(v),rest_min=float(rest.min()),rest_max=float(rest.max()),rest_p2_5=float(lo),rest_p97_5=float(hi),z_vs_rest=float((v-rest.mean())/rest.std()),pctile_in_rest=float((rest<v).mean()*100),outside_min_max=bool(v<rest.min() or v>rest.max()),outside_p2_5_97_5=bool(v<lo or v>hi)))
O1=pd.DataFrame(out); O1.to_csv(O+'R2_short_case_position.csv',index=False,float_format='%.5g')
res['short_outside_minmax']=O1[O1.outside_min_max==True][['code','variable','value']].values.tolist()
res['short_lt100_outside_p2_5_97_5']=O1[(O1.span_mm<100)&(O1.outside_p2_5_97_5==True)][['code','variable','value']].values.tolist()
# thong tin ROI / dieu kien dua vao
cols=['code4','z_span_mm','n_dcm_selected','replaced','carina_status','Dw_carina_cm','n_vox_aorta_roi','n_vox_lung_roi','n_aorta_slices','cnr_flags','n_common_slices','n_vox_aorta_common','n_vox_lung_common','n2v_flags','nps_n_roi','CTDIvol_mGy','DLP_mGycm','Dw_avg_cm','SSDE_mGy','cnr_pre_bm','cnr_post_bm3d','cnr_n2v_std','cnr_n2v_pd2','f_mean_pre','sigma_pre']
T[S250].sort_values('z_span_mm')[cols].to_csv(O+'R2_short_cases_table.csv',index=False,float_format='%.5g')
# do nhay hoi quy: log-log sigma NPS ~ Dw, CNR ~ Dw, SSDE~Dw
def ols(x,y):
    m=np.isfinite(x)&np.isfinite(y); X=np.c_[np.ones(m.sum()),x[m]]; b=np.linalg.lstsq(X,y[m],rcond=None)[0]; r=y[m]-X@b
    s2=r@r/(len(r)-2); se=np.sqrt(s2*np.linalg.inv(X.T@X)[1,1]); return float(b[1]),float(se),int(m.sum())
reg={}
for nm,xc,yc,lg in [('ln sigma_NPS ~ ln Dw,avg','Dw_avg_cm','sigma_pre',True),('ln CNR ~ ln Dw,avg','Dw_avg_cm','cnr_pre_bm',True),('SSDE ~ Dw,avg','Dw_avg_cm','SSDE_mGy',False)]:
    for tag,msk in [('all',np.ones(len(T),bool)),('excl_lt100',~S100.values),('excl_lt250',~S250.values)]:
        x=T[xc].values[msk]; y=T[yc].values[msk]
        if lg: x,y=np.log(x),np.log(y)
        b,se,n=ols(x,y); reg.setdefault(nm,{})[tag]=dict(slope=b,se=se,n=n)
res['regression_sensitivity']=reg
json.dump(res,open(O+'R2_short_scan.json','w'),indent=1,ensure_ascii=False)
print(json.dumps({k:res[k] for k in res if k not in('stats','regression_sensitivity')},indent=1,ensure_ascii=False))
print(pd.DataFrame(rows)[['variable','n_all','mean_all','sd_all','n_ex100','mean_ex100','sd_ex100','diff_mean','pct_diff','diff_sd','pct_diff_ex250']].to_string(float_format=lambda v:'%.4g'%v))
print(json.dumps(reg,indent=0))
