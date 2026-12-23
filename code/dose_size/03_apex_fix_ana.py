# NOTE (release): private absolute paths were replaced by placeholders in CAPITALS (KLDCT_ROOT, NIFTI_DIR, WORK_DIR, ...).
# Set them to your own directories (see README, section 'Path placeholders'). Needs image data that are NOT released unless stated.
import json, numpy as np, pandas as pd
R='KLDCT_ROOT'; O=R+'/apex_fix_20261221'
d=pd.read_csv(O+'/apex_all.csv',dtype={'code':str}); s=pd.read_csv(R+'/b2b_size/02b_size.csv',dtype={'code':str}).set_index('code')
res={'n':int(len(d)),'n_err':int(d.err.notna().sum()) if 'err' in d else 0}
d=d[d.lt_old.notna()].copy(); d=d.set_index('code',drop=False)
# validation against stored carina
m=s.loc[d.index]
val=dict(n=int(len(d)),status_mismatch=int((m.carina_status.map({'split':'split','no_split':'no_split'}).fillna('other')!=d.cs_old.fillna('x')).sum()))
both=d.cs_old.eq('split')&m.carina_status.eq('split')
val['slice_mismatch']=int((d.cz_old[both]!=m.slice_carina[both]).sum()); val['n_both_split']=int(both.sum())
val['below_max_abs_diff_mm']=float((d.cb_old[both]-m.carina_below_lung_top_mm[both]).abs().max())
res['validation_old_vs_stored']=val
d['mm']=d.zz
def pct(x): return {k:float(v) for k,v in zip(['min','p25','median','p75','p95','p99','max'],np.percentile(x,[0,25,50,75,95,99,100]))}
for k in ['A','B','AB']:
    d['sh_'+k]=(d.lt_old-d['lt_'+k])*d.zz
    x=d['sh_'+k].dropna()
    res['shift_'+k]=dict(n=int(len(x)),gt0=int((x>0).sum()),ge2=int((x>=2).sum()),ge5=int((x>=5).sum()),ge10=int((x>=10).sum()),ge20=int((x>=20).sum()),dist=pct(x),
        hist={'0':int((x==0).sum()),'(0,2)':int(((x>0)&(x<2)).sum()),'[2,5)':int(((x>=2)&(x<5)).sum()),'[5,10)':int(((x>=5)&(x<10)).sum()),'[10,20)':int(((x>=10)&(x<20)).sum()),'>=20':int((x>=20).sum())})
d['stray_ml']=d.stray_vox_above_A*(d.zx*2)*(d.zy*2)*d.zz/1000.0
res['stray']=dict(n_cases_with_stray_above_A=int((d.stray_vox_above_A>0).sum()),n_old_apex_is_stray_ge5mm=int((d.sh_A>=5).sum()),stray_ml_dist=pct(d.stray_ml[d.stray_vox_above_A>0]) if (d.stray_vox_above_A>0).any() else None,
   area_old_top_cm2_when_shift_ge5=pct(d.area_old_top_cm2[d.sh_A>=5]) if (d.sh_A>=5).any() else None,n_cc_keep_dist=d.n_cc_keep.value_counts().to_dict(),frac_keep_min=float(d.frac_keep.min()))
res['n_cases_B_nan']=int(d.lt_B.isna().sum())
# carina
LO,HI=62.5,115.0
def flag(cb,st,lo,hi): return (st.eq('split')&((cb<lo)|(cb>hi)))
sp_old=d.cs_old.eq('split'); 
for k in ['old','A','B','AB']:
    st=d['cs_'+k]; cb=d['cb_'+k]
    q=np.percentile(cb[st.eq('split')],[0.5,99.5])
    res['carina_'+k]=dict(n_split=int(st.eq('split').sum()),status=st.value_counts().to_dict(),flag_window_6250_11500=int(flag(cb,st,LO,HI).sum()),rederived_window=[float(q[0]),float(q[1])],flag_rederived_window=int(flag(cb,st,*q).sum()),
        below_dist=pct(cb[st.eq('split')]))
for k in ['A','B','AB']:
    ds=((d['cz_'+k]-d.cz_old)*d.zz); mk=d.cs_old.eq('split')&d['cs_'+k].eq('split')
    res['carina_slice_change_'+k]=dict(n_compared=int(mk.sum()),n_changed=int((ds[mk]!=0).sum()),n_ge2mm=int((ds[mk].abs()>=2).sum()),n_ge5mm=int((ds[mk].abs()>=5).sum()),max_abs_mm=float(ds[mk].abs().max()),status_changed=int((d.cs_old!=d['cs_'+k]).sum()))
    fo=flag(d.cb_old,d.cs_old,LO,HI); fn=flag(d['cb_'+k],d['cs_'+k],LO,HI)
    res['flag_transition_'+k]=dict(old=int(fo.sum()),new=int(fn.sum()),both=int((fo&fn).sum()),old_only=int((fo&~fn).sum()),new_only=int((~fo&fn).sum()))
# Dw,carina change (indicative only)
import os
dwd=[]
for c,r in d.iterrows():
    if r.cs_A=='split' and r.cs_old=='split' and r.cz_A!=r.cz_old:
        p=f"{R}/{r.src}/dw_z/{c}.npz"
        try:
            z=np.load(p); dwd.append((c,float(z['dw_cm'][int(r.cz_A)]-z['dw_cm'][int(r.cz_old)])))
        except Exception as e: dwd.append((c,np.nan))
x=np.array([v for _,v in dwd],float)
res['dw_carina_indicative_A']=dict(n_changed=len(dwd),n_nan=int(np.isnan(x).sum()),abs_max_cm=float(np.nanmax(np.abs(x))) if len(x) else 0,abs_median_cm=float(np.nanmedian(np.abs(x))) if len(x) else 0)
json.dump(res,open(O+'/apex_summary.json','w'),indent=1)
# private lists
d[['code','src','lt_old','lt_A','lt_B','sh_A','sh_B','cz_old','cz_A','cz_B','cb_old','cb_A','cb_B','stray_ml','area_old_top_cm2','area_A_top_cm2']].to_csv(O+'/PRIVATE_apex_cases.csv',index=False)
fo=flag(d.cb_old,d.cs_old,LO,HI); fn=flag(d.cb_A,d.cs_A,LO,HI)
d[fo|fn][['code','cz_old','cz_A','cb_old','cb_A']].assign(flag_old=fo[fo|fn],flag_new=fn[fo|fn]).to_csv(O+'/PRIVATE_carina_flag_lists.csv',index=False)
print(json.dumps(res,indent=1)[:6000])
