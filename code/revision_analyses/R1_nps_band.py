# NOTE (release): private absolute paths were replaced by placeholders in CAPITALS (KLDCT_ROOT, NIFTI_DIR, WORK_DIR, ...).
# Set them to your own directories (see README, section 'Path placeholders'). Needs image data that are NOT released unless stated.
import sys, json, numpy as np, pandas as pd
sys.path.insert(0,"KLDCT_ROOT/review1/scripts"); sys.path.insert(0,"KLDCT_ROOT/b2c_noise/scripts"); sys.dont_write_bytecode=True
from R1_common import *
core=__import__("02c_nps_core")
z=np.load(R+"/phase2/state/nps_all/case_raw.npz")
tab=pd.read_csv(R+"/phase2/state/nps_all/case_table_nps.csv",dtype={"code":str})
def band(f,nps,fmax):
    k=(f>0)&(f<=fmax+1e-9); return float((f[k]*nps[k]).sum()/nps[k].sum()), float(nps[k].sum()/nps[f>0].sum())
out={}
for key in ["all","diff4"]:
    sid=z[key+"_sid"]; px=z[key+"_px"]; P=z[key+"_psd2d_cases"].astype(np.float64); rows=[]
    for s,p,psd in zip(sid,px,P):
        f,n=core.radial_profile(psd,p); nyq=0.5/p
        fp,fm=core.peak_mean_freq(f,n)
        a05,_=band(f,n,0.5) ; a048,_=band(f,n,0.48); amin,_=band(f,n,min(nyq,0.5))
        _,fr=band(f,n,0.5)
        rows.append(dict(code=str(s)[-4:],px=p,nyquist=nyq,kmax_f=f[-1],f_mean_used=fm,f_mean_0_nyq=band(f,n,nyq)[0],f_mean_0_0p5=a05,f_mean_0_0p48=a048,f_mean_0_min=amin,power_frac_below_0p5=fr))
    d=pd.DataFrame(rows); d["diff_0p5_minus_nyq"]=d.f_mean_0_0p5-d.f_mean_0_nyq; d["rel_pct"]=100*d.diff_0p5_minus_nyq/d.f_mean_0_nyq
    d.to_csv(OUT+f"/R1_nps_band_{key}.csv",index=False,float_format="%.6g")
    o=dict(n=len(d),nyquist=dict(min=d.nyquist.min(),median=d.nyquist.median(),max=d.nyquist.max()),px=dict(min=d.px.min(),median=d.px.median(),max=d.px.max()),
        n_px_gt_1p0=int((d.px>1.0).sum()),n_nyq_lt_0p5=int((d.nyquist<0.5).sum()),codes_px_gt_1p0=d.code[d.px>1.0].tolist(),n_px_ne_0p703125=int((abs(d.px-0.703125)>1e-4).sum()),
        max_abs_used_vs_recomputed=float(abs(d.f_mean_used-d.f_mean_0_nyq).max()),radial_fmax_equals_nyquist=bool(np.allclose(d.kmax_f,d.nyquist)))
    for c in ["f_mean_used","f_mean_0_nyq","f_mean_0_0p5","f_mean_0_0p48","f_mean_0_min","power_frac_below_0p5","diff_0p5_minus_nyq","rel_pct"]:
        o[c]=dict(mean=d[c].mean(),sd=d[c].std(ddof=1),median=d[c].median(),min=d[c].min(),max=d[c].max())
    o["spearman_fmean_used_vs_px"]=stats.spearmanr(d.f_mean_used,d.px)[0]; o["spearman_fmean_0p5_vs_px"]=stats.spearmanr(d.f_mean_0_0p5,d.px)[0]
    o["spearman_fmean_0p48_vs_px"]=stats.spearmanr(d.f_mean_0_0p48,d.px)[0]
    sub=d[abs(d.px-0.703125)<1e-3]; o["px0703_only"]=dict(n=len(sub),f_mean_nyq=[sub.f_mean_0_nyq.mean(),sub.f_mean_0_nyq.std(ddof=1)],f_mean_0p5=[sub.f_mean_0_0p5.mean(),sub.f_mean_0_0p5.std(ddof=1)],diff_mean=sub.diff_0p5_minus_nyq.mean(),power_frac_below_0p5=sub.power_frac_below_0p5.mean())
    bins=[0,0.7,0.7032,0.76,0.82,2]; lab=["<0.700","0.7031","0.703-0.760","0.760-0.820",">0.820"]
    d["stratum"]=pd.cut(d.px,bins=[0,0.7,0.7032,0.76,0.82,2],labels=lab,include_lowest=True)
    o["by_pixel_stratum"]={str(g):dict(n=len(x),nyq=x.nyquist.mean(),f_mean_nyq=x.f_mean_0_nyq.mean(),f_mean_0p5=x.f_mean_0_0p5.mean(),diff=x.diff_0p5_minus_nyq.mean(),power_below_0p5=x.power_frac_below_0p5.mean()) for g,x in d.groupby("stratum",observed=True)}
    # published f_mean (case_table) check
    if key=="all":
        m=tab.merge(d[["code","f_mean_used"]],on="code"); o["max_abs_vs_case_table_nps_csv"]=float(abs(m.f_mean-m.f_mean_used).max()); o["n_matched"]=len(m)
    out[key]=o
json.dump(out,open(OUT+"/R1_nps_band.json","w"),indent=1,default=float); print(json.dumps({k:{a:v[a] for a in ["n","nyquist","n_px_gt_1p0","max_abs_used_vs_recomputed","radial_fmax_equals_nyquist","f_mean_0_nyq","f_mean_0_0p5","diff_0p5_minus_nyq"]} for k,v in out.items()},indent=1,default=float))
