# NOTE (release): private absolute paths were replaced by placeholders in CAPITALS (KLDCT_ROOT, NIFTI_DIR, WORK_DIR, ...).
# Set them to your own directories (see README, section 'Path placeholders'). Needs image data that are NOT released unless stated.
"""FIXED ANALYSIS RULE (written before running, 2026-12-21):
 model: y = a + b x + c max(x - tau, 0) vs linear H0; tau grid = 81 equally spaced quantiles of x between 10% and 90% (outer 10% each end excluded);
 statistic sup-F; p = wild (Rademacher) bootstrap under the linear fit, B=1999, p=(1+#>=obs)/(B+1); also iid residual bootstrap p (B=999) for continuity.
 Bonferroni: m=5 pre-specified family -> 0.0100; m=9 (all 9 tests run on pooled data) -> 0.0056; m=15 (9 pooled + 6 group-A tests of the earlier, since dropped, split analysis) -> 0.0033.
 Primary decision threshold alpha=0.05/15. A breakpoint is 'supported' only if p<alpha AND delta BIC (seg - lin) < 0 AND tau is not within the outer 10% of the grid (index <8 or >72) .
 Boundary flag: tau == grid min or max. CI of tau by residual bootstrap of the segmented fit (999) when p<0.05."""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0,"KLDCT_ROOT/review1/scripts"); sys.dont_write_bytecode=True
from R1_common import *
rng=np.random.default_rng(SEED)
D=pd.read_csv(IN+"/03_dose_dw_per_case.csv",dtype={"code":str})
TESTS=[("SSDE_meanz_mGy","Dw_avg_cm"),("SSDE_meanz_mGy","Dw_center_cm"),("DLP_mGycm","Dw_avg_cm"),("DLP_mGycm","Dw_carina_cm"),("CTDIvol_mGy","Dw_avg_cm")]
def hinge(x,Y,grid):
    n=len(x);A0=np.c_[np.ones(n),x];Q0,_=np.linalg.qr(A0);rss0=((Y-Q0@(Q0.T@Y))**2).sum(0)
    best=np.full(Y.shape[1],np.inf);bi=np.zeros(Y.shape[1],int)
    for i,c in enumerate(grid):
        Q,_=np.linalg.qr(np.c_[A0,np.maximum(x-c,0)]);r=((Y-Q@(Q.T@Y))**2).sum(0);u=r<best;best[u]=r[u];bi[u]=i
    return rss0,best,bi
def run(xn,yn,Bw=1999,Bi=999):
    m=D[xn].notna()&D[yn].notna();x=D.loc[m,xn].values.astype(float);y=D.loc[m,yn].values.astype(float);n=len(x)
    grid=np.quantile(x,np.linspace(0.1,0.9,81))
    r0,r1,bi=hinge(x,y[:,None],grid);F=((r0-r1)/(r1/(n-3)))[0];i=int(bi[0]);tau=float(grid[i])
    A0=np.c_[np.ones(n),x];b0=np.linalg.lstsq(A0,y,rcond=None)[0];fit0=A0@b0;res0=y-fit0
    def boot(B,kind):
        out=[]
        for s in range(0,B,200):
            k=min(200,B-s)
            if kind=="wild": e=res0[:,None]*rng.choice([-1.0,1.0],(n,k))
            else: e=res0[rng.integers(0,n,(n,k))]
            a0,a1,_=hinge(x,fit0[:,None]+e,grid);out.append((a0-a1)/(a1/(n-3)))
        return np.concatenate(out)
    pw=(1+np.sum(boot(Bw,"wild")>=F))/(Bw+1);pi=(1+np.sum(boot(Bi,"iid")>=F))/(Bi+1)
    A=np.c_[A0,np.maximum(x-tau,0)];b=np.linalg.lstsq(A,y,rcond=None)[0]
    dbic=float(n*np.log(r1[0]/r0[0])+2*np.log(n))
    o=dict(test=f"{yn}~{xn}",n=int(n),breakpoint=tau,grid_index=i,grid_range=[float(grid[0]),float(grid[-1])],supF=float(F),p_wild=float(pw),p_iid=float(pi),delta_BIC_seg_minus_lin=dbic,slope_left=float(b[1]),slope_right=float(b[1]+b[2]),
       at_grid_edge=bool(i in (0,80)),in_outer10pct_of_grid=bool(i<8 or i>72),r2_linear=float(1-r0[0]/((y-y.mean())**2).sum()),r2_segmented=float(1-r1[0]/((y-y.mean())**2).sum()))
    if min(pw,pi)<0.05:
        fit1=A@b;res1=y-fit1;cb=[]
        for s in range(0,999,200):
            k=min(200,999-s);_,_,bj=hinge(x,fit1[:,None]+res1[rng.integers(0,n,(n,k))],grid);cb.append(grid[bj])
        cb=np.concatenate(cb);o["breakpoint_ci95_boot"]=[float(np.percentile(cb,2.5)),float(np.percentile(cb,97.5))]
    for lab,a in [("0.0100_m5",0.01),("0.0056_m9",0.05/9),("0.0033_m15",0.05/15)]: o["p_wild_lt_"+lab]=bool(pw<a)
    o["supported_primary"]=bool(pw<0.05/15 and dbic<0 and not o["in_outer10pct_of_grid"])
    return o
res=[run(xn,yn) for yn,xn in TESTS]
# SSDE with CTDIvol covariate and CTDIvol-Dw structure (CTDIvol as measured variable, no group split)
extra={}
for xn in ["Dw_avg_cm","Dw_center_cm"]:
    m=D[xn].notna(); extra["SSDE~"+xn+"+CTDIvol"]=ols(np.c_[D.loc[m,xn],D.loc[m,"CTDIvol_mGy"]],D.loc[m,"SSDE_meanz_mGy"].values,["Dw","CTDIvol"])
    extra["corr_CTDIvol_"+xn]=float(np.corrcoef(D.loc[m,xn],D.loc[m,"CTDIvol_mGy"])[0,1])
extra["CTDIvol_values"]={str(k):int(v) for k,v in D.CTDIvol_mGy.round(2).value_counts().sort_index().items()}
extra["SSDE_over_CTDIvol"]=dict(mean=float((D.SSDE_meanz_mGy/D.CTDIvol_mGy).mean()),sd=float((D.SSDE_meanz_mGy/D.CTDIvol_mGy).std()),min=float((D.SSDE_meanz_mGy/D.CTDIvol_mGy).min()),max=float((D.SSDE_meanz_mGy/D.CTDIvol_mGy).max()))
# Task 4 recomputation of key report numbers
v={}
for c in ["CTDIvol_mGy","DLP_mGycm","ED_mSv","Dw_avg_cm","Dw_center_cm","Dw_carina_cm","SSDE_meanz_mGy","SSDE_Dwavg_mGy","SSDE_Dwcenter_mGy","mA","range_mm"]:
    a=D[c].dropna();v[c]=dict(n=int(len(a)),mean=float(a.mean()),sd=float(a.std(ddof=1)),median=float(a.median()),q1=float(a.quantile(.25)),q3=float(a.quantile(.75)),min=float(a.min()),max=float(a.max()))
for xn in ["Dw_avg_cm","Dw_center_cm","Dw_carina_cm"]:
    for yn in ["CTDIvol_mGy","DLP_mGycm","SSDE_meanz_mGy"]:
        m=D[xn].notna();x=D.loc[m,xn].values;y=D.loc[m,yn].values;r,_,ci=pearson(x,y);l=ols(x[:,None],y,["s"]);ll=ols(x[:,None],np.log(y),["s"])
        v[f"{yn}~{xn}"]=dict(r=float(r),ci=ci,rho=float(stats.spearmanr(x,y)[0]),slope=l["s"]["coef"],slope_ci=l["s"]["ci95"],r2=l["r2"],pct_per_cm=float((np.exp(ll["s"]["coef"])-1)*100),ll_ci=[float((np.exp(q)-1)*100) for q in ll["s"]["ci95"]],ll_r2=ll["r2"])
v["range~Dw_avg"]=float(np.corrcoef(D.Dw_avg_cm,D.range_mm)[0,1]);v["range~DLP"]=float(np.corrcoef(D.range_mm,D.DLP_mGycm)[0,1])
v["mA_counts"]={str(k):int(c) for k,c in D.mA.value_counts().items()}
sz=pd.read_csv(IN+"/02b_size.csv",dtype={"code":str});v["carina_status_counts"]=sz.carina_status.value_counts().to_dict();v["Dw_carina_missing_codes"]=D.code[D.Dw_carina_cm.isna()].tolist()
v["carina_status_of_missing"]=sz.set_index("code").loc[D.code[D.Dw_carina_cm.isna()],"carina_status"].to_dict()
v["trunc"]=dict(n_trunc_flag=int(D.trunc_flag.sum()),n_severe=int(D.trunc_flag_severe.sum()),n_any_trunc_slice=int(D.any_trunc_slice.sum()),n_corrected=int((D.n_corrected_slices>0).sum()))
v["dw_corr_delta"]=dict(mean=float((D.Dw_avg_corr_cm-D.Dw_avg_cm).mean()),sd=float((D.Dw_avg_corr_cm-D.Dw_avg_cm).std()),max=float((D.Dw_avg_corr_cm-D.Dw_avg_cm).max()))
v["quantiles_Dw"]={c:[float(q) for q in D[c].quantile([.1,.9])] for c in ["Dw_avg_cm","Dw_center_cm","Dw_carina_cm"]}
ssdeA=D.SSDE_meanz_mGy-D.SSDE_Dwavg_mGy;ssdeC=D.SSDE_meanz_mGy-D.SSDE_Dwcenter_mGy;v["ba_avg"]=dict(mean=float(ssdeA.mean()),loa=[float(ssdeA.mean()-1.96*ssdeA.std()),float(ssdeA.mean()+1.96*ssdeA.std())]);v["ba_center"]=dict(mean=float(ssdeC.mean()),loa=[float(ssdeC.mean()-1.96*ssdeC.std()),float(ssdeC.mean()+1.96*ssdeC.std())],pct=float((ssdeC/D.SSDE_Dwcenter_mGy).mean()*100))
# TG-204 f(Dw) and ED
f=3.704369*np.exp(-0.03671937*D.Dw_avg_cm);v["ssde_check_Dwavg_formula_maxdiff"]=float((D.CTDIvol_mGy*f-D.SSDE_Dwavg_mGy).abs().max())
v["ED_check_maxdiff"]=float((D.DLP_mGycm*0.014-D.ED_mSv).abs().max())
json.dump(dict(rule=__doc__,breakpoint=res,extra=extra,verify_recomputed=v),open(OUT+"/R1_breakpoint.json","w"),indent=1,default=float)
for o in res: print(o["test"],"n",o["n"],"tau %.2f idx %d"%(o["breakpoint"],o["grid_index"]),"p_w %.4f p_i %.3f"%(o["p_wild"],o["p_iid"]),"dBIC %.1f"%o["delta_BIC_seg_minus_lin"],"edge",o["at_grid_edge"],o["in_outer10pct_of_grid"],"sup",o["supported_primary"],o.get("breakpoint_ci95_boot"))
