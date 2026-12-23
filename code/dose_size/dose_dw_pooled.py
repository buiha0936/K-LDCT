# NOTE (release): private absolute paths were replaced by placeholders in CAPITALS (KLDCT_ROOT, NIFTI_DIR, WORK_DIR, ...).
# Set them to your own directories (see README, section 'Path placeholders'). Needs image data that are NOT released unless stated.
import json, sys, numpy as np, pandas as pd
from scipy import stats
import statsmodels.api as sm
SEED=20261220
rng=np.random.default_rng(SEED)
D=pd.read_csv("03_dose_dw_per_case.csv",dtype={"code":str})
old=json.load(open("03_dose_dw_stats.json"))
assert len(D)==2100 and D.code.is_unique
Y={"CTDIvol_mGy":"CTDIvol_mGy","DLP_mGycm":"DLP_mGycm","SSDE_meanz_mGy":"SSDE_meanz_mGy","ED_mSv":"ED_mSv"}
X=["Dw_avg_cm","Dw_center_cm","Dw_carina_cm"]
def desc(a):
    a=np.asarray(a,float);a=a[~np.isnan(a)]
    q=np.percentile(a,[2.5,25,50,75,97.5])
    return dict(n=int(a.size),mean=float(a.mean()),sd=float(a.std(ddof=1)) if a.size>1 else None,median=float(q[2]),q1=float(q[1]),q3=float(q[3]),min=float(a.min()),max=float(a.max()),p2_5=float(q[0]),p97_5=float(q[4]))
def corr(x,y,B=2000):
    m=~(np.isnan(x)|np.isnan(y));x=x[m];y=y[m];n=len(x)
    r,p=stats.pearsonr(x,y);z=np.arctanh(r);se=1/np.sqrt(n-3)
    rho,ps=stats.spearmanr(x,y)
    bs=[]
    for _ in range(B):
        i=rng.integers(0,n,n);bs.append(stats.spearmanr(x[i],y[i])[0])
    return dict(n=int(n),pearson_r=float(r),pearson_p=float(p),pearson_ci95=[float(np.tanh(z-1.96*se)),float(np.tanh(z+1.96*se))],spearman_rho=float(rho),spearman_p=float(ps),spearman_ci95_boot=[float(np.percentile(bs,2.5)),float(np.percentile(bs,97.5))])
def ols(x,y):
    m=~(np.isnan(x)|np.isnan(y));x=x[m];y=y[m]
    f=sm.OLS(y,sm.add_constant(x)).fit(cov_type="HC3");ci=f.conf_int()[1]
    return dict(n=int(len(x)),intercept=float(f.params[0]),slope=float(f.params[1]),slope_ci95=[float(ci[0]),float(ci[1])],slope_p=float(f.pvalues[1]),r2=float(f.rsquared),resid_sd=float(np.sqrt(f.scale)))
def reg(x,y):
    lin=ols(x,y);ll=ols(x,np.log(y));s=ll["slope"];c=ll["slope_ci95"]
    ll["pct_per_cm"]=float((np.exp(s)-1)*100);ll["pct_per_cm_ci95"]=[float((np.exp(c[0])-1)*100),float((np.exp(c[1])-1)*100)]
    return dict(linear=lin,loglinear=ll)
def hinge_fit(x,Ymat,grid):
    n=len(x);A0=np.c_[np.ones(n),x];P0=A0@np.linalg.pinv(A0)
    rss0=((Ymat-P0@Ymat)**2).sum(0)
    best=np.full(Ymat.shape[1],np.inf);bc=np.zeros(Ymat.shape[1])
    for c in grid:
        A=np.c_[A0,np.maximum(x-c,0)];Q,_=np.linalg.qr(A);R=Ymat-Q@(Q.T@Ymat);rss=(R**2).sum(0)
        u=rss<best;best[u]=rss[u];bc[u]=c
    return rss0,best,bc
def bp(x,y,B=999):
    m=~(np.isnan(x)|np.isnan(y));x=x[m];y=y[m];n=len(x)
    grid=np.quantile(x,np.linspace(0.1,0.9,81))
    rss0,rss1,c=hinge_fit(x,y[:,None],grid);rss0=rss0[0];rss1=rss1[0];c=c[0]
    supF=(rss0-rss1)/(rss1/(n-3))
    A0=np.c_[np.ones(n),x];b0=np.linalg.lstsq(A0,y,rcond=None)[0];fit0=A0@b0;res0=y-fit0
    idx=rng.integers(0,n,(B,n));Yb=(fit0[:,None]+res0[idx.T])
    r0,r1,_=hinge_fit(x,Yb,grid);sf=(r0-r1)/(r1/(n-3))
    p=(1+np.sum(sf>=supF))/(B+1)
    A=np.c_[A0,np.maximum(x-c,0)];b=np.linalg.lstsq(A,y,rcond=None)[0]
    dbic=n*np.log(rss1/rss0)+2*np.log(n)
    out=dict(n=int(n),supF=float(supF),breakpoint=float(c),p_boot=float(p),B=B,delta_BIC_seg_minus_lin=float(dbic),slope_left=float(b[1]),slope_right=float(b[1]+b[2]),grid_range=[float(grid[0]),float(grid[-1])],**{"significant_0.05":bool(p<0.05)})
    if p<0.05:
        fit1=A@b;res1=y-fit1;i2=rng.integers(0,n,(B,n));Yb2=fit1[:,None]+res1[i2.T]
        _,_,cb=hinge_fit(x,Yb2,grid);out["breakpoint_ci95_boot"]=[float(np.percentile(cb,2.5)),float(np.percentile(cb,97.5))]
    return out
new=json.loads(json.dumps(old))
for k in ["A_2p77_vs_2p98","ctdivol_by_mA","correlation_corrected_Dw_A"]: new.pop(k,None)
new["meta"].pop("mA_groups",None);new["meta"]["mA_counts"]=old["meta"]["mA_counts"]
new["meta"]["analysis"]="pooled n=2100, no grouping by mA or session"
mA=D.mA.values
new["mA_descriptive_all"]=dict(desc(mA),note="tube current of the whole set (mA), not split into groups")
new["ctdivol_value_counts_all"]={str(k):int(v) for k,v in D.CTDIvol_mGy.round(2).value_counts().sort_index().items()}
new["descriptive"]={"all":old["descriptive"]["all"]}
cols=list(old["descriptive"]["all"].keys())
for c in cols:
    new["descriptive"]["all"][c]=desc(D[c].values) if c in D else old["descriptive"]["all"][c]
cor={};rg={};bpr={}
for xn in X:
    for yn in Y:
        cor[f"{yn}~{xn}"]=corr(D[xn].values,D[yn].values)
        if yn!="ED_mSv":
            rg[f"{yn}~{xn}"]=reg(D[xn].values,D[yn].values)
            bpr[f"{yn}~{xn}"]=bp(D[xn].values,D[yn].values)
cor["range_vs_Dwavg_all"]=corr(D.Dw_avg_cm.values,D.range_mm.values);cor["range_vs_DLP_all"]=corr(D.range_mm.values,D.DLP_mGycm.values)
new["correlation"]={"all":{k:v for k,v in cor.items() if not k.startswith("range")},"range_vs_Dwavg_all":cor["range_vs_Dwavg_all"],"range_vs_DLP_all":cor["range_vs_DLP_all"]}
new["regression"]={"all":rg}
new["breakpoint"]["results"]={"all":bpr}
new["breakpoint"]["method"]=old["breakpoint"]["method"].replace("Bonferroni across 3 outcomes -> 0.0167","Bonferroni across 9 tests (3 outcomes x 3 Dw definitions) -> 0.0056")
new["correlation_corrected_Dw"]={"CTDIvol_mGy":corr(D.Dw_avg_corr_cm.values,D.CTDIvol_mGy.values),"DLP_mGycm":corr(D.Dw_avg_corr_cm.values,D.DLP_mGycm.values),"SSDE_meanz_corr_mGy":corr(D.Dw_avg_corr_cm.values,D.SSDE_meanz_corr_mGy.values)}
# compare with old pooled
diff={}
for k,v in old["correlation"]["all"].items():
    diff["r:"+k]=abs(v["pearson_r"]-new["correlation"]["all"][k]["pearson_r"])
for k,v in old["breakpoint"]["results"]["all"].items():
    n_=bpr[k];diff["bp:"+k]=(v["breakpoint"],n_["breakpoint"],v["p_boot"],n_["p_boot"],v["supF"],n_["supF"])
print("maxdiff r",max(v for k,v in diff.items() if k.startswith("r:")))
for k,v in diff.items():
    if k.startswith("bp"): print(k,[round(float(a),4) for a in v])
json.dump(new,open("out/03_dose_dw_stats_new.json","w"),indent=1,ensure_ascii=False)
