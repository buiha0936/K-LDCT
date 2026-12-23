# NOTE (release): private absolute paths were replaced by placeholders in CAPITALS (KLDCT_ROOT, NIFTI_DIR, WORK_DIR, ...).
# Set them to your own directories (see README, section 'Path placeholders'). Needs image data that are NOT released unless stated.
import sys, json, numpy as np, pandas as pd
sys.dont_write_bytecode=True
WS=sys.argv[1]; SEED=20261221; B=2000
D=pd.read_csv(WS+"/03_dose_dw_per_case_20261221.csv",dtype={"code":str})[["code","Dw_avg_cm","Dw_center_cm","CTDIvol_mGy"]]
P=pd.read_csv(WS+"/03_phase2_cnr_per_case_20261221.csv",dtype={"folder_code":str}).rename(columns={"folder_code":"code"})[["code","sd_aorta_HU"]].merge(pd.read_csv(WS+"/03_phase2_cnr_postbm3d_per_case_20261221.csv",dtype={"folder_code":str}).rename(columns={"folder_code":"code"})[["code","flags"]],on="code",how="left")
T=pd.read_csv(WS+"/02c_nps_case_table_20261221.csv",dtype={"code":str})[["code","sigma_resid"]]
d=D.merge(P,on="code").merge(T,on="code",how="left")
flag=d["flags"].fillna("").str.contains("LUNG_MEAN_IMPLAUSIBLE")
def hc3(x,y):
    X=np.c_[np.ones(len(x)),x]; XtXi=np.linalg.inv(X.T@X); b=XtXi@X.T@y; e=y-X@b
    h=np.einsum('ij,jk,ik->i',X,XtXi,X); w=(e/(1-h))**2
    V=XtXi@(X.T*w)@X@XtXi; se=np.sqrt(V[1,1]); return b[1],se
def run(x,y,rng):
    m=np.isfinite(x)&np.isfinite(y)&(y>0); x=x[m]; ly=np.log(y[m]); n=len(x)
    b,se=hc3(x,ly); pc=lambda v:float((np.exp(v)-1)*100)
    bs=np.empty(B)
    for i in range(B):
        k=rng.integers(0,n,n); xs=x[k]; ys=ly[k]; bs[i]=np.polyfit(xs,ys,1)[0]
    return dict(n=int(n),b=float(b),pct_per_cm=pc(b),ci_hc3=[pc(b-1.96*se),pc(b+1.96*se)],ci_boot=[pc(np.percentile(bs,2.5)),pc(np.percentile(bs,97.5))],
                pct_if_100b=float(100*b),mu_eff_100b_cm1=float(b),mu_eff_expb_cm1=float(np.log(1+pc(b)/100)))
out={"definition":"OLS ln(y)=a+b*Dw_avg(cm); pct_per_cm=(exp(b)-1)*100; CI = HC3 (b +/-1.96 SE, as in R1_noise_dw.py) and case bootstrap percentile B=%d seed %d"%(B,SEED)}
sets={"aorta_sigma":("sd_aorta_HU",d.sd_aorta_HU),"nps_resid_sd":("sigma_resid",d.sigma_resid)}
for nm,(_,y) in sets.items():
    for tag,mask in [("all_n2100",np.ones(len(d),bool)),("excl_flag",~flag.values)]:
        for xn in ["Dw_avg_cm","Dw_center_cm"]:
            rng=np.random.default_rng(SEED)
            out[f"{nm}|{xn}|{tag}"]=run(d.loc[mask,xn].values.astype(float),y[mask].values.astype(float),rng)
out["n_flagged"]=int(flag.sum())
# nps n=2098 may need also nan-excl check
json.dump(out,open(WS+"/03_pctcm_20261221.json","w"),indent=1,ensure_ascii=False)
for k,v in out.items():
    if isinstance(v,dict): print(k,v["n"],round(v["pct_per_cm"],3),[round(a,3) for a in v["ci_hc3"]],[round(a,3) for a in v["ci_boot"]],round(v["mu_eff_100b_cm1"],4),round(v["mu_eff_expb_cm1"],4))
