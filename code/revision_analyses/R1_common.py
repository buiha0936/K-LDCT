# NOTE (release): private absolute paths were replaced by placeholders in CAPITALS (KLDCT_ROOT, NIFTI_DIR, WORK_DIR, ...).
# Set them to your own directories (see README, section 'Path placeholders'). Needs image data that are NOT released unless stated.
import numpy as np
from scipy import stats
import statsmodels.api as sm
R="KLDCT_ROOT"; W=R+"/review1"; IN=W+"/in"; OUT=W+"/out"
SEED=20261221
def pearson(x,y):
    r,p=stats.pearsonr(x,y); n=len(x); z=np.arctanh(r); se=1/np.sqrt(n-3)
    return r,p,[float(np.tanh(z-1.96*se)),float(np.tanh(z+1.96*se))]
def spearman_ci(x,y,rng,B=1000):
    n=len(x); rho,p=stats.spearmanr(x,y); out=np.empty(B)
    for s in range(0,B,100):
        idx=rng.integers(0,n,(min(100,B-s),n))
        xr=stats.rankdata(x[idx],axis=1); yr=stats.rankdata(y[idx],axis=1)
        xr-=xr.mean(1,keepdims=True); yr-=yr.mean(1,keepdims=True)
        out[s:s+100]=(xr*yr).sum(1)/np.sqrt((xr**2).sum(1)*(yr**2).sum(1))
    return float(rho),float(p),[float(np.percentile(out,2.5)),float(np.percentile(out,97.5))]
def ols(X,y,names):
    f=sm.OLS(y,sm.add_constant(X)).fit(cov_type="HC3"); ci=f.conf_int()
    res=dict(n=int(len(y)),r2=float(f.rsquared),resid_sd=float(np.sqrt(f.scale)))
    for i,nm in enumerate(names):
        res[nm]=dict(coef=float(f.params[i+1]),ci95=[float(ci[i+1,0]),float(ci[i+1,1])],p=float(f.pvalues[i+1]))
    res["intercept"]=float(f.params[0]); return res
