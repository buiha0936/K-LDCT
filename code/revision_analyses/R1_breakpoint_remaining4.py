# NOTE (release): private absolute paths were replaced by placeholders in CAPITALS (KLDCT_ROOT, NIFTI_DIR, WORK_DIR, ...).
# Set them to your own directories (see README, section 'Path placeholders'). Needs image data that are NOT released unless stated.
"""Fills remaining 4 Table S1 wild p. Code copied from R1_breakpoint.py (run() unchanged)."""
import sys, json, numpy as np, pandas as pd
from scipy import stats
SEED=20261221
IN=r"WORKSPACE_DIR"
rng=np.random.default_rng(SEED)
D=pd.read_csv(IN+"/03_dose_dw_per_case_20261221.csv",dtype={"code":str})
TESTS=[("SSDE_meanz_mGy","Dw_avg_cm"),("SSDE_meanz_mGy","Dw_center_cm"),("DLP_mGycm","Dw_avg_cm"),("DLP_mGycm","Dw_carina_cm"),("CTDIvol_mGy","Dw_avg_cm"),
 # remaining 4, appended after the original 5 so the RNG stream of the first 5 is identical to the original run
 ("CTDIvol_mGy","Dw_center_cm"),("CTDIvol_mGy","Dw_carina_cm"),("DLP_mGycm","Dw_center_cm"),("SSDE_meanz_mGy","Dw_carina_cm")]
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
json.dump(dict(rule="same rule/code as R1_breakpoint.py; first 5 tests repeated for reproduction check (shared rng, seed 20261221), then 4 new",tests=res),open(IN+"/03_breakpoints_remaining4_20261221.json","w"),indent=1,default=float)
for o in res: print(o["test"],"n",o["n"],"tau %.4f idx %d"%(o["breakpoint"],o["grid_index"]),"p_w %.4f p_i %.3f"%(o["p_wild"],o["p_iid"]),"dBIC %.2f"%o["delta_BIC_seg_minus_lin"],"edge",o["at_grid_edge"],o["in_outer10pct_of_grid"],"sup",o["supported_primary"])
