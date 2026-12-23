# NOTE (release): private absolute paths were replaced by placeholders in CAPITALS (KLDCT_ROOT, NIFTI_DIR, WORK_DIR, ...).
# Set them to your own directories (see README, section 'Path placeholders'). Needs image data that are NOT released unless stated.
"""Figure 2 and S1-S4 from the n = 2100 (22/12) per-case table. Usage: python dose_figs_v4.py PER_CASE.csv STATS.json OUTDIR
Same layout as dose_dw_pooled_figs.py / the 21/12 figures; titles are computed from the data (r, rho) and p/breakpoint from the stats json."""
import sys, json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats as st
from statsmodels.nonparametric.smoothers_lowess import lowess
plt.rcParams.update({"font.size":9,"text.color":"black","axes.labelcolor":"black","xtick.color":"black","ytick.color":"black","axes.edgecolor":"black","axes.spines.top":False,"axes.spines.right":False,"font.family":"DejaVu Sans"})
D=pd.read_csv(sys.argv[1],dtype={"code":str}); S=json.load(open(sys.argv[2])); O=sys.argv[3]; assert len(D)==2100
C="#0072B2";Or="#D55E00";G="#009E73"
def save(f,n): f.savefig(O+"/"+n,dpi=300,bbox_inches="tight");plt.close(f)
bpr=S["breakpoint"]["results"]["all"]; log={}
f,ax=plt.subplots(3,2,figsize=(7.5,9))
ys=[("CTDIvol_mGy","CTDIvol (mGy)"),("DLP_mGycm","DLP (mGy cm)"),("SSDE_meanz_mGy","SSDE (mGy)")]; xs=[("Dw_avg_cm","Dw,avg (cm)"),("Dw_center_cm","Dw,center (cm)")]
for i,(y,yl) in enumerate(ys):
    for j,(x,xl) in enumerate(xs):
        a=ax[i,j];a.scatter(D[x],D[y],s=4,alpha=.35,color=C,edgecolors="none")
        b=np.polyfit(D[x],D[y],1);xx=np.linspace(D[x].min(),D[x].max(),50);a.plot(xx,np.polyval(b,xx),color=Or,lw=1.5,label="linear fit")
        r=st.pearsonr(D[x],D[y])[0]; rho=st.spearmanr(D[x],D[y])[0]; log[f"{y}~{x}"]=dict(r=float(r),rho=float(rho),n=len(D))
        a.set_xlabel(xl);a.set_ylabel(yl);a.set_title(f"r = {r:.3f}, rho = {rho:.3f} (n = {len(D)})",fontsize=8)
        if i==0 and j==0:a.legend(frameon=False,fontsize=7)
f.tight_layout();save(f,"dose_dw_scatter_20261222_v4.png")
f,ax=plt.subplots(1,2,figsize=(7.5,3.4))
for a,(c,l) in zip(ax,[("SSDE_Dwavg_mGy","SSDE(Dw,avg)"),("SSDE_Dwcenter_mGy","SSDE(Dw,center)")]):
    m=(D.SSDE_meanz_mGy+D[c])/2;d=D.SSDE_meanz_mGy-D[c];b=d.mean();s=d.std(ddof=1); log["BA_"+c]=dict(bias=float(b),lo=float(b-1.96*s),hi=float(b+1.96*s))
    a.scatter(m,d,s=4,alpha=.35,color=C,edgecolors="none");a.axhline(b,color=Or);a.axhline(b-1.96*s,color="black",ls="--",lw=.8);a.axhline(b+1.96*s,color="black",ls="--",lw=.8)
    a.set_xlabel(f"Mean of SSDE(z) and {l} (mGy)");a.set_ylabel(f"SSDE(z) minus {l} (mGy)");a.set_title(f"bias {b:.3f}, LoA {b-1.96*s:.3f} to {b+1.96*s:.3f} mGy",fontsize=8)
f.tight_layout();save(f,"dose_dw_bland_altman_20261222_v4.png")
f,ax=plt.subplots(2,3,figsize=(8,5))
for a,(c,l) in zip(ax.ravel(),[("mA","Tube current (mA)"),("CTDIvol_mGy","CTDIvol (mGy)"),("DLP_mGycm","DLP (mGy cm)"),("Dw_avg_cm","Dw,avg (cm)"),("SSDE_meanz_mGy","SSDE (mGy)"),("ED_mSv","Estimated effective dose (mSv)")]):
    a.hist(D[c],bins=40,color=C,edgecolor="white",lw=.3);a.axvline(D[c].median(),color=Or,lw=1.2);a.set_xlabel(l);a.set_ylabel("Number of cases");a.set_title(f"median {D[c].median():.2f}, range {D[c].min():.2f} to {D[c].max():.2f}",fontsize=8)
f.tight_layout();save(f,"dose_dw_distributions_20261222_v4.png")
f,ax=plt.subplots(1,3,figsize=(9,3.2))
ax[0].hist(D.pct_trunc_slices,bins=40,color=C,edgecolor="white",lw=.3);ax[0].set_xlabel("Truncated slices per case (%)");ax[0].set_ylabel("Number of cases")
d=D.Dw_avg_corr_cm-D.Dw_avg_cm;ax[1].scatter(D.Dw_avg_cm,d,s=4,alpha=.35,color=C,edgecolors="none");ax[1].set_xlabel("Dw,avg before correction (cm)");ax[1].set_ylabel("Change in Dw,avg (cm)")
d2=D.SSDE_meanz_corr_mGy-D.SSDE_meanz_mGy;ax[2].scatter(D.Dw_avg_cm,d2,s=4,alpha=.35,color=C,edgecolors="none");ax[2].set_xlabel("Dw,avg before correction (cm)");ax[2].set_ylabel("Change in SSDE (mGy)")
f.tight_layout();save(f,"dose_dw_truncation_20261222_v4.png")
f,ax=plt.subplots(1,2,figsize=(8,3.6))
for a,(x,xl) in zip(ax,xs):
    a.scatter(D[x],D.SSDE_meanz_mGy,s=4,alpha=.3,color=C,edgecolors="none")
    lw=lowess(D.SSDE_meanz_mGy,D[x],frac=.3);a.plot(lw[:,0],lw[:,1],color=Or,lw=1.8,label="LOWESS")
    b=np.polyfit(D[x],D.SSDE_meanz_mGy,1);xx=np.linspace(D[x].min(),D[x].max(),50);a.plot(xx,np.polyval(b,xx),color="black",ls="--",lw=1,label="linear fit")
    r=bpr[f"SSDE_meanz_mGy~{x}"];log["bp_"+x]=dict(breakpoint=r["breakpoint"],p_boot=r["p_boot"]);a.axvline(r["breakpoint"],color=G,lw=1,label=f"breakpoint {r['breakpoint']:.1f} cm (p = {r['p_boot']:.3f})")
    a.set_xlabel(xl);a.set_ylabel("SSDE (mGy)");a.legend(frameon=False,fontsize=7)
f.tight_layout();save(f,"dose_dw_ssde_lowess_20261222_v4.png")
json.dump(log,open(O+"/dose_figs_v4_log.json","w"),indent=1)
