# NOTE (release): private absolute paths were replaced by placeholders in CAPITALS (KLDCT_ROOT, NIFTI_DIR, WORK_DIR, ...).
# Set them to your own directories (see README, section 'Path placeholders'). Needs image data that are NOT released unless stated.
"""Figure 1 (mean 1D NPS) and Figure 3 (noise vs Dw,avg, 21-slice block) from the 22/12 state. Usage: python -I fig13_v4.py WS OUTDIR"""
import sys, json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import stats
sys.dont_write_bytecode=True
WS, O = sys.argv[1], sys.argv[2]; sfx="20261222"
plt.rcParams.update({"font.size":9,"axes.edgecolor":"black","axes.labelcolor":"black","xtick.color":"black","ytick.color":"black","text.color":"black","font.family":"DejaVu Sans"})
# ---- Figure 1
c=pd.read_csv(f"{WS}/nps_1d_mean_curve_{sfx}.csv"); p=pd.read_csv(f"{WS}/nps_1d_mean_curve_px0703_{sfx}.csv"); m=json.load(open(f"{WS}/nps_1d_mean_meta_{sfx}.json"))
fig,ax=plt.subplots(figsize=(6.5,4.2))
ax.fill_between(c.f_cycles_per_mm,c.p2_5,c.p97_5,color="#9ecae1",alpha=0.6,label="2.5th to 97.5th percentile of cases")
ax.plot(c.f_cycles_per_mm,c["mean"],color="#08306b",lw=2,label=f"Mean of cases (n = {m['n_cases']})")
ax.plot(p.f_cycles_per_mm,p["mean"],color="#08306b",lw=1,ls="--",label=f"Mean, pixel 0.703 mm only (n = {m['n_px0703']}), to 0.70")
ax.axvline(m["f_mean_mean"],color="#d95f02",ls="--",lw=1.5,ymax=0.62,label=f"Mean frequency f_mean = {m['f_mean_mean']:.3f} cycles/mm (case mean, to Nyquist)")
ax.axvline(0.711,color="black",ls=":",lw=1.5,ymax=0.62,label="Nyquist, pixel 0.703 mm: 0.71 cycles/mm")
ax.set_xlim(0,0.75); ax.set_ylim(0,48000); ax.set_xlabel("Spatial frequency (cycles/mm)"); ax.set_ylabel("1D NPS (HU$^2$·mm$^2$)")
ax.spines[["top","right"]].set_visible(False); ax.legend(frameon=False,fontsize=7.5,loc="upper right")
ax.text(0.36,2200,"Band and solid line stop at 0.48 cycles/mm",fontsize=7.5,ha="left"); fig.tight_layout(); fig.savefig(f"{O}/nps_1d_mean_20261222_v4.png",dpi=300); plt.close(fig)
# ---- Figure 3
r=lambda f: pd.read_csv(f"{WS}/{f}_{sfx}.csv",dtype={"code":str,"folder_code":str})
D=r("03_dose_dw_per_case")[["code","Dw_avg_cm"]]; Fl=r("03_phase2_cnr_postbm3d_per_case").rename(columns={"folder_code":"code"})[["code","flags"]]
Nn=r("03_n2v_cnr_per_case").drop(columns=["flags"]); Np=r("03_n2v_nps_per_case")[["code","sigma_pre","sigma_bm3d","sigma_n2v_std","sigma_n2v_pd2"]]
d=D.merge(Fl,on="code").merge(Nn,on="code",how="left").merge(Np,on="code",how="left"); assert len(d)==2100
d=d[~d["flags"].fillna("").str.contains("LUNG_MEAN_IMPLAUSIBLE")].reset_index(drop=True)
cols={"pre":"#000000","bm3d":"#0072B2","n2v_std":"#E69F00","n2v_pd2":"#D55E00"}; lab={"pre":"Original","bm3d":"BM3D","n2v_std":"N2V standard","n2v_pd2":"N2V pd2"}
M={"sd_aorta":{"pre":"sd_aorta_pre","bm3d":"sd_aorta_post_bm3d","n2v_std":"sd_aorta_n2v_std","n2v_pd2":"sd_aorta_n2v_pd2"},"sd_lung":{"pre":"sd_lung_pre","bm3d":"sd_lung_post_bm3d","n2v_std":"sd_lung_n2v_std","n2v_pd2":"sd_lung_n2v_pd2"},
   "cnr":{"pre":"cnr_pre","bm3d":"cnr_post_bm3d","n2v_std":"cnr_n2v_std","n2v_pd2":"cnr_n2v_pd2"},"snr_aorta":{"pre":"snr_aorta_pre","bm3d":"snr_aorta_post_bm3d","n2v_std":"snr_aorta_n2v_std","n2v_pd2":"snr_aorta_n2v_pd2"},
   "snr_lung":{"pre":"snr_lung_abs_pre","bm3d":"snr_lung_abs_post_bm3d","n2v_std":"snr_lung_abs_n2v_std","n2v_pd2":"snr_lung_abs_n2v_pd2"},"sigma":{"pre":"sigma_pre","bm3d":"sigma_bm3d","n2v_std":"sigma_n2v_std","n2v_pd2":"sigma_n2v_pd2"}}
panels=[("sd_aorta","Aortic ROI SD (HU)"),("sd_lung","Lung ROI SD (HU)"),("cnr","CNR"),("snr_aorta","HU-based SNR (|mean|/SD), aorta"),("snr_lung","HU-based SNR (|mean|/SD), lung"),("sigma","NPS residual SD (HU)")]
fig,axs=plt.subplots(2,3,figsize=(11,6.6),dpi=300); log={}
for ax,(mn,yl) in zip(axs.ravel(),panels):
    for k in cols:
        y=d[M[mn][k]].abs() if mn.startswith("snr") else d[M[mn][k]]
        mk=d.Dw_avg_cm.notna()&y.notna(); x=d.Dw_avg_cm[mk].values; yy=y[mk].values
        if k=="pre":
            ax.scatter(x,yy,s=2,c="#BBBBBB",alpha=0.5,linewidths=0,rasterized=True)
            rho=stats.spearmanr(x,yy)[0]; pos=yy>0; b=np.polyfit(np.log(x[pos]),np.log(yy[pos]),1)[0]; n0=int(mk.sum()); log[mn]=dict(n=n0,rho=float(rho),slope=float(b))
            ax.set_title(f"Original: rho = {rho:.2f}, log-log slope {b:.2f} (n = {n0})",fontsize=8)
        q=np.quantile(x,np.linspace(0,1,11)); bi=np.clip(np.digitize(x,q[1:-1]),0,9)
        xm=[x[bi==i].mean() for i in range(10)]; ym=[yy[bi==i].mean() for i in range(10)]; ys=[yy[bi==i].std(ddof=1) for i in range(10)]
        ax.errorbar(xm,ym,yerr=ys,fmt="o-",ms=3,lw=1,capsize=2,color=cols[k],label=lab[k])
    ax.set_xlabel("Dw,avg (cm)"); ax.set_ylabel(yl)
    for s in ["top","right"]: ax.spines[s].set_visible(False)
axs[0,0].legend(frameon=False,fontsize=7)
fig.text(0.01,0.005,"Grey: individual cases (original, 21-slice block). Lines: mean of each Dw,avg decile, error bars = SD within the decile. Case with implausible lung HU excluded.",fontsize=7)
fig.tight_layout(rect=(0,0.02,1,1)); fig.savefig(f"{O}/noise_vs_dw_20261222_v4.png",dpi=300); json.dump(log,open(f"{O}/fig13_v4_log.json","w"),indent=1); print(log)
