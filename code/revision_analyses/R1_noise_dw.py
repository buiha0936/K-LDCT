# NOTE (release): private absolute paths were replaced by placeholders in CAPITALS (KLDCT_ROOT, NIFTI_DIR, WORK_DIR, ...).
# Set them to your own directories (see README, section 'Path placeholders'). Needs image data that are NOT released unless stated.
import sys, json, numpy as np, pandas as pd
sys.path.insert(0,"KLDCT_ROOT/review1/scripts"); sys.dont_write_bytecode=True
from R1_common import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
rng=np.random.default_rng(SEED)
D=pd.read_csv(IN+"/03_dose_dw_per_case.csv",dtype={"code":str})[["code","Dw_avg_cm","Dw_center_cm","Dw_carina_cm","CTDIvol_mGy","mA"]]
P=pd.read_csv(IN+"/03_phase2_cnr_per_case.csv",dtype={"folder_code":str}).rename(columns={"folder_code":"code"})
Nn=pd.read_csv(IN+"/03_n2v_cnr_per_case.csv",dtype={"code":str})
Np=pd.read_csv(IN+"/03_n2v_nps_per_case.csv",dtype={"code":str})
Tn=pd.read_csv(R+"/phase2/state/nps_all/case_table_nps.csv",dtype={"code":str})
d=D.merge(P[["code","sd_aorta_HU","sd_lung_HU","cnr","tissue_snr_aorta","tissue_snr_lung"]],on="code",how="left")
d["snr_aorta_abs"]=d.tissue_snr_aorta.abs(); d["snr_lung_abs"]=d.tissue_snr_lung.abs()
S={}  # scenario -> {metric: Series}
S["pre_fullROI"]={"sd_aorta":d.sd_aorta_HU,"sd_lung":d.sd_lung_HU,"cnr":d.cnr,"snr_aorta_abs":d.snr_aorta_abs,"snr_lung_abs":d.snr_lung_abs}
d=d.merge(Nn,on="code",how="left")
def blk(tag,sa,sl,cn,sna,snl): S[tag]={"sd_aorta":d[sa],"sd_lung":d[sl],"cnr":d[cn],"snr_aorta_abs":d[sna].abs(),"snr_lung_abs":d[snl].abs()}
blk("pre_block21","sd_aorta_pre","sd_lung_pre","cnr_pre","snr_aorta_pre","snr_lung_abs_pre")
blk("bm3d_block21","sd_aorta_post_bm3d","sd_lung_post_bm3d","cnr_post_bm3d","snr_aorta_post_bm3d","snr_lung_abs_post_bm3d")
blk("n2v_std_block21","sd_aorta_n2v_std","sd_lung_n2v_std","cnr_n2v_std","snr_aorta_n2v_std","snr_lung_abs_n2v_std")
blk("n2v_pd2_block21","sd_aorta_n2v_pd2","sd_lung_n2v_pd2","cnr_n2v_pd2","snr_aorta_n2v_pd2","snr_lung_abs_n2v_pd2")
d=d.merge(Np[["code","sigma_pre","sigma_bm3d","sigma_n2v_std","sigma_n2v_pd2"]],on="code",how="left").merge(Tn[["code","sigma_resid"]],on="code",how="left")
S["nps_sigma_fulllength_pre"]={"sigma":d.sigma_resid}
S["nps_sigma_block_pre"]={"sigma":d.sigma_pre}; S["nps_sigma_block_bm3d"]={"sigma":d.sigma_bm3d}
S["nps_sigma_block_n2v_std"]={"sigma":d.sigma_n2v_std}; S["nps_sigma_block_n2v_pd2"]={"sigma":d.sigma_n2v_pd2}
res={}; rows=[]
for sc,mm in S.items():
    for mn,y in mm.items():
        for xn in ["Dw_avg_cm","Dw_center_cm"]:
            m=d[xn].notna()&y.notna()&(y>0)&d.CTDIvol_mGy.notna()
            x=d.loc[m,xn].values.astype(float); yy=y[m].values.astype(float); c=d.loc[m,"CTDIvol_mGy"].values.astype(float)
            r,p,ci=pearson(x,yy); rho,ps,cis=spearman_ci(x,yy,rng)
            lx=np.log(x); ly=np.log(yy); lc=np.log(c)
            ll=ols(lx[:,None],ly,["log_Dw"]); sl=ols(x[:,None],ly,["Dw"])
            ad=ols(np.c_[lx,lc],ly,["log_Dw","log_CTDIvol"])
            adm=ols(np.c_[lx,np.log(d.loc[m,"mA"].values.astype(float))],ly,["log_Dw","log_mA"])
            e=dict(n=int(m.sum()),mean=float(yy.mean()),sd=float(yy.std(ddof=1)),pearson_r=float(r),pearson_ci95=ci,pearson_p=float(p),spearman_rho=rho,spearman_ci95_boot=cis,spearman_p=ps,
                   loglog=ll,semilog=dict(sl,pct_per_cm=float((np.exp(sl["Dw"]["coef"])-1)*100),pct_per_cm_ci95=[float((np.exp(v)-1)*100) for v in sl["Dw"]["ci95"]]),
                   adj_CTDIvol=dict(ad,corr_logDw_logCTDIvol=float(np.corrcoef(lx,lc)[0,1]),delta_r2_vs_loglog=ad["r2"]-ll["r2"]),adj_mA=adm)
            res[f"{sc}|{mn}|{xn}"]=e
            rows.append(dict(scenario=sc,metric=mn,dw=xn,n=e["n"],pearson=r,p_lo=ci[0],p_hi=ci[1],spearman=rho,s_lo=cis[0],s_hi=cis[1],
                loglog_slope=ll["log_Dw"]["coef"],ll_lo=ll["log_Dw"]["ci95"][0],ll_hi=ll["log_Dw"]["ci95"][1],ll_r2=ll["r2"],
                adj_dw=ad["log_Dw"]["coef"],adj_dw_lo=ad["log_Dw"]["ci95"][0],adj_dw_hi=ad["log_Dw"]["ci95"][1],adj_ctdi=ad["log_CTDIvol"]["coef"],adj_ctdi_lo=ad["log_CTDIvol"]["ci95"][0],adj_ctdi_hi=ad["log_CTDIvol"]["ci95"][1],adj_r2=ad["r2"],
                semilog_pct_per_cm=e["semilog"]["pct_per_cm"],semilog_lo=e["semilog"]["pct_per_cm_ci95"][0],semilog_hi=e["semilog"]["pct_per_cm_ci95"][1],semilog_r2=sl["r2"]))
pd.DataFrame(rows).to_csv(OUT+"/R1_noise_vs_dw.csv",index=False,float_format="%.5g")
res["_meta"]=dict(seed=SEED,spearman_boot_B=1000,ols="HC3 robust SE",n_cases=int(len(d)),corr_Dw_avg_center=float(np.corrcoef(d.Dw_avg_cm,d.Dw_center_cm)[0,1]),
    note="log-log: ln y ~ ln Dw; adjusted: + ln CTDIvol (measured, header/Dose Report); effective mAs not in header (no rotation time), mA given as variant",
    ctdivol_corr_Dw_avg=float(d[["CTDIvol_mGy","Dw_avg_cm"]].corr().iloc[0,1]))
json.dump(res,open(OUT+"/R1_noise_vs_dw.json","w"),indent=1)
# figure
plt.rcParams.update({"font.size":9,"axes.edgecolor":"black","axes.labelcolor":"black","xtick.color":"black","ytick.color":"black","text.color":"black","font.family":"DejaVu Sans"})
cols={"pre":"#000000","bm3d":"#0072B2","n2v_std":"#E69F00","n2v_pd2":"#D55E00"}
panels=[("sd_aorta","Aortic ROI SD (HU)"),("sd_lung","Lung ROI SD (HU)"),("cnr","CNR"),("snr_aorta_abs","|Tissue SNR| aorta"),("snr_lung_abs","|Tissue SNR| lung"),("sigma","NPS residual SD (HU)")]
blkmap={"pre":"pre_block21","bm3d":"bm3d_block21","n2v_std":"n2v_std_block21","n2v_pd2":"n2v_pd2_block21"}
npsmap={"pre":"nps_sigma_block_pre","bm3d":"nps_sigma_block_bm3d","n2v_std":"nps_sigma_block_n2v_std","n2v_pd2":"nps_sigma_block_n2v_pd2"}
fig,axs=plt.subplots(2,3,figsize=(11,6.6),dpi=300)
for ax,(mn,lab) in zip(axs.ravel(),panels):
    for k,sc in blkmap.items():
        y=S[sc][mn] if mn!="sigma" else S[npsmap[k]]["sigma"]
        m=d.Dw_avg_cm.notna()&y.notna(); x=d.Dw_avg_cm[m].values; yy=y[m].values
        if k=="pre": ax.scatter(x,yy,s=2,c="#BBBBBB",alpha=0.5,linewidths=0,rasterized=True)
        q=np.quantile(x,np.linspace(0,1,11)); b=np.clip(np.digitize(x,q[1:-1]),0,9)
        xm=np.array([x[b==i].mean() for i in range(10)]); ym=np.array([yy[b==i].mean() for i in range(10)]); ys=np.array([yy[b==i].std(ddof=1) for i in range(10)])
        ax.errorbar(xm,ym,yerr=ys,fmt="o-",ms=3,lw=1,capsize=2,color=cols[k],label={"pre":"Original","bm3d":"BM3D","n2v_std":"N2V standard","n2v_pd2":"N2V pd2"}[k])
    ax.set_xlabel("Dw,avg (cm)"); ax.set_ylabel(lab)
    e=res.get(f"pre_block21|{mn}|Dw_avg_cm") if mn!="sigma" else res.get("nps_sigma_block_pre|sigma|Dw_avg_cm")
    ax.set_title(f"Original: rho = {e['spearman_rho']:.2f}, log-log slope {e['loglog']['log_Dw']['coef']:.2f}",fontsize=8)
    for s in ["top","right"]: ax.spines[s].set_visible(False)
axs[0,0].legend(frameon=False,fontsize=7)
fig.text(0.01,0.005,"Grey: individual cases (original, 21-slice block). Lines: mean of each Dw,avg decile, error bars = SD of the metric within the decile.",fontsize=7)
fig.tight_layout(rect=(0,0.02,1,1)); fig.savefig("KLDCT_ROOT/review1/out/noise_vs_dw.png",dpi=300); print("done",len(rows))
