# NOTE (release): private absolute paths were replaced by placeholders in CAPITALS (KLDCT_ROOT, NIFTI_DIR, WORK_DIR, ...).
# Set them to your own directories (see README, section 'Path placeholders'). Needs image data that are NOT released unless stated.
"""Kich ban S3 (chi bao cao, khong dua vao metrics): ca 1 va ca 2 deu co Dw,carina tai lat carina doc bang mat. Usage: python -I script WS DW1 DW2 CODE1 CODE2 OUT.json
Seed khong can (khong bootstrap). CODE1/CODE2 khong ghi ra output."""
import sys, json, numpy as np, pandas as pd
from scipy import stats
WS,DW1,DW2,C1,C2,OUT=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]),sys.argv[4],sys.argv[5],sys.argv[6]
A_,B_=3.704369,0.03671937
D0=pd.read_csv(WS+'/03_dose_dw_per_case_20261221.csv',dtype={'code':str}); i1=int(np.where(D0.code==C1)[0][0]); i2=int(np.where(D0.code==C2)[0][0])
def mk(dw1,dw2):
    D=D0.copy(); 
    for i,v in ((i1,dw1),(i2,dw2)):
        D.loc[i,'Dw_carina_cm']=v; D.loc[i,'SSDE_Dwcarina_mGy']=np.nan if np.isnan(v) else D.loc[i,'CTDIvol_mGy']*A_*np.exp(-B_*v)
    return D
SC={'old_n2099_manuscript':D0,'S1_AB_n2098':mk(np.nan,np.nan),'S3_both_included_n2100':mk(DW1,DW2)}
def desc(a):
    a=np.asarray(a,float);a=a[~np.isnan(a)];q=np.percentile(a,[25,50,75]);return dict(n=int(a.size),mean=a.mean(),sd=a.std(ddof=1),median=q[1],q1=q[0],q3=q[2],min=a.min(),max=a.max())
def cr(x,y):
    m=~(np.isnan(x)|np.isnan(y));x=x[m];y=y[m];n=len(x);r=stats.pearsonr(x,y)[0];z=np.arctanh(r);se=1/np.sqrt(n-3)
    sl,ic,_,_,_=stats.linregress(x,y);ll=stats.linregress(x,np.log(y))
    return dict(n=n,r=r,r_ci=[np.tanh(z-1.96*se),np.tanh(z+1.96*se)],rho=stats.spearmanr(x,y)[0],slope=sl,r2=r*r,pct_per_cm=(np.exp(ll.slope)-1)*100)
out={}
for k,D in SC.items():
    m=D.SSDE_Dwcarina_mGy.notna(); d=(D.SSDE_meanz_mGy-D.SSDE_Dwcarina_mGy)[m]; n=len(d); b=d.mean(); sd=d.std(ddof=1); se=sd/np.sqrt(n)
    out[k]=dict(Dw_carina=desc(D.Dw_carina_cm),SSDE_Dwcarina=desc(D.SSDE_Dwcarina_mGy),BA=dict(n=n,bias=b,ci=[b-1.96*se,b+1.96*se],loa=[b-1.96*sd,b+1.96*sd],pct=b/D.loc[m,'SSDE_Dwcarina_mGy'].mean()*100),
      corr={y:cr(D.Dw_carina_cm.values.astype(float),D[y].values.astype(float)) for y in ['CTDIvol_mGy','DLP_mGycm','SSDE_meanz_mGy']})
# 2 ca: gia tri SSDE
for nm,i,v in (('ca1',i1,DW1),('ca2',i2,DW2)):
    out[nm]=dict(CTDIvol=float(D0.loc[i,'CTDIvol_mGy']),Dw_avg=float(D0.loc[i,'Dw_avg_cm']),Dw_center=float(D0.loc[i,'Dw_center_cm']),SSDE_z=float(D0.loc[i,'SSDE_meanz_mGy']),Dw_carina_new=v,SSDE_Dwcarina_new=float(D0.loc[i,'CTDIvol_mGy']*A_*np.exp(-B_*v)))
def cv(o):
    if isinstance(o,dict): return {k:cv(v) for k,v in o.items()}
    if isinstance(o,(list,tuple)): return [cv(v) for v in o]
    return float(o) if isinstance(o,(np.floating,float)) else (int(o) if isinstance(o,(np.integer,)) else o)
json.dump(cv(out),open(OUT,'w'),indent=1,ensure_ascii=False)
for k in SC:
    o=out[k];print(k,{a:round(o['Dw_carina'][a],3) for a in ['n','mean','sd','median','q1','q3','min','max']},'SSDE',{a:round(o['SSDE_Dwcarina'][a],3) for a in ['mean','sd','median','q1','q3','min','max']})
    print('  BA',round(o['BA']['bias'],4),[round(x,4) for x in o['BA']['ci']],[round(x,4) for x in o['BA']['loa']],round(o['BA']['pct'],2))
    for y,c in o['corr'].items(): print('  ',y,round(c['r'],4),[round(x,3) for x in c['r_ci']],round(c['rho'],4),round(c['slope'],4),round(c['r2'],4),round(c['pct_per_cm'],3))
print(out['ca1'],out['ca2'])
