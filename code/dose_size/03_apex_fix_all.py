# NOTE (release): private absolute paths were replaced by placeholders in CAPITALS (KLDCT_ROOT, NIFTI_DIR, WORK_DIR, ...).
# Set them to your own directories (see README, section 'Path placeholders'). Needs image data that are NOT released unless stated.
# Dinh phoi: so sanh dinh nghia cu (bat ky voxel) va moi (thanh phan lien thong 3D lon nhat; dien tich 2D >= 5 cm2) tren 2100 ca. Chi doc mat na.
import os, sys, json, warnings, numpy as np, pandas as pd, nibabel as nib
from scipy import ndimage as ndi
from multiprocessing import Pool
warnings.filterwarnings('ignore')
R='KLDCT_ROOT'; OUT=R+'/apex_fix_20261221'
SRC=[R+'/v4_from_dicom/replacement_20261221/masks',R+'/v4_from_dicom/replacement_20261220/masks',R+'/v4_from_dicom/phase1/masks',R+'/round2_fill/masks',R+'/bo_sung/masks',R+'/b2b_size/masks']
LOBES=['lung_upper_lobe_left','lung_upper_lobe_right','lung_middle_lobe_right','lung_lower_lobe_left','lung_lower_lobe_right']
DMIN,DMAX,PERSIST,END_GAP_MM=46.64375,190.0,3,2.5
def carina(nz,zz,lt,la,prof):
    r=dict(status=None,slice=np.nan,below=np.nan)
    if lt is None: r['status']='no_trachea'; return r
    if prof is None or prof['vox']<1000:
        if prof is not None and lt>=nz-2 and la[lt]>=0.6*la.max(): r['status']='below_scan'; return r
        r['status']='no_trachea'; return r
    nc=prof['nc']; tb,tt=prof['bot'],prof['top']
    zhi=min(tt,int(round(lt-DMIN/zz))); zlo=max(tb,int(round(lt-DMAX/zz)))
    z=zlo; start=None
    while z+PERSIST-1<=zhi:
        if all(nc[z+i]>=2 for i in range(PERSIST)): start=z; break
        z+=1
    if start is None: r['status']='no_split'; r['slice']=tb
    else:
        gap=max(2,int(np.ceil(END_GAP_MM/zz))); z=start; ones=0; end=start
        while z<=tt:
            if nc[z]>=2: end=z; ones=0
            else:
                ones+=1
                if ones>=gap: break
            z+=1
        r['status']='split'; r['slice']=int(end+1)
    r['below']=float((lt-r['slice'])*zz); return r
def f(a):
    code,dirs=a
    for d in dirs:
        o=one(code,d)
        if o is not None: return o
    return dict(code=code,err='nomask')
def one(code,d):
    p=f'{d}/{code}'
    if not os.path.exists(p+'/DONE'): return None
    try:
        im=nib.load(p+'/trachea.nii.gz'); zx,zy,zz=[float(v) for v in im.header.get_zooms()[:3]]; sh=im.shape; nz=sh[2]
        lung=np.zeros(sh,bool)
        for l in LOBES: lung|=np.asarray(nib.load(f'{p}/{l}.nii.gz').dataobj)>0
        tr=np.asarray(im.dataobj)>0
    except Exception as e: return None
    la=lung.sum((0,1))*zx*zy/100.0
    nzs=np.nonzero(la>0)[0]
    r=dict(code=code,src=d.split('revision_2026-12/')[1].replace('/masks',''),nz=nz,zz=zz,zx=zx,zy=zy)
    if len(nzs)==0: r['err']='nolung'; return r
    lt0=int(nzs.max()); r['lt_old']=lt0; r['lt_bot']=int(nzs.min())
    # CC 3D (26) tren luoi giam 2x trong mat phang (z day du); giu thanh phan >= 10% tong the tich phoi
    bb=ndi.find_objects(lung.astype(np.uint8))[0]; sub=lung[bb][::2,::2,:]
    lab,n=ndi.label(sub,structure=np.ones((3,3,3))); sz=np.bincount(lab.ravel()); sz[0]=0
    tot=int(sz.sum()); keep=np.nonzero(sz>=0.10*tot)[0]; keep=keep[keep>0]
    r['n_cc']=int(n); r['n_cc_keep']=int(len(keep)); r['vox_total']=tot; r['frac_keep']=float(sz[keep].sum()/tot)
    m=np.isin(lab,keep); zb=np.nonzero(m.any((0,1)))[0]+bb[2].start; ltA=int(zb.max()); r['lt_A']=ltA
    r['stray_vox_above_A']=int(sub[:,:,(ltA+1-bb[2].start):].sum()) if ltA+1-bb[2].start<sub.shape[2] else 0
    r['area_old_top_cm2']=float(la[lt0]); r['area_A_top_cm2']=float(la[ltA]); r['area_max_cm2']=float(la.max())
    ab=np.nonzero(la>=5.0)[0]; r['lt_B']=int(ab.max()) if len(ab) else None
    la_big=np.zeros(nz); la_big[bb[2]]=m.sum((0,1))*(zx*2)*(zy*2)/100.0
    ab2=np.nonzero(la_big>=5.0)[0]; r['lt_AB']=int(ab2.max()) if len(ab2) else None
    # khi quan
    prof=None
    if tr.sum()>0:
        tb_=ndi.find_objects(tr.astype(np.uint8))[0]; trs=tr[tb_]; z0=tb_[2].start
        lab_t,nt=ndi.label(trs,structure=np.ones((3,3,3))); st=np.bincount(lab_t.ravel()); st[0]=0
        mm=lab_t==st.argmax(); zs=np.nonzero(mm.any((0,1)))[0]+z0
        minpx=max(3,int(round(10.0/(zx*zy)))); nc=np.zeros(nz,int)
        for z in range(zs.min(),zs.max()+1):
            l2,n2=ndi.label(mm[:,:,z-z0]); s2=np.bincount(l2.ravel())[1:] if n2 else np.array([])
            nc[z]=int((s2>=minpx).sum())
        prof=dict(vox=int(st.max()),bot=int(zs.min()),top=int(zs.max()),nc=nc)
        r['tr_top']=prof['top']; r['tr_bot']=prof['bot']
    for k,lt in [('old',lt0),('A',ltA),('B',r['lt_B']),('AB',r['lt_AB'])]:
        c=carina(nz,zz,lt,la,prof)
        r[f'cs_{k}']=c['status']; r[f'cz_{k}']=c['slice']; r[f'cb_{k}']=c['below']
    return r
if __name__=='__main__':
    os.makedirs(OUT,exist_ok=True)
    sz=pd.read_csv(R+'/b2b_size/02b_size.csv',dtype={'code':str})
    codes=list(sz.code)
    if len(sys.argv)>1: codes=sys.argv[1].split(',')
    tasks=[(c,SRC) for c in codes]
    with Pool(4) as P: res=P.map(f,tasks,chunksize=1)
    df=pd.DataFrame(res)
    df.to_csv(OUT+('/apex_all.csv' if len(sys.argv)==1 else '/apex_test.csv'),index=False)
    print(len(df),df.get('err',pd.Series()).notna().sum())
