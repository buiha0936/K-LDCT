# NOTE (release): private absolute paths were replaced by placeholders in CAPITALS (KLDCT_ROOT, NIFTI_DIR, WORK_DIR, ...).
# Set them to your own directories (see README, section 'Path placeholders'). Needs image data that are NOT released unless stated.
import sys, json, numpy as np, pandas as pd
sys.path.insert(0,"KLDCT_ROOT/review1/scripts"); sys.dont_write_bytecode=True
from R1_common import *
c=pd.read_csv(IN+"/cohort_v4.csv",dtype={"code":str}); c["code"]=c.code.str[-4:]; n=pd.read_csv(IN+"/03_n2v_nps_per_case.csv",dtype={"code":str})[["code","px"]]
s=pd.read_csv(IN+"/02b_size.csv",dtype={"code":str})[["code","pixel_spacing_mm","DFOV_mm","slice_spacing_mm","n_slices"]]
d=c.merge(n,on="code").merge(s,on="code"); assert len(d)==2100 and d.code.is_unique
def q(a): a=a.dropna(); return dict(n=int(len(a)),mean=float(a.mean()),sd=float(a.std(ddof=1)),median=float(a.median()),q1=float(a.quantile(.25)),q3=float(a.quantile(.75)),min=float(a.min()),max=float(a.max()))
o={}
o["pixel_spacing_mm"]=q(d.px); o["pixel_equal_0.703125"]=int((abs(d.px-0.703125)<1e-4).sum()); o["pixel_not_0.703125"]=int((abs(d.px-0.703125)>=1e-4).sum())
o["pixel_lt_0.700"]=int((d.px<0.700).sum()); o["pixel_gt_0.703125"]=int((d.px>0.703125+1e-4).sum()); o["pixel_gt_0.82"]=int((d.px>0.82).sum()); o["pixel_gt_1.0"]=int((d.px>1.0).sum())
o["pixel_strata"]={k:int(v) for k,v in pd.cut(d.px,[0,0.7,0.7032,0.76,0.82,0.9,1.0,2],labels=["<0.700","0.7031","0.703-0.760","0.760-0.820","0.820-0.900","0.900-1.000",">1.000"]).value_counts().sort_index().items()}
o["pixel_vs_DFOV_check_maxabs_mm"]=float(abs(d.px-d.dfov_mm/512).max())
o["dfov_mm"]=q(d.dfov_mm); o["dfov_equal_360"]=int((d.dfov_mm==360).sum()); o["dfov_not_360"]=int((d.dfov_mm!=360).sum()); o["dfov_gt_500"]=int((d.dfov_mm>500).sum())
for k in ["kernel","scanner","protocol","series_desc","kvp","pitch","slice_thickness_mm","tube_current_mA","sex"]: o[k]={str(a):int(b) for a,b in d[k].value_counts(dropna=False).items()}
o["slice_spacing_mm_02b"]={str(a):int(b) for a,b in d.slice_spacing_mm.round(3).value_counts().items()}
o["n_slices"]=q(d.n_slices); o["z_span_mm"]=q(d.z_span_mm); o["age_years"]=q(d.age_years); o["age_missing"]=int(d.age_years.isna().sum())
o["age_lt50"]=int((d.age_years<50).sum()); o["age_gt74"]=int((d.age_years>74).sum()); o["age_in_50_74"]=int(d.age_years.between(50,74).sum())
o["ctdivol_mGy"]=q(d.ctdivol_mGy); o["dlp_mGycm"]=q(d.dlp_mGycm)
o["asir"]="not available: GE private tag not written in DICOM header (02c_methods.md section 1, limitation iv); not reported"
o["n_codes"]=int(len(d))
json.dump(o,open(OUT+"/R1_descr.json","w"),indent=1)
d[["code","px","dfov_mm","slice_thickness_mm","tube_current_mA","kernel"]].to_csv(OUT+"/R1_pixel_fov_per_case.csv",index=False)
print(json.dumps({k:o[k] for k in ["pixel_spacing_mm","pixel_not_0.703125","pixel_gt_1.0","pixel_strata","pixel_vs_DFOV_check_maxabs_mm","dfov_mm","dfov_not_360","slice_thickness_mm","sex","age_in_50_74","age_lt50","age_gt74","z_span_mm","n_slices","slice_spacing_mm_02b","tube_current_mA"]},indent=0)[:3500])
