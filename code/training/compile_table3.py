# NOTE (release): private absolute paths were replaced by placeholders in CAPITALS (KLDCT_ROOT, NIFTI_DIR, WORK_DIR, ...).
# Set them to your own directories (see README, section 'Path placeholders'). Needs image data that are NOT released unless stated.
import json
B='TRAIN_ROOT/'
src={'Mayo':{'N2V (standard, run_012)':B+'eval_n2v_v1/run_012/reference_eval.json','N2V + PD stride-2':B+'n2v_stride2/eval_pd2/mayo/reference_eval.json','N2V + 3x3 footprint':B+'n2v_stride2/eval_struct3/mayo/reference_eval.json'},
     'TCIA chest':{'N2V (standard, run_012)':B+'eval_n2v_v1/run_012/chest/reference_eval.json','N2V + PD stride-2':B+'n2v_stride2/eval_pd2/chest/reference_eval.json','N2V + 3x3 footprint':B+'n2v_stride2/eval_struct3/chest/reference_eval.json'}}
out={}
for ds,m in src.items():
    for name,p in m.items():
        d=json.load(open(p)); o=d['overall']; out.setdefault(ds,{})
        if 'Input' not in out[ds]:
            out[ds]['Input']={w:(o[w]['input']['psnr']['mean'],o[w]['input']['ssim']['mean']) for w in o}
            out[ds]['Neighbour avg (z±1)']={w:(o[w]['skip']['psnr']['mean'],o[w]['skip']['ssim']['mean']) for w in o}
        out[ds][name]={w:(o[w]['model']['psnr']['mean'],o[w]['model']['ssim']['mean']) for w in o}
        ps=d.get('primary_stats')
        out[ds][name]['_stats']=ps
for ds,r in out.items():
    print('\n==',ds)
    for k,v in r.items():
        print(f"{k:28s}", '  '.join(f"{w}: {v[w][0]:.3f} dB / {v[w][1]:.4f}" for w in ('full','lung','soft') if w in v))
json.dump(out,open(B+'n2v_stride2/table3_new.json','w'),indent=1,default=str)
