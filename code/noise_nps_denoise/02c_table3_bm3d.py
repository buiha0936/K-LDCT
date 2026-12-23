# NOTE (release): private absolute paths were replaced by placeholders in CAPITALS (KLDCT_ROOT, NIFTI_DIR, WORK_DIR, ...).
# Set them to your own directories (see README, section 'Path placeholders'). Needs image data that are NOT released unless stated.
"""B2c step 2b: BM3D rows of Table 3, re-run with the ORIGINAL functions of evaluate_n2v_vs_bm3d.py
(unmodified copy in scripts/orig_evaluate_n2v_vs_bm3d.py; md5 928567c0200f06b059f33de528c81477).
Differences from the original main(): (a) output directory is b2c_noise/table3 (nothing in WORK_DIR is touched),
(b) the patient list is read from the re-run N2V json, (c) worker count is a parameter, (d) chunk-level checkpoint.
Usage: python 02c_table3_bm3d.py --dataset chest --workers 14
"""
import os, sys, json, time, argparse
os.environ["OMP_NUM_THREADS"] = "1"
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import orig_evaluate_n2v_vs_bm3d as ev

OUT = "KLDCT_ROOT/b2c_noise/table3"
ROOT = {"chest": "TCIA_NIFTI_DIR", "mayo": "MAYO_NIFTI_DIR"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["chest", "mayo"])
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--chunk", type=int, default=16)
    a = ap.parse_args()
    n2v = json.load(open(f"{OUT}/n2v_std_{a.dataset}/reference_eval.json"))
    patients = n2v["patients"]
    root = ROOT[a.dataset]
    ck_path = f"{OUT}/bm3d_{a.dataset}_chunks.jsonl"
    done = {}
    if os.path.exists(ck_path):
        for l in open(ck_path):
            r = json.loads(l)
            done[(r["pid"], r["z0"])] = r
    tasks = []
    for pid in patients:
        zs = ev._get_patient_slices(root, pid)
        for i in range(0, len(zs), a.chunk):
            tasks.append((root, pid, zs[i:i + a.chunk]))
    print(f"[{a.dataset}] {len(patients)} patients, {sum(len(t[2]) for t in tasks)} slices, {len(tasks)} chunks, "
          f"{len(done)} already done; N2V json slices {n2v['slices_scored']}", flush=True)
    todo = [t for t in tasks if (t[1], t[2][0]) not in done]
    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=ctx) as ex, open(ck_path, "a") as ck:
        futs = {ex.submit(ev._process_chunk, t): t for t in todo}
        for i, fut in enumerate(as_completed(futs)):
            r = fut.result()
            r["z0"] = futs[fut][2][0]
            ck.write(json.dumps(r) + "\n"); ck.flush()
            done[(r["pid"], r["z0"])] = r
            if (i + 1) % 10 == 0 or i + 1 == len(todo):
                print(f"  {i+1}/{len(todo)} chunks | {time.time()-t0:.0f}s", flush=True)
    # aggregate per patient (same arithmetic as original main())
    per = {}
    for pid in patients:
        rs = [done[(t[1], t[2][0])] for t in tasks if t[1] == pid]
        ns = sum(r["n_slices"] for r in rs)
        per[pid] = dict(pid=pid, n_slices=ns, sigma_est_mean_hu=round(sum(r["sigma_sum"] for r in rs) / ns, 2),
                        windows={w: {m: {k: round(sum(r["windows"][w][m][k] for r in rs) / ns, 4) for k in ("rmse", "psnr", "ssim")}
                                     for m in ("input", "bm3d")} for w in ev.WINDOWS})
    res = dict(dataset=a.dataset, n_patients=len(patients), slices_scored=sum(p["n_slices"] for p in per.values()),
               mean_blind_sigma_hu=round(float(np.mean([p["sigma_est_mean_hu"] for p in per.values()])), 2),
               bm3d_version="4.0.3", profile="BM3DProfileLC, ALL_STAGES, num_threads=1", per_patient=per,
               runtime_s=time.time() - t0)
    json.dump(res, open(f"{OUT}/bm3d_{a.dataset}.json", "w"), indent=1)
    print("wrote", f"{OUT}/bm3d_{a.dataset}.json", flush=True)


if __name__ == "__main__":
    main()
