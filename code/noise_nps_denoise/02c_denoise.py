# NOTE (release): private absolute paths were replaced by placeholders in CAPITALS (KLDCT_ROOT, NIFTI_DIR, WORK_DIR, ...).
# Set them to your own directories (see README, section 'Path placeholders'). Needs image data that are NOT released unless stated.
"""B2c step 3: denoise a +-10-slice block per K-LDCT case with N2V run_012, N2V pd2, BM3D (2D, blind sigma).
Block centre = round(0.55*(nz-1)) (array z index of the NIfTI), unless a carina slice is supplied via --carina-csv
(columns subject_id, slice_carina). Outputs (OUT/<method>/KLDCT_xxxx.npy, shape (512,512,Zb), array order = NIfTI (x,y,z)):
  input/   int16 HU (original)      n2v_std/  float32 HU      n2v_pd2/  float32 HU      bm3d/  float32 HU
Processing is identical to the Table-3 evaluation: HU clipped to [-1024,1200]; N2V = 8-fold D4 TTA; BM3D = LC profile,
ALL_STAGES, sigma from estimate_sigma_fov (Haar-HH MAD inside FOV). Resumable (skips existing outputs).
Usage:
  python 02c_denoise.py --method n2v_std --batch 7
  python 02c_denoise.py --method n2v_pd2 --batch 7
  python 02c_denoise.py --method bm3d --workers 14
"""
import os, sys, json, time, argparse, threading, queue
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import nibabel as nib

NII = "NIFTI_DIR"
OUT = "KLDCT_ROOT/b2c_noise/denoise"
HU_LO, HU_HI = -1024.0, 1200.0
HALF = 10
FRAC = 0.55
CK = {"n2v_std": "TRAIN_ROOT/run_012_n2v/best.pt",
      "n2v_pd2": "TRAIN_ROOT/n2v_stride2/run_pd2/best.pt"}


def log(m):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {m}", flush=True)


def case_ids():
    return sorted(f[:-7] for f in os.listdir(NII) if f.endswith(".nii.gz"))


def block_range(nz, sid, carina):
    if carina and sid in carina and carina[sid] == carina[sid]:
        c = int(carina[sid]); src = "carina"
    else:
        c = int(round(FRAC * (nz - 1))); src = "frac0.55"
    lo = max(0, c - HALF); hi = min(nz - 1, c + HALF)
    return c, lo, hi, src


def load_block(sid, carina):
    img = nib.load(f"{NII}/{sid}.nii.gz")
    nz = img.shape[2]
    c, lo, hi, src = block_range(nz, sid, carina)
    blk = np.asarray(img.dataobj[:, :, lo:hi + 1])
    meta = dict(subject_id=sid, shape_x=int(img.shape[0]), shape_y=int(img.shape[1]), nz=int(nz), z_center=c, z_lo=lo, z_hi=hi,
                n_block=hi - lo + 1, center_source=src, px=float(img.header.get_zooms()[0]), py=float(img.header.get_zooms()[1]),
                pz=float(img.header.get_zooms()[2]), z_axis_code=nib.aff2axcodes(img.affine)[2])
    return blk.astype(np.int16), meta


def save(path, arr):
    tmp = path + ".tmp.npy"
    np.save(tmp, arr)
    os.replace(tmp, path)


# ---------------------------------------------------------------- N2V (GPU)
def run_n2v(method, batch, carina):
    import torch
    import torch.nn.functional as F
    sys.path.insert(0, "WORK_DIR/kiennguyen/LDCT-Research/src")
    from ldct_training.dataset import hu_to_norm, norm_to_hu
    from ldct_training.model import ConvN2NBaseline, tta_denoise
    dev = torch.device("cuda")
    ck = torch.load(CK[method], map_location=dev)
    cfg = ck.get("config", {}) or {}
    model = ConvN2NBaseline(context_radius=cfg.get("context_radius", 1), num_blocks=cfg.get("num_blocks", 8),
                            bound_output=cfg.get("bound_output", True), in_channels=1, skip_mode="center").to(dev)
    model.load_state_dict(ck["model_state"]); model.eval()
    log(f"{method}: checkpoint {CK[method]} epoch {ck.get('epoch')}")
    if method == "n2v_pd2":
        base = model

        def fwd(x):
            B, C, H, W = x.shape
            s = F.pixel_unshuffle(x, 2).reshape(B * 4, C, H // 2, W // 2)
            o = base(s)
            return F.pixel_shuffle(o.reshape(B, 4, H // 2, W // 2), 2)
    else:
        fwd = model
    os.makedirs(f"{OUT}/{method}", exist_ok=True); os.makedirs(f"{OUT}/input", exist_ok=True)
    ids = case_ids()
    todo = [s for s in ids if not os.path.exists(f"{OUT}/{method}/{s}.npy")]
    log(f"{len(ids)} cases, {len(todo)} to do")
    q = queue.Queue(maxsize=3)

    def producer():
        for sid in todo:
            try:
                q.put(load_block(sid, carina))
            except Exception as e:  # noqa
                q.put((None, dict(subject_id=sid, error=str(e))))
        q.put(None)
    threading.Thread(target=producer, daemon=True).start()
    t0 = time.time(); n = 0
    mlog = open(f"{OUT}/meta_{method}.jsonl", "a")
    while True:
        item = q.get()
        if item is None:
            break
        blk, meta = item
        if blk is None:
            mlog.write(json.dumps(meta) + "\n"); mlog.flush(); continue
        t1 = time.time()
        x = np.transpose(blk, (2, 0, 1)).astype(np.float32)          # (Z, x, y) - same layout as evaluate_reference
        xn = torch.from_numpy(hu_to_norm(x)).unsqueeze(1)
        outs = []
        with torch.no_grad():
            for i in range(0, xn.shape[0], batch):
                b = xn[i:i + batch].to(dev)
                outs.append(norm_to_hu(tta_denoise(fwd, b)).squeeze(1).cpu().numpy())
        y = np.concatenate(outs, 0).astype(np.float32)
        y = np.transpose(y, (1, 2, 0))                                  # back to (x, y, z)
        save(f"{OUT}/{method}/{meta['subject_id']}.npy", y)
        ip = f"{OUT}/input/{meta['subject_id']}.npy"
        if not os.path.exists(ip):
            save(ip, blk)
        meta.update(method=method, sec=round(time.time() - t1, 2), vram_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2))
        mlog.write(json.dumps(meta) + "\n"); mlog.flush()
        n += 1
        if n % 20 == 0:
            el = time.time() - t0
            log(f"{n}/{len(todo)} | {el/n:.1f} s/case | ETA {(len(todo)-n)*el/n/3600:.2f} h | VRAM max {meta['vram_gib']} GiB")
    log(f"{method} finished {n} cases in {(time.time()-t0)/3600:.2f} h")


# ---------------------------------------------------------------- BM3D (CPU pool)
def bm3d_case(args):
    sid, carina = args
    import bm3d
    import orig_evaluate_n2v_vs_bm3d as ev
    out = f"{OUT}/bm3d/{sid}.npy"
    if os.path.exists(out):
        return dict(subject_id=sid, skipped=True)
    t0 = time.time()
    blk, meta = load_block(sid, carina)
    prof = bm3d.BM3DProfileLC(); prof.num_threads = 1
    x = np.clip(np.transpose(blk, (2, 0, 1)).astype(np.float32), HU_LO, HU_HI)
    y = np.empty_like(x); sig = []
    for i in range(x.shape[0]):
        s = ev.estimate_sigma_fov(x[i]); sig.append(s)
        y[i] = np.clip(bm3d.bm3d(x[i], sigma_psd=s, profile=prof, stage_arg=bm3d.BM3DStages.ALL_STAGES).astype(np.float32), HU_LO, HU_HI)
    save(out, np.transpose(y, (1, 2, 0)))
    ip = f"{OUT}/input/{sid}.npy"
    if not os.path.exists(ip):
        save(ip, blk)
    meta.update(method="bm3d", sec=round(time.time() - t0, 1), sigma_est_mean=float(np.mean(sig)), sigma_est_sd=float(np.std(sig)))
    return meta


def run_bm3d(workers, carina):
    import multiprocessing as mp
    os.makedirs(f"{OUT}/bm3d", exist_ok=True); os.makedirs(f"{OUT}/input", exist_ok=True)
    ids = case_ids()
    todo = [s for s in ids if not os.path.exists(f"{OUT}/bm3d/{s}.npy")]
    log(f"bm3d: {len(ids)} cases, {len(todo)} to do, workers {workers}")
    t0 = time.time(); n = 0
    mlog = open(f"{OUT}/meta_bm3d.jsonl", "a")
    with mp.get_context("spawn").Pool(workers) as pool:
        for meta in pool.imap_unordered(bm3d_case, [(s, carina) for s in todo]):
            mlog.write(json.dumps(meta) + "\n"); mlog.flush(); n += 1
            if n % 10 == 0:
                el = time.time() - t0
                log(f"{n}/{len(todo)} | {el/n:.1f} s/case wall | ETA {(len(todo)-n)*el/n/3600:.2f} h")
    log(f"bm3d finished {n} cases in {(time.time()-t0)/3600:.2f} h")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["n2v_std", "n2v_pd2", "bm3d"])
    ap.add_argument("--batch", type=int, default=7)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--carina-csv", default=None)
    a = ap.parse_args()
    carina = None
    if a.carina_csv and os.path.exists(a.carina_csv):
        import pandas as pd
        d = pd.read_csv(a.carina_csv)
        carina = dict(zip(d.subject_id, d.slice_carina))
        log(f"using carina slices for {len(carina)} cases from {a.carina_csv}")
    if a.method == "bm3d":
        run_bm3d(a.workers, carina)
    else:
        run_n2v(a.method, a.batch, carina)
