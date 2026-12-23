# NOTE (release): private absolute paths were replaced by placeholders in CAPITALS (KLDCT_ROOT, NIFTI_DIR, WORK_DIR, ...).
# Set them to your own directories (see README, section 'Path placeholders'). Needs image data that are NOT released unless stated.
"""B2c step 2a: re-run the N2V rows of Table 3 with the ORIGINAL evaluate_reference.evaluate_reference
(no source modification; the repo is imported read-only). Variants:
  std : run_012_n2v/best.pt   (standard N2V)
  pd2 : n2v_stride2/run_pd2/best.pt (pixel-unshuffle stride-2 N2V; wrapper identical to n2v_stride2/eval_variant.py)
Usage: python 02c_table3_n2v.py --variant std --dataset chest
"""
import os, sys, argparse, json, time
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True
sys.path.insert(0, "WORK_DIR/kiennguyen/LDCT-Research/src")
import torch
import torch.nn.functional as F
import ldct_training.evaluate_reference as er
from ldct_training.model import ConvN2NBaseline as Base

CK = {"std": "TRAIN_ROOT/run_012_n2v/best.pt",
      "pd2": "TRAIN_ROOT/n2v_stride2/run_pd2/best.pt"}
ROOT = {"chest": "TCIA_NIFTI_DIR", "mayo": "MAYO_NIFTI_DIR"}
OUT = "KLDCT_ROOT/b2c_noise/table3"

ap = argparse.ArgumentParser()
ap.add_argument("--variant", required=True, choices=["std", "pd2"])
ap.add_argument("--dataset", required=True, choices=["chest", "mayo"])
ap.add_argument("--batch", type=int, default=8)
a = ap.parse_args()

if a.variant == "pd2":
    class PD(Base):
        def forward(self, x, *k, **kw):
            B, C, H, W = x.shape
            s = F.pixel_unshuffle(x, 2).reshape(B * 4, C, H // 2, W // 2)
            o = super().forward(s, *k, **kw)
            return F.pixel_shuffle(o.reshape(B, 4, H // 2, W // 2), 2)
    er.ConvN2NBaseline = PD

t0 = time.time()
out_dir = f"{OUT}/n2v_{a.variant}_{a.dataset}"
res = er.evaluate_reference(checkpoint=CK[a.variant], mayo_root=ROOT[a.dataset], slice_stride=3,
                            batch_size=a.batch, out_dir=out_dir, tta=True)
print(f"[VRAM] max allocated {torch.cuda.max_memory_allocated()/2**30:.2f} GiB | elapsed {time.time()-t0:.0f}s", flush=True)
