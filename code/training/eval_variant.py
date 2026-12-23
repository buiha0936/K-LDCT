# NOTE (release): private absolute paths were replaced by placeholders in CAPITALS (KLDCT_ROOT, NIFTI_DIR, WORK_DIR, ...).
# Set them to your own directories (see README, section 'Path placeholders'). Needs image data that are NOT released unless stated.
"""Run the repo's evaluate_reference on a stride-2 variant checkpoint. pd2 needs pixel-unshuffle wrapping at inference."""
import sys, argparse, torch, torch.nn.functional as F
sys.path.insert(0, 'WORK_DIR/kiennguyen/LDCT-Research/src')
import ldct_training.evaluate_reference as er
from ldct_training.model import ConvN2NBaseline as Base
p = argparse.ArgumentParser(); p.add_argument('--variant', required=True); p.add_argument('--checkpoint', required=True)
p.add_argument('--root', required=True); p.add_argument('--out-dir', required=True); a = p.parse_args()
if a.variant == 'pd2':
    class PD(Base):
        def forward(self, x, *k, **kw):
            B, C, H, W = x.shape
            s = F.pixel_unshuffle(x, 2).reshape(B * 4, C, H // 2, W // 2)
            o = super().forward(s, *k, **kw)
            return F.pixel_shuffle(o.reshape(B, 4, H // 2, W // 2), 2)
    er.ConvN2NBaseline = PD
er.evaluate_reference(checkpoint=a.checkpoint, mayo_root=a.root, slice_stride=3, batch_size=16, out_dir=a.out_dir, tta=True)
