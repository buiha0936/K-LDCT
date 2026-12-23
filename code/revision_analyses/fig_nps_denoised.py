# NOTE (release): private absolute paths were replaced by placeholders in CAPITALS (KLDCT_ROOT, NIFTI_DIR, WORK_DIR, ...).
# Set them to your own directories (see README, section 'Path placeholders'). Needs image data that are NOT released unless stated.
import sys, json, numpy as np
sys.dont_write_bytecode = True
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
WS = sys.argv[1]; m = json.load(open(f"{WS}/02_metrics_v9_missing3.json"))["item4_nps1d"]; c = m["curves"]; f = np.array(m["grid_cycles_per_mm"])
plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "text.color": "black", "axes.labelcolor": "black", "axes.edgecolor": "black", "xtick.color": "black", "ytick.color": "black", "figure.facecolor": "white", "axes.facecolor": "white"})
st = {"pre": ("Original", "#000000", "-"), "bm3d": ("BM3D", "#0072B2", "--"), "n2v_std": ("N2V standard", "#E69F00", "-."), "n2v_pd2": ("N2V pd2", "#D55E00", ":")}
fig, axs = plt.subplots(1, 2, figsize=(9.5, 4.0), dpi=300)
for ax, log in zip(axs, (False, True)):
    for k, (lab, col, ls) in st.items():
        y = np.array(c[k]["mean"]); lo = np.array(c[k]["lo"]); hi = np.array(c[k]["hi"])
        ax.plot(f, y / 1000, color=col, ls=ls, lw=1.8, label=lab); ax.fill_between(f, lo / 1000, hi / 1000, color=col, alpha=0.2, lw=0)
    ax.set_xlabel("Spatial frequency (cycles/mm)"); ax.set_ylabel("NPS (10$^3$ HU$^2$ mm$^2$)"); ax.set_xlim(0, 0.5)
    if log: ax.set_yscale("log"); ax.set_ylim(0.3, 30); ax.set_title("(b) log scale", fontsize=10)
    else: ax.set_ylim(0, 23); ax.set_title("(a) linear scale", fontsize=10)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
axs[0].legend(frameon=False, fontsize=9)
fig.text(0.01, 0.005, f"Mean over cases of the radial 1D NPS (single-slice estimator, same ROI coordinates before and after denoising); n = {m['n_common_cases']} cases; shaded band: 95% case-level bootstrap CI of the mean.", fontsize=6.5)
fig.tight_layout(rect=(0, 0.03, 1, 1))
import os; os.makedirs(f"{WS}/figures/v5_nps_denoised", exist_ok=True)
fig.savefig(f"{WS}/figures/v5_nps_denoised/nps_1d_denoised_vs_original.png", dpi=300, facecolor="white")
