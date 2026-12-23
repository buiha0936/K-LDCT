# NOTE (release): private absolute paths were replaced by placeholders in CAPITALS (KLDCT_ROOT, NIFTI_DIR, WORK_DIR, ...).
# Set them to your own directories (see README, section 'Path placeholders'). Needs image data that are NOT released unless stated.
"""Draft figures for B2c (NPS, autocorrelation, phantom FBP vs ASIR, Table-3 re-run vs manuscript). 300 DPI, black text.
usage: python 02c_figs.py <dir with nps_summary.json + phantom_summary.json> <out dir> [table3 dir]"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NPS_DIR, OUT = sys.argv[1], sys.argv[2]
T3 = sys.argv[3] if len(sys.argv) > 3 else None
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "text.color": "black",
                     "axes.labelcolor": "black", "xtick.color": "black", "ytick.color": "black", "axes.edgecolor": "black",
                     "savefig.dpi": 300, "font.family": "DejaVu Sans"})
C = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "verm": "#D55E00", "sky": "#56B4E9", "purple": "#CC79A7", "grey": "#555555"}
S = json.load(open(f"{NPS_DIR}/nps_summary.json"))
ph = json.load(open(f"{NPS_DIR}/phantom_summary.json"))
A, D4 = S["all_px0703"], S["diff4_px0703"]
REG = {"post": ("posterior", C["verm"]), "cen": ("central", C["green"]), "ant": ("anterior", C["blue"])}


def pick(recon, ma):
    c = [p for p in ph if p["recon"] == recon and p["n_rois"] >= 200]
    return min(c, key=lambda p: abs(p["mA"] - ma)) if c else None


def band(ax, x, d, col, lab, ls="-"):
    ax.fill_between(x, d["nps1d_ci95_lo"], d["nps1d_ci95_hi"], color=col, alpha=0.2, lw=0)
    ax.plot(x, d["nps1d_mean"], color=col, lw=1.5, ls=ls, label=lab)


# ---------------- Figure 1: NPS
fig, ax = plt.subplots(1, 3, figsize=(10.2, 3.2))
band(ax[0], D4["f_grid_cycles_per_mm"], D4, C["blue"], f"difference method (z, z+5 mm), {D4['n_cases']} cases, {D4['n_rois']} ROIs")
band(ax[0], A["f_grid_cycles_per_mm"], A, C["verm"], f"single slice, detrended, {A['n_cases']} cases", ls="--")
ax[0].set_xlabel("Spatial frequency (cycles/mm)"); ax[0].set_ylabel("NPS (HU$^2$ mm$^2$)")
ax[0].set_title("a  K-LDCT, LUNG kernel, pixel 0.703 mm", fontsize=8.5, loc="left")
ax[0].legend(frameon=False, fontsize=6, loc="upper right", bbox_to_anchor=(1.0, 1.0)); ax[0].set_xlim(0, 0.7); ax[0].set_ylim(0, 22000)
for rg, (lab, col) in REG.items():
    d = S[f"diff4_{rg}"]
    ax[1].fill_between(d["f_grid_cycles_per_mm"], d["nps1d_ci95_lo"], d["nps1d_ci95_hi"], color=col, alpha=0.2, lw=0)
    ax[1].plot(d["f_grid_cycles_per_mm"], d["nps1d_mean"], color=col, lw=1.4, label=f"{lab} ROIs ({d['n_cases']} cases, {d['n_rois']} ROIs)")
ax[1].set_xlabel("Spatial frequency (cycles/mm)"); ax[1].set_ylabel("NPS (HU$^2$ mm$^2$)")
ax[1].set_title("b  Difference method by position in the body", fontsize=8.5, loc="left")
ax[1].legend(frameon=False, fontsize=6.5); ax[1].set_xlim(0, 0.5); ax[1].set_ylim(bottom=0)
for recon, col, lab in (("FBP", C["verm"], "FBP (ASIR 0%)"), ("ASIR30", C["orange"], "ASIR 30%")):
    p = pick(recon, 95)
    if p:
        ax[2].plot(p["f"], p["nps"], color=col, lw=1.5, label=f"Phantom {lab}, {p['mA']:.0f} mA, {p['n_rois']} ROIs")
ax[2].set_xlabel("Spatial frequency (cycles/mm)"); ax[2].set_ylabel("NPS (HU$^2$ mm$^2$)")
ax[2].set_title("c  Phantom, LUNG, px 0.977 mm", fontsize=8.5, loc="left")
ax[2].legend(frameon=False, fontsize=6.5); ax[2].set_xlim(0, 0.5); ax[2].set_ylim(bottom=0)
fig.tight_layout(); fig.savefig(f"{OUT}/02c_nps_1d.png"); plt.close(fig)

# ---------------- Figure 2: autocorrelation
fig, ax = plt.subplots(1, 3, figsize=(10.2, 3.1), gridspec_kw={"width_ratios": [1, 1.2, 1.2]})
d = S["diff4"]
M = np.array(d["acf_lag0_4_mean"])
ax[0].imshow(M.T, origin="lower", cmap="viridis", vmin=-0.1, vmax=1.0)
for i in range(5):
    for j in range(5):
        ax[0].text(i, j, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6.5, color="white" if M[i, j] < 0.5 else "black")
ax[0].set_xlabel("Lag in x, left-right (pixels)"); ax[0].set_ylabel("Lag in y, anterior-posterior (pixels)")
ax[0].set_title("a  2D autocorrelation, all ROIs (diff. method)", fontsize=8, loc="left"); ax[0].set_xticks(range(5)); ax[0].set_yticks(range(5))
lags = np.arange(0, 5)
for a_, axis, tt in ((1, 0, "b  Lag along x (left-right)"), (2, 1, "c  Lag along y (anterior-posterior)")):
    for rg, (lab, col) in REG.items():
        dd = S[f"diff4_{rg}"]; m = np.array(dd["acf_lag0_4_mean"]); lo = np.array(dd["acf_ci95_lo"]); hi = np.array(dd["acf_ci95_hi"])
        prof = m[:, 0] if axis == 0 else m[0, :]; plo = lo[:, 0] if axis == 0 else lo[0, :]; phi = hi[:, 0] if axis == 0 else hi[0, :]
        off = {"post": -0.07, "cen": 0.0, "ant": 0.07}[rg]
        ax[a_].errorbar(lags + off, prof, yerr=[prof - plo, phi - prof], fmt="o-", ms=3.2, lw=1.1, capsize=2, color=col, label=lab)
    wc = S["control_white"]
    ax[a_].plot([0, 1, 2], [1, wc["acf_lag1_x" if axis == 0 else "acf_lag1_y"], wc["acf_lag2_x"]], "s:", ms=3, lw=0.9, color=C["grey"], label="white-noise control")
    ax[a_].axhline(0, color="black", lw=0.5)
    ax[a_].set_xlabel("Lag (pixels, 0.70 mm typical)"); ax[a_].set_ylabel("Autocorrelation"); ax[a_].set_title(tt, fontsize=8.5, loc="left")
ax[1].legend(frameon=False, fontsize=6.5)
fig.tight_layout(); fig.savefig(f"{OUT}/02c_autocorr.png"); plt.close(fig)

# ---------------- Figure 3: phantom FBP vs ASIR vs mA
fig, ax = plt.subplots(1, 4, figsize=(10.2, 2.7))
for recon, col, mk in (("FBP", C["verm"], "o"), ("ASIR30", C["orange"], "s")):
    pp = sorted([p for p in ph if p["recon"] == recon and p["n_rois"] >= 200], key=lambda p: p["mA"])
    mA = [p["mA"] for p in pp]
    ax[0].plot(mA, [p["sigma_resid"] for p in pp], mk + "-", ms=3, color=col, label=recon)
    ax[1].plot(mA, [p["f_mean"] for p in pp], mk + "-", ms=3, color=col, label=recon)
    ax[2].plot(mA, [p["acf_x"][0] for p in pp], mk + "-", ms=3, color=col, label=recon)
    ax[3].plot(mA, [p["acf_y"][0] for p in pp], mk + "-", ms=3, color=col, label=recon)
for a_, (t, yl) in zip(ax, (("a  ROI noise SD", "HU"), ("b  f_mean", "cycles/mm"), ("c  lag-1 autocorr. (x)", "r"), ("d  lag-1 autocorr. (y)", "r"))):
    a_.set_xlabel("Tube current (mA)"); a_.set_ylabel(yl); a_.set_title(t, fontsize=8.5, loc="left")
ax[0].legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(f"{OUT}/02c_phantom_fbp_asir.png"); plt.close(fig)

# ---------------- Figure 4: Table 3 rerun vs manuscript
if T3 and os.path.exists(f"{T3}/table3_rerun_compiled.json"):
    dd = json.load(open(f"{T3}/table3_rerun_compiled.json"))
    cm = [c for c in dd["comparison_with_manuscript"] if c["quantity"] == "psnr_mean"]
    fig, ax = plt.subplots(figsize=(3.4, 3.2))
    for ds, col in (("chest", C["blue"]), ("mayo", C["orange"])):
        ax.plot([c["manuscript"] for c in cm if c["dataset"] == ds], [c["rerun"] for c in cm if c["dataset"] == ds], "o", ms=4, color=col,
                label={"chest": "TCIA chest (n=50)", "mayo": "Mayo-2016 (n=10)"}[ds])
    ax.plot([10, 40], [10, 40], color="black", lw=0.7)
    ax.set_xlabel("PSNR in manuscript (dB)"); ax.set_ylabel("PSNR re-run (dB)"); ax.legend(frameon=False, fontsize=7)
    ax.set_title("Table 3 PSNR means", fontsize=8.5, loc="left")
    fig.tight_layout(); fig.savefig(f"{OUT}/02c_table3_rerun_vs_manuscript.png"); plt.close(fig)
print("figures done")
