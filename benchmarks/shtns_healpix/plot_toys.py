"""Figures for the red / white / blue x full-sky / ACT benchmark (toys_results.jsonl).

  python plot_toys.py      # writes fig_toys_accuracy.{pdf,png} and fig_toys_time.{pdf,png}
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
# fixed categorical order (reference palette slots 1-6); marker shape is the secondary encoding
SERIES = [
    ("gmaster", "GMaster (v, D) fp32", "#2a78d6", "o"),
    ("gmaster_plain", "plain recurrence fp32", "#eb6834", "s"),
    ("gmaster_textbook", "textbook fp32", "#1baf7a", "^"),
    ("shtns32", "SHTns fp32 recurrence", "#eda100", "D"),
    ("shtns64", "SHTns fp64 recurrence", "#e87ba4", "v"),
]
NAMASTER = ("namaster", "NaMaster fp64 (CPU, 8 thr)", "#008300", "P")
SKIES = [("red", r"red  $C_\ell\propto(\ell+1)^{-2}$"), ("white", r"white  $C_\ell=$ const"),
         ("blue", r"blue  $C_\ell\propto(\ell+1)^{2}$")]
MASKS = [("full", "full sky"), ("act_eq", "ACT footprint"), ("so_lat", "SO LAT footprint"),
         ("so_sat", "SO SAT footprint")]


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, which="major", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def load():
    R = {}
    for r in map(json.loads, open(os.path.join(HERE, "toys_results.jsonl"))):
        R[(r["code"], r["nside"], r["sky"], r["mask"])] = r
    return R, sorted({k[1] for k in R})


def accuracy(R, nsides):
    fig, axes = plt.subplots(len(MASKS), 3, figsize=(10.5, 2.9 * len(MASKS) + 0.6), sharex=True, sharey=True,
                             facecolor=SURFACE)
    for i, (mask, mlabel) in enumerate(MASKS):
        for j, (sky, slabel) in enumerate(SKIES):
            ax = axes[i, j]
            style(ax)
            ax.axhline(1.0, color=INK2, lw=1, ls="--")
            for code, label, col, mk in SERIES:
                y = [R.get((code, n, sky, mask), {}).get("bp_cv_max", np.nan) for n in nsides]
                ax.plot(nsides, y, color=col, lw=2, marker=mk, ms=6, label=label,
                        markeredgecolor=SURFACE, markeredgewidth=1)
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.set_xticks(nsides, [str(n) for n in nsides])
            if i == 0:
                ax.set_title(slabel, fontsize=10, color=INK)
            if j == 0:
                ax.set_ylabel(f"{mlabel}\nmax |ΔBP| / σ_CV", fontsize=9, color=INK)
            if i == len(MASKS) - 1:
                ax.set_xlabel("Nside", fontsize=9, color=INK)
    axes[0, 0].text(nsides[0], 1.25, "cosmic variance", fontsize=7, color=INK2, va="bottom")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=8.5,
               labelcolor=INK, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Spin-0 pseudo-Cl vs NaMaster fp64: worst Δℓ=30 bandpower shift "
                 "(HEALPix, n_iter=3, lmax=3Nside−1)", fontsize=10.5, color=INK)
    fig.tight_layout(rect=(0, 0.04, 1, 0.975))
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, f"fig_toys_accuracy.{ext}"), dpi=160, facecolor=SURFACE)


def timing(R, nsides):
    fig, ax = plt.subplots(figsize=(5.6, 4.0), facecolor=SURFACE)
    style(ax)
    for code, label, col, mk in SERIES + [NAMASTER]:
        key = "field_s_incl_mask" if code == "namaster" else "map2alm_iter3_s"
        y = [R.get((code, n, "white", "full"), {}).get(key, np.nan) for n in nsides]
        ax.plot(nsides, y, color=col, lw=2, marker=mk, ms=6, label=label,
                markeredgecolor=SURFACE, markeredgewidth=1)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(nsides, [str(n) for n in nsides])
    ax.set_xlabel("Nside", fontsize=9, color=INK)
    ax.set_ylabel("wall time per map2alm, n_iter=3 [s]", fontsize=9, color=INK)
    ax.set_title("Time (GPU0 RTX PRO 6000; NaMaster incl. mask alm)", fontsize=9.5, color=INK)
    ax.legend(frameon=False, fontsize=7.5, labelcolor=INK)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, f"fig_toys_time.{ext}"), dpi=160, facecolor=SURFACE)


if __name__ == "__main__":
    R, nsides = load()
    accuracy(R, nsides)
    timing(R, nsides)
