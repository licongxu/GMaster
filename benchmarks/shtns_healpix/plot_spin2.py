"""Figures for the spin-2 benchmark (spin2_results.jsonl).

  python plot_spin2.py    # fig_spin2_{EE,BB}.{pdf,png}, fig_spin2_time.{pdf,png}
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_toys import HERE, INK, INK2, NAMASTER, SERIES, SKIES, SURFACE, style

LABELS2 = {"gmaster_plain": "plain 3-term (accurate coeffs) fp32",
           "gmaster_textbook": "NaMaster/ducc 3-term recurrence in fp32",
           "shtns32": "SHTns spin-2 (ð² identity), fp32 rec",
           "shtns64": "SHTns spin-2 (ð² identity), fp64 rec"}
SERIES2 = [(c, LABELS2.get(c, lab), col, mk) for c, lab, col, mk in SERIES]
MASKS = [("full", "full sky"), ("act_eq", "ACT footprint"), ("so_sat", "SO SAT footprint")]


def load():
    R = {}
    for r in map(json.loads, open(os.path.join(HERE, "spin2_results.jsonl"))):
        R[(r["code"], r["nside"], r["sky"], r["mask"])] = r
    return R, sorted({k[1] for k in R})


def accuracy(R, nsides, spec):
    fig, axes = plt.subplots(len(MASKS), 3, figsize=(10.5, 2.9 * len(MASKS) + 0.6), sharex=True,
                             sharey=True, facecolor=SURFACE)
    for i, (mask, mlabel) in enumerate(MASKS):
        for j, (sky, slabel) in enumerate(SKIES):
            ax = axes[i, j]
            style(ax)
            ax.axhline(1.0, color=INK2, lw=1, ls="--")
            for code, label, col, mk in SERIES2:
                y = [R.get((code, n, sky, mask), {}).get(f"{spec}_bp_cv_max", np.nan) for n in nsides]
                ax.plot(nsides, y, color=col, lw=2, marker=mk, ms=6, label=label,
                        markeredgecolor=SURFACE, markeredgewidth=1)
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.set_xticks(nsides, [str(n) for n in nsides])
            if i == 0:
                ax.set_title(slabel.replace("C_\\ell", "C^{EE}_\\ell"), fontsize=10, color=INK)
            if j == 0:
                ax.set_ylabel(f"{mlabel}\nmax |ΔBP| / σ_CV", fontsize=9, color=INK)
            if i == len(MASKS) - 1:
                ax.set_xlabel("Nside", fontsize=9, color=INK)
    axes[0, 0].text(nsides[0], 1.25, "cosmic variance", fontsize=7, color=INK2, va="bottom")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=8.5, labelcolor=INK,
               bbox_to_anchor=(0.5, 0.0))
    extra = " (C^BB = 0.01 C^EE)" if spec == "BB" else ""
    fig.suptitle(f"Spin-2 {spec} pseudo-Cl vs NaMaster fp64: worst Δℓ=30 bandpower shift{extra}",
                 fontsize=10.5, color=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 0.975))
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, f"fig_spin2_{spec}.{ext}"), dpi=160, facecolor=SURFACE)


def timing(R, nsides):
    fig, ax = plt.subplots(figsize=(5.6, 4.0), facecolor=SURFACE)
    style(ax)
    for code, label, col, mk in SERIES2 + [NAMASTER]:
        key = "field_s_incl_mask" if code == "namaster" else "map2alm_iter3_s"
        y = [R.get((code, n, "white", "full"), {}).get(key, np.nan) for n in nsides]
        ax.plot(nsides, y, color=col, lw=2, marker=mk, ms=6, label=label,
                markeredgecolor=SURFACE, markeredgewidth=1)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(nsides, [str(n) for n in nsides])
    ax.set_xlabel("Nside", fontsize=9, color=INK)
    ax.set_ylabel("wall time per spin-2 map2alm, n_iter=3 [s]", fontsize=9, color=INK)
    ax.set_title("Spin-2 time (GPU0 RTX PRO 6000; NaMaster incl. mask alm)", fontsize=9.5, color=INK)
    ax.legend(frameon=False, fontsize=7.5, labelcolor=INK)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, f"fig_spin2_time.{ext}"), dpi=160, facecolor=SURFACE)


if __name__ == "__main__":
    R, nsides = load()
    accuracy(R, nsides, "EE")
    accuracy(R, nsides, "BB")
    timing(R, nsides)
