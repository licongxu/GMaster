"""End-to-end power-spectrum stage with SHTns as the transform (fig_act_perf).

SHTns has no mode-coupling matrix, so an SHTns end-to-end time is the sum of
  * SHTns-HEALPix analysis of the masked ACT DR6 map(s), n_iter = 3 (spin 0: T;
    spin 2: Q, U), plus the coupled spectrum of those a_lm, and
  * GMaster's remaining stage on the same footprint: mask transform, coupling matrix
    and decoupling (NmtField without maps + NmtWorkspace + decouple_cell), linear bins
    of 30.
Each part is one process: one untimed call, then warm calls (median of 3).

  python bench_e2e_shtns.py mcm <spin> <nside>
  python bench_e2e_shtns.py <fp64|fp32all> <spin> <nside>
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "e2e_shtns.jsonl")
CACHE = os.path.join(HERE, "..", "..", ".qwen", "tmp", "accuracy", "act_cache")
REPS = 3


def load(nside, spin):
    import healpy as hp
    src = min(n for n in (256, 512, 1024, 2048, 4096, 8192) if n >= nside)
    w = np.load(f"{CACHE}/act_w_nside{src}.npy").astype(np.float64)
    comps = ["T"] if spin == 0 else ["Q", "U"]
    maps = [np.load(f"{CACHE}/act_{c}_nside{src}.npy").astype(np.float64) for c in comps]
    if src != nside:
        w = hp.ud_grade(w, nside)
        maps = [hp.ud_grade(m, nside) for m in maps]
    mask = (w > 0).astype(np.float64)
    return mask, [mask * m for m in maps]


def timed(f, sync):
    f(); sync()
    ts = []
    for _ in range(REPS):
        t0 = time.perf_counter(); f(); sync(); ts.append(time.perf_counter() - t0)
    return ts


def run_mcm(spin, nside):
    os.environ.setdefault("JAX_ENABLE_X64", "1")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    import jax
    jax.config.update("jax_enable_x64", True)
    import gmaster as nmt
    mask, _ = load(nside, spin)
    lmax = 3 * nside - 1
    bins = nmt.NmtBin.from_lmax_linear(lmax, 30)
    ncl = 1 if spin == 0 else 4
    pcl = np.ones((ncl, lmax + 1))

    def once():
        f = nmt.NmtField(mask, None, spin=spin, n_iter=3)
        w = nmt.NmtWorkspace()
        w.compute_coupling_matrix(f, f, bins)
        jax.block_until_ready(w.decouple_cell(pcl))
    return {"part": "gmaster_mcm", "seconds": timed(once, lambda: None)}


def run_shtns(prec, spin, nside):
    if prec == "fp32all":
        os.environ["SHTNS_GPU_REC_PREC"] = "1"
    sys.path.insert(0, HERE)
    import cupy as cp
    from shtns_healpix import HealpixSHT
    _, maps = load(nside, spin)
    T = HealpixSHT(nside, precision="fp32" if prec == "fp32all" else "fp64")
    lmax = T.lmax
    d = [cp.asarray(m.astype(T.rtype)) for m in maps]
    w = cp.asarray(np.where(np.arange(T.nlm) <= lmax, 1.0, 2.0))     # m = 0 counted once

    def cl(a, b):          # coupled spectrum sum_m a b* / (2l+1), healpy index order
        return cp.real(a * cp.conj(b)) * w

    def once():
        if spin == 0:
            a = T.map2alm(d[0], n_iter=3)
            cl(a, a)
        else:
            e, b = T.map2alm_spin2(d[0], d[1], n_iter=3)
            cl(e, e); cl(b, b); cl(e, b)
    return {"part": "shtns_analysis", "precision": prec,
            "seconds": timed(once, cp.cuda.Device().synchronize)}


if __name__ == "__main__":
    what, spin, nside = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    rec = {"nside": nside, "spin": spin, "gpu": os.environ.get("CUDA_VISIBLE_DEVICES")}
    try:
        rec.update(run_mcm(spin, nside) if what == "mcm" else run_shtns(what, spin, nside))
    except Exception as exc:
        rec.update({"part": "gmaster_mcm" if what == "mcm" else "shtns_analysis",
                    "precision": None if what == "mcm" else what, "seconds": None,
                    "error": f"{type(exc).__name__}: {str(exc)[:160]}"})
    with open(OUT, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print("RESULT", json.dumps(rec), flush=True)
