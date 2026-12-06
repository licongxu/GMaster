"""SHTns-on-HEALPix transform timings for the paper's SHT figure (fig_sht_times).

Same protocol as benchmarks/scaling/bench_three_way.py: random inputs, lmax = 3 nside - 1,
alm2map and one map2alm pass (n_iter = 0), one untimed call then five warm calls.

  precision fp64    : float64 plan (data, FFTs, sums and SHTns's recurrence in float64)
  precision fp32all : SHT_FP32 plan with SHTNS_GPU_REC_PREC=1 (everything float32)

  python bench_sht_times.py <fp64|fp32all> <spin> <nside>   # appends to sht_times.jsonl
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "sht_times.jsonl")
REPS = 5


def main(prec, spin, nside):
    if prec == "fp32all":
        os.environ["SHTNS_GPU_REC_PREC"] = "1"
    sys.path.insert(0, HERE)
    import cupy as cp
    from shtns_healpix import HealpixSHT
    rec = {"engine": "shtns", "nside": nside, "spin": spin, "precision": prec,
           "grid": "healpix", "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
           "runs": "five warm runs"}
    try:
        T = HealpixSHT(nside, precision="fp32" if prec == "fp32all" else "fp64")
        rng = np.random.default_rng(0)
        nalm, npix = T.nlm, 12 * nside * nside
        ct, rt = T.ctype, T.rtype

        def ralm():
            a = cp.asarray(rng.normal(size=nalm) + 1j * rng.normal(size=nalm)).astype(ct)
            a[: T.lmax + 1] = a[: T.lmax + 1].real
            return a
        sync = cp.cuda.Device().synchronize
        if spin == 0:
            a, m = ralm(), cp.asarray(rng.normal(size=npix)).astype(rt)
            ops = {"alm2map": lambda: T.alm2map(a), "map2alm": lambda: T.map2alm(m, 0)}
        else:
            e, b = ralm(), ralm()
            q, u = (cp.asarray(rng.normal(size=npix)).astype(rt) for _ in range(2))
            ops = {"alm2map": lambda: T.alm2map_spin2(e, b),
                   "map2alm": lambda: T.map2alm_spin2(q, u, 0)}
        for op, f in ops.items():
            f(); sync()
            ts = []
            for _ in range(REPS):
                t0 = time.perf_counter(); f(); sync(); ts.append(time.perf_counter() - t0)
            write(dict(rec, op=op, seconds=ts))
    except Exception as exc:            # out of memory at the largest Nside is recorded
        for op in ("alm2map", "map2alm"):
            write(dict(rec, op=op, seconds=None, error=f"{type(exc).__name__}: {str(exc)[:160]}"))


def write(r):
    with open(OUT, "a") as f:
        f.write(json.dumps(r) + "\n")
    print("RESULT", json.dumps(r), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
