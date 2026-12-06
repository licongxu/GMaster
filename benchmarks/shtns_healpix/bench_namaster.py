"""NaMaster's own row in the toy benchmark: time and accuracy of pymaster.utils.map2alm.

  OMP_NUM_THREADS=<t> python bench_namaster.py time <nside>   # white, full sky, n_iter=3
  python bench_namaster.py acc <nside>                         # all toy cases vs healpy

`time` measures pymaster.utils.map2alm (ducc0 float64, n_iter = 3): the operation the GPU
codes run, without the mask transform that NmtField adds.  `acc` compares NaMaster's
reference pseudo-Cl (written by bench_sims.py) with an independent float64 transform,
healpy.map2alm (healpix_cxx, iter = 3), using the same bandpower metric, so NaMaster
gets a measured floor in the accuracy figure instead of an implied zero.
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("BENCH_SKIES", "red white blue")
os.environ.setdefault("BENCH_MASKS", "full act_eq")
from sims_prep import DATA, MASKS, SKIES  # noqa: E402
from bench_sims import metrics, alm2cl     # noqa: E402

RESULTS = os.path.join(HERE, "toys_results.jsonl")


def write(rec):
    with open(RESULTS, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print("RESULT", json.dumps(rec), flush=True)


def run_time(nside):
    import pymaster as nmt
    from pymaster import utils
    lmax = 3 * nside - 1
    m = np.load(f"{DATA}/sky_white_{nside}.npy").astype(np.float64)[None]
    mi, ai = utils.NmtMapInfo(None, [m.shape[1]]), utils.NmtAlmInfo(lmax)
    utils.map2alm(m, 0, mi, ai, n_iter=3)
    ts = []
    for _ in range(3 if nside <= 2048 else 2):
        t0 = time.perf_counter()
        utils.map2alm(m, 0, mi, ai, n_iter=3)
        ts.append(time.perf_counter() - t0)
    write({"code": "namaster_m2a", "nside": nside, "sky": "white", "mask": "full",
           "threads": int(os.environ.get("OMP_NUM_THREADS", "0")),
           "map2alm_iter3_s": float(np.median(ts)), "pymaster": nmt.__version__})


def run_acc(nside):
    import healpy as hp
    lmax = 3 * nside - 1
    for sky in SKIES:
        s = np.load(f"{DATA}/sky_{sky}_{nside}.npy")
        for mask in MASKS:
            w = np.load(f"{DATA}/mask_{mask}_{nside}.npy").astype(np.float32)
            mt = (w * s).astype(np.float64)
            a = hp.map2alm(mt, lmax=lmax, iter=3, use_weights=False)
            ref = np.load(f"{DATA}/ref_cl_{sky}_{mask}_{nside}.npy")
            ref_a = np.load(f"{DATA}/ref_alm_{sky}_{mask}_{nside}.npy").astype(np.complex128)
            write({"code": "namaster_vs_healpy", "nside": nside, "sky": sky, "mask": mask,
                   "fsky": float(w.mean()),
                   # ref_alm is stored complex64, so this rms is floored at ~1e-7
                   "alm_rms_rel": float(np.linalg.norm(a - ref_a) / np.linalg.norm(ref_a)),
                   **metrics(alm2cl(a, lmax), ref, float(w.mean()), nside)})


if __name__ == "__main__":
    {"time": run_time, "acc": run_acc}[sys.argv[1]](int(sys.argv[2]))
