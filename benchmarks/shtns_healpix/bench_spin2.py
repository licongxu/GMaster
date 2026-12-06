"""Spin-2 pseudo-Cl benchmark (EE, BB): NaMaster fp64 vs GMaster and SHTns-based spin 2.

Skies: Gaussian E and B with C_l^EE = (l+1)^p (p = -2, 0, +2: red, white, blue) and
C_l^BB = 0.01 C_l^EE, so transform error leaking E into B is measured against a small B.
Masks: full sky, ACT footprint (equatorial), SO SAT footprint (equatorial).  HEALPix,
lmax = 3 nside - 1, n_iter = 3, coupled spectra compared with NaMaster's.

  codes: namaster | gmaster | gmaster_plain | gmaster_textbook | shtns32 | shtns64
    shtns32/64: spin 2 built from SHTns's scalar and vector (spheroidal) Legendre kernels
    via d^2 Y identities (shtns_healpix.HealpixSHT.map2alm_spin2), fp32 / fp64 recurrence.

  python bench_spin2.py prep <nside>
  python bench_spin2.py <code> <nside>
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sims_prep import DATA                 # noqa: E402
from bench_sims import metrics             # noqa: E402

RESULTS = os.path.join(HERE, "spin2_results.jsonl")
SKIES = {"red": -2.0, "white": 0.0, "blue": 2.0}
MASKS = tuple(os.environ.get("BENCH_MASKS", "full act_eq so_sat").split())
B_OVER_E = 0.01


def prep(nside):
    import ducc0
    import healpy as hp
    lmax = 3 * nside - 1
    ell = np.arange(lmax + 1)
    g = ducc0.healpix.Healpix_Base(nside, "RING").sht_info()
    for name, p in SKIES.items():
        cl = (ell + 1.0) ** p
        cl[:2] = 0
        cl /= np.sum((2 * ell + 1) * cl) / (4 * np.pi)
        np.random.seed(5000 + nside + int(10 * p))
        e = hp.synalm(cl, lmax=lmax, new=True)
        b = hp.synalm(B_OVER_E * cl, lmax=lmax, new=True)
        qu = ducc0.sht.experimental.synthesis(alm=np.array([e, b]), spin=2, lmax=lmax,
                                              nthreads=8, **g)
        np.save(f"{DATA}/pol_{name}_{nside}.npy", qu.astype(np.float32))


def cases(nside):
    for sky in SKIES:
        qu = np.load(f"{DATA}/pol_{sky}_{nside}.npy")
        for mask in MASKS:
            w = np.load(f"{DATA}/mask_{mask}_{nside}.npy").astype(np.float32)
            yield sky, mask, w, (qu * w[None]).astype(np.float32)


def cl_of(a, b, lmax):
    import healpy as hp
    return hp.alm2cl(np.asarray(a, np.complex128), np.asarray(b, np.complex128), lmax=lmax)


def run_namaster(nside):
    import pymaster as nmt
    lmax = 3 * nside - 1
    for sky, mask, w, qu in cases(nside):
        t0 = time.perf_counter()
        f = nmt.NmtField(w.astype(np.float64), list(qu.astype(np.float64)), n_iter=3, lmax=lmax,
                         lmax_mask=lmax, masked_on_input=True)
        e, b = f.get_alms()
        np.save(f"{DATA}/ref2_alm_{sky}_{mask}_{nside}.npy", np.array([e, b]).astype(np.complex64))
        cl = nmt.compute_coupled_cell(f, f)
        np.save(f"{DATA}/ref2_cl_{sky}_{mask}_{nside}.npy", np.array([cl[0], cl[3]]))
        dt = time.perf_counter() - t0
        print(f"namaster {nside} {sky} {mask} {dt:.1f}s", flush=True)
        with open(RESULTS, "a") as fh:
            fh.write(json.dumps({"code": "namaster", "nside": nside, "sky": sky, "mask": mask,
                                 "field_s_incl_mask": dt,
                                 "threads": os.environ.get("OMP_NUM_THREADS")}) + "\n")


def make_engine(code, nside):
    lmax = 3 * nside - 1
    if code.startswith("gmaster"):
        plain = {"gmaster": 0, "gmaster_plain": 1, "gmaster_textbook": 2}[code]
        if plain:
            os.environ["GMASTER_V2_DEFS"] = f"MARCH_PLAIN={plain}"
        os.environ.setdefault("JAX_ENABLE_X64", "1")
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        os.environ["GMASTER_DC"] = "0"
        import jax
        jax.config.update("jax_enable_x64", True)
        import jax.numpy as jnp
        import gmaster as gm
        from gmaster import utils
        gm.set_latitudinal_method("march")
        mi, ai = utils.NmtMapInfo(None, [12 * nside * nside]), utils.NmtAlmInfo(lmax)

        def analyse(qu):
            return jax.block_until_ready(
                utils.map2alm(jnp.asarray(qu.astype(np.float64)), 2, mi, ai, n_iter=3))
        return analyse, lambda a: np.asarray(a)
    os.environ["SHTNS_GPU_REC_PREC"] = {"shtns32": "1", "shtns64": "2"}[code]
    import cupy as cp
    from shtns_healpix import HealpixSHT
    T = HealpixSHT(nside)

    def analyse(qu):
        e, b = T.map2alm_spin2(cp.asarray(qu[0]), cp.asarray(qu[1]), n_iter=3)
        cp.cuda.Device().synchronize()
        return e, b
    return analyse, lambda a: np.array([cp.asnumpy(a[0]), cp.asnumpy(a[1])])


def run_code(code, nside):
    lmax = 3 * nside - 1
    analyse, to_np = make_engine(code, nside)
    timing = None
    for sky, mask, w, qu in cases(nside):
        e, b = to_np(analyse(qu))
        if timing is None:
            ts = []
            for _ in range(3):
                t0 = time.perf_counter(); analyse(qu); ts.append(time.perf_counter() - t0)
            timing = float(np.median(ts))
        ref_a = np.load(f"{DATA}/ref2_alm_{sky}_{mask}_{nside}.npy").astype(np.complex128)
        ref = np.load(f"{DATA}/ref2_cl_{sky}_{mask}_{nside}.npy")
        fs = float(w.mean())
        rec = {"code": code, "nside": nside, "sky": sky, "mask": mask, "fsky": fs,
               "map2alm_iter3_s": timing,
               "E_rms_rel": float(np.linalg.norm(e - ref_a[0]) / np.linalg.norm(ref_a[0])),
               "B_rms_rel": float(np.linalg.norm(b - ref_a[1]) / np.linalg.norm(ref_a[1]))}
        for k, (x, y) in (("EE", (e, e)), ("BB", (b, b))):
            rec.update({f"{k}_{n}": v for n, v in
                        metrics(cl_of(x, y, lmax), ref[0 if k == "EE" else 1], fs, nside).items()})
        with open(RESULTS, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print("RESULT", json.dumps(rec), flush=True)


if __name__ == "__main__":
    os.makedirs(DATA, exist_ok=True)
    what, nside = sys.argv[1], int(sys.argv[2])
    {"prep": prep, "namaster": run_namaster}.get(what, lambda n: run_code(what, n))(nside)
