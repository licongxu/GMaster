"""Spin-0 pseudo-Cl benchmark on simulated skies: NaMaster fp64 vs fp32 recurrences.

For every sky x mask from sims_prep.py, each code analyses the same float32 masked
map (HEALPix, lmax = 3 nside - 1, n_iter = 3) and its coupled TT pseudo-Cl is compared
with NaMaster's (float64, ducc0).

  codes:
    namaster          reference; writes alm and pseudo-Cl
    gmaster           GMaster float32 (v, D) difference march (shipped kernel)
    gmaster_plain     same kernel, MARCH_PLAIN=1: plain three-term march, same
                      two-word coefficients (isolates the difference form)
    gmaster_textbook  MARCH_PLAIN=2: single-word float32 |x| and coefficients
    shtns32           SHTns GPU Legendre kernels, SHTns's own float32 recurrence
    shtns64           same with SHTns's float64 recurrence (control)

  python bench_sims.py <code> <nside>     # all sky x mask cases, one process
  python bench_sims.py report             # tables from sims_results.jsonl

Metrics vs NaMaster: alm rms relative error; per-ell |dC|/C (median, max) for
ell >= 2; and the largest bandpower shift in units of the cosmic variance of that
bandpower, sigma_b = sqrt(sum_l sigma_l^2) / n_b with
sigma_l = C_l sqrt(2 / ((2l + 1) f_sky)), bins of 30 multipoles from ell = 2.
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sims_prep import DATA, MASKS, SKIES  # noqa: E402

RESULTS = os.path.join(HERE, os.environ.get("BENCH_RESULTS", "sims_results.jsonl"))
NB = 30


def cases(nside):
    for sky in SKIES:
        s = np.load(f"{DATA}/sky_{sky}_{nside}.npy")
        for mask in MASKS:
            w = np.load(f"{DATA}/mask_{mask}_{nside}.npy").astype(np.float32)
            yield sky, mask, w, (w * s).astype(np.float32)


def alm2cl(alm, lmax):
    import healpy as hp
    return hp.alm2cl(np.asarray(alm, np.complex128), lmax=lmax)


def make_engine(code, nside):
    """Return (analyse(map float32) -> alm numpy complex, sync)."""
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

        def analyse(m):
            a = utils.map2alm(jnp.asarray(m.astype(np.float64)[None]), 0, mi, ai, n_iter=3)
            return jax.block_until_ready(a)
        return analyse, lambda a: np.asarray(a[0])
    os.environ["SHTNS_GPU_REC_PREC"] = {"shtns32": "1", "shtns64": "2"}[code]
    import cupy as cp
    from shtns_healpix import HealpixSHT
    T = HealpixSHT(nside)

    def analyse(m):
        a = T.map2alm(cp.asarray(m), n_iter=3)
        cp.cuda.Device().synchronize()
        return a
    return analyse, cp.asnumpy


def run_namaster(nside):
    import pymaster as nmt
    lmax = 3 * nside - 1
    for sky, mask, w, mt in cases(nside):
        t0 = time.perf_counter()
        f = nmt.NmtField(w.astype(np.float64), [mt.astype(np.float64)], n_iter=3, lmax=lmax,
                         lmax_mask=lmax, masked_on_input=True)
        alm = f.get_alms()[0]
        np.save(f"{DATA}/ref_alm_{sky}_{mask}_{nside}.npy", alm.astype(np.complex64))
        np.save(f"{DATA}/ref_cl_{sky}_{mask}_{nside}.npy", nmt.compute_coupled_cell(f, f)[0])
        dt = time.perf_counter() - t0
        print(f"namaster {nside} {sky} {mask} {dt:.1f}s", flush=True)
        with open(RESULTS, "a") as fh:
            fh.write(json.dumps({"code": "namaster", "nside": nside, "sky": sky, "mask": mask,
                                 "field_s_incl_mask": dt,
                                 "threads": os.environ.get("OMP_NUM_THREADS")}) + "\n")


def metrics(cl, ref, fsky, nside):
    lmax = 3 * nside - 1
    ell = np.arange(lmax + 1)
    sig = ref * np.sqrt(2.0 / ((2 * ell + 1) * fsky))
    g = slice(2, None)
    d = np.abs(cl - ref)[g] / ref[g]
    edges = np.arange(2, lmax + 1 - NB + 1, NB)
    dbp = np.array([abs((cl - ref)[a:a + NB].mean()) for a in edges])
    sbp = np.array([np.sqrt(np.sum(sig[a:a + NB] ** 2)) / NB for a in edges])
    r = dbp / sbp
    k = int(np.argmax(r))
    return {"cl_rel_median": float(np.median(d)), "cl_rel_max": float(d.max()),
            "bp_cv_max": float(r.max()), "bp_cv_median": float(np.median(r)),
            "bp_cv_argmax_ell": int(edges[k] + NB // 2)}


def run_code(code, nside):
    lmax = 3 * nside - 1
    analyse, to_np = make_engine(code, nside)
    timing = None
    for sky, mask, w, mt in cases(nside):
        a = to_np(analyse(mt))
        if timing is None:                      # warm timing on the first case
            ts = []
            for _ in range(3):
                t0 = time.perf_counter(); analyse(mt); ts.append(time.perf_counter() - t0)
            timing = float(np.median(ts))
        ref_a = np.load(f"{DATA}/ref_alm_{sky}_{mask}_{nside}.npy").astype(np.complex128)
        ref = np.load(f"{DATA}/ref_cl_{sky}_{mask}_{nside}.npy")
        rec = {"code": code, "nside": nside, "sky": sky, "mask": mask,
               "fsky": float(w.mean()), "map2alm_iter3_s": timing,
               "alm_rms_rel": float(np.linalg.norm(a - ref_a) / np.linalg.norm(ref_a)),
               **metrics(alm2cl(a, lmax), ref, float(w.mean()), nside)}
        with open(RESULTS, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print("RESULT", json.dumps(rec), flush=True)


def report():
    rows = {}
    for r in map(json.loads, open(RESULTS)):
        rows[(r["code"], r["nside"], r["sky"], r["mask"])] = r
    codes = ["gmaster", "gmaster_plain", "gmaster_textbook", "shtns32", "shtns64"]
    for key, title in (("bp_cv_max", "max |dBP| / sigma_CV (bins of 30)"),
                       ("cl_rel_median", "median |dC_l| / C_l"),
                       ("alm_rms_rel", "alm rms relative error")):
        print(f"\n### {title}\n")
        print("| sky | mask | Nside | " + " | ".join(codes) + " |")
        print("|---" * (3 + len(codes)) + "|")
        for sky in SKIES:
            for mask in MASKS:
                for n in sorted({k[1] for k in rows}):
                    vals = [rows.get((c, n, sky, mask), {}).get(key) for c in codes]
                    if all(v is None for v in vals):
                        continue
                    cells = ["-" if v is None else f"{v:.1e}" for v in vals]
                    print(f"| {sky} | {mask} | {n} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report()
    elif sys.argv[1] == "namaster":
        run_namaster(int(sys.argv[2]))
    else:
        run_code(sys.argv[1], int(sys.argv[2]))
