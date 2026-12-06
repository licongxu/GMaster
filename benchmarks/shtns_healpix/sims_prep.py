"""Simulated temperature skies and masks for the recurrence benchmark (spin 0).

  python sims_prep.py cls                # CAMB Planck 2018 lensed TT, once
  python sims_prep.py <nside>            # skies and masks at this nside
  python sims_prep.py toys <nside>       # red / white / blue Gaussian skies, C_l = (l+1)^{-2, 0, +2}

Skies (lmax = 3 nside - 1, fixed seeds, stored float32 so every code reads identical input):
  cmb    : lensed CMB TT, no beam, no noise (red spectrum, dominated by low ell)
  cmbn   : lensed CMB x Gaussian beam (1.4' FWHM) + white noise 20 uK-arcmin
           (ACT-like; noise dominates at high ell, so the high multipoles carry power)

Masks (binary, uint8).  The variable is where the poles of the HEALPix grid fall:
  full      : no mask, both poles observed
  act_eq    : ACT DR6 footprint in equatorial coordinates (latitudes -63..+22.5 deg,
              nothing within 27 deg of a pole)
  act_gal   : the same footprint expressed in galactic coordinates (south galactic
              pole inside it)
  gal20     : Planck-like galactic cut |b| > 20 deg, map in galactic coordinates
              (both poles observed)
  cap10     : 10-deg cap around the north pole (adversarial)
  so_lat    : SO LAT footprint, hits > 10% max of the public LT4 MF hit map (equatorial)
  so_sat    : SO SAT footprint, same threshold on the ST2 MF hit map (equatorial)
"""
import os
import sys

import numpy as np

DATA = os.environ.get("SIMS_DIR",
                      "/scratch/scratch-lxu/agent_dev/auto_research_agent/GMaster/.qwen/tmp/shtns_hp/sims")
ACT = "/scratch/scratch-lxu/agent_dev/auto_research_agent/GMaster/.qwen/tmp/accuracy/act_cache"
LMAX_CLS = 3 * 8192
BEAM_ARCMIN = 1.4
NOISE_UK_ARCMIN = 20.0
SKIES = tuple(os.environ.get("BENCH_SKIES", "cmb cmbn").split())
MASKS = tuple(os.environ.get("BENCH_MASKS", "full act_eq act_gal gal20 cap10").split())
TOYS = {"red": -2.0, "white": 0.0, "blue": 2.0}     # C_l = (l + 1)^p, Gaussian, unit-ish rms


def make_cls():
    import camb
    pars = camb.set_params(H0=67.36, ombh2=0.02237, omch2=0.1200, tau=0.0544,
                           As=np.exp(3.044) * 1e-10, ns=0.9649, lmax=LMAX_CLS + 300,
                           lens_potential_accuracy=1)
    res = camb.get_results(pars)
    cl = res.get_cmb_power_spectra(pars, CMB_unit="muK", raw_cl=True,
                                   lmax=LMAX_CLS)["lensed_scalar"]
    np.save(f"{DATA}/cl_lensed_TT.npy", cl[:, 0])
    print("cls", cl.shape, cl[2, 0], cl[3000, 0])


def synth(alm, nside, lmax):
    import ducc0
    g = ducc0.healpix.Healpix_Base(nside, "RING").sht_info()
    return ducc0.sht.experimental.synthesis(alm=alm[None], spin=0, lmax=lmax, nthreads=8, **g)[0]


def make_skies(nside):
    import healpy as hp
    lmax = 3 * nside - 1
    cl = np.load(f"{DATA}/cl_lensed_TT.npy")[: lmax + 1]
    np.random.seed(1000 + nside)
    alm = hp.synalm(cl, lmax=lmax, new=True)
    np.save(f"{DATA}/sky_cmb_{nside}.npy", synth(alm, nside, lmax).astype(np.float32))
    bl = hp.gauss_beam(np.radians(BEAM_ARCMIN / 60), lmax=lmax)
    sky = synth(hp.almxfl(alm, bl), nside, lmax)
    pix_arcmin = np.sqrt(hp.nside2pixarea(nside, degrees=True)) * 60
    rng = np.random.default_rng(2000 + nside)
    sky += rng.normal(scale=NOISE_UK_ARCMIN / pix_arcmin, size=sky.size)
    np.save(f"{DATA}/sky_cmbn_{nside}.npy", sky.astype(np.float32))


def make_toys(nside):
    import healpy as hp
    lmax = 3 * nside - 1
    ell = np.arange(lmax + 1)
    for name, p in TOYS.items():
        cl = (ell + 1.0) ** p
        cl /= np.sum((2 * ell + 1) * cl) / (4 * np.pi)          # unit map variance
        np.random.seed(3000 + nside + int(10 * p))
        alm = hp.synalm(cl, lmax=lmax, new=True)
        np.save(f"{DATA}/sky_{name}_{nside}.npy", synth(alm, nside, lmax).astype(np.float32))


SO_DIR = "/scratch/scratch-lxu/agent_dev/auto_research_agent/GMaster/.qwen/tmp/shtns_hp/so"
SO_HITS = {"so_lat": "LT4_MFS1", "so_sat": "ST2_MFS1"}   # portal.nersc.gov/project/sobs/so_mapsims_data/v0.2/healpix


def make_so_masks(nside):
    """SO footprints: hits > 10% of max in the public TOAST hit maps (equatorial)."""
    import healpy as hp
    for name, tube in SO_HITS.items():
        h = hp.read_map(f"{SO_DIR}/{tube}_01_of_20.nominal_telescope_all_time_all_hmap.fits.gz")
        if hp.get_nside(h) != nside:
            h = hp.ud_grade(h, nside)
        m = (h > 0.1 * h.max()).astype(np.uint8)
        np.save(f"{DATA}/mask_{name}_{nside}.npy", m)
        print(nside, name, "fsky %.3f" % m.mean(), "pole N/S observed:", bool(m[0]), bool(m[-1]))


def make_masks(nside):
    import healpy as hp
    npix = 12 * nside * nside
    np.save(f"{DATA}/mask_full_{nside}.npy", np.ones(npix, np.uint8))
    act = (np.load(f"{ACT}/act_w_nside{nside}.npy") > 0)
    np.save(f"{DATA}/mask_act_eq_{nside}.npy", act.astype(np.uint8))
    # galactic pixel -> equatorial direction -> ACT pixel
    rot = hp.Rotator(coord=["G", "C"])
    gal = np.empty(npix, np.uint8)
    lat = np.empty(npix, np.float32)
    step = 1 << 22
    for p0 in range(0, npix, step):
        p = np.arange(p0, min(p0 + step, npix))
        th, ph = hp.pix2ang(nside, p)
        lat[p] = 90 - np.degrees(th)
        th_c, ph_c = rot(th, ph)
        gal[p] = act[hp.ang2pix(nside, th_c, ph_c)]
    np.save(f"{DATA}/mask_act_gal_{nside}.npy", gal)
    np.save(f"{DATA}/mask_gal20_{nside}.npy", (np.abs(lat) > 20).astype(np.uint8))
    np.save(f"{DATA}/mask_cap10_{nside}.npy", (lat > 80).astype(np.uint8))
    for name in MASKS:
        m = np.load(f"{DATA}/mask_{name}_{nside}.npy")
        print(nside, name, "fsky %.3f" % m.mean(), "pole N/S observed:", bool(m[0]), bool(m[-1]))


if __name__ == "__main__":
    os.makedirs(DATA, exist_ok=True)
    if sys.argv[1] == "cls":
        make_cls()
    elif sys.argv[1] == "so":
        make_so_masks(int(sys.argv[2]))
    elif sys.argv[1] == "toys":
        make_toys(int(sys.argv[2]))
    else:
        n = int(sys.argv[1])
        make_skies(n)
        make_masks(n)
