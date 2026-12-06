# SHTns on the HEALPix grid, fp32 recurrence, vs GMaster and NaMaster

SHTns (v3.7-33, `/scratch/scratch-lxu/shtns_build/shtns-git`) has no HEALPix grid.
`shtns_healpix.patch` adds a Legendre-only GPU mode to it:

* `cushtns_set_latitudes(cfg, cos_theta, weights)` replaces the plan's colatitudes and
  ring weights.  HEALPix is passed as `4 nside` latitudes with the equator listed
  twice at half weight, so the grid stays even and symmetric.
* `cu_SH_to_fourier_float` / `cu_fourier_to_SH_float` run only SHTns's Legendre kernels.
* `SHTNS_GPU_NO_FFT=1` skips the cuFFT plan and the init self-test, both of which need
  SHTns's own uniform-ring FFT.  It also disables SHTns's fp32 "separate mean" trick in
  the m = 0 analysis.  That trick assumes the quadrature annihilates `Y_l0` for l > 0,
  which holds on Gauss nodes and not on HEALPix (it left 4e-4 errors in m = 0).

`shtns_healpix.py` does the HEALPix longitude step on the GPU with cupy.  The
`2 nside + 1` belt rings go through one batched FFT, and the polar-cap rings through
one batched Bluestein FFT.  Modes m ≥ n_ring alias onto the ring, and each ring's
phase offset is applied.  The recurrence is SHTns's own:

* `SHTNS_GPU_REC_PREC=1` forces SHTns's standard three-term recurrence in fp32.  SHTns
  turns off its Ishioka variant in that mode.
* `SHTNS_GPU_REC_PREC=2` forces it to fp64.
* With the plain `SHT_FP32` flag, SHTns picks fp64 itself for lmax > 128 on this card.

Data, FFTs and sums are fp32 in all modes.  Spin 0 is native; spin 2 is built from SHTns kernels (section 5).

Build: apply the patch, then
`CUDA_PATH=/usr/local/cuda-13.0 python setup.py build_ext --inplace`.
Runtime: cupy-cuda12x needs `nvidia/cufft/lib` and `nvidia/cuda_nvrtc/lib` (CUDA 12)
on `LD_LIBRARY_PATH`.

## Runs (2026-10-08, GPU0 RTX PRO 6000 Blackwell, idle; GPU1 was held by another job)

All runs use HEALPix, lmax = 3 nside - 1 and spin 0.

### 1. ACT DR6 PA4 f150 masked temperature map, n_iter = 3 (`bench_pcl.py`)

The reference is NaMaster 2.x in fp64 (ducc0 on the CPU, 8 threads).  "fp32 rec" is
SHTns with `SHTNS_GPU_REC_PREC=1`, "march" is GMaster's fp32 (v, D) march, and "fp64 rec"
is the SHTns control.  σ_CV = C_l sqrt(2 / ((2l+1) f_sky)).  The bandpowers are binned
at Δℓ = 30.

| Nside | code | alm rms rel. err | Cl median rel. err | max ΔCl/σ_CV | max ΔBP/σ_CV | map2alm n_iter=3 |
|---|---|---|---|---|---|---|
| 256  | SHTns fp32 rec | 1.2e-5 | 1.5e-6 | 1.7e-4 | 5.8e-4 | 1.54 ms |
| 256  | GMaster march  | 3.3e-6 | 2.9e-7 | 2.4e-5 | 4.3e-5 | 1.62 ms |
| 1024 | SHTns fp32 rec | 4.8e-5 | 1.1e-5 | 2.0e-3 | 7.3e-3 | 31.6 ms |
| 1024 | GMaster march  | 1.4e-5 | 3.3e-6 | 2.2e-4 | 9.1e-4 | 41.6 ms |
| 2048 | SHTns fp32 rec | 9.6e-5 | 8.5e-6 | 4.1e-3 | 6.7e-3 | 184 ms |
| 2048 | GMaster march  | 2.6e-5 | 9.8e-6 | 6.8e-4 | 3.3e-3 | 246 ms |
| 4096 | SHTns fp32 rec | 6.3e-4 (max 5.6e-3) | 1.0e-5 | 1.2e-2 | 1.6e-2 | 1.22 s |
| 4096 | GMaster march  | 5.2e-5 (max 5.1e-5) | 8.2e-6 | 1.6e-3 | 7.9e-3 | 2.80 s |
| 4096 | SHTns fp64 rec | 2.2e-6 | 1.1e-7 | 1.7e-5 | 5.4e-5 | 7.49 s |

### 2. White-spectrum stress test (`bench_white.py`)

Every (l, m) has unit variance, so low ℓ cannot hide the recurrence error.  The reference
is ducc0 in fp64.  Synthesis errors are relative to the map rms.  The analysis is a single
pass (n_iter = 0) compared with ducc0's own single pass.

| Nside | SHTns fp32 rec: syn rms / **syn max** / ana rms | GMaster march | SHTns fp64 rec |
|---|---|---|---|
| 256  | 2.5e-5 / 3.3e-3 / 2.6e-5 | 3.3e-6 / 2.6e-5 / 2.7e-6 | 7.8e-7 / 4.4e-5 / 1.1e-6 |
| 512  | 5.4e-5 / 1.7e-2 / 4.8e-5 | 6.3e-6 / 6.3e-5 / 5.1e-6 | 1.1e-6 / 9.0e-5 / 2.0e-6 |
| 1024 | 1.1e-4 / 5.0e-2 / 1.1e-4 | 1.2e-5 / 1.3e-4 / 9.9e-6 | 1.5e-6 / 1.7e-4 / 3.7e-6 |
| 2048 | 2.4e-4 / 2.2e-1 / 2.2e-4 | 2.4e-5 / 2.6e-4 / 2.0e-5 | 2.1e-6 / 3.9e-4 / 6.9e-6 |
| 4096 | 6.0e-4 / **2.8**  / 5.4e-4 | 4.8e-5 / 5.0e-4 / 3.9e-5 | 2.9e-6 / 8.1e-4 / 1.3e-5 |

The plain fp32 recurrence has an rms error about 10× GMaster's at every Nside, and its
maximum error blows up at the poles.  At Nside 1024 the worst rings are within 0.05° of
a pole (5e-2), against 4.8e-4 for |latitude| < 60°.  That is the near-double
characteristic root of the three-term recurrence (`gmaster/_sht/march_v2.py` docstring).
The (v, D) difference form removes it: GMaster's max/rms ratio stays about 10 at every
Nside.  The fp64-recurrence control's max error (8e-4 at 4096) is the fp32 ring-FFT
stage of `shtns_healpix.py`, not the recurrence.

### Timing notes

* Times are on the same GPU, warm, median of 5.
* SHTns-HEALPix with its fp32 recurrence is 1.3× faster than GMaster's march at
  Nside 1024–2048 and 2.3× faster at 4096 (map2alm, n_iter = 3).  It is at par at 256.
* The cupy ring-FFT stage is 20–60 % of one SHTns analysis, so the Legendre kernel
  alone is faster still.
* With an fp64 recurrence, SHTns is 4–7× slower than with fp32 on this card, which
  has 1/64-rate fp64.

## 3. Simulated skies (spin 0): where the poles fall (`sims_prep.py`, `bench_sims.py`)

The input is CAMB lensed TT (Planck 2018) with two skies:

* `cmbn` (realistic): 1.4′ beam plus 20 µK-arcmin white noise.
* `cmb` (stress test): noise-free CMB, with no power of its own near lmax.

There are five binary masks:

* `full`
* `act_eq`: the ACT DR6 footprint in equatorial coordinates, with no pixel within 27° of a pole.
* `act_gal`: the same footprint in galactic coordinates, which puts the south galactic pole inside it.
* `gal20`: |b| > 20°.
* `cap10`: a 10° cap on the north pole.

Every code gets the same float32 masked map, with n_iter = 3, and is compared with
NaMaster in fp64.  The tables give the largest bandpower shift, in units of σ_CV,
over bins of 30 multipoles.  The two GMaster ablation columns are the same CUDA kernel
built with `GMASTER_V2_DEFS=MARCH_PLAIN=1` (plain three-term recurrence) or `=2`
(textbook fp32).

`cmbn`, Nside 4096 (lmax 12287):

| mask | GMaster (v,D) | plain | textbook | SHTns fp32 rec | SHTns fp64 rec |
|---|---|---|---|---|---|
| full    | 7.1e-4 | 1.1e-2 | 4.6e-2 | **15**  | 1.7e-4 |
| act_eq  | 4.2e-4 | 4.3e-4 | 6.0e-3 | 7.9e-3  | 8.8e-5 |
| act_gal | 7.1e-4 | 3.5e-3 | 6.0e-2 | **14**  | 1.2e-4 |
| gal20   | 8.7e-4 | 1.5e-2 | 5.9e-2 | **20**  | 1.5e-4 |
| cap10   | 1.6e-4 | 1.4e-1 | 4.7e-1 | **82**  | 4.0e-5 |

At Nside 1024 every code is below 2e-2 σ on every mask.

`cmb` (noise-free), Nside 4096:

| mask | GMaster (v,D) | plain | textbook | SHTns fp32 rec | SHTns fp64 rec |
|---|---|---|---|---|---|
| full | 6.2e-3 | 43 | 67 | 5e4 | 3.1e-3 |
| gal20 | 1.8e-1 | 7.9 | 12 | 8e3 | 5.9e-3 |

The GMaster `gal20` worst case sits at ℓ ≈ 12000, at the band edge, where the
noise-free sky has almost no power, so any fp32 error is large relative to the signal.
It is not only the data floor: the fp64-recurrence control is 30× lower there, so
GMaster's own fp32 recurrence error does show up on this unphysical sky.

Timing (map2alm with n_iter = 3, GPU0, Nside 4096): GMaster 3.04 s (plain 3.05 s,
textbook 3.11 s), SHTns fp32 recurrence 1.28 s, SHTns fp64 recurrence 7.57 s.
The ablations cost the same as the shipped kernel, so the difference form is
free.

## 4. Red / white / blue × full sky / ACT (`sims_prep.py toys`, `plot_toys.py`)

The skies are Gaussian, with C_ℓ ∝ (ℓ+1)^p for p = −2, 0, +2.  The masks are full sky
and `act_eq`.  All other settings are as in section 3; the results are in
`toys_results.jsonl`.  Figures: `fig_toys_accuracy.{pdf,png}` and `fig_toys_time.{pdf,png}`.

Nside 4096: max |ΔBP| / σ_CV (alm rms relative error in brackets)

| mask, sky | GMaster (v,D) | plain | textbook | SHTns fp32 rec | SHTns fp64 rec |
|---|---|---|---|---|---|
| full, red   | 6.5e-4 (1.4e-5) | 0.11 (3.0e-3) | 0.29 (4.8e-3) | 130 (9.6e-2) | 1.5e-4 (2.9e-6) |
| full, white | 6.3e-4 (4.1e-5) | 1.5e-2 (4.1e-3) | 0.17 (1.3e-2) | 14 (0.13) | 1.3e-4 (4.4e-6) |
| full, blue  | 2.8e-2 (4.9e-5) | 4.6 (1.5e-3) | 4.3 (6.1e-3) | 1300 (7.5e-2) | 1.1e-3 (4.3e-6) |
| ACT, red    | 3.8e-4 (1.6e-5) | 3.7e-4 (1.6e-5) | 6.0e-3 (7.2e-5) | 8.0e-3 (1.5e-4) | 8.0e-5 (3.4e-6) |
| ACT, white  | 4.4e-4 (4.6e-5) | 4.3e-4 (4.9e-5) | 6.0e-3 (2.4e-4) | 7.9e-3 (5.9e-4) | 7.5e-5 (5.3e-6) |
| ACT, blue   | 1.4e-2 (5.4e-5) | 1.4e-2 (5.9e-5) | 2.6e-2 (3.0e-4) | 2.0e-2 (7.0e-4) | 2.8e-4 (4.9e-6) |

Time at Nside 4096 (map2alm, n_iter = 3): GMaster 3.08 s, SHTns fp32 recurrence
1.30 s, SHTns fp64 recurrence 7.56 s (GPU0), and NaMaster 87 s.  The NaMaster figure
is a field on 8 CPU threads, including its mask transform.

SO footprints were added to the same benchmark (`sims_prep.py so`).  The masks are
hits > 10% of the maximum in the public TOAST hit maps from
`portal.nersc.gov/project/sobs/so_mapsims_data/v0.2/healpix`: LT4 MF for the LAT
(f_sky 0.51–0.54) and ST2 MF for the SAT (f_sky 0.22).  Both are equatorial and avoid the
poles.  At Nside 4096 GMaster and its plain ablation agree within 10% on every spectrum
(≤ 2.3e-3 σ on LAT, ≤ 1.2e-2 σ on SAT), as on ACT.  `fig_toys_accuracy` has one row per
footprint.

## 5. Spin 2 (`bench_spin2.py`, `plot_spin2.py`)

SHTns has no spin-2 transform.  `HealpixSHT.alm2map_spin2` / `map2alm_spin2` build one
from SHTns's scalar kernel and the θ part of its vector kernel, using

    ð²Y  = −2(cotθ + m/sinθ) ∂θY + (2m cotθ/sinθ + 2m²/sin²θ − ℓ(ℓ+1)) Y,

and ð̄²Y with m → −m.  The patch adds `cu_SHsph_to_fourier_t_float` and
`cu_fourier_t_to_SHsph_float`, the θ component only, one Legendre call each.  Analysis
is the exact adjoint.  Every pass makes six SHTns Legendre calls, and the θ-factor
arithmetic is fused into one CUDA kernel per direction.  The construction matches
ducc0's spin-2 transform to 4e-7 at Nside 32 with the fp64 recurrence.  Its 1/sinθ and
1/sin²θ factors cancel analytically at the poles, but not in floating point.

NaMaster's spin-2 transform is ducc0's direct three-term recurrence on the two Wigner
rows d^ℓ_{m,±2} (`sht_inner_loop.h`: `l1p = (cth*fx10 - fx11)*l2p - l1p`), seeded with
half-angle powers.  GMaster's `MARCH_PLAIN=2` ("textbook") runs that recurrence on the
GPU in fp32.

The skies are Gaussian E and B with C^EE ∝ (ℓ+1)^p and C^BB = 0.01 C^EE, so transform
error leaking E into B is measured against a small B.  Masks: full sky, ACT, SO SAT;
n_iter = 3; reference NaMaster fp64.

Nside 4096, max |ΔBP| / σ_CV, given as EE / BB:

| mask, sky | GMaster (v,D) | plain | ducc recurrence in fp32 | SHTns spin-2, fp32 rec | SHTns spin-2, fp64 rec |
|---|---|---|---|---|---|
| full, red   | 6e-4 / 1.2e-3 | 0.063 / 2.9 | 0.22 / 11 | 2e6 / 2e8 | 6e-4 / 2.5e-3 |
| full, white | 6e-4 / 2.2e-3 | 5e-3 / 0.17 | 0.18 / 6.8 | 1e5 / 1e7 | 1.4e-4 / 2.3e-4 |
| full, blue  | 0.066 / **4.4** | 2.3 / 210 | 2.0 / 180 | 2e5 / 1e7 | 2.7e-3 / 0.027 |
| ACT, blue   | 7.9e-3 / 0.033 | 8.0e-3 / 0.033 | 0.016 / 0.063 | 0.26 / 4.8 | 3.4e-4 / 3.7e-4 |
| SAT, blue   | 8.8e-3 / 0.019 | 8.8e-3 / 0.019 | 0.017 / 0.034 | 1.9 / 190 | 1.3e-4 / 2.0e-4 |

Time (spin-2 map2alm, n_iter = 3), Nside 2048 / 4096:

* GMaster: 0.77 / 5.2 s (plain 0.76 / 5.2 s, ducc recurrence 0.74 / 4.7 s).
* SHTns spin-2 with fp32 recurrence: 0.89 / 6.4 s.
* SHTns spin-2 with fp64 recurrence: 6.9 / 46 s.
* NaMaster fp64 on 8 CPU threads, including the mask: 26 / 183 s.
