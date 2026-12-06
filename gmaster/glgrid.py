"""Spherical-harmonic transforms on a Gauss–Legendre grid.

The colatitudes are the roots of a Legendre polynomial and every ring has the same
number of longitudes, so one analysis is the quadrature.  HEALPix ``map2alm`` /
``alm2map`` are a separate route and still use ``n_iter``.

Spin 0 takes one real map.  Spin 2 takes ``(Q, U)`` and returns Healpy-packed ``(E, B)``.
The latitudinal step is the float32 Wigner-d march.  A band-limited map on this grid
is recovered to the march's accuracy, with no Jacobi iteration.
"""

from functools import lru_cache, partial

import jax
import jax.numpy as jnp
import numpy as np

from ._sht import healpix as _healpix
from ._sht import march_v2 as _march

__all__ = ["gl_alm2map", "gl_map2alm", "gl_shape"]

_DEV = {}


def gl_shape(lmax):
    """``(nlat, nphi)`` of the grid that integrates exactly up to ``lmax``.

    ``nlat`` is the next odd integer at least ``lmax + 1`` (an equatorial ring, which
    is how the march folds the two hemispheres).  ``nphi = 2 lmax + 2``.
    """
    nlat = int(lmax) + 1
    if nlat % 2 == 0:
        nlat += 1
    return nlat, 2 * int(lmax) + 2


def _leggauss(n):
    """Gauss–Legendre nodes and weights on [-1, 1], Newton-polished in float64."""
    x = np.polynomial.legendre.leggauss(int(n))[0].astype(np.float64)
    n = int(n)

    def legendre(z):
        p0 = np.ones_like(z)
        p1 = z.copy()
        for k in range(2, n + 1):
            p0, p1 = p1, ((2 * k - 1) * z * p1 - (k - 1) * p0) / k
        return p1, n * (z * p1 - p0) / (z * z - 1.0)

    for _ in range(3):
        p, dp = legendre(x)
        x = x - p / dp
    _, dp = legendre(x)
    return x, 2.0 / ((1.0 - x * x) * dp * dp)


@lru_cache(maxsize=8)
def _grid_host(lmax):
    nlat, nphi = gl_shape(lmax)
    x, w = _leggauss(nlat)
    # ``leggauss`` runs south to north.  The march wants theta increasing from the north.
    theta = np.arccos(np.clip(x[::-1], -1.0, 1.0))
    return theta, np.ascontiguousarray(w[::-1]), nphi


def _windows_for(L, npad, spin):
    """m-windows sized so one launch's partials stay inside the march's budget."""
    width = _march._M_WINDOW
    tile = _march.TILE_ANA_PAIR if spin == 0 else _march.TILE_ANA
    per_row = (int(npad) // tile) * int(L) * 4 * 4
    width = min(width, max(4, _march._PARTS_BUDGET // max(per_row, 1)))
    width = max(4, 1 << (int(width).bit_length() - 1))
    out, m0 = [], 0
    while m0 < L:
        mb = min(width, L - m0)
        out.append((int(m0), int(mb), int(-(-mb // 4) * 4)))
        m0 += mb
    return tuple(out)


def _device_grid(lmax, spin):
    key = (int(lmax), int(spin))
    hit = _DEV.get(key)
    if hit is not None:
        return hit
    theta, weights, nphi = _grid_host(int(lmax))
    L = int(lmax) + 1
    geo = _march._layout(theta, L, int(spin))
    arrays = tuple(jnp.asarray(geo[k]) for k in _march._GEO_KEYS)
    w = jnp.asarray(weights * (2.0 * np.pi / nphi))
    phase = jnp.zeros(theta.shape[0], np.float64)
    windows = _windows_for(L, geo["npad"], int(spin))
    hit = (arrays, w, phase, nphi, windows)
    _DEV[key] = hit
    return hit


def _require(L, spin):
    if int(spin) not in (0, 2):
        raise ValueError(f"the Gauss–Legendre route implements spins 0 and 2, got {spin}")
    if not _march.enabled(L) or (spin and not _march.spin_enabled(spin, L)):
        raise RuntimeError("the Gauss–Legendre route uses the latitudinal march, which is off")


@partial(jax.jit, static_argnames=("L", "windows"))
def _analyze(spec, weights, phase, garr, *, L, windows):
    return _march._fold_analyze(
        [spec], weights, phase, garr, None, L=L, nside=None, windows=windows)[0]


@partial(jax.jit, static_argnames=("L", "windows"))
def _synthesize(positive, phase, garr, *, L, windows):
    return _march._fold_synthesise(
        [positive], phase, garr, None, L=L, nside=None, windows=windows)[0]


@partial(jax.jit, static_argnames=("L", "spin", "windows"))
def _analyze_spin(ftm, garr, *, L, spin, windows):
    return _march._forward_impl(
        ftm, garr, None, L=L, nside=None, spin=spin, windows=windows)


@partial(jax.jit, static_argnames=("L", "spin", "windows"))
def _synthesize_spin(flm, garr, *, L, spin, windows):
    return _march._inverse_impl(
        flm, garr, None, L=L, nside=None, spin=spin, windows=windows)


# ponytail: one cuFFT of every ring at Nside 8192 asks for an 18 GiB work area.
# Batches of about 2 GiB stay under that. Upgrade path is a single plan once the card has room.
_FFT_BYTES = 2 << 30


def _fft_rows(nphi):
    return max(1, _FFT_BYTES // max(16 * int(nphi), 1))


@partial(jax.jit, static_argnames=("L",))
def _map_to_rings(sky, *, L):
    return jnp.fft.fft(sky, axis=-1)[:, :L]


def _map_to_rings_chunked(sky, *, L):
    sky = np.asarray(sky, dtype=np.float64)
    nlat, nphi = sky.shape
    rows = _fft_rows(nphi)
    if nlat <= rows:
        return _map_to_rings(jnp.asarray(sky), L=L)
    parts = [
        np.asarray(_map_to_rings(jnp.asarray(sky[i:i + rows]), L=L))
        for i in range(0, nlat, rows)
    ]
    return np.concatenate(parts, axis=0)


@partial(jax.jit, static_argnames=("nphi",))
def _rings_to_map(positive, *, nphi):
    spec = jnp.pad(positive, ((0, 0), (0, nphi - positive.shape[-1])))
    return (2.0 * jnp.fft.ifft(spec, axis=-1) * nphi - positive[:, :1]).real


@partial(jax.jit, static_argnames=("L",))
def _qu_to_ftm(qu, weights, *, L):
    """``(Q, U)`` -> weighted centered ring spectrum, column ``L + m`` holding order ``m``."""
    full = jnp.fft.fft(qu[0] + 1j * qu[1], axis=-1)
    nphi = full.shape[-1]
    centered = jnp.concatenate((full[:, nphi - L + 1 :], full[:, :L]), axis=1)
    ftm = jnp.concatenate(
        (jnp.zeros((centered.shape[0], 1), centered.dtype), centered), axis=1)
    return ftm * weights[:, None]


def _qu_to_spectrum(qu, weights, *, L):
    """Ring-batched forward FFT. Slices stay on the host so the full sky is never one buffer."""
    qu = np.asarray(qu, dtype=np.float64)
    nlat = int(qu.shape[1])
    nphi = int(qu.shape[2])
    rows = _fft_rows(nphi)
    w = np.asarray(weights)
    if nlat <= rows:
        return _qu_to_ftm(jnp.asarray(qu), jnp.asarray(w), L=L)
    parts = [
        np.asarray(_qu_to_ftm(
            jnp.asarray(qu[:, i:i + rows]), jnp.asarray(w[i:i + rows]), L=L))
        for i in range(0, nlat, rows)
    ]
    return np.concatenate(parts, axis=0)


@partial(jax.jit, static_argnames=("nphi", "spin"))
def _ftm_to_qu(ftm, *, nphi, spin):
    """Inverse of :func:`_qu_to_ftm` without the quadrature weight."""
    ftm = ftm * ((-1.0) ** abs(int(spin)))
    centered = ftm[:, 1:]
    L = centered.shape[-1] // 2 + 1
    zeros_right = jnp.zeros((centered.shape[0], nphi - L), centered.dtype)
    zeros_left = jnp.zeros((centered.shape[0], nphi - L + 1), centered.dtype)
    slot = (jnp.concatenate((centered[:, L - 1 :], zeros_right), axis=1)
            + jnp.concatenate((zeros_left, centered[:, :L - 1]), axis=1))
    sky = jnp.fft.ifft(slot, axis=-1) * nphi
    return jnp.stack((sky.real, sky.imag))


def _ftm_to_map(ftm, *, nphi, spin):
    """Ring-batched inverse FFT.

    ponytail: one cuFFT of every ring at Nside 8192 asks for an 18 GiB work area
    on top of the spectrum.  Batches of about 2 GiB stay under that.  Upgrade
    path is a single plan once the card has room for both.
    """
    nlat = int(ftm.shape[0])
    rows = _fft_rows(nphi)
    if nlat <= rows:
        return _ftm_to_qu(ftm, nphi=nphi, spin=spin)
    parts = [
        np.asarray(_ftm_to_qu(ftm[i:i + rows], nphi=nphi, spin=spin))
        for i in range(0, nlat, rows)
    ]
    return np.concatenate(parts, axis=1)


def _pack(positive):
    positive = np.asarray(positive)
    L = positive.shape[0]
    alm = np.concatenate([positive[m:, m] for m in range(L)])
    alm[:L] = alm[:L].real
    return alm


@lru_cache(maxsize=8)
def _upper(L):
    ell = np.concatenate([np.arange(m, L) for m in range(L)])
    order = np.concatenate([np.full(L - m, m, np.int64) for m in range(L)])
    return ell, order


def _pack_eb(plus, lmax):
    plus = np.asarray(plus)
    L = int(lmax) + 1
    ell, order = _upper(L)
    pm = plus[ell, L - 1 + order]
    mm = ((-1.0) ** order) * np.conj(plus[ell, L - 1 - order])
    e = -(pm + mm) / 2
    b = 0.5j * (pm - mm)
    e = np.where(order == 0, e.real, e)
    b = np.where(order == 0, b.real, b)
    return np.stack((e, b))


def gl_map2alm(sky, lmax, spin=0):
    """One analysis on the Gauss–Legendre grid.  Returns Healpy-packed coefficients.

    Spin 0: ``sky`` has shape ``(nlat, nphi)`` and the result is one ``alm``.
    Spin 2: ``sky`` has shape ``(2, nlat, nphi)`` as ``(Q, U)`` and the result is
    ``(E, B)``, each Healpy-packed.  Row 0 is the northernmost ring.  Longitude
    ``p`` is ``2π p / nphi``.
    """
    spin = int(spin)
    L = int(lmax) + 1
    _require(L, spin)
    nlat, nphi = gl_shape(lmax)
    garr, weights, phase, _, windows = _device_grid(lmax, spin)
    if spin == 0:
        sky = np.asarray(sky, dtype=np.float64)
        if sky.shape != (nlat, nphi):
            raise ValueError(f"sky shape {sky.shape} is not {(nlat, nphi)}")
        positive = _analyze(
            _map_to_rings_chunked(sky, L=L), weights, phase, garr, L=L, windows=windows)
        return _pack(positive)
    sky = np.asarray(sky, dtype=np.float64)
    if sky.shape != (2, nlat, nphi):
        raise ValueError(f"spin-2 sky shape {sky.shape} is not {(2, nlat, nphi)}")
    spec = _qu_to_spectrum(sky, weights, L=L)
    del sky
    flm = _analyze_spin(spec, garr, L=L, spin=spin, windows=windows)
    del spec
    plus = _healpix._finish_forward_s2fft(flm, L=L, spin=spin, reality=False)
    del flm
    return _pack_eb(plus, lmax)


def gl_alm2map(alm, lmax, spin=0):
    """Synthesise Healpy-packed coefficients onto the Gauss–Legendre grid."""
    spin = int(spin)
    L = int(lmax) + 1
    _require(L, spin)
    nalm = L * (L + 1) // 2
    alm = jnp.asarray(alm)
    garr, _, phase, nphi, windows = _device_grid(lmax, spin)
    if spin == 0:
        if alm.shape != (nalm,):
            raise ValueError(f"alm length {alm.shape} is not {nalm} for lmax={lmax}")
        positive = _healpix._packed_triangle(alm, L)
        rings = _synthesize(positive, phase, garr, L=L, windows=windows)
        return _rings_to_map(rings, nphi=nphi)
    if alm.shape != (2, nalm):
        raise ValueError(f"spin-2 alm shape {alm.shape} is not {(2, nalm)}")
    flm = _healpix._prepare_inverse_s2fft(_healpix._unpack_spin(alm, L, L), L=L)
    ftm = _synthesize_spin(flm, garr, L=L, spin=spin, windows=windows)
    return _ftm_to_map(ftm, nphi=nphi, spin=spin)
