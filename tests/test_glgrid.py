"""Gauss–Legendre route: one analysis recovers a band-limited map."""

import healpy as hp
import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from gmaster import gl_alm2map, gl_map2alm, gl_shape
from gmaster._sht import march_v2
from gmaster._sht.cuda_gpu import on_cuda_gpu


pytestmark = pytest.mark.march_v2


def _skip_without_march():
    if not on_cuda_gpu() or not march_v2.enabled(33):
        pytest.skip("Gauss–Legendre route needs the CUDA march")


def test_constant_map_roundtrip():
    """A map of 1 is the Y_00 mode, and one analysis returns it."""
    _skip_without_march()
    lmax = 32
    alm = np.zeros(hp.Alm.getsize(lmax), np.complex128)
    alm[0] = np.sqrt(4.0 * np.pi)
    sky = np.asarray(gl_alm2map(alm, lmax))
    assert sky.shape == gl_shape(lmax)
    np.testing.assert_allclose(sky, 1.0, atol=1e-4)
    back = gl_map2alm(np.asarray(sky), lmax)
    np.testing.assert_allclose(back[0], np.sqrt(4.0 * np.pi), rtol=1e-4)
    np.testing.assert_allclose(back[1:], 0.0, atol=1e-4)


def _random_alm(rng, lmax, spin):
    alm = rng.normal(size=hp.Alm.getsize(lmax)) + 1j * rng.normal(size=hp.Alm.getsize(lmax))
    for m in range(lmax + 1):
        for ell in range(m, lmax + 1):
            i = hp.Alm.getidx(lmax, ell, m)
            if ell < spin or m == 0:
                alm[i] = 0.0 if ell < spin else alm[i].real
    return alm


def test_bandlimited_roundtrip():
    _skip_without_march()
    lmax = 16
    alm = _random_alm(np.random.default_rng(0), lmax, 0)
    sky = gl_alm2map(alm, lmax)
    back = gl_map2alm(np.asarray(sky), lmax)
    scale = np.max(np.abs(alm))
    np.testing.assert_allclose(back, alm, atol=1e-4 * scale, rtol=1e-4)


def test_spin2_roundtrip():
    _skip_without_march()
    lmax = 16
    rng = np.random.default_rng(1)
    alm = np.stack([_random_alm(rng, lmax, 2), _random_alm(rng, lmax, 2)])
    sky = gl_alm2map(alm, lmax, spin=2)
    nlat, nphi = gl_shape(lmax)
    assert sky.shape == (2, nlat, nphi)
    back = gl_map2alm(np.asarray(sky), lmax, spin=2)
    scale = np.max(np.abs(alm))
    np.testing.assert_allclose(back, alm, atol=1e-4 * scale, rtol=1e-4)
