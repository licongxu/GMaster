"""SHTns on the HEALPix grid, on the GPU, with SHTns's own Legendre recurrence.

SHTns only knows grids whose rings all have the same number of longitudes.  This
module keeps SHTns for the latitudinal (Legendre) step and does the HEALPix
longitude step itself:

* the SHTns GPU plan is built on ``4 nside`` latitudes (the HEALPix rings, with the
  equator ring listed twice at half weight so the grid is even and symmetric), and
  its colatitudes and weights are replaced by the HEALPix ones through
  ``cushtns_set_latitudes`` (a local patch of ``sht_gpu.cu``);
* ``cu_SH_to_fourier[_float]`` / ``cu_fourier_to_SH[_float]`` (same patch) run SHTns's
  Legendre kernels only, on ``F_m(theta)`` in the phi-contiguous layout ``[m][theta]``;
* ring FFTs: one batched FFT for the ``2 nside + 1`` equatorial-belt rings (all
  ``4 nside`` long) and a batched Bluestein (chirp-z) FFT, in row chunks, for the
  ``4 nside - 4`` polar-cap rings of different lengths.  Modes ``m >= n_ring`` alias
  onto the ring, and each ring's first-pixel phase is applied, as in HEALPix/ducc0.

``precision="fp64"`` builds a float64 plan: data, FFTs, sums and SHTns's recurrence are
float64.  ``precision="fp32"`` builds an ``SHT_FP32`` plan: data, FFTs and sums are
float32, and the recurrence is SHTns's choice unless ``SHTNS_GPU_REC_PREC`` is set
before the plan is built (``1`` forces SHTns's float32 three-term recurrence, so the
whole transform is float32; ``2`` forces float64).

Requires the patched build in /scratch/scratch-lxu/shtns_build/shtns-git and
``SHTNS_GPU_NO_FFT=1`` (set here) so the plan does not need a cuFFT layout that
cuFFT does not support.
"""

import ctypes
import os
import sys

import numpy as np

SHTNS_DIR = "/scratch/scratch-lxu/shtns_build/shtns-git"
CHUNK_BYTES = 1 << 31          # working set of one polar-cap Bluestein chunk


def _import_shtns():
    os.environ["SHTNS_GPU_NO_FFT"] = "1"
    if SHTNS_DIR not in sys.path:
        sys.path.insert(0, SHTNS_DIR)
    import shtns
    return shtns


def healpix_rings(nside):
    """Per-ring (cos theta, npix, first pixel, phi0) in RING order, north to south."""
    nside = int(nside)
    nring = 4 * nside - 1
    i = np.arange(1, nring + 1)
    npix = np.where(i < nside, 4 * i, np.where(i > 3 * nside, 4 * (4 * nside - i), 4 * nside))
    start = np.concatenate([[0], np.cumsum(npix)[:-1]])
    z = np.empty(nring)
    north = i < nside
    south = i > 3 * nside
    belt = ~(north | south)
    z[north] = 1 - i[north] ** 2 / (3.0 * nside**2)
    z[south] = -(1 - (4 * nside - i[south]) ** 2 / (3.0 * nside**2))
    z[belt] = 4.0 / 3 - 2 * i[belt] / (3.0 * nside)
    phi0 = np.empty(nring)
    cap = north | south
    phi0[cap] = np.pi / npix[cap]                          # pi / (4 i)
    shifted = ((i - nside) % 2) == 0
    phi0[belt] = np.where(shifted[belt], np.pi / (4 * nside), 0.0)
    return z, npix, start, phi0


_RING_SRC = r"""
typedef REAL real;
typedef REAL2 real2;
extern "C" __global__ void expand(const real2* D, const int ld, const int* row_of_ring,
    const int* lat_ring, const int* npix, const double* phi0, real2* F,
    const int nlat, const real scale_num) {
    // F[m*nlat + it] = (nphi_plan / n) * D[row, m mod n] * exp(-i m phi0)
    const int it = blockIdx.x * blockDim.x + threadIdx.x;
    const int m = blockIdx.y;
    if (it >= nlat) return;
    const int r = lat_ring[it];
    const int n = npix[r];
    const real2 d = D[(long)row_of_ring[r] * ld + (m % n)];
    double s, c;
    sincos(-(double)m * phi0[r], &s, &c);
    const real sc = scale_num / n;
    real2 out;
    out.x = sc * (d.x * (real)c - d.y * (real)s);
    out.y = sc * (d.x * (real)s + d.y * (real)c);
    F[(long)m * nlat + it] = out;
}
extern "C" __global__ void fold(const real2* F, const int nlat, const int mmax,
    const int* row_of_ring, const int* ring_to_lat, const int* npix, const double* phi0,
    real2* H, const int ld) {
    // H[row, k] = sum_{m = k mod n, m <= mmax} (m ? 2 : 1) F[m, lat] exp(+i m phi0)
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    const int n = npix[r];
    if (k >= n) return;
    const int it = ring_to_lat[r];
    const double ph = phi0[r];
    real hx = 0, hy = 0;
    for (int m = k; m <= mmax; m += n) {
        const real2 f = F[(long)m * nlat + it];
        double s, c;
        sincos((double)m * ph, &s, &c);
        const real w = m ? 2 : 1;
        hx += w * (f.x * (real)c - f.y * (real)s);
        hy += w * (f.x * (real)s + f.y * (real)c);
    }
    real2 o; o.x = hx; o.y = hy;
    H[(long)row_of_ring[r] * ld + k] = o;
}
extern "C" __global__ void chirp(real2* x, const int* ncap, const int r0, const int M,
                                 const long total) {
    // x[row, j] *= exp(-i pi (j^2 mod 2n) / n) for j < n, else 0   (n = ring length)
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int row = (int)(i / M), j = (int)(i - (long)row * M);
    const long n = ncap[r0 + row];
    if (j >= n) { x[i].x = 0; x[i].y = 0; return; }
    const long q = ((long)j * j) % (2 * n);
    double s, c;
    sincospi(-(double)q / (double)n, &s, &c);
    const real2 v = x[i];
    x[i].x = v.x * (real)c - v.y * (real)s;
    x[i].y = v.x * (real)s + v.y * (real)c;
}
"""

_S2_HEAD = """
    const int m = i / nlat, it = i - m * nlat;
    const R c = cot[it], ms = (R)m * invs[it], m2 = ms * ms;
    const complex<R> I(0, 1);
"""


class HealpixSHT:
    """Spin-0 and spin-2 transforms on HEALPix with SHTns's GPU Legendre step.

    ``alm`` is complex in healpy order (m-major, ``l = m..lmax``), which is also SHTns's
    order.  Maps are real in HEALPix RING order.  All arrays are cupy.
    """

    def __init__(self, nside, lmax=None, precision="fp32"):
        import cupy as cp
        shtns = _import_shtns()
        self.cp = cp
        self.precision = precision
        fp32 = precision == "fp32"
        self.rtype = np.float32 if fp32 else np.float64
        self.ctype = np.complex64 if fp32 else np.complex128
        sfx = "_float" if fp32 else ""
        self.nside = nside = int(nside)
        self.lmax = lmax = 3 * nside - 1 if lmax is None else int(lmax)
        self.mmax = lmax
        self.npix = 12 * nside * nside
        self.nlat = 4 * nside                         # equator listed twice
        self.nphi_plan = 2 * lmax + 2
        sh = shtns.sht(lmax, lmax, 1, shtns.sht_orthonormal)
        flags = shtns.sht_gauss | shtns.SHT_PHI_CONTIGUOUS | shtns.SHT_ALLOW_GPU
        if fp32:
            flags |= shtns.SHT_FP32
        sh.set_grid(self.nlat, self.nphi_plan, flags=flags)
        self.sh = sh
        self.cfg = int(sh.this)
        self.nlm = sh.nlm
        mod = sys.modules.get("_shtns_cuda") or sys.modules["_shtns"]
        lib = ctypes.CDLL(mod.__file__)
        self._f = {}
        for key, nargs in (("SH_to_fourier", 3), ("fourier_to_SH", 3),
                           ("SHsph_to_fourier_t", 4), ("fourier_t_to_SHsph", 4)):
            fn = getattr(lib, "cu_" + key + sfx)
            fn.argtypes = [ctypes.c_void_p] * nargs + [ctypes.c_int]
            self._f[key] = fn
        lib.cushtns_set_latitudes.argtypes = [ctypes.c_void_p] * 3
        lib.cushtns_set_latitudes.restype = ctypes.c_int
        self.lib = lib

        z, npix, start, phi0 = healpix_rings(nside)
        eq = 2 * nside - 1                            # equator ring index
        lat_ring = np.concatenate([np.arange(2 * nside), np.arange(eq, 4 * nside - 1)])
        ct = np.ascontiguousarray(z[lat_ring])
        ct[eq] = ct[eq + 1] = 0.0
        w = 2.0 * npix[lat_ring] / self.npix
        w[eq] *= 0.5
        w[eq + 1] *= 0.5
        ct = np.ascontiguousarray(ct, np.float64)
        w = np.ascontiguousarray(w, np.float64)
        if lib.cushtns_set_latitudes(self.cfg, ct.ctypes.data, w.ctypes.data) != 0:
            raise RuntimeError("cushtns_set_latitudes refused the HEALPix rings")
        self._ct = ct
        self._setup_rings(npix, start, phi0, lat_ring)
        self._F_buf = None

    @property
    def _F(self):
        if self._F_buf is None:
            self._F_buf = self.cp.zeros((self.mmax + 1) * self.nlat, self.ctype)
        return self._F_buf

    # ------------------------------------------------------------------ rings
    def _setup_rings(self, npix, start, phi0, lat_ring):
        cp = self.cp
        nside = self.nside
        nring = 4 * nside - 1
        belt = np.arange(nside - 1, 3 * nside)        # rings with 4 nside pixels
        cap = np.concatenate([np.arange(nside - 1), np.arange(3 * nside, nring)])
        self.belt_start = int(start[belt[0]])
        self.belt_len = int(4 * nside * len(belt))
        self.nbelt = len(belt)
        self.ncap = len(cap)
        self.nring = nring
        self.kmax = 4 * nside                         # >= every ring length
        self.lat_ring = cp.asarray(lat_ring.astype(np.int32))
        self.ring_phi0 = cp.asarray(phi0)
        self.ring_npix = cp.asarray(npix.astype(np.int32))
        order = np.concatenate([belt, cap])           # spectrum table rows: belt, then caps
        row_of_ring = np.empty(nring, np.int32)
        row_of_ring[order] = np.arange(nring)
        self.row_of_ring = cp.asarray(row_of_ring)
        ring_to_lat = np.arange(nring, dtype=np.int32)           # north copy of each ring
        ring_to_lat[2 * nside:] = np.arange(2 * nside, nring) + 1
        self.ring_to_lat = cp.asarray(ring_to_lat)

        fp32 = self.precision == "fp32"
        src = _RING_SRC.replace("REAL2", "float2" if fp32 else "double2").replace(
            "REAL", "float" if fp32 else "double")
        mod = cp.RawModule(code=src)
        self._expand, self._fold, self._chirp = (mod.get_function(k)
                                                 for k in ("expand", "fold", "chirp"))
        # one (nring, 4 nside) table, reused for analysis spectra and synthesis folds
        self._D = cp.empty((nring, self.kmax), self.ctype)

        if not self.ncap:
            return
        n_c = npix[cap].astype(np.int64)
        M = 1
        while M < 2 * int(n_c.max()) - 1:
            M *= 2
        self.M = M
        self.cap_n = cp.asarray(n_c.astype(np.int32))
        # Bluestein kernel FFT per distinct ring length (north and south caps share them;
        # the chirps themselves are made on the fly)
        uniq, inv = np.unique(n_c, return_inverse=True)
        self.cap_kf_row = cp.asarray(inv.astype(np.int64))
        t = np.arange(M, dtype=np.int64)
        tt = np.minimum(t, M - t)
        kf = cp.empty((len(uniq), M), self.ctype)
        step = 256
        for r0 in range(0, len(uniq), step):
            n = uniq[r0:r0 + step, None]
            ph = np.pi * ((tt[None, :] * tt[None, :]) % (2 * n)) / n
            b = np.where(tt[None, :] < n, np.exp(1j * ph), 0).astype(self.ctype)
            kf[r0:r0 + len(n)] = cp.fft.fft(cp.asarray(b), axis=1)
        self.cap_kernel_f = kf
        # cap pixels in row order: row r covers cap_pix[off[r]:off[r+1]], columns 0..n-1
        self.cap_off = np.concatenate([[0], np.cumsum(n_c)])
        self.cap_pix = cp.asarray(np.concatenate([start[r] + np.arange(npix[r]) for r in cap]))
        self.cap_col = cp.asarray(np.concatenate([np.arange(n) for n in n_c]).astype(np.int64))
        self.cap_rowid = cp.asarray(np.repeat(np.arange(self.ncap), n_c).astype(np.int64))
        csize = np.dtype(self.ctype).itemsize
        self.cap_chunk = max(1, int(CHUNK_BYTES // (4 * M * csize)))

    def _cap_chunks(self):
        for r0 in range(0, self.ncap, self.cap_chunk):
            yield r0, min(self.ncap, r0 + self.cap_chunk)

    def _cap_dft(self, x, r0):
        """Forward DFT (exp(-2 pi i jk/n)) of cap rows r0.. (x: (rows, M), in place-ish)."""
        cp = self.cp
        rows, M = x.shape
        total = rows * M
        thr = 256
        grid = ((total + thr - 1) // thr,)
        self._chirp(grid, (thr,), (x, self.cap_n, np.int32(r0), np.int32(M), np.int64(total)))
        y = cp.fft.fft(x, axis=1)
        y *= self.cap_kernel_f[self.cap_kf_row[r0:r0 + rows]]
        y = cp.fft.ifft(y, axis=1)
        self._chirp(grid, (thr,), (y, self.cap_n, np.int32(r0), np.int32(M), np.int64(total)))
        return y

    # --------------------------------------------------------------- transforms
    def map2fourier(self, m, out=None):
        """Ring Fourier sums for every SHTns latitude, scaled for SHTns analysis."""
        cp = self.cp
        nside, ld = self.nside, self.kmax
        D = self._D
        belt = m[self.belt_start:self.belt_start + self.belt_len].reshape(self.nbelt, 4 * nside)
        bstep = max(1, int(CHUNK_BYTES // (2 * 4 * nside * np.dtype(self.ctype).itemsize)))
        for b0 in range(0, self.nbelt, bstep):
            b1 = min(self.nbelt, b0 + bstep)
            D[b0:b1] = cp.fft.fft(belt[b0:b1].astype(self.ctype), axis=1)
        for r0, r1 in self._cap_chunks():
            p0, p1 = self.cap_off[r0], self.cap_off[r1]
            x = cp.zeros((r1 - r0, self.M), self.ctype)
            x[self.cap_rowid[p0:p1] - r0, self.cap_col[p0:p1]] = m[self.cap_pix[p0:p1]]
            y = self._cap_dft(x, r0)
            D[self.nbelt + r0:self.nbelt + r1] = y[:, :ld]
            del x, y
        out = self._F if out is None else out
        thr = 128
        self._expand(((self.nlat + thr - 1) // thr, self.mmax + 1), (thr,),
                     (D, np.int32(ld), self.row_of_ring, self.lat_ring, self.ring_npix,
                      self.ring_phi0, out, np.int32(self.nlat), self.rtype(self.nphi_plan)))
        return out

    def fourier2map(self, F):
        cp = self.cp
        nside, ld = self.nside, self.kmax
        H = self._D
        H.fill(0)
        thr = 128
        self._fold(((ld + thr - 1) // thr, self.nring), (thr,),
                   (F, np.int32(self.nlat), np.int32(self.mmax), self.row_of_ring,
                    self.ring_to_lat, self.ring_npix, self.ring_phi0, H, np.int32(ld)))
        out = cp.empty(self.npix, self.rtype)
        # f_j = Re sum_k H_k exp(+2 pi i jk/n) = Re DFT_forward(conj H)_j
        ob = out[self.belt_start:self.belt_start + self.belt_len].reshape(self.nbelt, 4 * nside)
        bstep = max(1, int(CHUNK_BYTES // (2 * 4 * nside * np.dtype(self.ctype).itemsize)))
        for b0 in range(0, self.nbelt, bstep):
            b1 = min(self.nbelt, b0 + bstep)
            ob[b0:b1] = cp.fft.ifft(H[b0:b1], axis=1).real * (4 * nside)
        for r0, r1 in self._cap_chunks():
            p0, p1 = self.cap_off[r0], self.cap_off[r1]
            x = cp.zeros((r1 - r0, self.M), self.ctype)
            x[:, :ld] = cp.conj(H[self.nbelt + r0:self.nbelt + r1])   # zero beyond n already
            y = self._cap_dft(x, r0)
            out[self.cap_pix[p0:p1]] = y[self.cap_rowid[p0:p1] - r0, self.cap_col[p0:p1]].real
            del x, y
        return out

    def alm2map(self, alm):
        alm = self.cp.ascontiguousarray(alm, self.ctype)
        self._f["SH_to_fourier"](self.cfg, alm.data.ptr, self._F.data.ptr, self.lmax)
        return self.fourier2map(self._F)

    def map2alm(self, m, n_iter=0):
        cp = self.cp
        m = cp.ascontiguousarray(m, self.rtype)
        alm = self._analyse(m)
        for _ in range(n_iter):
            alm += self._analyse(m - self.alm2map(alm))
        return alm

    def _analyse(self, m):
        F = self.map2fourier(m)
        out = self.cp.empty(self.nlm, self.ctype)
        self._f["fourier_to_SH"](self.cfg, F.data.ptr, out.data.ptr, self.lmax)
        return out

    # ------------------------------------------------------------------ spin 2
    # SHTns has no spin-2 transform.  It is built from SHTns's scalar kernel (Y) and the
    # theta part of its vector kernel (d_theta Y), with the exact identity
    #   d^2 Y  = -2 (cot + m/s) Y' + (2 m cot/s + 2 m^2/s^2 - l(l+1)) Y   (spin +2),
    #   db^2 Y = -2 (cot - m/s) Y' + (-2 m cot/s + 2 m^2/s^2 - l(l+1)) Y  (spin -2),
    # _{+-2}Y = n_l d^2 Y (resp. db^2 Y), n_l = ((l-1) l (l+1) (l+2))^{-1/2}.  With W = (d^2 + db^2)/2
    # and X = (d^2 - db^2)/2 (per Fourier order m, real functions of theta):
    #   W(c) = -2 cot D_c + 2 m^2/s^2 S_c - L_c,   X(c) = -2 (m/s) (D_c - cot S_c),
    # S_c = sum_l c n Y, D_c = sum_l c n Y', L_c = sum_l c n l(l+1) Y, and healpy's convention
    # Q_m = -(W(E) + i X(B)), U_m = -(W(B) - i X(E)).  Analysis is the exact adjoint (quadrature
    # weights inside SHTns's analysis kernels).  The 1/s and 1/s^2 factors cancel analytically at
    # the poles but not in floating point: that cancellation belongs to this construction, not to
    # SHTns's recurrence.  E and B are processed one after the other to bound memory.
    # Every term of W and X is linear in one of S, D, L, so Q and U are accumulated one
    # Legendre sum at a time (one scratch Fourier buffer):
    #   E: S -> Q -= 2 m2 S,  U += 2i ms c S;  D -> Q += 2c D,  U -= 2i ms D;  L -> Q += L
    #   B: S -> Q -= 2i ms c S,  U -= 2 m2 S;  D -> Q += 2i ms D,  U += 2c D;  L -> U += L
    def _spin2_setup(self):
        if getattr(self, "_s2", None) is not None:
            return self._s2
        cp = self.cp
        import healpy as hp
        ell, _ = hp.Alm.getlm(self.lmax)
        ell = ell.astype(np.float64)
        n = np.where(ell >= 2, 1.0 / np.sqrt(np.maximum((ell - 1) * ell * (ell + 1) * (ell + 2), 1)), 0)
        ct = self._ct
        st = np.sqrt((1 - ct) * (1 + ct))
        size = (self.mmax + 1) * self.nlat
        R = "float" if self.precision == "fp32" else "double"
        cn = "complex64" if self.precision == "fp32" else "complex128"
        rn = "float32" if self.precision == "fp32" else "float64"
        head = _S2_HEAD.replace("R ", R + " ").replace("<R>", "<" + R + ">").replace("(R)", "(" + R + ")")
        geo = f"raw {rn} cot, raw {rn} invs, int32 nlat"
        cr = "<" + R + ">"
        self._s2 = {
            "n": cp.asarray(n.astype(self.rtype)),
            "nll": cp.asarray((n * ell * (ell + 1)).astype(self.rtype)),   # also D^T weight
            "cot": cp.asarray((ct / st).astype(self.rtype)),
            "invs": cp.asarray((1 / st).astype(self.rtype)),
            "zlm": cp.zeros(self.nlm, self.ctype),
            "tmp_lm": cp.empty(self.nlm, self.ctype),
            "F": cp.empty(size, self.ctype),
            "QU": [cp.empty(size, self.ctype) for _ in range(2)],
            "c": cp.empty(self.nlm, self.ctype),
            # case: 0 E-S, 1 E-D, 2 E-L, 3 B-S, 4 B-D, 5 B-L ; first E case sets, others add
            "syn": cp.ElementwiseKernel(
                f"raw {cn} F, int32 kase, {geo}", f"{cn} Q, {cn} U", head + f"""
                const complex{cr} f = F[i];
                complex{cr} q(0, 0), u(0, 0);
                switch (kase) {{
                  case 0: q = -2 * m2 * f;      u = 2 * ms * c * I * f; break;
                  case 1: q = 2 * c * f;        u = -2 * ms * I * f;    break;
                  case 2: q = f;                                        break;
                  case 3: q = -2 * ms * c * I * f; u = -2 * m2 * f;     break;
                  case 4: q = 2 * ms * I * f;   u = 2 * c * f;          break;
                  case 5:                       u = f;                  break;
                }}
                if (kase == 0) {{ Q = q; U = u; }} else {{ Q = Q + q; U = U + u; }}""",
                f"s2_syn_{R}"),
            # H1 = 2 c A + 2 i ms Bf (D^T),  H2 = -2 m2 A - 2 i ms c Bf (S^T)
            "ana": cp.ElementwiseKernel(
                f"raw {cn} A, raw {cn} Bf, {rn} sgn, int32 which, {geo}", f"{cn} H", head + f"""
                const complex{cr} a = A[i], b = sgn * Bf[i];
                H = which ? (-2 * m2 * a - 2 * ms * c * I * b) : (2 * c * a + 2 * ms * I * b);""",
                f"s2_ana_{R}"),
        }
        return self._s2

    def alm2map_spin2(self, E, B):
        cp, s2 = self.cp, self._spin2_setup()
        Qm, Um = s2["QU"]
        F, c = s2["F"], s2["c"]
        geo = (s2["cot"], s2["invs"], np.int32(self.nlat))
        for base, a in ((0, E), (3, B)):
            a = cp.ascontiguousarray(a, self.ctype)
            cp.multiply(a, s2["n"], out=c)
            self._f["SH_to_fourier"](self.cfg, c.data.ptr, F.data.ptr, self.lmax)
            s2["syn"](F, np.int32(base + 0), *geo, Qm, Um)
            self._f["SHsph_to_fourier_t"](self.cfg, c.data.ptr, s2["zlm"].data.ptr, F.data.ptr, self.lmax)
            s2["syn"](F, np.int32(base + 1), *geo, Qm, Um)
            cp.multiply(a, s2["nll"], out=c)
            self._f["SH_to_fourier"](self.cfg, c.data.ptr, F.data.ptr, self.lmax)
            s2["syn"](F, np.int32(base + 2), *geo, Qm, Um)
        return self.fourier2map(Qm), self.fourier2map(Um)

    def _adj(self, key, H):
        out = self.cp.empty(self.nlm, self.ctype)
        if key == "S":
            self._f["fourier_to_SH"](self.cfg, H.data.ptr, out.data.ptr, self.lmax)
        else:
            self._f["fourier_t_to_SHsph"](self.cfg, H.data.ptr, out.data.ptr,
                                          self._s2["tmp_lm"].data.ptr, self.lmax)
        return out

    def _analyse_spin2(self, Q, U):
        s2 = self._spin2_setup()
        GQ = self.map2fourier(Q, out=s2["QU"][0])
        GU = self.map2fourier(U, out=s2["QU"][1])
        H = s2["F"]
        n, nll = s2["n"], s2["nll"]
        geo = (s2["cot"], s2["invs"], np.int32(self.nlat))
        res = []
        for A, Bf, sgn in ((GQ, GU, 1), (GU, GQ, -1)):
            s2["ana"](A, Bf, self.rtype(sgn), np.int32(0), *geo, H)
            out = nll * self._adj("D", H)
            s2["ana"](A, Bf, self.rtype(sgn), np.int32(1), *geo, H)
            out += n * self._adj("S", H)
            out += nll * self._adj("S", A)
            res.append(out)
        return res[0], res[1]

    def map2alm_spin2(self, Q, U, n_iter=0):
        cp = self.cp
        Q = cp.ascontiguousarray(Q, self.rtype)
        U = cp.ascontiguousarray(U, self.rtype)
        E, B = self._analyse_spin2(Q, U)
        for _ in range(n_iter):
            q, u = self.alm2map_spin2(E, B)
            q = Q - q
            u = U - u
            dE, dB = self._analyse_spin2(q, u)
            del q, u
            E += dE
            B += dB
        return E, B
