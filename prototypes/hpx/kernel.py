"""Kernels and k-point sets for HPX (plane-wave Gram factorization of LR exchange).

    E_K,LR = -(1/4) Σ D_μν D_λσ (μλ|v|νσ) = -(1/4) ∫ A(s) v(s) d³s,
    A(s) = ∫ |γ(r, r+s)|² dr   (the exchange-hole autocorrelation; intensive)

With ṽ(k) the Fourier transform of v and Z_k = C'ᵀ M_k C' (D = C' C'ᵀ):
    lattice (kernel periodized on a cube of side P):  E = -(1/4P³) Σ_G ṽ_P(G) ‖Z_G‖²
    windowless (free space):                           E = -(1/4(2π)³) ∫ d³k ṽ(k) ‖Z_k‖²

Kernels (all radial):
  window  v_W = W(r)·erf(ωr)/r, W = 1 for r<l, C∞ taper to 0 over [l, l+τ]
          (the brainstorm's choice; NOT positive-definite in general, checked here)
  sag     v = (1/r·[r<R]) ⊛ ρ_ω, R = l+τ: Spencer–Alavi truncated Coulomb smoothed by the
          normalized Gaussian of exponent ω² that turns 1/r into erf(ωr)/r. Its transform
          4π(1-cos kR)/k² · e^{-k²/4ω²} is ≥ 0, so −K is NSD by construction. It equals
          erf(ωr)/r up to ~erfc(ω(R-r)) for r < R, and its support has a Gaussian tail
          beyond R, so the periodization needs P ≥ R + l + (tail).
"""

from __future__ import annotations

import numpy as np
from scipy.special import erf

OMEGA = 0.3


def taper(t: np.ndarray) -> np.ndarray:
    """C∞ step: 0 for t<=0, 1 for t>=1 (f(t)/(f(t)+f(1-t)), f = exp(-1/t))."""
    t = np.clip(t, 0.0, 1.0)
    with np.errstate(divide="ignore", over="ignore"):
        f = np.where(t > 0, np.exp(-1.0 / np.where(t > 0, t, 1.0)), 0.0)
        g = np.where(t < 1, np.exp(-1.0 / np.where(t < 1, 1 - t, 1.0)), 0.0)
    return f / (f + g)


def window(r, l, tau):
    return taper((l + tau - np.asarray(r)) / tau)


def vhat_window(k, l, tau, omega=OMEGA, nq=4000):
    """FT of W(r) erf(ωr)/r: (4π/k)∫_0^{l+τ} W erf(ωr) sin(kr) dr; k=0: 4π∫ r W erf/r r dr."""
    k = np.atleast_1d(np.asarray(k, float))
    x, w = np.polynomial.legendre.leggauss(nq)
    rmax = l + tau
    r = 0.5 * rmax * (x + 1)
    w = 0.5 * rmax * w
    f = window(r, l, tau) * erf(omega * r)
    out = np.empty_like(k)
    small = k < 1e-8
    out[small] = 4 * np.pi * np.sum(w * f * r)
    kk = k[~small]
    out[~small] = 4 * np.pi / kk * (np.sin(np.outer(kk, r)) @ (w * f))
    return out


def vhat_sag(k, R, omega=OMEGA):
    k = np.atleast_1d(np.asarray(k, float))
    out = np.empty_like(k)
    small = k < 1e-6
    out[small] = 2 * np.pi * R**2 - 0.0  # limit of 4π(1-cos kR)/k² at k→0 is 2πR²
    kk = k[~small]
    out[~small] = 4 * np.pi * (1 - np.cos(kk * R)) / kk**2 * np.exp(-kk**2 / (4 * omega**2))
    # higher-order k->0 correction of the Gaussian factor is irrelevant at k=0 exactly
    return out


def vhat_erf(k, omega=OMEGA):
    k = np.asarray(k, float)
    return 4 * np.pi / k**2 * np.exp(-k**2 / (4 * omega**2))


def v_sag_real(r, R, omega=OMEGA, nq=2000):
    """Real-space value of the sag kernel (for the window-error picture): radial inverse FT."""
    kmax = 12 * omega
    x, w = np.polynomial.legendre.leggauss(nq)
    k = 0.5 * kmax * (x + 1)
    w = 0.5 * kmax * w
    vh = vhat_sag(k, R, omega)
    r = np.atleast_1d(r)
    return (k**2 * vh * w) @ np.sinc(np.outer(k, r) / np.pi) / (2 * np.pi**2)


def lattice(P: float, kmax: float):
    """Half-space set of G = 2πn/P with |G| <= kmax (G=0 first), and the ±G weight (1 or 2)."""
    nmax = int(np.floor(kmax * P / (2 * np.pi)))
    r = np.arange(-nmax, nmax + 1)
    n = np.stack(np.meshgrid(r, r, r, indexing="ij"), -1).reshape(-1, 3)
    g = 2 * np.pi / P * np.linalg.norm(n, axis=1)
    keep = g <= kmax + 1e-12
    half = (n[:, 0] > 0) | ((n[:, 0] == 0) & (n[:, 1] > 0)) | (
        (n[:, 0] == 0) & (n[:, 1] == 0) & (n[:, 2] >= 0))
    n = n[keep & half]
    g = 2 * np.pi / P * np.linalg.norm(n, axis=1)
    order = np.argsort(g, kind="stable")
    n, g = n[order], g[order]
    mult = np.where(g > 0, 2.0, 1.0)
    return n, g, mult


def spherical(n_rad: int, s_max: float, kcap: float = 1e9, lmin: int = 3, omega=OMEGA):
    """Windowless rule for ∫ d³k ṽ_erf(k) F(k): the 1/k² cancels the Jacobian, leaving
    4π ∫_0^∞ e^{-k²/4ω²} dk ∮ F. Radial: positive half of n_rad-point Gauss–Hermite in
    s = k/2ω (F's spherical average is even in k). Angular: Lebedev of degree ≈ 2k·s_max,
    halved by inversion symmetry (‖Z_{-k}‖ = ‖Z_k‖). Returns k-vectors (N,3), weights for
    E = -(1/4(2π)³) Σ w ‖Z‖² (inversion multiplicity included)."""
    from scipy.integrate import lebedev_rule
    avail = [3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 35, 41, 47, 53, 59, 65,
             71, 77, 83, 89, 95, 101, 107, 113, 119, 125, 131]
    xs, ws = np.polynomial.hermite.hermgauss(2 * n_rad)
    pos = xs > 0
    xs, ws = xs[pos], ws[pos]  # ∫_0^∞ e^{-s²} f = Σ_{x>0} w f(x) for even f (w = full GH weight)
    ks, wts = [], []
    for x, wr in zip(xs, ws):
        k = 2 * omega * x
        if k > kcap:
            continue
        need = max(lmin, int(np.ceil(2 * k * s_max)))
        deg = next((d for d in avail if d >= need), avail[-1])
        pts, wang = lebedev_rule(deg)
        pts = pts.T
        # inversion-symmetric grid: keep one of each ±pair, double its weight
        key = np.round(pts, 12)
        half = (key[:, 0] > 0) | ((key[:, 0] == 0) & (key[:, 1] > 0)) | (
            (key[:, 0] == 0) & (key[:, 1] == 0) & (key[:, 2] > 0))
        assert half.sum() * 2 == len(pts)
        ks.append(k * pts[half])
        # radial: 4π e^{-k²/4ω²} dk = 4π (2ω) e^{-s²} ds; Lebedev weights sum to 4π
        wts.append(4 * np.pi * 2 * omega * wr * 2 * wang[half])
    return np.concatenate(ks), np.concatenate(wts)


if __name__ == "__main__":
    import json
    import sys
    out = []
    ks = np.linspace(0, 4.0, 4001)
    for tau in (2.0, 2.5, 3.0):
        for l in (8, 10, 12, 14):
            vh = vhat_window(ks, l, tau)
            mn, mx = vh.min(), vh.max()
            kneg = ks[np.argmax(vh < -1e-14 * mx)] if (vh < -1e-14 * mx).any() else None
            # most negative within k<=3 and the largest |negative| relative to the erf value
            sel = (ks > 0) & (ks <= 3.0)
            rel = np.min(vh[sel] / vhat_erf(ks[sel]))
            row = dict(kernel="window", l=l, tau=tau, min_over_max=mn / mx,
                       first_negative_k=kneg, min_ratio_to_erf_k_le_3=rel)
            out.append(row)
            print(json.dumps(row))
    for l in (8, 10, 12, 14):
        R = l + 3.0
        vh = vhat_sag(ks, R)
        row = dict(kernel="sag", l=l, R=R, min_over_max=vh.min() / vh.max())
        out.append(row)
        print(json.dumps(row))
    # real-space error of sag vs erf/r inside l, as a function of R - r
    for d in (2, 4, 6, 8, 10, 12):
        R = 20.0
        r = R - d
        v = v_sag_real(np.array([r]), R)[0]
        print(json.dumps(dict(kernel="sag_real", R_minus_r=d,
                              rel_err=(v - erf(OMEGA * r) / r) / (erf(OMEGA * r) / r))))
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w") as f:
            for row in out:
                f.write(json.dumps(row) + "\n")
