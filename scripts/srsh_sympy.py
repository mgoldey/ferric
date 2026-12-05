#!/usr/bin/env python3
"""Proofs: the SRSH-PBE functional name and its libxc mapping.

Derivation: `book/src/19-tddft/08-srsh.md#srsh-def`. The code transcribed here:

  * ferric-dft/src/srsh.rs SrshParams::libxc_ext_params:
      [_alpha, _beta, _omega] = [alpha + beta, -beta, omega]
  * ferric-dft/src/srsh.rs parse_srsh_name, the eps form: beta = 1/eps - alpha
  * libxc CAM convention (ferric-dft/src/libxc.rs CamCoeffs):
      c_sr = _alpha + _beta, c_lr = _alpha
  * libxc HYB_GGA_XC_CAM_PBEH semilocal part (measured, see S5):
      (1 - _alpha) E_x^PBE - _beta E_x^{HJS,SR}(omega) + E_c^PBE
  * ferric-dft/src/libxc.rs xc_def_from_name_nspin_omega: the omega override
      starts from the applied external parameters, not libxc's defaults.

Checked (claim S1, claim S2, claim S3, claim S4, claim S5):
  S1  (symbolic) the mapping gives c_sr = alpha and c_lr = alpha + beta; in the
      eps form c_lr = 1/eps.
  S2  (symbolic) the SRSH semilocal exchange
      (1 - alpha) E^SR + (1 - alpha - beta) E^LR, with E^LR = E^PBE - E^SR,
      equals CAM_PBEH's (1 - _alpha) E^PBE - _beta E^SR under the mapping.
  S3  (symbolic) limits: beta = 0 is the global hybrid alpha HF + (1 - alpha) PBE
      (PBE0 at alpha = 1/4); alpha + beta = 1 is LRC-wPBEh (c_lr = 1, no LR
      semilocal exchange); eps -> oo leaves short-range exact exchange only.
  S4  (transcription) the omega override keeps alpha and beta: overriding
      _omega on the mapped parameters changes only the third entry.
  S5  (numerical, needs PySCF's bundled libxc; skipped without it) libxc
      CAM_PBEH at the mapped parameters equals the composite
      (1 - c_lr) GGA_X_PBE + beta GGA_X_HJS_PBE(omega) + GGA_C_PBE point by
      point on random densities, rel. 1e-12; and its CAM coefficients read
      back as (alpha, alpha + beta, omega). Control: libxc's stock CAM_PBEH
      (defaults 0.2, 0.8, 0.7) is not the composite.

Mutations (each turns the script red):
  libxc_ext_params with _beta = +beta            -> S1 fails
  the complement without the beta E^SR term       -> S2 fails
  the omega override resets to libxc defaults     -> S4 fails

Run: python3 scripts/srsh_sympy.py
"""

import sys

import sympy as sp

FAILS = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


# ================================================================ code transcriptions


def libxc_ext_params(alpha, beta, omega):
    """srsh.rs SrshParams::libxc_ext_params."""
    return [alpha + beta, -beta, omega]


def cam_coefficients(ext):
    """libxc CAM convention: (c_sr, c_lr, omega)."""
    a, b, w = ext
    return a + b, a, w


def cam_pbeh_semilocal(ext, e_pbe, e_sr):
    """HYB_GGA_XC_CAM_PBEH semilocal exchange at ext = (_alpha, _beta, _omega)."""
    a, b, _ = ext
    return (1 - a) * e_pbe - b * e_sr


DEFAULTS = [0.2, 0.8, 0.7]  # libxc CAM_PBEH defaults (_alpha, _beta, _omega)


def omega_override(applied, omega):
    """libxc.rs xc_def_from_name_nspin_omega: start from the applied parameters."""
    values = list(applied) if applied is not None else list(DEFAULTS)
    values[2] = omega
    return values


# ================================================================ claims

alpha, beta, omega, eps, e_pbe, e_sr = sp.symbols("alpha beta omega epsilon E_PBE E_SR")

ext = libxc_ext_params(alpha, beta, omega)
c_sr, c_lr, w = cam_coefficients(ext)
check("S1 c_sr = alpha", sp.simplify(c_sr - alpha) == 0, str(c_sr))
check("S1 c_lr = alpha + beta", sp.simplify(c_lr - (alpha + beta)) == 0, str(c_lr))
c_lr_eps = cam_coefficients(libxc_ext_params(alpha, 1 / eps - alpha, omega))[1]
check("S1 eps form: c_lr = 1/eps", sp.simplify(c_lr_eps - 1 / eps) == 0, str(c_lr_eps))

srsh = (1 - alpha) * e_sr + (1 - alpha - beta) * (e_pbe - e_sr)
code = cam_pbeh_semilocal(ext, e_pbe, e_sr)
check("S2 complement", sp.expand(srsh - code) == 0, str(sp.expand(code)))

e_hf_sr, e_hf_lr, e_c = sp.symbols("E_HFSR E_HFLR E_c")


def srsh_total(a_, b_):
    ex = libxc_ext_params(a_, b_, omega)
    s, lr, _ = cam_coefficients(ex)
    return s * e_hf_sr + lr * e_hf_lr + cam_pbeh_semilocal(ex, e_pbe, e_sr) + e_c


# beta = 0: E_HF^SR + E_HF^LR = E_HF (full range).
e_hf = sp.symbols("E_HF")
glob = srsh_total(alpha, 0).subs(e_hf_lr, e_hf - e_hf_sr)
check(
    "S3 beta = 0 is the global hybrid",
    sp.expand(glob - (alpha * e_hf + (1 - alpha) * e_pbe + e_c)) == 0,
    str(sp.expand(glob)),
)
pbe0 = glob.subs(alpha, sp.Rational(1, 4))
check(
    "S3 alpha = 1/4, beta = 0 is PBE0",
    sp.expand(pbe0 - (e_hf / 4 + sp.Rational(3, 4) * e_pbe + e_c)) == 0,
)
lrc = srsh_total(alpha, 1 - alpha)
check(
    "S3 alpha + beta = 1 is LRC-wPBEh",
    sp.expand(lrc - (alpha * e_hf_sr + e_hf_lr + (1 - alpha) * e_sr + e_c)) == 0,
    str(sp.expand(lrc)),
)
screened = sp.limit(srsh_total(alpha, 1 / eps - alpha), eps, sp.oo)
check(
    "S3 eps -> oo: short-range exact exchange only",
    sp.expand(screened - (alpha * e_hf_sr + e_pbe - alpha * e_sr + e_c)) == 0,
    str(sp.expand(screened)),
)

applied = libxc_ext_params(0.35, 1 / 37.5 - 0.35, 0.192)
over = omega_override(applied, 0.25)
check(
    "S4 omega override keeps alpha and beta",
    over[:2] == applied[:2] and over[2] == 0.25,
    str(over),
)


def s5():
    try:
        import numpy as np
        from pyscf.dft import libxc
    except ImportError:
        print("[SKIP] S5 (PySCF not importable)")
        return
    rng = np.random.default_rng(0)
    n = 64
    rho = 10 ** rng.uniform(-4, 1, n)
    sig = rho ** (8 / 3) * 10 ** rng.uniform(-2, 1.5, n)
    r = np.zeros((4, n))
    r[0] = rho
    r[1] = np.sqrt(sig)
    for k, (a_, b_, w_) in enumerate(
        [(0.35, 1 / 37.5 - 0.35, 0.192), (0.2, 0.8, 0.3), (0.0, 0.5, 0.1)]
    ):
        ext = libxc_ext_params(a_, b_, w_)
        name = f"SRSH_S5_{k}"
        libxc.register_custom_functional_(
            name, "HYB_GGA_XC_CAM_PBEH", ext_params={681: ext}
        )
        exc_cam = libxc.eval_xc(name, r, deriv=0)[0]
        # PySCF: (omega, c_LR, c_SR - c_LR)
        w_rb, lr_rb, d_rb = libxc.rsh_coeff(name)
        ok = abs(w_rb - w_) < 1e-14 and abs(lr_rb - (a_ + b_)) < 1e-14
        ok = ok and abs(lr_rb + d_rb - a_) < 1e-14
        check(
            f"S5 CAM read-back ({a_:.4g}, {b_:.4g}, {w_})",
            ok,
            f"{w_rb}, {lr_rb}, {d_rb}",
        )
        lr = a_ + b_
        comp = (
            f"RSH({lr!r};{-b_!r};{w_!r})+{1.0 - lr!r}*GGA_X_PBE"
            f"+{b_!r}*GGA_X_HJS_PBE,GGA_C_PBE"
        )
        exc_comp = libxc.eval_xc(comp, r, deriv=0)[0]
        dev = float(np.max(np.abs(exc_cam - exc_comp) / np.abs(exc_comp)))
        check(
            f"S5 CAM_PBEH = composite ({a_:.4g}, {b_:.4g}, {w_})",
            dev < 1e-12,
            f"rel {dev:.1e}",
        )
        stock = libxc.eval_xc("HYB_GGA_XC_CAM_PBEH", r, deriv=0)[0]
        ctl = float(np.max(np.abs(stock - exc_comp) / np.abs(exc_comp)))
        check(
            f"S5 control: stock CAM_PBEH is not the composite ({a_:.4g})",
            ctl > 1e-3,
            f"rel {ctl:.1e}",
        )


s5()

if FAILS:
    print(f"\n{len(FAILS)} claim(s) FAILED: {FAILS}")
    sys.exit(1)
print("\nall claims pass")
