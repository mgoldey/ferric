"""Every ``scripts/*_sympy.py`` derivation proof holds, and turns red under its mutations.

CONTRIBUTING.md, "Every method has a derivation and a sympy proof": each proof
script exits 0 when its identities hold and nonzero when any fails. This runner
executes each script unmodified (it must exit 0), then once per recorded
mutation: a copy of the script with one exact source substitution, which must
exit nonzero on a failed CHECK (any traceback other than an AssertionError is a
crash, not a detection) and print the named failing check. The substitution
must occur exactly once in the source, so a renamed line cannot turn a mutation
into a silent no-op. Each script's header lists the same mutations.

Scripts with a runtime budget of ``SLOW_S`` seconds or more are marked
``validation`` (``pytest -m validation``); book.yml's ``slow-proofs`` job runs
them nightly and on workflow_dispatch, one job per script.

The registry (``testdata/derivations/registry.json``,
``test_derivation_registry.py``) counts a script as run when its file name
appears in a test here.

``FERRIC_PROOF_SCRIPTS`` (space-separated script names) restricts both tests to
those scripts; book.yml sets it on a pull request from
``scripts/select_proofs.py``. Unset, every case runs. A name that is not in
``CASES``, or an empty value, is a collection error, never an empty run.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import sympy  # noqa: F401  (a missing sympy must fail, not skip)

SCRIPTS = Path(__file__).resolve().parents[3] / "scripts"

# (script, typical-runtime budget in s (the subprocess gets 4x, at least 120 s), [(old source text, mutated text, failing-check marker)])
CASES = [
    (
        "cc_local_ccd_sympy.py",
        60,
        [
            ("w1_half=1, w2_sign", "w1_half=2, w2_sign", "FAIL [symbolic-ring]"),
            ("w2_sign=-1, fvv_sign", "w2_sign=1, fvv_sign", "FAIL [symbolic-ring]"),
            ("fvv_sign=-1):", "fvv_sign=1):", "FAIL [symbolic-ring]"),
            ("hh_wrong=False", "hh_wrong=True", "FAIL [residual]"),
            ("two=2.0", "two=1.0", "FAIL [energy]"),
        ],
    ),
    (
        "cc_local_ccsd_sympy.py",
        60,
        [
            ("t1, sign=-1):", "t1, sign=1):", "FAIL [dressing]"),
            ("driver=1, exchange=1", "driver=1, exchange=0", "FAIL [linear-terms]"),
            ("y, hole=1", "y, hole=2", "FAIL [singles]"),
            ("dressed_w1=True", "dressed_w1=False", "FAIL [doubles]"),
            ("m, exchange=1", "m, exchange=0", "FAIL [energy]"),
            ("[2 * r1.ravel()", "[1 * r1.ravel()", "FAIL [symmetric]"),
            ("r1[i] += w[i, j] * np", "r1[i] += np", "FAIL [domain-coupling]"),
        ],
    ),
    (
        "eom_ccsd_properties_sympy.py",
        15,
        [
            ("DIAGONAL = 2", "DIAGONAL = 1", "FAIL [C2 z_singles]"),
            ("REFERENCE_WEIGHT = 1 ", "REFERENCE_WEIGHT = 0 ", "FAIL [C5 <0~|V|k>]"),
            ("Z_WEIGHT = 1 ", "Z_WEIGHT = 0 ", "FAIL [C5 <0~|V|k>]"),
            ("FOO_SIGN = 1 ", "FOO_SIGN = -1 ", "FAIL [C1 omega_v]"),
        ],
    ),
    (
        "orbital_localization_sympy.py",
        10,
        [
            ("b += w * 2 * d * q", "b += w * d * q", "FAIL [C1]"),
            (
                "4 * q * (qii**3 - qjj**3)",
                "4 * q * (qii**3 + qjj**3)",
                "FAIL [C2]",
            ),
            (
                "6 * (qii**2 + qjj**2) * q**2",
                "2 * (qii**2 + qjj**2) * q**2",
                "FAIL [C3]",
            ),
            (
                "a_iao = p12 + 2 * otp - op - tp",
                "a_iao = p12 + otp - op",
                "FAIL [C4]",
            ),
            (
                "s = qii**2 + qii * qjj + qjj**2",
                "s = qii**2 - qii * qjj + qjj**2",
                "FAIL [C6]",
            ),
            ("mat = 2 * comm(v, m)", "mat = comm(v, m)", "FAIL [C7]"),
        ],
    ),
    (
        "omega_ri_sympy.py",
        10,
        [
            ("KERNEL = sp.erfc(w * r) / r", "KERNEL = sp.erf(w * r) / r", "FAIL [C1]"),
            (
                "GALERKIN_COULOMB = True",
                "GALERKIN_COULOMB = False",
                "FAIL [C4-coulomb-order]",
            ),
            (
                "wmat = sla.cho_solve(sla.cho_factor(v_w, lower=True), l_)",
                "wmat = sla.cho_solve(sla.cho_factor(v_w, lower=True), np.eye(l_.shape[0]))",
                "FAIL [C5]",
            ),
            ("EXCHANGE_OFFDIAG = 2.0", "EXCHANGE_OFFDIAG = 1.0", "FAIL [C6]"),
            ("FERMI_SIGN_VIR = -1.0", "FERMI_SIGN_VIR = 1.0", "FAIL [C6]"),
            (
                "return float(coul(c) - coul(1 / (1 / c + 1 / mp.mpf(wv) ** 2)))",
                "return float(coul(1 / (1 / c + 1 / mp.mpf(wv) ** 2)))",
                "FAIL [C3-model]",
            ),
            (
                "lo_orth, piv = pivoted_cholesky_factored(s_half @ (c * scale), 0.0)",
                "lo_orth, piv = pivoted_cholesky_factored(c * scale, 0.0)",
                "FAIL [C6-lowdin-pivots]",
            ),
            ("lo = s_mhalf @ lo_orth", "lo = lo_orth", "FAIL [C6]"),
        ],
    ),
    (
        "rpa_drpa_pdep_sympy.py",
        30,
        [
            ("SCALE_CS = 4.0", "SCALE_CS = 2.0", "FAIL [freq-vs-definition]"),
            (
                "B2 = 2.0 * K\n    a = np.diag(gaps(eo, ev)) + B2",
                "B2 = 1.0 * K\n    a = np.diag(gaps(eo, ev)) + B2",
                "FAIL [plasmon-vs-definition]",
            ),
            ("SCALE_U = 2.0", "SCALE_U = 4.0", "FAIL [u-freq-vs-definition]"),
            (
                "rhs = B2 + f_t + bt_ + t @ B2 + t @ bt_",
                "rhs = B2 + f_t + bt_ + t @ bt_",
                "FAIL [riccati-vs-definition]",
            ),
            (
                "bt_chol = np.linalg.solve(lchol, qia)",
                "bt_chol = np.linalg.solve(lchol.T, qia)",
                "FAIL [ri-factor-freedom]",
            ),
            (
                "t = y @ np.linalg.inv(x)",
                "t = np.linalg.inv(x) @ y",
                "FAIL [riccati-eigenvector-form]",
            ),
            (
                "u_rand = np.linalg.qr(",
                "u_rand = 1.5 * np.linalg.qr(",
                "FAIL [pdep-truncation-sign]",
            ),
            (
                "f = sp.log(1 + xs) - xs + xs**2 / 2",
                "f = sp.log(1 + xs) - xs + xs**2 / 3",
                "FAIL [static-summand-bound]",
            ),
        ],
    ),
    (
        "rpa_rs_mp2_rpa_sympy.py",
        15,
        [
            (
                "return e_mp2_c + e_rpa_l - 2.0 * eos_l",
                "return e_mp2_c + e_rpa_l - eos_l",
                "FAIL [b-form-second-order]",
            ),
            (
                "eos += g_ab * g_ab / denom",
                "eos += 2.0 * g_ab * g_ab / denom",
                "FAIL [ring2-equals-2eos]",
            ),
            (
                "ess += g_ab * (g_ab - g_ba) / denom",
                "ess += g_ab * (g_ab + g_ba) / denom",
                "FAIL [mp2-vs-spin-orbital]",
            ),
            (
                "return e_mp2_c + (e_rpa_c - 2.0 * eos_c) - (e_rpa_s - 2.0 * eos_s)",
                "return e_mp2_c + (e_rpa_c - 2.0 * eos_c) - e_rpa_s",
                "FAIL [t-form-second-order]",
            ),
        ],
    ),
    (
        "rs_mp2_rpa_small_set_sympy.py",
        60,
        [
            (
                "sp.exp(-a * k**2), (k, 0",
                "sp.exp(-2 * a**2 * k**2), (k, 0",
                "FAIL [damping]",
            ),
            ("return 1 + 0 * sp.cos", "return 1 + 1 * sp.cos", "FAIL [angular-blocks]"),
            (
                "    schur = v[np.ix_(drop, drop)] - v[",
                "    schur = v[np.ix_(drop, drop)] - 0 * v[",
                "FAIL [projection]",
            ),
            ("* sp.cos(k * r0)\n", "* sp.cos(2 * k * r0)\n", "FAIL [terf-transform]"),
            ("neg.T @ neg, want", "-neg.T @ neg, want", "FAIL [signed-split]"),
            (
                "w @ metric(x, p, omega, r0) @ w.T",
                "2 * w @ metric(x, p, omega, r0) @ w.T",
                "FAIL [terf-bounded]",
            ),
            (
                "second(gaps, s * (k - x)) - second",
                "second(gaps, s * k) - second",
                "FAIL [delta-order]",
            ),
            ("(10 - 15 * t", "(10 - 14 * t", "FAIL [fade]"),
        ],
    ),
    (
        "lr_local_fit_sympy.py",
        30,
        [
            (
                "    M = g * V * g + U * V0\n",
                "    M = g * V * g + U * V0 + sp.eye(3)\n",
                "FAIL [fit-global]",
            ),
            (
                "    V0 = sp.diag(*[V[i, i] for i in range(3)])",
                "    V0 = sp.eye(3)",
                "FAIL [fit-block]",
            ),
            (
                "c3, _ = fit([0, 0, 1])",
                "c3, _ = fit([0, 0, sp.Rational(1, 2)])",
                "FAIL [fit-outside]",
            ),
            ("KERNEL_COS = sp.cos", "KERNEL_COS = sp.sin", "FAIL [kernel-transform]"),
            ("ERR_SCALE = 1.0  #", "ERR_SCALE = 3.0  #", "FAIL [grid-bound]"),
            (
                "TIME_STOP = 6.0  #",
                "TIME_STOP = 0.06  #",
                "FAIL [exp-sum]",
            ),
            (
                "HALF = sp.Rational(1, 2)\n",
                "HALF = 1\n",
                "FAIL [half-propagator]",
            ),
            ("MU_SIGN = -1  #", "MU_SIGN = 1  #", "FAIL [mu-drops]"),
            ("USE_FULL_F = True  #", "USE_FULL_F = False  #", "FAIL [canonical]"),
            ("TIME_FACTOR = 4  #", "TIME_FACTOR = 2  #", "FAIL [frequency-time]"),
            (
                "SECOND = sp.Rational(1, 2)  #",
                "SECOND = 1  #",
                "FAIL [second-order]",
            ),
            ("RING_NORM = 2  #", "RING_NORM = 1  #", "FAIL [one-mode-ring]"),
            ("CUT_HALF = True  #", "CUT_HALF = False  #", "FAIL [positive]"),
            ("BANDED = True\n", "BANDED = False\n", "FAIL [decay]"),
            (
                "s = u**3 * (10 - 15 * u + 6 * u**2)",
                "s = u**3 * (10 - 14 * u + 6 * u**2)",
                "FAIL [fade-smooth]",
            ),
        ],
    ),
    (
        "rs_mp2_rpa_matched_local_sympy.py",
        10,
        [
            (
                "return -2.0 * np.dot(self.galerkin(j, keep), j)",
                "return -1.0 * np.dot(self.galerkin(j, keep), j)",
                "FAIL [complete-set]",
            ),
            (
                "return 2.0 * d_s @ self.a @ (d_c + d_l) - swap(d_c) @ self.a @ d_c",
                "return 2.0 * d_s @ self.a @ d_s - swap(d_c) @ self.a @ d_c",
                "FAIL [matched-error]",
            ),
            (
                "return keep  # swap-closed",
                "return one_sided(keep)",
                "FAIL [second-order]",
            ),
            (
                "return (mp.erfc(om * (r - r0)) + mp.erfc(om * (r + r0))) / 2  # SWITCH",
                "return mp.erfc(om * (r + r0))",
                "FAIL [far-pair]",
            ),
            (
                "schur = aee - aek @ np.linalg.solve(m.a[np.ix_(k, k)], aek.T)",
                "schur = aee",
                "FAIL [element-jump]",
            ),
            (
                "pen = (1.0 - w**2) * d",
                "pen = (1.0 - w) * d",
                "FAIL [switch-order]",
            ),
            (
                "return u**3 * (10 - 15 * u + 6 * u**2)",
                "return u",
                "FAIL [switch-smooth]",
            ),
        ],
    ),
    (
        "rpa_terf_signed_fit_sympy.py",
        15,
        [
            ("SIGMA_SR = -1.0", "SIGMA_SR = 1.0", "FAIL [signed-factor]"),
            (
                "keep = np.abs(w) > 1e-10 if signed else w > 1e-10",
                "keep = w > 1e-10 if signed else w > 1e-10",
                "FAIL [signed-is-exact]",
            ),
            ("SCALE_CS = 4.0", "SCALE_CS = 2.0", "FAIL [logdet-vs-plasmon]"),
        ],
    ),
    (
        "terf_kernel_sign_sympy.py",
        30,
        [
            (
                "FIRST_ARG_SIGN = -1",
                "FIRST_ARG_SIGN = 1",
                "FAIL [two-charge]",
            ),
            (
                "return mp.cos(k * r0)  # PHASE",
                "return mp.mpf(1)  # PHASE",
                "FAIL [two-charge-fourier]",
            ),
            ("BRACKET_DIV = 4", "BRACKET_DIV = 2", "FAIL [one-mode-sign]"),
        ],
    ),
    (
        "u_attenuated_sympy.py",
        15,
        [
            (
                "return e_ab + 0.5 * (d_aa + d_bb)",
                "return 2.0 * e_ab",
                "FAIL [u-ring2-equals-dmp2]",
            ),
            ("pi = pi_a + pi_b", "pi = pi_a", "FAIL [u-freq-vs-plasmon]"),
            (
                "return 0.5 * e, direct  # same-spin block",
                "return 1.0 * e, direct  # same-spin block",
                "FAIL [u-mp2-vs-spin-orbital]",
            ),
            ("e_os = e_ab", "e_os = e_ab + e_aa", "FAIL [os-is-ab]"),
            (
                "return e_mp2_c + (e_rpa_c - dmp2_c) - (e_rpa_s - dmp2_s)",
                "return e_mp2_c + (e_rpa_c - dmp2_c) - e_rpa_s",
                "FAIL [u-t-form-second-order]",
            ),
        ],
    ),
    (
        "mbd_coupled_dipole_sympy.py",
        20,
        [
            (
                "c6 = 1.5 * a0[0] * a0[1] * om[0] * om[1] / (om[0] + om[1])",
                "c6 = 0.75 * a0[0] * a0[1] * om[0] * om[1] / (om[0] + om[1])",
                "FAIL [two-oscillator-ratio]",
            ),
            (
                "return 0.5 * np.sum(np.sqrt(lam)) - 1.5 * om.sum()",
                "return 0.5 * np.sum(np.sqrt(lam)) - 1.0 * om.sum()",
                "FAIL [qho-vs-frequency]",
            ),
            (
                "extra = 2.0 * zeta * zeta * theta / r**5",
                "extra = zeta * zeta * theta / r**5",
                "FAIL [t-gg-is-hessian]",
            ),
            (
                "FRAC = sp.sqrt(2 / sp.pi) / 3",
                "FRAC = sp.Rational(1, 3)",
                "FAIL [sigma-self-energy]",
            ),
            (
                "for b in range(n) for i in range(3))\n",
                "for b in [a] for i in range(3))\n",
                "FAIL [scs-dimer-closed-form]",
            ),
            (
                "return (v * (0.25 / np.sqrt(lam))) @ v.T",
                "return (v * (0.5 / np.sqrt(lam))) @ v.T",
                "FAIL [energy-adjoint]",
            ),
            (
                "dg2_ds = -2.0 * z2t * (3.0 - 2.0 * zeta * zeta) / (sigma * r5)\n    radial",
                "dg2_ds = -2.0 * z2t * (3.0 + 2.0 * zeta * zeta) / (sigma * r5)\n    radial",
                "FAIL [vjp-partials]",
            ),
            (
                'abar = c6t_bar * (6.0 / np.pi) * tp["weights"][k] * ak',
                'abar = c6t_bar * (3.0 / np.pi) * tp["weights"][k] * ak',
                "FAIL [gradient-vs-fd]",
            ),
            (
                "a0t_bar += rt_bar * rt / (3.0 * a0t)",
                "a0t_bar += rt_bar * rt / (2.0 * a0t)",
                "FAIL [gradient-vs-fd]",
            ),
            (
                "            abar = abar + a0t_bar\n",
                "            abar = abar + 0.0 * a0t_bar\n",
                "FAIL [gradient-vs-fd]",
            ),
            (
                "+ r_free / (3.0 * np.cbrt(ratio) ** 2) * gr",
                "+ r_free / (3.0 * np.cbrt(ratio)) * gr",
                "FAIL [ratio-chain-rule]",
            ),
            (
                'errs["closed"] = abs(fd - (-0.5 * np.sum(s1 * (d @ v @ d))))',
                'errs["closed"] = abs(fd - (-1.0 * np.sum(s1 * (d @ v @ d))))',
                "FAIL [orthonormality-term]",
            ),
            (
                "w_q = da @ v @ da + pc @ v @ pc + 0.5 * (cross + cross.T)",
                "w_q = da @ v @ da + pc @ v @ pc",
                "FAIL [orthonormality-term]",
            ),
        ],
    ),
    (
        "mbd_hirshfeld_gradient_sympy.py",
        20,
        [
            (
                "term_ii = rho * (cc[b] * ell[b] ** 3 - phi) / den * g_b",
                "term_ii = rho * (cc[b] * ell[b] ** 3) / den * g_b",
                "FAIL [volume-point-terms]",
            ),
            (
                "radial = -3.0 * wg * rho",
                "radial = -2.0 * wg * rho",
                "FAIL [volume-gradient-vs-fd]",
            ),
            (
                "d_sym = 0.5 * (dens + dens.T)",
                "d_sym = dens",
                "FAIL [volume-gradient-vs-fd]",
            ),
            (
                "rhs = [-2.0 * c[:, k:].T",
                "rhs = [-4.0 * c[:, k:].T",
                "FAIL [pipeline-uks]",
            ),
            (
                "ride += np.einsum(",
                "ride += 0.0 * np.einsum(",
                "FAIL [volume-gradient-vs-fd]",
            ),
            (
                "np.add.at(ride, home, -t.sum(axis=1))",
                "np.add.at(ride, home, 0.0 * t.sum(axis=1))",
                "FAIL [pipeline-rks]",
            ),
        ],
    ),
    (
        "ts_volume_ratio_sympy.py",
        20,
        [
            ("c6 = x * x * c6_free", "c6 = x * c6_free", "FAIL [frequency-unchanged]"),
            ("MOMENT = 3  #", "MOMENT = 2  #", "FAIL [volume-scales-as-cube]"),
            (
                "g = -(r / z**2 + r**2 / (2 * z)) * phi0",
                "g = -(r / z**2) * phi0",
                "FAIL [hydrogenic-exponent]",
            ),
            (
                'FLOOR = mp.mpf("0")',
                'FLOOR = mp.mpf("1e-12")',
                "FAIL [isolated-atom]",
            ),
            (
                "return sp.Rational(1, 2 * l + 1)",
                "return sp.Integer(1 if m == 0 else 0)",
                "FAIL [spherical-shell]",
            ),
            (
                "return sum(blocks, sp.zeros(*blocks[0].shape)) / len(blocks)",
                "return blocks[len(blocks) // 2]",
                "FAIL [averaged-fock]",
            ),
        ],
    ),
    (
        "omega_tuning_sympy.py",
        20,
        [
            (
                "return eps_homo + e_cation - e_neutral",
                "return -eps_homo + e_cation - e_neutral",
                "FAIL [curvature]",
            ),
            ("INVPHI = 0.6180339887498949", "INVPHI = 0.6", "FAIL [search-steps]"),
            ("< tol and changes", "< tol", "FAIL [no-root]"),
            ("(b - a) < tol and", "len(evals) < max_evals and", "FAIL [cap-flag]"),
            ("if fc < fd:", "if fc > fd:", "FAIL [best-in-bracket]"),
            (
                "return coul[i, j] - exch[i, j]",
                "return coul[i, j]",
                "FAIL [koopmans-frozen]",
            ),
        ],
    ),
    (
        "local_amplitude_mask_sympy.py",
        30,
        [
            (
                "ident = max(ident, abs(err - r @ g @ np",
                "ident = max(ident, abs(err - r @ np",
                "FAIL [mask-error-identity]",
            ),
            (
                'out += np.einsum("acbd,icjd->iajb"',
                'out -= np.einsum("acbd,icjd->iajb"',
                "FAIL [operator-structure]",
            ),
            (
                "return k + d @ t + t @ d + k @ t + t @ k + t @ k @ t",
                "return k + d @ t + t @ d + k @ t + t @ k",
                "FAIL [riccati-error-identity]",
            ),
            (
                "return k + d * x + x * d + k * x + x * k + x * k * x",
                "return k + d * x + x * d + 2 * k * x + x * k + x * k * x",
                "FAIL [riccati-expansion]",
            ),
        ],
    ),
    (
        "laplace_open_shell_sos_sympy.py",
        15,
        [
            (
                "return x[i] * y[a]",
                "return x[i] / y[a]",
                "FAIL [mixed-spin-factorization]",
            ),
            (
                "off = 2.0 * np.tril(prod, -1).sum()",
                "off = np.tril(prod, -1).sum()",
                "FAIL [lower-triangle]",
            ),
            ("ymin = g0 + g1", "ymin = 2.0 * g0", "FAIL [range-enumerated]"),
            ("ymax = w0 + w1", "ymax = 2.0 * w0", "FAIL [range-enumerated]"),
        ],
    ),
    (
        "laplace_local_sympy.py",
        60,
        [
            (
                "return m.T @ (w[:, None] * m)",
                "return m @ (w[:, None] * m.T)",
                "FAIL [rotated-equals-canonical]",
            ),
            (
                "out.append([j for j in range(len(vir)) if seen[j]])",
                "out.append([j for j in range(len(vir)) if seen[j] and j == len(out)])",
                "FAIL [rotated-equals-canonical]",
            ),
            (
                "return np.linalg.inv(np.linalg.cholesky(v))  # M",
                "return np.linalg.cholesky(v).T  # M",
                "FAIL [rotated-equals-canonical]",
            ),
            (
                "if norm2 / (f_vir[a] - f_occ[i]) >= tau:",
                "if norm2 / (f_occ[i] - f_vir[a]) >= tau:",
                "FAIL [energy-cut-vacuous]",
            ),
            (
                "expf = expm_sym(f_loc, t)",
                "expf = np.diag(np.exp(t * np.diag(f_loc)))",
                "FAIL [ao-sparse-vacuous-equals-canonical]",
            ),
            (
                "Q = R.T * sp.diag(*y) * R",
                "Q = R * sp.diag(*y) * R.T",
                "FAIL [rotated-identity]",
            ),
        ],
    ),
    (
        "u_oo_rimp2_response_sympy.py",
        15,
        [
            (
                "pair_gamma_rows(blk_aa, 1.0, 1.0, 0.5, ba, gamma_a[:oa])",
                "pair_gamma_rows(blk_aa, 1.0, 1.0, 1.0, ba, gamma_a[:oa])",
                "FAIL [kernel-vs-fd]",
            ),
            (
                '"ab_a": 2.0 * g_a[:, oa:]',
                '"ab_a": 1.0 * g_a[:, oa:]',
                "FAIL [kernel-vs-fd]",
            ),
            (
                "pair_ooov_term(blk_aa, 1.0, 1.0, -0.5, ooov_a, i, oa, va, same)",
                "pair_ooov_term(blk_aa, 1.0, 1.0, 0.5, ooov_a, i, oa, va, same)",
                "FAIL [kernel-vs-fd]",
            ),
            (
                "cross += -1.0 * ab(i, jj).T @ o",
                "cross += 1.0 * ab(i, jj).T @ o",
                "FAIL [kernel-vs-fd]",
            ),
            (
                "row = bp[first_occ + i]",
                "row = bp[i]",
                "FAIL [kernel-vs-fd-frozen-core]",
            ),
            (
                "return u_v @ g_act @ u_o.T",
                "return u_v @ g_act @ u_o",
                "FAIL [assembled-vs-fd]",
            ),
            (
                "g[a, i] += 2.0 * f_mo[nocc + a, i]",
                "g[a, i] += 1.0 * f_mo[nocc + a, i]",
                "FAIL [assembled-vs-fd]",
            ),
            (
                "g[:, first_occ:nocc_total] = g_act",
                "g[:, 0 : nocc_total - first_occ] = g_act",
                "FAIL [assembled-vs-fd-frozen-core]",
            ),
            (
                "return p * a - q * a.T + p * b.T - q * b",
                "return p * a - q * a.T + p * b.T + q * b",
                "FAIL [pair-combination]",
            ),
        ],
    ),
    (
        "cc_adc3_singlets_sympy.py",
        60,
        [
            (
                'TERMS_RS = rust("adc3_terms.rs")',
                'TERMS_RS = rust("adc3_terms.rs").replace(\'spec: "ijab,jLAa,IiDb->IDLA"\', \'spec: "ijab,jLDa,IiAb->IDLA"\', 1)',
                "FAIL [m11-third]",
            ),
            (
                'TERMS_RS = rust("adc3_terms.rs")',
                'TERMS_RS = rust("adc3_terms.rs").replace(\'coef: -2.0,\\n        spec: "Iiab,Labi->IL"\', \'coef: -1.0,\\n        spec: "Iiab,Labi->IL"\', 1)',
                "FAIL [m11-second]",
            ),
            (
                'TERMS_RS = rust("adc3_terms.rs")',
                'TERMS_RS = rust("adc3_terms.rs").replace(\'s1.scaled_add(2.0, &ein_n("ILab,LbDa->ID"\', \'s1.scaled_add(-2.0, &ein_n("ILab,LbDa->ID"\', 1)',
                "FAIL [m11-third]",
            ),
            (
                'TERMS_RS = rust("adc3_terms.rs")',
                'TERMS_RS = rust("adc3_terms.rs").replace(\'s1.scaled_add(-3.0, &ein_n("ijab,ikab,IDkj->ID"\', \'s1.scaled_add(-2.0, &ein_n("ijab,ikab,IDkj->ID"\', 1)',
                "FAIL [m12-second]",
            ),
            (
                'TERMS_RS = rust("adc3_terms.rs")',
                'TERMS_RS = rust("adc3_terms.rs").replace(\'scaled_add(-1.0, &ein_n("Ia,iJCb,iaDb->IJCD"\', \'scaled_add(1.0, &ein_n("Ia,iJCb,iaDb->IJCD"\', 1)',
                "FAIL [m21-second]",
            ),
            (
                'TERMS_RS = rust("adc3_terms.rs")',
                'TERMS_RS = rust("adc3_terms.rs").replace(\'s2.scaled_add(1.0, &ein_n("ijab,abcd->ijcd"\', \'s2.scaled_add(0.5, &ein_n("ijab,abcd->ijcd"\', 1)',
                "FAIL [m22-first]",
            ),
            (
                'ADC3_RS = rust("adc3.rs")',
                'ADC3_RS = rust("adc3.rs").replace(\'t2.scaled_add(2.0, &ein("kcbj,kica->ijab"\', \'t2.scaled_add(1.0, &ein("kcbj,kica->ijab"\', 1)',
                "FAIL [amplitudes]",
            ),
            (
                'ADC3_RS = rust("adc3.rs")',
                'ADC3_RS = rust("adc3.rs").replace(\'vvvv: ein("Pac,Pbd->abcd"\', \'vvvv: ein("Pab,Pcd->abcd"\', 1)',
                "FAIL [amplitudes]",
            ),
            ("S2_RANKS = (1, 2)", "S2_RANKS = (2,)", "FAIL [m12-second]"),
            (
                "x2 = orthonormal(corr[1], [ground, x1])",
                "x2 = orthonormal(corr[1], [ground])",
                "FAIL [isr]",
            ),
            ("HALF = sp.Rational(1, 2)", "HALF = sp.Integer(1)", "FAIL [bch-orders]"),
            (
                "SWAP = sp.Rational(1, 2)",
                "SWAP = sp.Integer(1)",
                "FAIL [singlet-metric]",
            ),
        ],
    ),
    (
        "cc_uccsd_update_amps_sympy.py",
        10,
        [
            (
                'woVvO = woVvO + 0.5 * ein("nJfB',
                'woVvO = woVvO - 0.5 * ein("nJfB',
                "FAIL [w-blocks]",
            ),
            (
                'u2aa = u2aa + 2.0 * ein("iMaE',
                'u2aa = u2aa + 1.0 * ein("iMaE',
                "FAIL [t2-residual]",
            ),
            (
                "def strict_hole_operand(oooo, ovoo, ovov, t1, tau, ladder=0.5):",
                "def strict_hole_operand(oooo, ovoo, ovov, t1, tau, ladder=0.25):",
                "FAIL [hole-operand]",
            ),
            (
                'fa = fvva - 0.5 * ein("mb,me->be", t1a, fova)',
                "fa = fvva",
                "FAIL [t2-residual]",
            ),
            (
                "def same_blocks(s, t1s, t2s, half=0.5):",
                "def same_blocks(s, t1s, t2s, half=1.0):",
                "FAIL [f-blocks]",
            ),
            (
                "def symbolic(merged=sp.Rational(1, 2)):",
                "def symbolic(merged=sp.Rational(1, 4)):",
                "FAIL [tau-split]",
            ),
        ],
    ),
    (
        "rpa_gradient_sympy.py",
        20,
        [
            (
                "xs = wk / (4.0 * np.pi)",
                "xs = wk / (2.0 * np.pi)",
                "FAIL [gamma-vs-fd]",
            ),
            (
                "return 4.0 * (w2 - x * y)",
                "return 4.0 * (w2 + x * y)",
                "FAIL [p-vs-fd]",
            ),
            (
                "w_mat[nocc:, :nocc] = z * eps[None, :nocc]",
                "w_mat[nocc:, :nocc] = 0.5 * z * eps[None, :nocc]",
                "FAIL [gradient-vs-fd]",
            ),
            (
                "p_ic = -y_mat[:nfc, nfc:nocc] / (2.0 * (eps[:nfc, None] - eps[None, nfc:nocc]))",
                "p_ic = -y_mat[:nfc, nfc:nocc] / (eps[:nfc, None] - eps[None, nfc:nocc])",
                "FAIL [gradient-vs-fd-frozen-core]",
            ),
            (
                "+ 4.0 * (cv.T @ g_op(lt, p_ao) @ co)",
                "+ 2.0 * (cv.T @ g_op(lt, p_ao) @ co)",
                "FAIL [gradient-vs-fd]",
            ),
            (
                "g2c = -weight * c_fit @ y_ov.T",
                "g2c = weight * c_fit @ y_ov.T",
                "FAIL [gradient-vs-fd-metric]",
            ),
            (
                "def metric_term(half=sp.Rational(1, 2)):",
                "def metric_term(half=sp.Integer(1)):",
                "FAIL [metric-term]",
            ),
        ],
    ),
    (
        "rpa_c6_polarizability_sympy.py",
        15,
        [
            (
                "PREF = 3.0 / np.pi",
                "PREF = 3.0 / (2.0 * np.pi)",
                "FAIL [c6-quadrature-converged]",
            ),
            (
                "tensor[d][j] = 4.0 * bare - 16.0 * coupled",
                "tensor[d][j] = 4.0 * bare - 4.0 * coupled",
                "FAIL [kernel-vs-casida]",
            ),
            (
                "omega_a = (4.0 / 3.0) * c6_eff / (alpha_eff * alpha_eff)",
                "omega_a = c6_eff / (alpha_eff * alpha_eff)",
                "FAIL [ts-pole-reproduces-c6]",
            ),
            (
                "ct = mol - sum(per_atom)",
                "ct = mol - sum(per_atom[1:])",
                "FAIL [ct-sum-rule]",
            ),
        ],
    ),
    (
        "hf_energy_sympy.py",
        20,
        [
            ("f = h + jm - 0.5 * km", "f = h + jm - km", "FAIL N2 E_RHF"),
            (
                "return 1 if sp_p == sp_q else 0",
                "return 1",
                "FAIL N8 <0|H|0>",
            ),
            (
                "f = f + pot @ fb @ pc",
                "f = f + pot @ fa @ pc",
                "FAIL N3 Roothaan effective Fock block table",
            ),
            (
                "g[p, q] = fa_mo[p, q] + fb_mo[p, q]",
                "g[p, q] = fa_mo[p, q]",
                "FAIL N4 dE/dkappa",
            ),
            ("return h + jm - km_s", "return h + jm - 0.5 * km_s", "FAIL N6 E_ROHF"),
            (
                "return u[:, kept] / np.sqrt(lam[kept])",
                "return u[:, kept] / lam[kept]",
                "FAIL [O1]",
            ),
            ("return x @ x.T @ s_bs", "return s_bs", "FAIL [O2]"),
        ],
    ),
    (
        "hf_gradient_sympy.py",
        20,
        [
            (
                "return 2.0 * (co * eps[:nocc]) @ co.T",
                "return (co * eps[:nocc]) @ co.T",
                "FAIL G1 RHF gradient",
            ),
            (
                "w = da @ fa @ da + da @ fb @ db",
                "w = da @ fa @ da + da @ fa @ db",
                "FAIL G3 ROHF gradient",
            ),
            ("d, d) - 0.5 * (", "d, d) - 0.25 * (", "FAIL G2 UHF gradient"),
            ("            - pulay", "            + pulay", "FAIL G1 RHF gradient"),
        ],
    ),
    (
        "hessian_factored_k_sympy.py",
        10,
        [
            ("    return g + g.T", "    return g", "FAIL [F1]"),
            (
                "kb = k_factored(BS, xb, cb_o)",
                "kb = k_factored(BS, xb, ca_o[:, :nb])",
                "FAIL [F2]",
            ),
            ("return (c @ u)[:, :k]", "return (c @ u.T)[:, :k]", "FAIL [F3]"),
        ],
    ),
    (
        "zvector_factored_k_sympy.py",
        15,
        [
            ("    return g + g.T", "    return g", "FAIL [Z1]"),
            (
                "return j_ri(bs, d), k_factored(bs, half_transform(bs, c_o), x)",
                "return j_ri(bs, d), k_factored(bs, half_transform(bs, x), x)",
                "FAIL [Z2]",
            ),
            (
                "return az2 / 2, scale * jz, scale * kz",
                "return az2, scale * jz, scale * kz",
                "FAIL [Z2]",
            ),
            (
                "c_o = c[:, :nocc]  # every occupied orbital (first_occ = 0)",
                "c_o = c[:, 1 : nocc + 1]  # every occupied orbital (first_occ = 0)",
                "FAIL [N2]",
            ),
            (
                "c_o = cs[s][:, : noccs[s]]",
                "c_o = cs[0][:, : noccs[s]]",
                "FAIL [Z3]",
            ),
        ],
    ),
    (
        "hf_hessian_sympy.py",
        20,
        [
            (
                "uf = np.vstack([-0.5 * s[:no], u])",
                "uf = np.vstack([-s[:no], u])",
                "FAIL H1 RHF Hessian",
            ),
            ("hs = 2.0 * occ * (f1_mo", "hs = occ * (f1_mo", "FAIL H1 RHF Hessian"),
            (
                "+ dy[0] @ fb @ db + da @ fy[1] @ db + da @ fb @ dy[1]",
                "+ dy[0] @ fb @ db + da @ fb @ dy[1]",
                "FAIL H4 ROHF Hessian",
            ),
            (
                "c.T @ vs @ c + f @ k - k @ f for",
                "c.T @ vs @ c + (np.diag(f)[:, None] - np.diag(f)[None, :]) * k for",
                "FAIL H4 ROHF Hessian",
            ),
        ],
    ),
    (
        "dft_becke_weight_hessian_sympy.py",
        90,
        [
            (
                "+ 2 * mu0 * r_x * r_y / rv**2",
                "+ 0 * mu0 * r_x * r_y / rv**2",
                "FAIL W1 mu_x, mu_xy and s_xy pair formulas",
            ),
            (
                "+ 2 * p_val[home] * tg * tg.T / t0**3",
                "+ 0 * p_val[home] * tg * tg.T / t0**3",
                "FAIL W2 log-form",
            ),
        ],
    ),
    (
        "hessian_one_electron_ops_sympy.py",
        10,
        [
            (
                "if self.op and vx_in_fx:",
                "if self.op and vx_in_fx and False:",
                "FAIL O1 skeleton",
            ),
            (
                "3.0 * np.outer(d, d) / r5",
                "2.0 * np.outer(d, d) / r5",
                "FAIL O1 skeleton",
            ),
            ("in (1, 2)", "in (1,)", "FAIL O5 masked stencil"),
            ("if a == b:", "if a == b and k == 0:", "FAIL O5 masked stencil"),
        ],
    ),
    (
        "cosx_gradient_sympy.py",
        30,
        [
            (
                "out[x] += c * vpt[HOME == x].sum(axis=0)",
                "out[x] += 0.0 * vpt[HOME == x].sum(axis=0)",
                "FAIL X1 fit off",
            ),
            (
                'out += c * np.einsum("g,gxc->xc", e, geo.dw)',
                'out += 0.0 * np.einsum("g,gxc->xc", e, geo.dw)',
                "FAIL X1 fit off",
            ),
            (
                "[(-pz * cv.T @ delta @ co).ravel() for co, cv, _, _, delta in blocks]",
                "[(-0.5 * pz * cv.T @ delta @ co).ravel() for co, cv, _, _, delta in blocks]",
                "FAIL X6 fit on RHF",
            ),
            (
                'out -= np.einsum("xcmn,nm->xc", dsn, p2)',
                'out -= 0.0 * np.einsum("xcmn,nm->xc", dsn, p2)',
                "FAIL X5 fit on",
            ),
            (
                "occ = co.T @ (delta + rm) @ co + np.diag(eo)",
                "occ = co.T @ rm @ co + np.diag(eo)",
                "FAIL X6 fit on RHF",
            ),
        ],
    ),
    (
        "df_jk_hessian_sympy.py",
        30,
        [
            (
                "metric_second = -0.5 * c @ fit.v2(lam, k, ll) @ c",
                "metric_second = -1.0 * c @ fit.v2(lam, k, ll) @ c",
                "FAIL N1 RI-J E_xy",
            ),
            (
                "skel[k, ll] += 2.0 * alpha * np.sum(z[k] * gx[ll])",
                "skel[k, ll] += alpha * np.sum(z[k] * gx[ll])",
                "FAIL N2 RI-K E_xy",
            ),
            (
                'j = j + np.einsum("P,Pmn->mn", y[k], a)',
                "j = j",
                "FAIL N3 J^x, K^x",
            ),
            (
                'kx = kx - np.einsum("PQ,Pmj,Qlj->ml", vx[k], chat, chat)',
                "kx = kx",
                "FAIL H1 fitted RHF Hessian (RI-K)",
            ),
            (
                "STENCIL = [(-2.0, 1.0), (-1.0, -8.0), (1.0, 8.0), (2.0, -1.0)]",
                "STENCIL = [(-2.0, 0.0), (-1.0, -6.0), (1.0, 6.0), (2.0, 0.0)]",
                "FAIL ST1 fourth-order stencil",
            ),
        ],
    ),
    (
        "dft_vv10_gradient_sympy.py",
        10,
        [
            (
                "    vsig = 1.5 * w * dw0_dg",
                "    vsig = 1.5 * u * dw0_dg",
                "FAIL G1",
            ),
            (
                "            pref = wr[sl, None] * dphi",
                "            pref = 0.5 * wr[sl, None] * dphi",
                "FAIL G2",
            ),
            (
                "rho * (BETA + f), dW)",
                "rho * (BETA + 0.5 * f), dW)",
                "FAIL G2",
            ),
        ],
    ),
    (
        "df_jk_gradient_sympy.py",
        10,
        [
            (
                "term2 = -sp.Rational(1, 2) * (c.T * v1 * c)[0]",
                "term2 = -(c.T * v1 * c)[0]",
                "FAIL D1 RI-J gradient formula",
            ),
            (
                "return 1.0 / (lk * (lk - ll))",
                "return 0.0",
                "FAIL D3 truncated-metric derivative",
            ),
            (
                "sp.simplify(ri_j_formula(dt) - de_jt) == 0",
                "sp.simplify(ri_j_formula(d) - de_jt) == 0",
                "FAIL D4 pair-screened RI-J",
            ),
        ],
    ),
    (
        "fock_hook_gradient_sympy.py",
        10,
        [
            (
                "explicit = kappa * np.sum(d * model.bxp(x)) + lam * np.sum(d * model.sxp(x))",
                "explicit = kappa * np.sum(d * model.bxp(x))",
                "FAIL K1 hooked gradient",
            ),
            (
                "w = 2.0 * eps0[0] * (c0 @ c0.T)",
                "w = 2.0 * (c0.T @ fock_hooked(model, x, d, hook, hooked=False) @ c0)[0, 0] * (c0 @ c0.T)",
                "FAIL K1 hooked gradient",
            ),
        ],
    ),
    (
        "local_mp2_fit_pno_sympy.py",
        10,
        [
            (
                "e_pno, u = np.linalg.eigh(f_pno)",
                "e_pno, u = np.diag(f_pno), np.eye(npno)",
                "FAIL L3 full-rank PNO",
            ),
            (
                "return w_i.T @ w_j",
                "return w_i.T @ w_i",
                "FAIL L1 whitened Gram product",
            ),
            (
                "return float(np.sum((comp @ t) ** 2) + np.sum((t @ comp) ** 2))",
                "return float(np.sum((comp @ t) ** 2))",
                "FAIL L5 dropped PNO occupations",
            ),
            (
                "y = a_b - v_bd * v_dd.inv() * a_d",
                "y = a_b",
                "FAIL L6 domain restriction",
            ),
        ],
    ),
    (
        "geometry_search_steps_sympy.py",
        10,
        [
            (
                "term1 = (ys + yhy) * rho * rho",
                "term1 = yhy * rho * rho",
                "FAIL B2 inverse of the direct BFGS update",
            ),
            (
                "    if ys <= CURVATURE_EPS * np.linalg.norm(y) * np.linalg.norm(s):",
                "    if ys <= -np.inf:",
                "FAIL B3 curvature guard",
            ),
            (
                "lam_p = 0.5 * (b_p + np.sqrt(b_p * b_p + 4.0 * g_p * g_p))",
                "lam_p = 0.5 * (b_p - np.sqrt(b_p * b_p + 4.0 * g_p * g_p))",
                "FAIL P2 prfo_step equals the augmented-Hessian",
            ),
            (
                "- e_dx * dx[i] * dx[j] / (dx_dx * dx_dx)",
                "- 0.0 * dx[i] * dx[j] / (dx_dx * dx_dx)",
                "FAIL F2 bofill_update",
            ),
            (
                "return -length * g / (masses * gn)",
                "return -length * g / (np.sqrt(masses) * gn)",
                "FAIL I1 mass-weighted gradient",
            ),
            (
                "TRUST_SHRINK_RATIO = 0.25\nTRUST_GROW_RATIO = 0.75",
                "TRUST_SHRINK_RATIO = 0.75\nTRUST_GROW_RATIO = 0.25",
                "FAIL T2 ratio_trust_update decision table",
            ),
            (
                "    if not accept or predicted >= 0.0 or ratio < TRUST_SHRINK_RATIO:",
                "    if ratio < TRUST_SHRINK_RATIO:",
                "FAIL T3 the radius never grows",
            ),
            (
                "    return alpha * p\n",
                "    return clip_per_block(p, angular, dist_trust, ang_trust)\n",
                "FAIL C1 uniform clip always descends",
            ),
        ],
    ),
    (
        "lindh_hessian_sympy.py",
        10,
        [
            (
                "BF_ALPHA = [\n    [1.0000, 0.3949, 0.3949],",
                "BF_ALPHA = [\n    [1.0000, 0.2800, 0.3949],",
                "FAIL L4 water = stored reference",
            ),
            (
                'add((i, j, k), 0.15 * w, "angle")',
                'add((i, j, k), 0.45 * w, "angle")',
                "FAIL L4 water = stored reference",
            ),
            (
                "    dj = -(t1 + 1.0) * di + t2 * dl\n",
                "    dj = (t1 - 1.0) * di + t2 * dl\n",
                "FAIL L2 Wilson tors",
            ),
            (
                "    return np.exp(alpha * (rref * rref - r * r))",
                "    return np.exp(-alpha * (rref * rref - r * r))",
                "FAIL L1 numeric rho below 1 past r_ref",
            ),
        ],
    ),
    (
        "hf_frequencies_sympy.py",
        15,
        [
            (
                "AU_FREQ_TO_CM = 219_474.631_363_2",
                "AU_FREQ_TO_CM = 219_474.631_363_2 / (2.0 * np.pi)",
                "FAIL D1 diatomic wavenumber",
            ),
            (
                "np.array([1.0 / np.sqrt(mass_au[c // 3]) for c in range(n)])",
                "np.array([1.0 / mass_au[c // 3] for c in range(n)])",
                "FAIL D1 diatomic wavenumber",
            ),
            (
                "0: [0.0, -r[2], r[1]],",
                "0: [0.0, r[2], r[1]],",
                "FAIL P1 rotation vectors preserve",
            ),
            (
                "np.outer(ht, t) - np.outer(t, t) * tht",
                "np.outer(ht, t) + np.outer(t, t) * tht",
                "FAIL P4 off-minimum",
            ),
        ],
    ),
    (
        "mp2_family_sympy.py",
        120,
        [
            (
                "return g * (2 * g - gx) / d  # closed-shell kernel",
                "return g * (2 * g + gx) / d  # closed-shell kernel",
                "FAIL A",
            ),
            (
                "quarter = sp.Rational(1, 4)  # u_rimp2 same-spin",
                "quarter = sp.Rational(1, 2)  # u_rimp2 same-spin",
                "FAIL B",
            ),
            (
                "e_ss_win = e_ss2 - e_ss1  # scs.rs",
                "e_ss_win = e_ss1 - e_ss2  # scs.rs",
                "FAIL C",
            ),
            (
                "half_w = sp.Rational(1, 2)  # Laplace factor",
                "half_w = sp.Integer(1)  # Laplace factor",
                "FAIL F",
            ),
            (
                "omega_link = 1 / (r0 * sp.sqrt(2))  # Operator::terfc",
                "omega_link = 1 / (r0 * 2)  # Operator::terfc",
                "FAIL D",
            ),
            (
                "return 1 - tc * tc  # vv10.rs factor_from_r2",
                "return 1 - tc  # vv10.rs factor_from_r2",
                "FAIL E",
            ),
            (
                "d1 = 1 - sp.exp(k * denom)  # 1 - e^{-kappa Delta}",
                "d1 = 1 - sp.exp(-k * denom)  # 1 - e^{-kappa Delta}",
                "FAIL G",
            ),
            (
                "cross = 2.0 * b_ss(g1, gd)  # the g1-d cross term of the window",
                "cross = 1.0 * b_ss(g1, gd)  # the g1-d cross term of the window",
                "FAIL C",
            ),
            (
                "CBS_POWER = 3  # the X^-3 model",
                "CBS_POWER = 2  # the X^-3 model",
                "FAIL H",
            ),
        ],
    ),
    (
        "rohf_singles_sympy.py",
        5,
        [
            ("GAP_SIGN = 1.0", "GAP_SIGN = -1.0", "FAIL [S2b]"),
            ("SEMICANONICAL = True", "SEMICANONICAL = False", "FAIL [S2d]"),
            ("K_WEIGHT = 1.0", "K_WEIGHT = 0.0", "FAIL [S2a]"),
            ("CROSS = 0", "CROSS = 1", "FAIL [S1]"),
            (
                "MEAN_FIELD_FOLLOWS = False",
                "MEAN_FIELD_FOLLOWS = True",
                "FAIL [S3]",
            ),
        ],
    ),
    (
        "double_hybrid_sympy.py",
        5,
        [
            ('"c_os": 0.51, "c_ss": 0.36}', '"c_os": 0.51, "c_ss": 0.35}', "FAIL P"),
            ('"cab_3": 11.869,', '"cab_3": -11.869,', "FAIL P"),
            (
                "e_ss = np.sum(g * (g - g.transpose(0, 3, 2, 1)) / den)",
                "e_ss = np.sum(g * g / den)",
                "FAIL E1",
            ),
            (
                "return e_ks + c_os * e_os + c_ss * e_ss",
                "return e_ks + c_ss * e_os + c_os * e_ss",
                "FAIL E2",
            ),
            (
                "f = h + jm - 0.5 * a_x * km + vxc",
                "f = h + jm - a_x * km + vxc",
                "FAIL E1",
            ),
            (
                '"dsdpbep86": {"s6": 0.48,',
                '"dsdpbep86": {"s6": 0.418,',
                "FAIL P",
            ),
            ("e_ss = e_aa + e_bb", "e_ss = e_aa", "FAIL U2"),
            (
                'e_dh = assemble(e_ks, e_os, e_ss, p["c_os"], p["c_ss"])  # U assembly',
                'e_dh = assemble(e_ks, e_os, e_ss, p["c_ss"], p["c_os"])  # U assembly',
                "FAIL U2",
            ),
            (
                "inv_sqrt(lam * v2), lam * t3)",
                "inv_sqrt(v2), lam * t3)",
                "FAIL L1",
            ),
            (
                "e_c = linlccd_hh(so_1, e_so, lam, lam)",
                "e_c = linlccd_hh(so_1, e_so, lam, 1.0)",
                "FAIL L1",
            ),
        ],
    ),
    (
        "nevpt2_sympy.py",
        10,
        [
            ("qx, qy, _ = axis_charges()", "qx = qy = 1", "FAIL O5"),
            (
                'a -= perm(x["f3ca"], (1, 4, 0, 2, 5, 3))',
                'a += perm(x["f3ca"], (1, 4, 0, 2, 5, 3))',
                "FAIL C1",
            ),
            (
                'a -= ein("bi,qpai->pqab", h1e, dm2)',
                'a += ein("bi,qpai->pqab", h1e, dm2)',
                "FAIL C8",
            ),
            ("f = 0.5 if i == j else 1.0", "f = 1.0", "FAIL C4"),
            ("theta = 2.0 * v - g[i, bb, j, a]", "theta = v", "FAIL C3"),
            ("val += dm2[p, u, r, s_]", "val += 0.0", "FAIL R1"),
            (
                "- 2.0 * dl(i, k) * dm1[l_, j]",
                "- 1.0 * dl(i, k) * dm1[l_, j]",
                "FAIL R2",
            ),
            (
                'rp = ein("jfDE,ejE->efD", e, w)',
                'rp = ein("ejDE,fjE->efD", e, w)',
                "FAIL R3",
            ),
            (
                "v_sijr=perm(blk([cc, ca, cc, cv]), (3, 1, 2, 0))",
                "v_sijr=perm(blk([cc, ca, cc, cv]), (3, 1, 0, 2))",
                "FAIL T",
            ),
            (
                '-(x["eps_c"][i] + x["eps_c"][j])))',
                '(x["eps_c"][i] + x["eps_c"][j])))',
                "FAIL C7",
            ),
        ],
    ),
    (
        "att_rimp2_gradient_sympy.py",
        10,
        [
            (
                'grad += -2 * np.einsum("PQ,Pia,Qia->", dv, m_u, y)  # metric derivative',
                'grad += 0.0 * np.einsum("PQ,Pia,Qia->", dv, m_u, y)  # metric derivative',
                "FAIL L",
            ),
            (
                'du_3c = m[f"du_{corr}"]  # 3-centre derivative operator',
                'du_3c = m["du_coul"]  # 3-centre derivative operator',
                "FAIL L",
            ),
            (
                "xvo = veff_mo[nocc:, :nocc] + i_ia - i_ai  # Z-vector RHS",
                "xvo = i_ia - i_ai  # Z-vector RHS",
                "FAIL L",
            ),
            (
                'deri_ref = m["deri_coul"]  # four-centre derivative operator',
                'deri_ref = m["deri_erfc"]  # four-centre derivative operator',
                "FAIL L",
            ),
            (
                "RHO_W_SCALE = 1  # erf-part exponent",
                "RHO_W_SCALE = 0  # erf-part exponent",
                "FAIL E",
            ),
        ],
    ),
    (
        "terfc_rimp2_gradient_sympy.py",
        90,
        [
            (
                'grad += -2 * np.einsum("PQ,Pia,Qia->", dv, m_u, y)  # metric derivative',
                'grad += 0.0 * np.einsum("PQ,Pia,Qia->", dv, m_u, y)  # metric derivative',
                "FAIL L",
            ),
            (
                'dv = m[f"dv_{corr}"]  # 2-centre derivative operator',
                'dv = m["dv_coul"]  # 2-centre derivative operator',
                "FAIL L",
            ),
            (
                'deri_ref = m["deri_coul"]  # four-centre derivative operator',
                'deri_ref = m["deri_terfc"]  # four-centre derivative operator',
                "FAIL L",
            ),
            (
                "jz, kz = jk(eri_ref, dz)  # Z-vector coupling operator",
                'jz, kz = jk(m["eri_terfc"], dz)  # Z-vector coupling operator',
                "FAIL L",
            ),
            (
                "TERFC_SIGN = -1  # terfc = Coulomb + TERFC_SIGN * terf",
                "TERFC_SIGN = 1  # terfc = Coulomb + TERFC_SIGN * terf",
                "FAIL K",
            ),
            (
                "HERMITE_LOWER = 1  # weight of the -i E^{i-1,j} term of the derivative",
                "HERMITE_LOWER = 0  # weight of the -i E^{i-1,j} term of the derivative",
                "FAIL H",
            ),
        ],
    ),
    (
        "scs_2terfc_gradient_sympy.py",
        60,
        [
            (
                "(r2, 0 * c_os, c_ss),  # term 2: the non-bonded cutoff",
                "(r1, 0 * c_os, c_ss),  # term 2: the non-bonded cutoff",
                "FAIL C",
            ),
            (
                "w_ss, w_os = b_, a_  # (same-spin, opposite-spin) weights",
                "w_ss, w_os = a_, b_  # (same-spin, opposite-spin) weights",
                "FAIL U",
            ),
            (
                "z[1] = 1.0 * z[1]  # beta Z-vector",
                "z[1] = 0.0 * z[1]  # beta Z-vector",
                "FAIL U",
            ),
            (
                "eri_z = eri_ref  # Z-vector coupling kernel",
                'eri_z = np.einsum("Pmn,PQ,Qls->mnls", u, np.linalg.inv(v), u)  # Z-vector coupling kernel',
                "FAIL C",
            ),
            (
                "imat_sum = imat_sum + imat  # every term's Imat",
                "imat_sum = imat  # every term's Imat",
                "FAIL C",
            ),
            (
                "w_same, w_opp = w_ss, w_os  # (same-spin, opposite-spin) weights of x",
                "w_same, w_opp = w_os, w_ss  # (same-spin, opposite-spin) weights of x",
                "FAIL S",
            ),
        ],
    ),
    (
        "u_att_rimp2_gradient_sympy.py",
        15,
        [
            (
                "ck = corr  # correlation operator of amplitudes, b_full, Imat, RI response",
                'ck = "coul"  # correlation operator of amplitudes, b_full, Imat, RI response',
                "FAIL U",
            ),
            (
                'deri_ref = m["deri_coul"]  # two-electron derivative operator',
                'deri_ref = m["deri_erfc"]  # two-electron derivative operator',
                "FAIL U",
            ),
            (
                'eri_ref = m["eri_coul"]  # Z-vector and veff operator',
                'eri_ref = m["eri_erfc"]  # Z-vector and veff operator',
                "FAIL U",
            ),
            (
                "dtot = d_hf[0] + d_hf[1] + d_rel[0] + d_rel[1]  # relaxed density",
                "dtot = d_hf[0] + d_hf[1] + d_rel[0]  # relaxed density",
                "FAIL U",
            ),
            (
                "z[1] = 1.0 * z[1]  # beta Z-vector",
                "z[1] = 0.0 * z[1]  # beta Z-vector",
                "FAIL U",
            ),
            (
                "p_scale = scale  # scaling of the unrelaxed densities",
                "p_scale = 1.0  # scaling of the unrelaxed densities",
                "FAIL U",
            ),
        ],
    ),
    (
        "u_rimp2_gradient_sympy.py",
        5,
        [
            (
                "AB_IN_X_BETA = 1.0  # alpha-beta weight in x^beta",
                "AB_IN_X_BETA = 0.0  # alpha-beta weight in x^beta",
                "FAIL S",
            ),
            (
                "z[1] = 1.0 * z[1]  # beta Z-vector",
                "z[1] = 0.0 * z[1]  # beta Z-vector",
                "FAIL G",
            ),
            (
                "coupled = [ja + jb - ka, ja + jb - kb]  # CPHF opposite-spin Coulomb",
                "coupled = [ja - ka, jb - kb]  # CPHF opposite-spin Coulomb",
                "FAIL G",
            ),
            (
                "RI_SPIN_WEIGHT = 1.0  # RI response weight per spin",
                "RI_SPIN_WEIGHT = 2.0  # RI response weight per spin",
                "FAIL G",
            ),
        ],
    ),
    (
        "mp2_gradient_sympy.py",
        60,
        [
            (
                "coupling = 0.5 * az  # Z-vector coupling",
                "coupling = 1.0 * az  # Z-vector coupling",
                "FAIL G",
            ),
            (
                "xvo = veff_mo[nocc:, :nocc] + i_ia - i_ai  # RHS",
                "xvo = veff_mo[nocc:, :nocc] + i_ia + i_ai  # RHS",
                "FAIL G",
            ),
            (
                "p_oo = c_ss * p_mp2_oo + (c_os - c_ss) * p_os_oo  # SCS density weight",
                "p_oo = c_ss * p_mp2_oo + c_os * p_os_oo  # SCS density weight",
                "FAIL G",
            ),
            (
                "zeta[nocc:, :nocc] = eps[None, :nocc] * dm1[nocc:, :nocc]  # zeta occ-vir weight",
                "zeta[nocc:, :nocc] = eps[nocc:, None] * dm1[nocc:, :nocc]  # zeta occ-vir weight",
                "FAIL G",
            ),
            (
                "return [(p, 2 * weight), (n, 2 * weight), (p + n, -weight)]  # sign-split P + N",
                "return [(p, 2 * weight), (n, 2 * weight)]  # sign-split P + N",
                "FAIL F",
            ),
            (
                "return q @ (div * (q.T @ dv @ q)) @ q.T  # Daleckii-Krein dM",
                "return -cut_inverse(v)[0] @ dv @ cut_inverse(v)[0]  # Daleckii-Krein dM",
                "FAIL F",
            ),
            (
                "w_overlap = im1 - zeta_ao - vhf  # oo_rimp2_gradient w_overlap",
                "w_overlap = im1 - zeta_ao  # oo_rimp2_gradient w_overlap",
                "FAIL O",
            ),
            (
                "j_tot = jk(eri, pa + pb)[0]  # J[P^a + P^b]",
                "j_tot = jk(eri, pa)[0]  # J[P^a + P^b]",
                "FAIL U",
            ),
            (
                "rot = 2 * (f_mo @ w - w @ f_mo)  # U-OO rotation part",
                "rot = 2 * (w @ f_mo - f_mo @ w)  # U-OO rotation part",
                "FAIL U",
            ),
        ],
    ),
    (
        "mp2_variant_identities.py",
        15,
        [
            (
                "e_ss = np.sum(giajb * (giajb - gibja) / d)",
                "e_ss = np.sum(giajb * (giajb + gibja) / d)",
                "FAIL E_SS spatial",
            ),
            (
                "rhs = np.sum(gab**2 / dpos) + 0.5 * np.sum((gab - gab.T) ** 2 / dpos)",
                "rhs = np.sum(gab**2 / dpos) + np.sum((gab - gab.T) ** 2 / dpos)",
                "FAIL pair-energy sign split",
            ),
            (
                "def same_spin(bs, eo, ev, scale=0.25):",
                "def same_spin(bs, eo, ev, scale=0.5):",
                "FAIL same-spin kernel",
            ),
            (
                "bt = b * np.exp(-0.5 * t * (ev[None, None, :] - eo[None, :, None]))",
                "bt = b * np.exp(-1.0 * t * (ev[None, None, :] - eo[None, :, None]))",
                "FAIL sum_PQ J_PQ(t)^2",
            ),
            (
                "(4.0 * gs * gl - gs * gl.transpose(0, 1, 3, 2)",
                "(2.0 * gs * gl - gs * gl.transpose(0, 1, 3, 2)",
                "FAIL E[s+l]",
            ),
            (
                "az = cv.T @ (4.0 * jz - kz - kz.T) @ co",
                "az = cv.T @ (4.0 * jz - kz) @ co",
                "FAIL (4J-K-K^T)",
            ),
            (
                "coeffs_u[obs_idx] = -ls12_u @ c2_u",
                "coeffs_u[obs_idx] = ls12_u @ c2_u",
                "FAIL interleaved S_O,R C == 0",
            ),
            (
                "return np.sum(g * (2.0 * h - h.transpose(0, 1, 3, 2)) / d)",
                "return np.sum(g * (2.0 * h + h.transpose(0, 1, 3, 2)) / d)",
                "FAIL X == 2 B(s, l)",
            ),
            (
                "coef = np.linalg.solve(v, three)  # V^-1 (Q|ia)",
                "coef = np.linalg.solve(chi.T @ chi, three)  # V^-1 (Q|ia)",
                "FAIL (ia|jb) - sum_P B B == (delta_ia|delta_jb)",
            ),
            (
                "b += m[p0:p1, q0:q1] @ mo_blk  # beta = 1",
                "b = m[p0:p1, q0:q1] @ mo_blk  # beta = 1",
                "FAIL chunked dressing",
            ),
            (
                "return start, start + (q + 1 if rank < s else q)",
                "return start, start + q",
                "FAIL band partials sum to G^(i)",
            ),
            (
                "U64, U32 = 2.0**-53, 2.0**-24",
                "U64, U32 = 2.0**-70, 2.0**-24",
                "FAIL two f64 orders",
            ),
            (
                "(1 + gamma(b, U32))",
                "(1 + gamma(b, U64))",
                "FAIL mixed bound, sub-ulp panel",
            ),
        ],
    ),
    (
        "mm_cutoff_sympy.py",
        15,
        [
            ("/ w_  # dS/dr", "# dS/dr", "BAD 5"),
            ("2.0 * qq_ * k * rr", "qq_ * k * rr", "BAD 5"),
            ("return 2 * kb * dr", "return kb * dr", "BAD 6 bond"),
        ],
    ),
    (
        "mm_dihedral_gradient_sympy.py",
        15,
        [
            (
                "gj = -gi + p * gi - q * gl",
                "gj = -gi + p * gi + q * gl",
                "FAIL: claim 2",
            ),
            ("- ct * B / bn**2)", "- ct * B / an**2)", "FAIL: claim 4"),
        ],
    ),
    (
        "d3_atm_gradient_sympy.py",
        30,
        [
            (
                "- sp.Rational(3, 2) / (q * P**3)",
                "- sp.Rational(3, 4) / (q * P**3)",
                "[FAIL] 3.",
            ),
            ("comp = 2 * dq[q]", "comp = dq[q]", "[FAIL] 5."),
        ],
    ),
    (
        "d3_cn_chain_rule_gradient_sympy.py",
        480,
        [
            (
                "w = (de_dcn[i] + de_dcn[j]) * dg_dr",
                "w = de_dcn[i] * dg_dr",
                "[FAIL] 5a.",
            ),
            ("c8 = 3 * c6 * q  # c8", "c8 = c6 * q  # c8", "[FAIL] 5a."),
        ],
    ),
    (
        "md_integrators_sympy.py",
        10,
        [
            (
                "    pn = ph - dt / 2 * g(xn)  # second kick at the NEW position",
                "    pn = ph - dt / 2 * g(xx)  # second kick at the NEW position",
                "FAIL [verlet-symplectic]",
            ),
            (
                "def vv_step_numeric(xx, pp, h, mm, g):\n    ph = pp - h / 2 * g(xx)",
                "def vv_step_numeric(xx, pp, h, mm, g):\n    ph = pp - h * g(xx)",
                "FAIL [verlet-time-reversal]",
            ),
            (
                "k * xx**2 / 2 * (1 - w2 * dt**2 / 4)\n    d =",
                "k * xx**2 / 2 * (1 - w2 * dt**2 / 2)\n    d =",
                "FAIL [verlet-shadow-energy]",
            ),
            (
                "amp2 = (1 - cc**2) * kT / m",
                "amp2 = (1 - cc) * kT / m",
                "FAIL [baoab-ou-variance]",
            ),
            (
                "O = sp.Matrix([[1, 0], [0, c]])",
                "O = sp.Matrix([[1, 0], [0, c**2]])",
                "FAIL [baoab-harmonic-config]",
            ),
            (
                "lam2 = 1 + dt / tau * (T0 / T - 1)",
                "lam2 = 1 + dt / tau * (T / T0 - 1)",
                "FAIL [berendsen-rate]",
            ),
        ],
    ),
    (
        "d3_hessian_sympy.py",
        10,
        [
            ("            h = madd(h, mixed_tt)", "            h = h", "[FAIL] 6a."),
            ('kw.get("g2_coeff", 72)', 'kw.get("g2_coeff", 36)', "[FAIL] 6a."),
            ("m[i][j] -= g * cij", "m[i][j] -= 0 * cij", "[FAIL] 6a."),
            (
                "code_c2 = -2 / R * c1 + a_ * (1 - 2 * cfun) * c1",
                "code_c2 = -2 / R * c1 + a_ * c1",
                "[FAIL] 1. c''",
            ),
        ],
    ),
    (
        "pvp_ss_sympy.py",
        15,
        [
            ("(2 * dv * pv**2.5)", "(dv * pv**2.5)", "FAIL s/s"),
            (
                "- mpmath.pi * mpmath.exp(-pv * dv**2) / pv**2",
                "+ mpmath.pi * mpmath.exp(-pv * dv**2) / pv**2",
                "FAIL s/s",
            ),
            (
                "resid = abs(-lb - cf - rem)",
                "resid = abs(lb - cf - rem)",
                "FAIL bra-bra",
            ),
            ("zv * av * na * nb", "zv * bv * na * nb", "FAIL bra-bra"),
            (
                "mpmath.exp(-pv * dv**2) / pv\n",
                "mpmath.exp(-pv * dv**2) / pv * (dv > 0)\n",
                "FAIL bra-bra",
            ),
        ],
    ),
    (
        "x2c_sympy.py",
        15,
        [
            ("spin = I * sum(", "spin = sum(", "FAIL [dirac-identity]"),
            ("metric = 2 * c**2", "metric = 4 * c**2", "FAIL [modified-dirac]"),
            (
                "lag = Vm + T * X + X.T * T - X.T * T * X",
                "lag = Vm + T * X + X.T * T + X.T * T * X",
                "FAIL [decoupling]",
            ),
            ("xx.T @ w @ xx * k", "xx.T @ w @ xx * 2 * k", "FAIL [spectrum]"),
            (
                "r = sym_pow(s, -0.5) @ inner @ sym_pow(s, 0.5)",
                "r = sym_pow(s, -0.5) @ sym_pow(s, 0.5)",
                "FAIL [renorm]",
            ),
        ],
    ),
    (
        "terf_identities_sympy.py",
        10,
        [
            (
                "sp.erf(sp.sqrt(S) - sp.sqrt(s))",
                "sp.erf(sp.sqrt(s) - sp.sqrt(S))",
                "FAIL [two-center]",
            ),
            (
                "df.append(df[-1] * (2 * i) / (2 * i + 1))",
                "df.append(df[-1] * (2 * i + 1) / (2 * i + 2))",
                "FAIL [series]",
            ),
            (
                "return pref * mp.sqrt(ph2 / th2) * G0c_num(",
                "return pref * G0c_num(",
                "FAIL [two-center]",
            ),
            (
                "CURVATURE_R0W = 1 / sp.sqrt(2)",
                "CURVATURE_R0W = sp.Rational(1, 2)",
                "FAIL [curvature]",
            ),
            (
                "(4 * w**4 * r0**2 - 2 * w**2) * sp.exp",
                "(4 * w**4 * r0**2 - w**2) * sp.exp",
                "FAIL [taylor-steps]",
            ),
        ],
    ),
    (
        "terf_primitive_screen_sympy.py",
        15,
        [
            (
                "C_BATHTUB = 1.5 * (4.0",
                "C_BATHTUB = 0.375 * (4.0",
                "FAIL [bathtub]",
            ),
            (
                "nxt = [shift * x for x in c] + [0.0]  # x -> x + shift",
                "nxt = [0.0 * x for x in c] + [0.0]",
                "FAIL [bound]",
            ),
            (
                "m_scale = 1 if m == 0 else sp.sqrt(2)",
                "m_scale = sp.sqrt(2)",
                "FAIL [harmonics]",
            ),
            (
                "terf = (sp.erf(w * (r - r0)) + sp.erf(w * (r + r0))) / 2",
                "terf = (sp.erf(w * (r + r0)) - sp.erf(w * (r - r0))) / 2",
                "FAIL [kernel]",
            ),
            ("cut = tau / n_triples", "cut = tau", "FAIL [total]"),
        ],
    ),
    (
        "screening_bounds_sympy.py",
        15,
        [
            (
                "1 - mp.cos(kk * r0v) * mp.exp",
                "1 + mp.cos(kk * r0v) * mp.exp",
                "FAIL [fourier]",
            ),
            (
                "m[i, j] = 2 * ph / mp.sqrt(mp.pi) * mp.exp(-(ph**2) * r0v**2)",
                "m[i, j] = 2 * ph / mp.sqrt(mp.pi)",
                "FAIL [indefinite]",
            ),
            (
                'QQR_SAFETY = mp.mpf("1.10")',
                'QQR_SAFETY = mp.mpf("0.50")',
                "FAIL [qqr-s]",
            ),
            (
                "return mp.sqrt(eri_s(name, fa, fb, fa, fb, w, r0v))",
                "return eri_s(name, fa, fb, fa, fb, w, r0v)",
                "FAIL [schwarz]",
            ),
            (
                "diffuse_coeff = sp.Rational(1, 4)",
                "diffuse_coeff = sp.Rational(1, 2)",
                "FAIL [diffuse]",
            ),
        ],
    ),
    (
        "yukawa_geminal_sympy.py",
        30,
        [
            (
                "sla_book = 8 * sp.pi * z / (k**2 + z**2) ** 2",
                "sla_book = 8 * sp.pi * z / (k**2 + z**2)",
                "FAIL [transforms]",
            ),
            ("    g2 = gamma * gamma", "    g2 = gamma", "FAIL [stg-scaling]"),
            (
                "/ (kk**2 + zeta**2)",
                "/ (kk**2 + zeta)",
                "FAIL [tu-reduction]",
            ),
        ],
    ),
    (
        "robust_fit_sympy.py",
        10,
        [
            (
                "return cj + cj.T - coef.T @ VCm @ coef",
                "return cj + cj.T",
                "FAIL [model]",
            ),
            (
                "G = robust_g(coef, VC, J)\n# residual-density",
                "G = robust_g(coef, Vw, J)\n# residual-density",
                "FAIL [model]",
            ),
            ("cj + cj.T - coef", "cj + cj - coef", "FAIL [model]"),
            ("Vinv_used = M.T @ M", "Vinv_used = M @ M", "FAIL [collapse]"),
            (
                "naive_metric = Vw",
                "naive_metric = VC",
                "FAIL [naive-complete]",
            ),
        ],
    ),
    (
        "lmp2_attenuated_pair_skip_sympy.py",
        30,
        [
            (
                "wv = (np.abs(Fp) / D[None, :]).sum(axis=1)",
                "wv = 0.0 * (np.abs(Fp) / D[None, :]).sum(axis=1)",
                "claim 2: dressed",
            ),
        ],
    ),
    (
        "lmp2_direct_maps_sympy.py",
        10,
        [
            (
                "schur = A[nk:, nk:] - A[nk:, :nk] * A[:nk, :nk].inv() * A[:nk, nk:]",
                "schur = A[nk:, nk:] + A[nk:, :nk] * A[:nk, :nk].inv() * A[:nk, nk:]",
                "claim 1: Schur",
            ),
            (
                "rhs = 2 * (t3.T * dJ)[0, 0] - (dJ.T * A3.inv() * dJ)[0, 0]",
                "rhs = 2 * (t3.T * dJ)[0, 0]",
                "claim 2: expansion",
            ),
            (
                "+ 2 * (tk.T * dJk)[0, 0]",
                "+ 2 * (t_star[:nk, 0].T * dJk)[0, 0]",
                "claim 3: kept-block",
            ),
        ],
    ),
    (
        "lmp2_hylleraas_vs_wshg23_sympy.py",
        10,
        [
            (
                "- _t[b * 2 + a] * J[a * 2 + b]",
                "+ _t[b * 2 + a] * J[a * 2 + b]",
                "claim 4: exchange sign",
            ),
            (
                "(2 * J_num + A_num * t_m)",
                "(J_num + A_num * t_m)",
                "closed mask must have no first-order term",
            ),
        ],
    ),
    (
        "lmp2_half_product_sympy.py",
        10,
        [
            ("HALF_OCC = -1  #", "HALF_OCC = 1  #", "FAIL [half-product]"),
            (
                "return z + s * mirror(z)",
                "return z + s * z.transpose(1, 0, 2, 3)",
                "FAIL [masked]",
            ),
            (
                "bare = x * keep",
                "bare = (x + mirror(x)) * keep",
                "FAIL [needs-symmetry]",
            ),
            ("skew = big - big.T", "skew = big + big.T", "FAIL [fock-asymmetry]"),
            ("halved(odd, -1)", "halved(odd, 1)", "FAIL [parts]"),
        ],
    ),
    (
        "lmp2_fock_screen_sympy.py",
        10,
        [
            (
                "schur = A_DD - A_DK * A_KK.inv() * A_KD",
                "schur = A_DD + A_DK * A_KK.inv() * A_KD",
                "claim 1: Schur",
            ),
            (
                "t_est = -Delta.inv() * (Jm + lam * Ap * t0)",
                "t_est = -Delta.inv() * Jm",
                "claim 2: first order",
            ),
            (
                "return g + Fo * t + t * Fo",
                "return g + Fo * t + t",
                "claim 3: transpose",
            ),
            (
                "beta += qj[b] * wi[a] + qi[a] * wj[b]",
                "beta += 0",
                "claim 4: bound",
            ),
        ],
    ),
    (
        "lmp2_hard_virtuals_sympy.py",
        3,
        [
            (
                "kept = h @ u[:, first:]",
                "kept = h @ u[:, first + (k == 0) :]",
                "FAIL [span]",
            ),
            (
                "    y = y - e @ (e.T @ s @ y)\n",
                "    y = y - e @ (e.T @ s @ y)\n    y = y / np.sqrt(np.diag(y.T @ s @ y))\n",
                "FAIL [choice]",
            ),
            (
                "finish(*complement(s, m), s, e)",
                "finish(*pivoted(s, e)[:2], s, e)",
                "FAIL [no-step]",
            ),
        ],
    ),
    (
        "lmp2_gate_sketch_sympy.py",
        6,
        [
            (
                "(bz + phi[:, None] * cz)",
                "(bz + 0 * phi[:, None] * cz)",
                "FAIL [factors]",
            ),
            (
                "average = m * expect(2) / m\n",
                "average = m * expect(2) / (m + 1)\n",
                "FAIL [mean]",
            ),
            (
                "COLUMNS = 8\n",
                "COLUMNS = 4\n",
                "FAIL [miss]",
            ),
            (
                "values = (-1.0, 1.0)",
                "values = (-1.0, 2.0)",
                "FAIL [signs]",
            ),
            (
                "2 * x * (2 * x - y)",
                "2 * x * (2 * x + y)",
                "FAIL [cost]",
            ),
            (
                "first + second)",
                "first)",
                "FAIL [screen]",
            ),
        ],
    ),
    (
        "lmp2_robust_local_fit_sympy.py",
        8,
        [
            (
                "scaled = g * metric * g + sp.diag(0, u * w)",
                "scaled = g * metric * g + sp.diag(0, w)",
                "FAIL [penalty]",
            ),
            (
                "    last = ci.T @ v @ cj\n",
                "    last = ci.T @ v @ cj / 2\n",
                "FAIL [second-order]",
            ),
            (
                "    ri[inner] = 0\n",
                "    ri[inner | win] = 0\n",
                "FAIL [panel]",
            ),
            (
                "p = np.flatnonzero(ui == 0)",
                "p = np.flatnonzero(ui < 1)",
                "FAIL [own-domain]",
            ),
            (
                "    return s**2\n",
                "    return s\n",
                "FAIL [smooth]",
            ),
            (
                " + w[:, None] * blocks(m, k) * w",
                "",
                "FAIL [condition]",
            ),
            (
                "    return np.where(same, v, 0.0)",
                "    return np.diag(np.diag(v))",
                "FAIL [rotation]",
            ),
            (
                "                total += nri * ncj\n",
                "                total += 0 * nri * ncj\n",
                "FAIL [bound]",
            ),
        ],
    ),
    (
        "lmp2_smooth_cutoff_sympy.py",
        7,
        [
            (
                "    p = 8 * max(1.0, np.log(2) / np.log(rho))",
                "    p = 2",
                "FAIL [weight-window]",
            ),
            (
                "shift = d * (1 / w**2 - 1)",
                "shift = d * (1 / w - 1)",
                "FAIL [shift-form]",
            ),
            (
                "sigma = wdot(t_w, c_w * t_w)",
                "sigma = 1e-30 * wdot(t_w, c_w * t_w)",
                "FAIL [certificate]",
            ),
            (
                "lower = sigma + x**2 / yq",
                "lower = 2 * sigma + x**2 / yq",
                "FAIL [line-search]",
            ),
            (
                "union = 1 - (1 - wa) * (1 - wb)",
                "union = sp.Max(wa, wb)",
                "FAIL [union]",
            ),
            (
                "bt = tens(mat(weight * b) @ mat(t))",
                "bt = tens(mat(keep * b) @ mat(t))",
                "FAIL [ring-step]",
            ),
            (
                "return KP * g_.multiply_elementwise(g_) * KP.T",
                "return KP * g_.multiply_elementwise(g_)",
                "FAIL [near-rotation]",
            ),
            (
                "return np.sqrt(k @ g_**2 @ k.T)",
                "return np.abs(g_) + 0 * k",
                "FAIL [near-lift]",
            ),
            (
                "return left + right",
                "return -left - right",
                "FAIL [occupied-gate]",
            ),
            (
                "return left + right",
                "return 2 * left",
                "FAIL [occupied-swap]",
            ),
            (
                "return sp.sqrt(sum(x_**2 for x_ in c_))",
                "return tail_max(c_)",
                "FAIL [tail-norm]",
            ),
            (
                "cross = fro(co_m) * fro(cv_n) + fro(cv_m) * fro(co_n)",
                "cross = 0.1 * fro(co_m) * fro(cv_n)",
                "FAIL [skip-bound]",
            ),
            (
                "return 1 - (1 - p) * (1 - q_)",
                "return p * q_",
                "FAIL [reach]",
            ),
            (
                "s_ia = np.where(kept, 1.0, draw.random((NV,)))",
                "s_ia = np.where(kept, 0.5, draw.random((NV,)))",
                "FAIL [reach-below]",
            ),
        ],
    ),
    (
        "lmp2_mask_certificate_sympy.py",
        10,
        [
            (
                "rQ = gv[2:, :] + Apq.T * tP",
                "rQ = gv[2:, :]",
                "FAIL [C1 Schur identity]",
            ),
            (
                "Sc2 = Aqq - Apq.T * App.inv() * Apq",
                "Sc2 = Aqq",
                "FAIL [C2 inverse block]",
            ),
            (
                "    m = 2 * np.eye(len(g)) - sw\n    t_ex = -np.linalg.solve(am, g)\n    e_ex",
                "    m = np.eye(len(g))\n    t_ex = -np.linalg.solve(am, g)\n    e_ex",
                "FAIL [C3 numeric]",
            ),
            (
                "    return 2 * (ev.min() - eo.max())",
                "    return 2 * (np.diag(fvv).min() - np.diag(foo).max())",
                "FAIL [C4 node above lambda_min]",
            ),
            (
                "ru, cu = quad(am, m, r, 1.0 * node(foo, fvv, eo, ev))",
                "ru, cu = quad(am, m, r, 1.5 * node(foo, fvv, eo, ev))",
                "FAIL [C5 enclosure]",
            ),
            (
                "    beta2 = nu / mu0 - alpha * alpha",
                "    beta2 = 0.0 * (nu / mu0 - alpha * alpha)",
                "FAIL [C5: lanczos form",
            ),
            (
                "        lb = x * x / y\n",
                "        lb = 2 * x\n",
                "FAIL [C6 lower bound]",
            ),
            (
                "    ub = (np.sqrt(e1) + np.sqrt(e2)) ** 2",
                "    ub = e1 + e2",
                "FAIL [C7 split bound]",
            ),
            (
                "    g_far2 = (\n        max(g_tot - np.sum(g[p] ** 2) - np.sum(g[near] ** 2), 0.0) if far.any() else 0.0\n    )",
                "    g_far2 = 0.0",
                "FAIL [C8: upper]",
            ),
            (
                "    r = g + h\n",
                "    r = g + np.where(p, h, 0.0)\n",
                "FAIL [C8: upper]",
            ),
            (
                "    if alpha - a <= 1e-14 * abs(alpha):",
                "    if False:",
                "FAIL [C8: one mode]",
            ),
            (
                "    return mu0 * (a + s) / (a * (alpha + s))",
                "    return mu0 * (a + s) / (alpha * (a + s) - beta2)",
                "FAIL [C9 cancellation]",
            ),
        ],
    ),
    (
        "lmp2_lambda_boys_sympy.py",
        25,
        [
            (
                "pair_grad = sum(4 * w * (X[p, p] - X[q, q]) * X[p, q]",
                "pair_grad = sum(w * (X[p, p] - X[q, q]) * X[p, q]",
                "S1: gradient",
            ),
            (
                "    return np.arctan2(b, a) / 4",
                "    return np.arctan2(-b, -a) / 4",
                "S2: maximum",
            ),
            (
                "for X, w in list(zip(Xm, (1.0, 1.0, 1.0))) + [(Fm, lam_v)]:",
                "for X, w in list(zip(Xm, (1.0, 1.0, 1.0))) + [(Fm, 0.0)]:",
                "S3: stationarity",
            ),
            (
                "    return sp.atan2(-Bb_, Ab_) / 4",
                "    return sp.atan2(Bb_, Ab_) / 4",
                "S4: Boys",
            ),
            (
                "2 * comm(diagm(A_), X) + comm(comm(eta",
                "comm(diagm(A_), X) + comm(comm(eta",
                "S5: Hessian",
            ),
            (
                "return to_mat(np.linalg.solve(-H, gamma_num(Xm, Fm, lam_v)[iu]))",
                "return to_mat(np.linalg.solve(H, gamma_num(Xm, Fm, lam_v)[iu]))",
                "S6: Newton",
            ),
        ],
    ),
    (
        "lmp2_combined_sympy.py",
        20,
        [
            (
                "schur_a = A_DD - A[np.ix_(D, K)]",
                "schur_a = A_DD + 0 * A[np.ix_(D, K)]",
                "P1: residual identity",
            ),
            (
                "g -= sum(fo[i, k] * T(k, j, a, b_) for k in range(no_s) if k != i)",
                "g -= 0",
                "P2: Jacobi",
            ),
            (
                "rhs = self.J[K] + self.B[np.ix_(K, D)] @ tau[D]",
                "rhs = self.J[K] - self.B[np.ix_(K, D)] @ tau[D]",
                "P3: exact when f_oo diagonal",
            ),
            (
                "                for X, w in [(X, 1.0) for X in R] + [(F, lam)]:",
                "                for X, w in [(X, 1.0) for X in R] + [(F, 0.0)]:",
                "P4: stationarity",
            ),
            (
                "4 * X3[p, q] * (X3[q, q] - X3[p, p])",
                "X3[p, q] * (X3[q, q] - X3[p, p])",
                "P4: gradient",
            ),
            (
                "md.J4, Uo, Uo, Uv, Uv",
                "md.J4, Uo, np.eye(md.no), Uv, Uv",
                "P6: rotational invariance",
            ),
        ],
    ),
    (
        "casci_slater_condon_phases_sympy.py",
        300,
        [
            (
                "e += gsym(p, p, q, q) - gsym(p, q, q, p)",
                "e += gsym(p, p, q, q) + gsym(p, q, q, p)",
                "FAIL n=",
            ),
            ("- gsym(a, p, p, i)", "", "FAIL n="),
            (
                "def hamiltonians_claim5(n, seed, exchange_sign=-1.0, quarter=0.25)",
                "def hamiltonians_claim5(n, seed, exchange_sign=1.0, quarter=0.25)",
                "FAIL claim 5 forms",
            ),
            (
                "f = hso + np.einsum(",
                "f = hso + 0.0 * np.einsum(",
                "FAIL claim 6 split",
            ),
            (
                "    return pa * pb * gsym(a, i, b, j)",
                "    return -pa * pb * gsym(a, i, b, j)",
                "FAIL claim 7",
            ),
        ],
    ),
    (
        "cc_adc2_singlets_sympy.py",
        10,
        [
            (
                "def adc2_m11(x, theta=THETA, xi_scale=-0.5)",
                "def adc2_m11(x, theta=THETA, xi_scale=-1.0)",
                "FAIL [m11-jacobian]",
            ),
            (
                "def k_prime(x, exchange=0.5)",
                "def k_prime(x, exchange=1.0)",
                "FAIL [m11-jacobian]",
            ),
            (
                "G_PAB = 0.5  # G = 1 - G_PAB P_ab",
                "G_PAB = 1.0  # G = 1 - G_PAB P_ab",
                "FAIL [spin-orbital-spectrum]",
            ),
            (
                "    return half + half.transpose(1, 0, 3, 2) if both_halves else half",
                "    return half",
                "FAIL [spin-orbital-spectrum]",
            ),
        ],
    ),
    (
        "cc_cc2_sympy.py",
        10,
        [
            (
                "    return t, 2.0 * t - t.transpose(0, 3, 2, 1)",
                "    return t, 1.0 * t - t.transpose(0, 3, 2, 1)",
                "FAIL [singles]",
            ),
            (
                '    s = s - np.einsum("Pli,la->Pia", big_m, t1)',
                '    s = s + np.einsum("Pli,la->Pia", big_m, t1)',
                "FAIL [singles]",
            ),
            (
                "    energy += 2.0 * (m @ m)",
                "    energy += 1.0 * (m @ m)",
                "FAIL [energy]",
            ),
            (
                '    b_ai = b_ai - np.einsum("Pki,ka->Pia", B_OO, t1)\n',
                "",
                "FAIL [doubles]",
            ),
        ],
    ),
    (
        "cc_ccsd_eom_brute_force_sympy.py",
        60,
        [
            (
                "r += 0.5 * (\n",
                "r += 1.0 * (\n",
                "FAIL [ccd-residual]",
            ),
            (
                "def ccsd_r(t1, t2, wmbej_t2=0.5)",
                "def ccsd_r(t1, t2, wmbej_t2=1.0)",
                "FAIL [ccsd-residual]",
            ),
            (
                "def ccsd_energy(t1, t2, quarter_t1=0.5)",
                "def ccsd_energy(t1, t2, quarter_t1=0.25)",
                "FAIL [ccsd-energy]",
            ),
            (
                "def cs_energy(t1s, t2s, exchange=1.0)",
                "def cs_energy(t1s, t2s, exchange=0.0)",
                "FAIL [spin-adaptation]",
            ),
            (
                "hsd = basis @ hbar @ basis.T - e_cc * np.eye(n)",
                "hsd = basis @ hbar @ basis.T + e_cc * np.eye(n)",
                "FAIL [eom-jacobian]",
            ),
            (
                "def claim_cis(coulomb=2.0)",
                "def claim_cis(coulomb=1.0)",
                "FAIL [cis-limit]",
            ),
            (
                "+ 0.5 * ((r2 - r2.transpose(0, 1, 3, 2)) ** 2).sum()",
                "+ 1.0 * ((r2 - r2.transpose(0, 1, 3, 2)) ** 2).sum()",
                "FAIL [spin-norm]",
            ),
            (
                "    return x + x.transpose(1, 0, 3, 2)  # P(ij)(ab)",
                "    return 2 * x  # P(ij)(ab)",
                "FAIL [rccsd-factorization]",
            ),
            (
                "def rccsd_r(t1, t2, wvovo_t2=-0.5):",
                "def rccsd_r(t1, t2, wvovo_t2=0.5):",
                "FAIL [rccsd-factorization]",
            ),
            (
                "def eom_sigma(r1, r2, t1, t2, g, im, ladder_half=0.5):",
                "def eom_sigma(r1, r2, t1, t2, g, im, ladder_half=1.0):",
                "FAIL [eom-closed-shell]",
            ),
            (
                "def claim_bch_termination(last=5):",
                "def claim_bch_termination(last=4):",
                "FAIL [bch-termination]",
            ),
        ],
    ),
    (
        "ci_rdm_casscf_gradient_sympy.py",
        30,
        [
            (
                "def generalized_fock(c, gam, big, core_factor=2.0, k_active=0.5)",
                "def generalized_fock(c, gam, big, core_factor=1.0, k_active=0.5)",
                "FAIL [casscf-gradient]",
            ),
            (
                "def generalized_fock(c, gam, big, core_factor=2.0, k_active=0.5)",
                "def generalized_fock(c, gam, big, core_factor=2.0, k_active=0.0)",
                "FAIL [casscf-gradient]",
            ),
            ("def rdms(c, swap=False)", "def rdms(c, swap=True)", "FAIL [rdm-energy]"),
            (
                "        + 2.0 * c1 * c2 * g_act[0, 1, 0, 1]",
                "        + 1.0 * c1 * c2 * g_act[0, 1, 0, 1]",
                "FAIL [rdm-two-config]",
            ),
            (
                "def ah_hessian_product(c, gam, big, x, commutator=0.5)",
                "def ah_hessian_product(c, gam, big, x, commutator=0.0)",
                "FAIL [ah-hessian]",
            ),
            (
                "    dfa = fa @ x - x @ fa + c.T @ (ja - 0.5 * ka) @ c",
                "    dfa = fa @ x - x @ fa",
                "FAIL [ah-frame-derivative]",
            ),
            (
                "def claim_relaxed_hessian(ci_response=1.0)",
                "def claim_relaxed_hessian(ci_response=0.0)",
                "FAIL [relaxed-hessian]",
            ),
            (
                "def claim_sigma(h_eff, g_act, hm, half=0.5)",
                "def claim_sigma(h_eff, g_act, hm, half=1.0)",
                "FAIL [sigma-split]",
            ),
        ],
    ),
    (
        "cc_triples_weights_and_linlccd_spin_adaptation_sympy.py",
        15,
        [
            ("SO_DIVISOR = 6.0", "SO_DIVISOR = 36.0", "[FAIL] claim 4"),
            ("4.0 * Wf", "2.0 * Wf", "[FAIL] claim 4b"),
            ('"jbkc,ia->ijkabc"', '"jckb,ia->ijkabc"', "[FAIL] claim 4b"),
            (
                "iajb * (2.0 * T - T.transpose(0, 3, 2, 1))",
                "iajb * (T - T.transpose(0, 3, 2, 1))",
                "[FAIL] claim 6",
            ),
            (
                "[[w[a, b, c, d] - w[a, b, d, c] for (c, d) in v_lt]",
                "[[w[a, b, c, d] + w[a, b, d, c] for (c, d) in v_lt]",
                "[FAIL] claim 8",
            ),
            (
                "2.0 * x - x.transpose(1, 0, 2, 3)",
                "2.0 * x - x",
                "[FAIL] claim 9",
            ),
            (
                "weight = 1.0 if i == j else 2.0",
                "weight = 1.0",
                "[FAIL] claim 10",
            ),
            (
                "v = v - np.array([[g[j, a - a0, i, c]",
                "v = v + np.array([[g[j, a - a0, i, c]",
                "[FAIL] claim 11",
            ),
        ],
    ),
    (
        "fno_mp2_sympy.py",
        15,
        [
            (
                "EXCHANGE = 1.0  # density",
                "EXCHANGE = 0.0  # density",
                "FAIL [claim 2 density]",
            ),
            (
                "SEMICANONICAL = True",
                "SEMICANONICAL = False",
                "FAIL [claim 3 exact limit]",
            ),
            ("ENERGY_EXCHANGE = 1.0", "ENERGY_EXCHANGE = 0.0", "FAIL [claim 2 energy]"),
        ],
    ),
    (
        "cc_uccsd_spin_blocks_sympy.py",
        15,
        [
            ("W_AAB = 0.5", "W_AAB = 1.0 / 6.0", "[FAIL] claim 2"),
            (
                "            return -self.t2ab[iq, ir].T",
                "            return self.t2ab[iq, ir].T",
                "[FAIL] claim 2",
            ),
            (
                "- x * 0.25 * np.einsum(",
                "- 0.0 * 0.25 * np.einsum(",
                "[FAIL] claim 3",
            ),
        ],
    ),
    (
        "gw_self_energy_sympy.py",
        30,
        [
            ("Pi_u = 2 * b**2", "Pi_u = 1 * b**2", "[FAIL] unrestricted"),
            (
                "0.5j * (cauchy(x1) - cauchy(1 / x1))",
                "0.5j * (cauchy(x1) + cauchy(1 / x1))",
                "[FAIL] product rule",
            ),
        ],
    ),
    (
        "gw_contour_deformation_sympy.py",
        10,
        [
            ("R_OCC_SIGN = -1", "R_OCC_SIGN = +1", "FAIL [CD1]"),
            ("PREF_CLOSED = 4", "PREF_CLOSED = 2", "FAIL [CD2]"),
        ],
    ),
    (
        "gw_hybrid_vmf_sympy.py",
        15,
        [
            (
                "- 0.5 * c_x * k_of(eri, D)",
                "- c_x * k_of(eri, D)",
                "FAIL [H1]",
            ),
            ("shift = Sx - v_mf", "shift = Sx - vsl", "FAIL [H2]"),
        ],
    ),
    (
        "bse_full_sympy.py",
        10,
        [
            (
                "b_mat[ia, jb] = 2.0 * coul_x - screened(i, b_loc, a_loc, j)",
                "b_mat[ia, jb] = 1.0 * coul_x - screened(i, b_loc, a_loc, j)",
                "FAIL [N1]",
            ),
            (
                "b_mat[ia, jb] = 2.0 * coul_x - screened(i, b_loc, a_loc, j)",
                "b_mat[ia, jb] = 2.0 * coul_x + screened(i, b_loc, a_loc, j)",
                "FAIL [N1]",
            ),
            (
                "m = amb_sqrt @ (a_mat + b_mat) @ amb_sqrt",
                "m = amb_sqrt @ (a_mat - b_mat) @ amb_sqrt",
                "FAIL [N1]",
            ),
            (
                "xpy = (amb_sqrt @ z) / np.sqrt(omega)",
                "xpy = (amb_sqrt @ z) / omega",
                "FAIL [N3]",
            ),
        ],
    ),
    (
        "gw_bse_rpax_sympy.py",
        30,
        [
            (
                "apb[ia, jb] = 4.0 * coul - w_abij - w_ibaj",
                "apb[ia, jb] = 2.0 * coul - w_abij - w_ibaj",
                "FAIL [R1]",
            ),
            (
                "amb[ia, jb] = w_ibaj - w_abij",
                "amb[ia, jb] = w_abij - w_ibaj",
                "FAIL [R1]",
            ),
            (
                "a_bse[ia, jb] = 2.0 * coul - scr",
                "a_bse[ia, jb] = 1.0 * coul - scr",
                "FAIL [B1]",
            ),
            (
                "mu_x = SQRT2 * float(xv @ r_ia)",
                "mu_x = float(xv @ r_ia)",
                "FAIL [B3]",
            ),
        ],
    ),
    (
        "gw_ucohsex_sympy.py",
        30,
        [
            (
                "pi_a = pi_spin(b_a, eps_a, nocc_a, 2.0)",
                "pi_a = pi_spin(b_a, eps_a, nocc_a, 4.0)",
                "FAIL [U1]",
            ),
            (
                "occ = range(nocc_of[spin])",
                "occ = range(nocc_of[1 - spin])",
                "FAIL [U1]",
            ),
            (
                "on_occupied_side = (z - eps_q).real > 0",
                "on_occupied_side = True",
                "FAIL [U2]",
            ),
            (
                "return 2.0 * (bov * (gaps",
                "return 4.0 * (bov * (gaps",
                "FAIL [U3]",
            ),
            (
                "w_d = u0.T @ np.linalg.inv(eps_mat) @ u0 - np.eye(M)",
                "w_d = u0.T @ np.linalg.inv(eps_mat) @ u0",
                "FAIL [U3]",
            ),
        ],
    ),
    (
        "gw_evgw_sympy.py",
        15,
        [
            (
                "eps_prop = [eps_qp[m] for m in (OCC, VIR)]",
                "eps_prop = list(EPS_MF)",
                "[FAIL] EV2",
            ),
            (
                "eps_qp = [EPS_MF[m] for m in (OCC, VIR)]",
                'eps_qp = [EPS_MF[m] + mpf("0.01") for m in (OCC, VIR)]',
                "[FAIL] EV1",
            ),
            (
                "om, s = one_pair_pole(eps_qp[VIR] - eps_qp[OCC])",
                "om, s = one_pair_pole(EPS_MF[VIR] - EPS_MF[OCC])",
                "[FAIL] EV3",
            ),
        ],
    ),
    (
        "rpa_response_modes_sympy.py",
        15,
        [
            (
                "return bare - 16.0 * w @ np.linalg.solve(eps, w.T), eps, w, bare",
                "return bare - 4.0 * w @ np.linalg.solve(eps, w.T), eps, w, bare",
                "FAIL [M1]",
            ),
            (
                "out -= np.outer(s, s) / lam[k]",
                "out += np.outer(s, s) / lam[k]",
                "FAIL [M2]",
            ),
            (
                "return bare - 4.0 * w_t @ np.linalg.solve(eps, w_t.T), w_t, eps",
                "return bare - 16.0 * w_t @ np.linalg.solve(eps, w_t.T), w_t, eps",
                "FAIL [M4]",
            ),
            (
                "return gaps / (u * u + gaps * gaps)",
                "return 1.0 / (u * u + gaps * gaps)",
                "FAIL [M5]",
            ),
        ],
    ),
    (
        "cosmo_sympy.py",
        20,
        [
            (
                'return np.einsum("k,kmn->mn", q, m)',
                'return 0.5 * np.einsum("k,kmn->mn", q, m)',
                "FAIL C2 Tr[V dP]",
            ),
            (
                "return (eps - 1) / (eps + sp.Rational(1, 2))",
                "return (eps - 1) / eps",
                "FAIL C3 f = Kirkwood",
            ),
            (
                "return xk * xl / np.sqrt(xk * xk + xl * xl)",
                "return xk * xl / (xk + xl)",
                "FAIL C4 Gaussian S",
            ),
        ],
    ),
    (
        "mp2_f12_sympy.py",
        15,
        [
            (
                "C_SINGLET = sp.Rational(1, 2)  # Kato",
                "C_SINGLET = sp.Rational(1, 4)  # Kato",
                "FAIL [cusp]",
            ),
            (
                "KERNEL_F2_EXPONENT = 2  #",
                "KERNEL_F2_EXPONENT = 1  #",
                "FAIL [kernels]",
            ),
            (
                "COMMUTATOR_COEFF = sp.Rational(1, 2)  # commutator",
                "COMMUTATOR_COEFF = sp.Rational(1, 4)  # commutator",
                "FAIL [commutator]",
            ),
            ("SPIN_FACTOR = 2.0  #", "SPIN_FACTOR = 1.0  #", "FAIL [spin]"),
            (
                "REMOVE_OCC_CABS = True  #",
                "REMOVE_OCC_CABS = False  #",
                "FAIL [Q-projector]",
            ),
            ("B_IV_SIGN = 1.0  #", "B_IV_SIGN = -1.0  #", "FAIL [3C-vs-dense]"),
            ("B_TAU_COEFF = 1.0  #", "B_TAU_COEFF = 0.5  #", "FAIL [b-identity]"),
            ("SINGLES_FACTOR = 2.0  #", "SINGLES_FACTOR = 1.0  #", "FAIL [singles]"),
            ("ROBUST_LAST = 1.0  #", "ROBUST_LAST = 0.0  #", "FAIL [df-robust]"),
            ("COUPLING2_SIGN = -1.0  #", "COUPLING2_SIGN = 1.0  #", "FAIL [coupling2]"),
            ("GAUSS_DELTA_ZETA = 1  #", "GAUSS_DELTA_ZETA = 2  #", "FAIL [cgtg]"),
        ],
    ),
    (
        "external_potential_sympy.py",
        20,
        [
            (
                "f2 = -gp * (2.0 / (width * width) + 2.0 / (r * r)) + 2.0 * g / (r * r * r)",
                "f2 = -gp * (1.0 / (width * width) + 2.0 / (r * r)) + 2.0 * g / (r * r * r)",
                "FAIL E2 smeared_radial_derivs",
            ),
            ("    return +1\n", "    return -1\n", "FAIL E4 field origin"),
            (
                "grad[a, c] = (energy_of(cp) - energy_of(cm)) / (2.0 * h)",
                "grad[a, c] = (energy_of(cp) - energy_of(cm)) / h",
                "FAIL E5 FD field-density",
            ),
        ],
    ),
    (
        "qmmm_boundary_sympy.py",
        30,
        [
            (
                "full[q_full] += (1.0 - g) * d",
                "full[q_full] += g * d",
                "FAIL Q3 full_gradient",
            ),
            ("full[m1] -= 0.5 * f", "full[m1] -= 1.0 * f", "FAIL Q3 full_gradient"),
            ("qb = 2 * q0", "qb = q0", "FAIL Q2 RCD conserves"),
            (
                "qm_mm_coul = 0.0  # the embedding holds it",
                "qm_mm_coul = 1.0  # the embedding holds it",
                "FAIL Q5 additive MM terms",
            ),
        ],
    ),
    (
        "thole_polarizable_sympy.py",
        60,
        [
            (
                "g[k] += -1.0 * d_dot_dr",
                "g[k] += -0.5 * d_dot_dr",
                "FAIL T3 site and charge",
            ),
            (
                'return -np.einsum("ic,icmn->mn", mu, f_ints)',
                'return -0.5 * np.einsum("ic,icmn->mn", mu, f_ints)',
                "FAIL T4 dE/dD",
            ),
            (
                "return lam3, lam3 - v * v * v / 6 * e",
                "return lam3, lam3 - v * v * v / 2 * e",
                "FAIL T1 lam5",
            ),
            (
                "        * z ** sp.Rational(5, 4)\n",
                "        * z ** sp.Rational(3, 4)\n",
                "FAIL T6 norm_int_p",
            ),
        ],
    ),
    (
        "atomic_charges_sympy.py",
        60,
        [
            (
                "    m = s_half @ d @ s_half\n",
                "    m = s @ d @ s\n",
                "FAIL A1 Mulliken and Lowdin",
            ),
            (
                "rhs = np.append(r.T @ v, q_total)\n    return np.linalg.solve(mat, rhs)[:n]",
                "rhs = np.append(r.T @ v, 0.0)\n    return np.linalg.solve(mat, rhs)[:n]",
                "FAIL A3 CHELPG",
            ),
            (
                "mat[k, k] += a / np.sqrt(q[k] * q[k] + b * b)",
                "mat[k, k] += a / (2 * np.sqrt(q[k] * q[k] + b * b))",
                "FAIL A4 RESP",
            ),
            (
                "scale = nelec / n_e.sum() if",
                "scale = 1.0 if",
                "FAIL A2 Becke and Hirshfeld",
            ),
        ],
    ),
    (
        "pcm_ief_sympy.py",
        150,
        [
            (
                "z8 = y8 - p8 * A8 * dty8",
                "z8 = y8 + p8 * A8 * dty8",
                "[FAIL] 8 response gradient",
            ),
            (
                "np.fill_diagonal(D, -xi * np.sqrt(2 / np.pi) / (2 * rad))",
                "np.fill_diagonal(D, -xi * np.sqrt(2 / np.pi) / rad)",
                "[FAIL] 7 sphere",
            ),
            ("d_kern = -R * (1 - c)", "d_kern = +R * (1 - c)", "[FAIL] 1 D kernel"),
            (
                "d_l = sp.simplify(-s_l / (2 * R))",
                "d_l = sp.simplify(-s_l / R)",
                "[FAIL] 2 S_l",
            ),
            (
                "R_l = -f * (1 - D_l / (2 * sp.pi))",
                "R_l = -f * (1 + D_l / (2 * sp.pi))",
                "[FAIL] 3 IEF channel",
            ),
            (
                "K1, R1 = k_r(1, Dm)",
                "K1, R1 = k_r(sp.Rational(77, 79), Dm)",
                "[FAIL] 4 f=1",
            ),
            (
                "q_sym = (q_raw + Rf.T * (Kf.T).inv() * v) / 2",
                "q_sym = (q_raw + (Kf.T).inv() * Rf.T * v) / 2",
                "[FAIL] 5 E(q_sym)",
            ),
            ("qv = Qsym * vD", "qv = Qm * vD", "[FAIL] 6 dE/dD"),
            (
                "+ 2.0 * c * xi9**3 * ex / rr",
                "+ c * xi9**3 * ex / rr",
                "[FAIL] 9 GaussianSmeared",
            ),
        ],
    ),
    (
        "pbc_force_sympy.py",
        120,
        [
            (
                "two_e_pref=8.0,",
                "two_e_pref=4.0,",
                "[FAIL] (claim force-fixed-density)",
            ),
            (
                "def analytic_stress(pos, das, volume_term=True):",
                "def analytic_stress(pos, das, volume_term=False):",
                "[FAIL] (claim stress-fixed-density)",
            ),
            (
                "z_half=0.5,",
                "z_half=1.0,",
                "[FAIL] (claim force-fixed-density)",
            ),
            (
                "lr_nucleus=True)",
                "lr_nucleus=False)",
                "[FAIL] (claim force-fixed-density)",
            ),
            (
                "elif kept_dropped and keep[i] != keep[j]:",
                "elif False:",
                "[FAIL] (claim rsgdf-fit-derivative)",
            ),
        ],
    ),
    (
        "pbc_ewald_pairft_stress_sympy.py",
        60,
        [
            (
                "kp = -k * (1 / (4 * omega**2) + 1 / g2)",
                "kp = -k * (1 / (4 * omega**2))",
                "[FAIL] S5 Ewald strain",
            ),
            (
                "e_g0 = -math.pi * sum(q) ** 2 / (2 * vol * omega**2)",
                "e_g0 = -math.pi * sum(q) ** 2 / (vol * omega**2)",
                "[FAIL] S1 charged triclinic toy",
            ),
            (
                "vm = -2.0 * ewald(sc,",
                "vm = -1.0 * ewald(sc,",
                "[FAIL] S1 simple-cubic",
            ),
            (
                "grad[m][c] += -4.0 * math.pi / vol",
                "grad[m][c] += 4.0 * math.pi / vol",
                "[FAIL] S1 Ewald gradient",
            ),
            (
                "* mp.exp(-1j * Gv * Pv)",
                "* mp.exp(1j * Gv * Pv)",
                "[FAIL] S2 MD expansion",
            ),
            (
                "dE = -sp.Rational(1, 4) * vm",
                "dE = -sp.Rational(1, 2) * vm",
                "[FAIL] S4 Delta E",
            ),
            (
                "return math.pi / (w * w * det3(lat)) - math.fsum(acc)",
                "return -math.fsum(acc)",
                "[FAIL] S4 v_M^LR",
            ),
        ],
    ),
    (
        "pbc_rsgdf_sympy.py",
        60,
        [
            (
                "(g2 <= gcut * gcut) & (first > 0)",
                "(g2 <= gcut * gcut) & (g2 > 0)",
                "[FAIL] (claim auto-omega-gcount)",
            ),
            (
                "j3_split = j3_split - g0",
                "j3_split = j3_split + 0 * g0",
                "[FAIL] (claim split-j3)",
            ),
            (
                "w = evecs[:, keep] / np.sqrt(evals[keep])",
                "w = evecs[:, keep] / evals[keep]",
                "[FAIL] (claim fit-trivial)",
            ),
        ],
    ),
    (
        "pbc_kpoint_corr_sympy.py",
        60,
        [
            (
                "np.conj(bloch_pair(kp, kv)),",
                "bloch_pair(kp, kv),",
                "[FAIL] (claim krsgdf-block-diagonal)",
            ),
            (
                "np.conj(x), x, 4 * math.pi / kv**2",
                "x, x, 4 * math.pi / kv**2",
                "[FAIL] (claim krsgdf-block-diagonal)",
            ),
            (
                "km[k] += mad * madelung_scale",
                "km[k] += mad * madelung_scale / NK",
                "[FAIL] (claim krhf-supercell)",
            ),
            (
                "def kmesh_jk(dms, madelung_scale=1.0, kernel_at_g=False):",
                "def kmesh_jk(dms, madelung_scale=1.0, kernel_at_g=True):",
                "[FAIL] (claim krhf-supercell)",
            ),
            (
                "kb = (ki + kj - ka) % NK",
                "kb = (ki - kj + ka) % NK",
                "[FAIL] (claim kmp2-supercell)",
            ),
            (
                "pi_q = (4.0 / NK) *",
                "pi_q = (4.0) *",
                "[FAIL] (claim kdrpa-supercell)",
            ),
        ],
    ),
    (
        "pbc_xc_sympy.py",
        120,
        [
            (
                "    centre = r\n",
                "    centre = Fr(0)\n",
                "[FAIL] (claim cell-integral)",
            ),
            (
                "size_slope = 1 - 2 * ac * mu",
                "size_slope = 1",
                "[FAIL] (claim weight-derivative)",
            ),
            (
                "2 * ker[3] * grad[0] + ker[4] * grad[1],",
                "2 * ker[3] * grad[0],",
                "[FAIL] (claim vxc-bloch)",
            ),
            (
                "x3[homes[g]] -= a_pt[g].sum(axis=0)",
                "x3[homes[g]] += a_pt[g].sum(axis=0)",
                "[FAIL] (claim xc-force)",
            ),
            (
                "fold[home] -= wrl * dw.sum(axis=0)",
                "fold[home] -= 0 * dw.sum(axis=0)",
                "[FAIL] (claim xc-force)",
            ),
            (
                "anch.append(POS[home])",
                "anch.append(r)",
                "[FAIL] (claim xc-strain)",
            ),
            (
                "volume_response = np.eye(3)",
                "volume_response = 0 * np.eye(3)",
                "[FAIL] (claim xc-strain)",
            ),
            (
                "(d1[k, i].conj() * (0.5 * wts * vt[s]))",
                "(d1[k, i].conj() * (wts * vt[s]))",
                "[FAIL] (claim mgga-vxc-bloch)",
            ),
            (
                "+= -1 / NK * wts * vt[s] * t[mu].real",
                "+= -2 / NK * wts * vt[s] * t[mu].real",
                "[FAIL] (claim mgga-force)",
            ),
            (
                "+= 1 / NK * np.sum(wts * vt[s] * t.sum(0).real)",
                "+= 2 / NK * np.sum(wts * vt[s] * t.sum(0).real)",
                "[FAIL] (claim mgga-strain)",
            ),
        ],
    ),
    (
        "pbc_rsh_sympy.py",
        300,
        [
            (
                "math.pi / (w**2 * vol(lat)) - (erfc(w * r) / r).sum()",
                "-(erfc(w * r) / r).sum()",
                "[FAIL] (claim rsh-probe)",
            ),
            (
                "    mad_lat = supercell(LAT)\n",
                "    mad_lat = LAT\n",
                "[FAIL] (claim rsh-supercell)",
            ),
            (
                "out = np.eye(3) * e.sum() + 2 * np.einsum",
                "out = 2 * np.einsum",
                "[FAIL] (claim rsh-madelung-strain)",
            ),
            (
                "f = csr + (clr - csr) * np.exp(-k2 / (4 * w**2))",
                "f = clr + (csr - clr) * np.exp(-k2 / (4 * w**2))",
                "[FAIL] (claim rsh-force)",
            ),
            (
                "slope = -v / k2 + 4 * math.pi / k2 * fslope",
                "slope = -v / k2",
                "[FAIL] (claim rsh-strain)",
            ),
        ],
    ),
    (
        "pbc_kro_fock_sympy.py",
        60,
        [
            (
                "f = f + h(po) @ fb @ pc",
                "f = f + h(po) @ fa @ pc",
                "[FAIL] (claim kro-blocks)",
            ),
            (
                "h(pv) @ fc @ pv) * half",
                "2 * h(pv) @ fc @ pv) * half",
                "[FAIL] (claim kro-blocks)",
            ),
            (
                "w = da @ fa @ da + da @ fb @ db",
                "w = da @ fa @ da + db @ fb @ db",
                "[FAIL] (claim kro-overlap)",
            ),
            (
                "levels = sorted((e, k, i) for",
                "levels = sorted((i, k, i) for",
                "[FAIL] (claim kro-fixed-point)",
            ),
        ],
    ),
    (
        "pbc_ecp_sympy.py",
        300,
        [
            (
                "centre = -(bra + ket)",
                "centre = bra + ket",
                "[FAIL] (claim ecp-force)",
            ),
            (
                "p[ROWS[:, 1]] + l)",
                "p[ROWS[:, 1]])",
                "[FAIL] (claim ecp-strain)",
            ),
            (
                "phases = [np.exp(2j",
                "phases = [np.exp(-2j",
                "[FAIL] (claim ecp-weight)",
            ),
            (
                "(2 * l + 1) * f * env",
                "f * env",
                "[FAIL] (claim ecp-kernel)",
            ),
            (
                "envelope = radial_k(al, be, ze, ra, rb)",
                "envelope = al * be / (al + be) * (ra + rb) ** 2",
                "[FAIL] (claim ecp-screen)",
            ),
        ],
    ),
    (
        "pbc_rsgdf_options_sympy.py",
        300,
        [
            (
                "s = pair_ft(obs, obs, zero, kp) - pair_ft(os, os, zero, kp)",
                "s = pair_ft(obs, obs, zero, kp)",
                "[FAIL] (claim split-tensors)",
            ),
            (
                "sr_three(obs, oc, ac) + sr_three(oc, os, ac)\n    j2",
                "sr_three(obs, oc, ac) + sr_three(obs, os, ac)\n    j2",
                "[FAIL] (claim split-tensors)",
            ),
            (
                "v_sr = -full * np.expm1(-k2 / (4 * OMEGA**2))",
                "g2 = ((kv - q @ RECIP) ** 2).sum(1) + 1e-9; v_sr = -4 * np.pi / g2 / VOLUME * np.expm1(-g2 / (4 * OMEGA**2))",
                "[FAIL] (claim split-tensors)",
            ),
            (
                "return e, f * libint(ll, e, c)",
                "return e, libint(ll, e, c)",
                "[FAIL] (claim split-factor)",
            ),
            (
                "off = long[q] / single[q] * np.sqrt(norm2(ll, exps, single) / s_k)",
                "off = long[q] / single[q]",
                "[FAIL] (claim rotation-map)",
            ),
        ],
    ),
    (
        "pbc_rsgdf_strain_sympy.py",
        300,
        [
            (
                "d_sr = -w_sr / k2 + w_lr / (4 * OMEGA**2)",
                "d_sr = 0 * k2",
                "[FAIL] (claim fit-strain)",
            ),
            (
                "metric_volume = 1.0",
                "metric_volume = 0.0",
                "[FAIL] (claim fit-strain)",
            ),
            (
                "lo[i, j] = (f[i] - f[j]) / (s[i] - s[j])",
                "lo[i, j] = 0.0",
                "[FAIL] (claim fit-derivative)",
            ),
            (
                "smooth_volume = 1.0",
                "smooth_volume = 0.0",
                "[FAIL] (claim fit-strain)",
            ),
            (
                "ket_vec = cb[image] - cc[it]",
                "ket_vec = atoms[sb[0]] - cc[it]",
                "[FAIL] (claim fit-strain)",
            ),
        ],
    ),
    (
        "dft_becke_weight_grad_sympy.py",
        120,
        [
            (
                "* (1 - 2 * ac * mu_ij) / 2",
                "* (1 - 2 * ac * mu_ij)",
                "[FAIL] 5. becke_weights_and_grad assembly",
            ),
            (
                "/ (rJ * Rij) + mu_ij / Rij**2 * vij[k])",
                "/ (rJ * Rij) - mu_ij / Rij**2 * vij[k])",
                "[FAIL] 5. becke_weights_and_grad assembly",
            ),
            (
                "w_cheb = (math.pi / np1) * math.sin(theta)",
                "w_cheb = (math.pi / np1) * math.sin(theta) ** 2",
                "[FAIL] 6. radial: 75-point",
            ),
        ],
    ),
    (
        "dft_vxc_matrix_elements_sympy.py",
        750,
        [
            ("sp.Rational(1, 2) * vt * DCHI_N", "vt * DCHI_N", "[FAIL] numeric closed"),
            (
                "2 * vss * gs[b] + d[3] * gc[b]",
                "2 * vss * gs[b] + 2 * d[3] * gc[b]",
                "[FAIL] numeric polarized alpha",
            ),
            (
                "def closed_code(m, n, gga_fac=2, tau_fac=sp.Rational(1, 2)):",
                "def closed_code(m, n, gga_fac=1, tau_fac=sp.Rational(1, 2)):",
                "[FAIL] closed: V_mn",
            ),
        ],
    ),
    (
        "dft_fxc_kernel_sympy.py",
        30,
        [
            ("st[2 * c + t_]", "st[3 * t_ + c]", "[FAIL] 5. numeric: linearize_point"),
            (
                "2 * vs[0] * da[c] + vs[1] * db[c]",
                "vs[0] * da[c] + vs[1] * db[c]",
                "[FAIL] 5. numeric: linearize_point",
            ),
            (
                "w_a = [2 * dv_sig_aa * ga[b] + c * dv_sig_ab * gb[b] for b in AX]",
                "w_a = [dv_sig_aa * ga[b] + c * dv_sig_ab * gb[b] for b in AX]",
                "[FAIL] 3. w^a == d G^a / dt",
            ),
        ],
    ),
    (
        "dft_mgga_tau_gradient_sympy.py",
        40,
        [
            (
                "c = [2 * vs * grad_rho[b] for b in AX]",
                "c = [vs * grad_rho[b] for b in AX]",
                "[FAIL] 4. -2 (gga_ao_partials",
            ),
            ("        hess_col = 2 * (", "        hess_col = (", "[FAIL] 5. hess_col"),
        ],
    ),
    (
        "dft_vv10_potential_sympy.py",
        20,
        [
            (
                "    dk_dr = kap(i) / 6",
                "    dk_dr = kap(i) / 3",
                "[FAIL] W_i vrho_i, W_i vsig_i",
            ),
            (
                "    vsig = fac * wv * dw0_dg",
                "    vsig = fac * u * dw0_dg",
                "[FAIL] W_i vrho_i, W_i vsig_i",
            ),
        ],
    ),
    (
        "ks_fixed_grid_hessian_sympy.py",
        700,
        [
            (
                'coef = two_out * w * (k["rs"] * rho1 + 2 * k["ss"] * gg1)',
                'coef = two_out * w * (k["rs"] * rho1 + k["ss"] * gg1)',
                "[FAIL] 6. weights_response",
            ),
            (
                "+ self.d1[m][a] * self.d1[n][c]",
                "- self.d1[m][a] * self.d1[n][c]",
                "[FAIL] 9. first_order_fock",
            ),
        ],
    ),
    (
        "uks_xc_hessian_sympy.py",
        1800,
        [
            (
                "2 * dot(g[0], g1[0]),",
                "dot(g[0], g1[0]),",
                "[FAIL] 5. V1^s[D1^a, D1^b]",
            ),
            (
                "+ k.d1[3] * g1[t][c]",
                "- k.d1[3] * g1[t][c]",
                "[FAIL] 5. V1^s[D1^a, D1^b]",
            ),
        ],
    ),
    (
        "dft_hybrid_rsh_sympy.py",
        10,
        [
            ("return alpha + beta, alpha", "return alpha, alpha + beta", "[FAIL] C1"),
            (
                "return h + j - 0.5 * k_total(d, mix)",
                "return h + j - 0.25 * k_total(d, mix)",
                "[FAIL] B5",
            ),
            (
                "return h + j - k_total(ds, mix)",
                "return h + j - 0.5 * k_total(ds, mix)",
                "[FAIL] B5",
            ),
            (
                "return c_sr * k_of(eri_erfc, d) + c_lr * k_of(eri_erf, d)",
                "return c_sr * k_of(eri_erf, d) + c_lr * k_of(eri_erfc, d)",
                "[FAIL] B3",
            ),
            (
                "return 0.5 * np.sum(d * (h + f))",
                "return np.sum(d * (h + f))",
                "[FAIL] B4",
            ),
        ],
    ),
    (
        "tddft_pcm_sympy.py",
        10,
        [
            ("    return 0.5 * (q + q.T)\n", "    return q\n", "[FAIL] P4a"),
            (
                'return 2.0 if spin == "singlet" else 0.0',
                'return 1.0 if spin == "singlet" else 0.0',
                "[FAIL] P4b",
            ),
            (
                'return 2.0 if spin == "singlet" else 0.0',
                'return 2.0 if spin == "singlet" else 2.0',
                "[FAIL] P2",
            ),
            (
                "np.block([[li.T @ q @ lj for lj in ls] for li in ls])",
                "np.block([[li.T @ q @ lj if li is lj else 0 * (li.T @ q @ lj) for lj in ls] for li in ls])",
                "[FAIL] P5",
            ),
        ],
    ),
    (
        "srsh_sympy.py",
        10,
        [
            (
                "    return [alpha + beta, -beta, omega]\n",
                "    return [alpha + beta, beta, omega]\n",
                "[FAIL] S1",
            ),
            (
                "    return (1 - a) * e_pbe - b * e_sr\n",
                "    return (1 - a) * e_pbe\n",
                "[FAIL] S2",
            ),
            (
                "    values = list(applied) if applied is not None else list(DEFAULTS)\n",
                "    values = list(DEFAULTS)\n",
                "[FAIL] S4",
            ),
        ],
    ),
    (
        "rt_tddft_sympy.py",
        10,
        [
            ("KQ_SIGN = 1  #", "KQ_SIGN = -1  #", "FAIL [C2]"),
            ("KQ_KEPT = 1  #", "KQ_KEPT = 0  #", "FAIL [C7]"),
            ("MIDPOINT = True  #", "MIDPOINT = False  #", "FAIL [C4]"),
        ],
    ),
    (
        "tddft_response_sympy.py",
        10,
        [
            (
                'return 2.0 if spin == "singlet" else 0.0',
                'return 1.0 if spin == "singlet" else 0.0',
                "[FAIL] B1",
            ),
            ('s = 1.0 if spin == "singlet" else -1.0', "s = 1.0", "[FAIL] B1"),
            ("kov4.transpose(0, 3, 2, 1)", "kov4.transpose(0, 1, 2, 3)", "[FAIL] B1"),
            ("xpy = t_half @ z / np.sqrt(w)", "xpy = t_half @ z / w", "[FAIL] B4"),
            ("tdip = np.sqrt(2.0) * np.einsum", "tdip = np.einsum", "[FAIL] B2"),
            ("a[:da, da:] = cross", "a[:da, da:] = 0.0 * cross", "[FAIL] B5"),
            (
                "cross = 2.0 * np.trace(xa.T @ o[:na, :nb]",
                "cross = 1.0 * np.trace(xa.T @ o[:na, :nb]",
                "[FAIL] D2",
            ),
            (
                "return s2_m_terms(na, nb) + beta_occ - np.sum(o[:na, :nb] ** 2)",
                "return s2_m_terms(na, nb) + beta_occ",
                "[FAIL] D1",
            ),
            (
                "return 0.5 * (xpy + apb_xpy / omega)",
                "return 0.5 * (xpy - apb_xpy / omega)",
                "[FAIL] D4",
            ),
            (
                "lhs = 2 * sp.diff(e_unpol, rho, 2)",
                "lhs = 1 * sp.diff(e_unpol, rho, 2)",
                "[FAIL] A2",
            ),
            ("return pr - eps * px", "return pr", "[FAIL] E1"),
            ("u = l_half @ z / np.sqrt(om)", "u = l_half @ z / om", "[FAIL] E2"),
            (
                "return ra, sg, ta, wt * (2 * vs[0] - vs[1])",
                "return ra, sg, ta, wt * (2 * vs[0] + vs[1])",
                "[FAIL] E3",
            ),
        ],
    ),
    (
        "cdft_constraint_coupling_sympy.py",
        30,
        [
            (
                "f_a, f_b = f_a + lw, f_b + lw",
                "f_a, f_b = f_a - lw, f_b - lw",
                "[FAIL] 4. total: dE/dN",
            ),
            ('f_b = e_b + st_b["lam"] * n_b', "f_b = e_b", "[FAIL] 3. H_ab invariant"),
            (
                'return alpha * pb["det_m"] + beta * pa["det_m"]',
                'return alpha * pa["det_m"] + beta * pb["det_m"]',
                "[FAIL] 1. cross_one_body",
            ),
        ],
    ),
    (
        "basis_normalization_sympy.py",
        15,
        [
            (
                "** (l + sp.Rational(3, 2))",
                "** (l + 1)",
                "FAIL S_l(a,b)",
            ),
            (
                "c_unit = coef / np.sqrt(s)  # overlap-matrix renormalization",
                "c_unit = coef / np.sqrt(np.sum(coef**2))  # overlap-matrix renormalization",
                "FAIL max |<phi|phi>",
            ),
        ],
    ),
    (
        "acd_auxiliary_sympy.py",
        180,
        [
            ("s + t + sp.Rational(1, 2))", "s + t + sp.Rational(3, 2))", "FAIL L = 0"),
            ("/ (4 * sp.pi) * cg**2", "/ (2 * sp.pi) * cg**2", "FAIL a, b = 1, 1"),
        ],
    ),
    (
        "scf_jk_builders_sympy.py",
        10,
        [
            ("return np.linalg.solve(v, gamma)", "return gamma", "FAIL [N1]"),
            (
                "return 2.0 * rik_occupied(b, c_occ)",
                "return 1.0 * rik_occupied(b, c_occ)",
                "FAIL [N4]",
            ),
            (
                "return rik_occupied(b, xp) - rik_occupied(b, xm)",
                "return rik_occupied(b, xp) + rik_occupied(b, xm)",
                "FAIL [N5]",
            ),
            (
                "wt = 1.0 if m == n else 2.0",
                "wt = 1.0 if m == n else 1.0",
                "FAIL [N7]",
            ),
            (
                "jb, kb = jb + j_exact(dd), kb + k_exact(dd)",
                "jb, kb = j_exact(dd), k_exact(dd)",
                "FAIL [N9]",
            ),
            (
                "qk = s_exact @ np.linalg.solve(s_num, k_tilde)",
                "qk = k_tilde",
                "FAIL [C2]",
            ),
            (
                "return -0.25 * np.sum(d * k)",
                "return 0.25 * np.sum(d * k)",
                "FAIL [N10]",
            ),
        ],
    ),
    (
        "scf_diis_sympy.py",
        10,
        [
            (
                "return f @ d @ s - s @ d @ f",
                "return f @ d @ s + s @ d @ f",
                "FAIL [S1]",
            ),
            ("a[:m, m] = 1.0", "a[:m, m] = -1.0", "FAIL [N3]"),
            (
                "return error_vector(f, ds, S)",
                "return error_vector(f, dt, S)",
                "FAIL [N5]",
            ),
            (
                "return 4.0 * f[NOCC:, :NOCC]",
                "return 2.0 * f[NOCC:, :NOCC]",
                "FAIL [N1]",
            ),
            (
                "return f + mu * scv @ scv.T",
                "return f + mu * scv @ scv.T @ s",
                "FAIL [L1]",
            ),
            ("EDIIS_QUAD = 0.25", "EDIIS_QUAD = 0.5", "FAIL [E3]"),
            (
                "if fermi_dirac(eps, mid, sigma).sum() > n_pairs:",
                "if fermi_dirac(eps, mid, sigma).sum() < n_pairs:",
                "FAIL [F1]",
            ),
            (
                "h[i, j] = -0.5 * np.sum((ds[i] - ds[j]) * (fs[i] - fs[j]))",
                "h[i, j] = -1.0 * np.sum((ds[i] - ds[j]) * (fs[i] - fs[j]))",
                "FAIL [E1]",
            ),
        ],
    ),
    (
        "scf_orbital_hessian_sympy.py",
        10,
        [
            (
                "dd = 2.0 * c @ ksym @ c.T\n    df = jmat(dd) - 0.5 * kmat(dd)",
                "dd = 1.0 * c @ ksym @ c.T\n    df = jmat(dd) - 0.5 * kmat(dd)",
                "FAIL [H2]",
            ),
            (
                "df = jmat(dd) - 0.5 * kmat(dd)",
                "df = jmat(dd) - 1.0 * kmat(dd)",
                "FAIL [H2]",
            ),
            ("df = jt - kmat(dd)", "df = jmat(dd) - kmat(dd)", "FAIL [H4]"),
            ("df = -0.5 * kmat(dd)", "df = 0.0 * kmat(dd)", "FAIL [S1]"),
            (
                "g += 0.5 * dn * a + 0.5 * b + dn * dfm",
                "g += 0.5 * dn * a + 1.0 * b + dn * dfm",
                "FAIL [H5]",
            ),
            (
                "cheap = 0.5 * (gv @ kv + mu * kv @ kv)",
                "cheap = 0.5 * (gv @ kv - mu * kv @ kv)",
                "FAIL [T1]",
            ),
        ],
    ),
    (
        "ks_zvector_sympy.py",
        10,
        [
            (
                "    rhs = -4.0 * cv.T @ v_ao @ co\n",
                "    rhs = -2.0 * cv.T @ v_ao @ co\n",
                "FAIL Z1 RKS:",
            ),
            (
                "return 0.25 * (g_at(1.0) - g_at(-1.0)) / (2.0 * t), z, hmat",
                "return 0.5 * (g_at(1.0) - g_at(-1.0)) / (2.0 * t), z, hmat",
                "FAIL Z2 RKS:",
            ),
            (
                "w_dot = 0.5 * (dd @ f_ao @ d + d @ f_ao @ dd + d @ df @ d)",
                "w_dot = 0.5 * (dd @ f_ao @ d + d @ f_ao @ dd)",
                "FAIL Z2 RKS:",
            ),
            (
                "rhs = [-2.0 * cv.T @ v_ao @ co for co, cv, _ in blocks]",
                "rhs = [-4.0 * cv.T @ v_ao @ co for co, cv, _ in blocks]",
                "FAIL Z3 UKS",
            ),
            (
                "rhs = [-4.0 * cv.T @ v_ao @ cc, -2.0",
                "rhs = [-2.0 * cv.T @ v_ao @ cc, -2.0",
                "FAIL Z4 ROKS",
            ),
            (
                "return alpha + closed + 0.5 * (cross + cross.T)",
                "return alpha + closed",
                "FAIL Z4 ROKS",
            ),
            (
                "sgt = s0 @ model.gen.T",
                "sgt = model.gen.T",
                "FAIL Z5 UKS: the state breaks the symmetry and H u = 0",
            ),
            (
                "def claim_z5_symbols(dropped_scale=1)",
                "def claim_z5_symbols(dropped_scale=-1)",
                "FAIL Z5 symbols",
            ),
        ],
    ),
    (
        "mp2_polarizability_sympy.py",
        15,
        [
            (
                'grad -= np.einsum("ijcb,ikjb->ck"',
                'grad += np.einsum("ijcb,ikjb->ck"',
                "FAIL P1",
            ),
            ("xvo = lag + veff_vo(c, dm_p)", "xvo = lag", "FAIL P2"),
            ("return r + jd - 0.5 * kd", "return r + 2 * jd - 0.5 * kd", "FAIL P3"),
            (
                "sysm = amb @ apb + omega**2 * np.eye(n)",
                "sysm = amb @ apb + omega * np.eye(n)",
                "FAIL P4",
            ),
            (
                "return 3.0 / np.pi * np.sum",
                "return 3.0 / (2 * np.pi) * np.sum",
                "FAIL P5",
            ),
        ],
    ),
    (
        "rpax_plasmon_sympy.py",
        30,
        [
            ("PAIR_WEIGHT = 1.0", "PAIR_WEIGHT = 2.0", "FAIL [z-two-vectors-limit]"),
            ("MB_HALF = 0.5", "MB_HALF = 1.0", "FAIL [e2-identity]"),
            (
                "TRIPLET_MULT = 3.0",
                "TRIPLET_MULT = 1.0",
                "FAIL [plasmon-vs-definition]",
            ),
            (
                "singlet = (k - jp, k - xp)",
                "singlet = (0.5 * k - jp, k - xp)",
                "FAIL [plasmon-vs-definition]",
            ),
            (
                "triplet = (-jp, -xp)",
                "triplet = (jp, -xp)",
                "FAIL [spectrum-vs-spin-orbital]",
            ),
            (
                "OPPOSITE_SPIN_EXCHANGE = 0.0",
                "OPPOSITE_SPIN_EXCHANGE = 1.0",
                "FAIL [u-plasmon-vs-definition]",
            ),
            ("U_WEIGHT = 0.5", "U_WEIGHT = 0.25", "FAIL [u-e2-identity]"),
            ("U_WEIGHT = 0.5", "U_WEIGHT = 1.0", "FAIL [u-closed-shell-limit]"),
            (
                "[-ijab(0, 1, 0, 1), np",
                "[ijab(0, 1, 0, 1), np",
                "FAIL [u-spectrum-vs-spin-orbital]",
            ),
        ],
    ),
    (
        "rpa_quadrature_sympy.py",
        15,
        [
            (
                "weights = w * 2.0 * u0 / (1.0 - x) ** 2",
                "weights = w * u0 / (1.0 - x) ** 2",
                "FAIL Q3",
            ),
            (
                "w_k = (math.pi / np1) * math.sin(theta_k) * (u0 * math.pi / 4.0) * sec2",
                "w_k = (math.pi / np1) * math.sin(theta_k) ** 2 * (u0 * math.pi / 4.0) * sec2",
                "FAIL Q2",
            ),
            ("(u0 * math.pi / 4.0) * sec2", "(u0 * math.pi / 2.0) * sec2", "FAIL Q4"),
            (
                "    if n <= 16:\n        return 0.4",
                "    if n <= 16:\n        return 0.5",
                "FAIL Q6",
            ),
            (
                "weights[j] = dw * (a / w) * (b / w)",
                "weights[j] = dw * (b / w)",
                "FAIL Q8",
            ),
            (
                "return 4.0 / math.expm1(",
                "return 2.0 / math.expm1(",
                "FAIL Q8",
            ),
            (
                "(b_mat * (4.0 / d)) @ b_mat.T",
                "(b_mat * (2.0 / d)) @ b_mat.T",
                "FAIL Q10",
            ),
        ],
    ),
    (
        "rpa_laplace_chi0_sympy.py",
        15,
        [
            (
                "    k = 4.0 * laplace_kernel(gaps(eo, ev), u, quad)",
                "    k = 2.0 * laplace_kernel(gaps(eo, ev), u, quad)",
                "FAIL L3",
            ),
            (
                "    nodes = sum(w * math.cos(u * t) * np.exp(-t * e) for t, w in zip(t_pts, w_pts))",
                "    nodes = sum(w * math.cos(u * t) * np.exp(-t * e / 2) for t, w in zip(t_pts, w_pts))",
                "FAIL L3",
            ),
            (
                "    return t / ymin, w / ymin, r_tab",
                "    return t * ymin, w / ymin, r_tab",
                "FAIL L2",
            ),
            (
                "(u * max(t_pts) - math.pi / 4) / (math.pi / 2 - math.pi / 4)",
                "(u * max(t_pts) - math.pi / 4) / (math.pi - math.pi / 4)",
                "FAIL L5",
            ),
            (
                "        k = 2.0 * laplace_kernel(gaps(eo, ev), u, quad)",
                "        k = 4.0 * laplace_kernel(gaps(eo, ev), u, quad)",
                "FAIL L6",
            ),
        ],
    ),
    (
        "rrho_thermo_sympy.py",
        15,
        [
            (
                "q = kt_over_h**1.5 * math.sqrt(math.pi) / (sigma * math.sqrt(abc))",
                "q = kt_over_h**1.5 * math.sqrt(math.pi) / math.sqrt(abc)",
                "FAIL N1 water",
            ),
            (
                "return dict(e=1.5 * R_EH * t, h=2.5 * R_EH * t, s=R_EH * (2.5 + math.log(q)))",
                "return dict(e=1.5 * R_EH * t, h=2.5 * R_EH * t, s=R_EH * (1.5 + math.log(q)))",
                "FAIL S1 transcribed S_trans",
            ),
            (
                "s += x * bose - math.log(-math.expm1(-x))",
                "s += x * bose + math.log(-math.expm1(-x))",
                "FAIL S3 transcribed S_vib",
            ),
            (
                "C2 = 100.0 * PLANCK_J_S * LIGHT_SPEED_M_PER_S / BOLTZMANN_J_PER_K",
                "C2 = 100.0 * PLANCK_J_S / BOLTZMANN_J_PER_K",
                "FAIL K1 c2",
            ),
        ],
    ),
    (
        "ir_intensity_sympy.py",
        15,
        [
            (
                "return w[keep], (u[:, keep] * inv[:, None]).T",
                "return w[keep], u[:, keep].T",
                "FAIL N2 diatomic",
            ),
            (
                "AU_TO_KM_PER_MOL = 1_777_097.731_306",
                "AU_TO_KM_PER_MOL = 974.880_111_8",
                "FAIL C1 AU_TO_KM_PER_MOL",
            ),
            (
                "rows.append(-(gp - gm) / (2.0 * h))",
                "rows.append((gp - gm) / (2.0 * h))",
                "FAIL N3 field route",
            ),
            (
                "return AU_TO_KM_PER_MOL * np.sum(dmu**2, axis=0)",
                "return AU_TO_KM_PER_MOL * dmu[2] ** 2",
                "FAIL N1 contraction",
            ),
        ],
    ),
]


def _run(path, timeout):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1")
    return subprocess.run(
        [sys.executable, "-I", str(path)],
        capture_output=True,
        text=True,
        env=env,
        timeout=max(4 * timeout, 120),
    )


def _crashed(stderr):
    if "Traceback" not in stderr:
        return False
    last = [ln for ln in stderr.strip().splitlines() if ln.strip()][-1]
    return not last.startswith("AssertionError")


# Proofs whose own runtime budget is SLOW_S or more (the exact-derivative XC
# Hessian and V_xc models, minutes each) are the validation tier: book.yml's
# nightly slow-proofs job, not the pull-request run.
SLOW_S = 600


def _tier(budget, *values, id):
    marks = [pytest.mark.validation] if budget >= SLOW_S else []
    return pytest.param(*values, marks=marks, id=id)


def _selected():
    """The scripts named by FERRIC_PROOF_SCRIPTS, or every case when unset."""
    names = {c[0] for c in CASES}
    only = os.environ.get("FERRIC_PROOF_SCRIPTS")
    if only is None:
        return names
    picked = set(only.split())
    if not picked or picked - names:
        raise ValueError(
            f"FERRIC_PROOF_SCRIPTS={only!r}: empty, or names scripts not in "
            f"CASES: {sorted(picked - names)}"
        )
    return picked


SELECTED = _selected()


@pytest.mark.parametrize(
    ("script", "timeout"),
    [_tier(c[1], c[0], c[1], id=c[0]) for c in CASES if c[0] in SELECTED],
)
def test_script_holds(script, timeout):
    r = _run(SCRIPTS / script, timeout)
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]


MUTATIONS = [
    (script, timeout, old, new, marker)
    for script, timeout, muts in CASES
    for old, new, marker in muts
]


def test_mask_certificate_markers_are_failure_messages():
    """A bare check id such as "C6" is also in the section title and the PASS
    line, so a mutation that failed a LATER check would satisfy it. Every
    marker of this script is the message of one assertion instead."""
    script = "lmp2_mask_certificate_sympy.py"
    src = (SCRIPTS / script).read_text()
    markers = [m[-1] for m in MUTATIONS if m[0] == script]
    assert len(markers) == 12
    for marker in markers:
        assert marker.startswith("FAIL [") and src.count(marker) >= 1, marker


@pytest.mark.parametrize(
    ("script", "timeout", "old", "new", "marker"),
    [
        _tier(m[1], *m, id=f"{m[0]}:{i}")
        for i, m in enumerate(MUTATIONS)
        if m[0] in SELECTED
    ],
)
def test_mutation_turns_the_script_red(tmp_path, script, timeout, old, new, marker):
    src = (SCRIPTS / script).read_text()
    assert src.count(old) == 1, f"mutation anchor not unique in {script}: {old!r}"
    mutated = tmp_path / script
    mutated.write_text(src.replace(old, new))
    r = _run(mutated, timeout)
    out = r.stdout + r.stderr
    assert r.returncode != 0, f"{script} stayed green under {old!r} -> {new!r}"
    assert not _crashed(r.stderr), (
        f"{script} crashed instead of failing:\n{out[-3000:]}"
    )
    assert marker in out, f"failing check {marker!r} not reported:\n{out[-3000:]}"
