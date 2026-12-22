#!/usr/bin/env python3
"""Pre-checks of the contour-deformation (CD) gate before the Rust port.

Three questions the 2026-11-29 prototype (gw_continuation_proto.py) did not
answer, each on every state of a small system, against the largest-weight
root of the exact real-axis pole sum ON THE SAME W:

  ks     G0W0@PBE and @PBE0 (H2O RKS, OH UKS): does large Thiele amplification
         A appear within 0.6 Ha of e_F, and does the A trigger catch it?
  trunc  trunc_thresh > 0 (PDEP truncation): the truncated W is the RPA of the
         projected RI factors V^T L, V = the static modes of eps(0) with
         |lambda - 1| > thresh (ferric-rpa config.rs). "Exact" is the Casida
         pole sum of that projected problem. CD and Thiele are both built on
         it; inside the window they must agree to the usual level.
  basis  H2O aug-cc-pVDZ / aug-cc-pvdz-ri: the A envelope and the CD cost.

The gate is the one proposed in the book (eq. gw-cd-gate): CD if
|e_p - e_F| > 0.6 Ha or A > 1e6. Data: ferric's product rule at n_quad = 100
(pr100) unless --data says otherwise.

Run: python3 scripts/prototypes/gw_cd_prechecks.py ks|trunc|basis [--out JSON]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gw_continuation_proto as gp  # noqa: E402


def build_ks(label, xc, basis=gp.BASIS, aux=gp.AUX):
    """RKS (closed) or UKS (open) reference: channels plus the static shift
    Sigma_x - v_xc per MO (DF Sigma_x on the same L; v_xc = v_eff - J, the
    gen_gw / PySCF gw.vxc convention, hybrid exchange included)."""
    from pyscf import dft

    mult = gp.SYSTEMS[label]
    xyz = gp.REPO / "testdata" / "molecules" / "validation" / f"{label}.xyz"
    mol = gp.common.build_pyscf_mol(xyz, basis, 0, mult)
    symbols = [mol.atom_symbol(i) for i in range(mol.natm)]
    Lao, _, _ = gp.gda.df_factors(mol, aux, symbols)
    mf = dft.RKS(mol) if mult == 1 else dft.UKS(mol)
    mf.xc = xc
    mf.conv_tol, mf.max_cycle = 1e-12, 400
    mf.kernel()
    if not mf.converged:  # UKS radicals: second-order polish from the DIIS end point
        mf = mf.newton()
        mf.kernel(mf.mo_coeff if hasattr(mf, "mo_coeff") else None)
    assert mf.converged, f"{label}/{xc}: SCF did not converge"
    dm = mf.make_rdm1()
    veff = mf.get_veff(mol, dm)
    if mult == 1:
        vj = mf.get_j(mol, dm)
        C, e = mf.mo_coeff, mf.mo_energy
        nocc = mol.nelectron // 2
        L = gp._mo_L(Lao, C, False)
        vxc = np.diag(C.T @ (veff - vj) @ C)
        sx = -2.0 * 0.5 * np.einsum("Ppi,Ppi->p", L[:, :, :nocc], L[:, :, :nocc])
        chans = [gp.Channel(e.copy(), nocc, L)]
        shifts = [sx - vxc]
    else:
        vj = mf.get_j(mol, dm)
        vj = vj[0] + vj[1]
        chans, shifts = [], []
        for s, no in enumerate(mf.nelec):
            C, e = mf.mo_coeff[s], mf.mo_energy[s]
            L = gp._mo_L(Lao, C, False)
            vxc = np.diag(C.T @ (veff[s] - vj) @ C)
            sx = -np.einsum("Ppi,Ppi->p", L[:, :, :no], L[:, :, :no])
            chans.append(gp.Channel(e.copy(), no, L))
            shifts.append(sx - vxc)
    return gp.System(label, mult == 1, chans, mol, float(mf.e_tot)), shifts


def build_hf(label, basis=gp.BASIS, aux=gp.AUX):
    b0, a0 = gp.BASIS, gp.AUX
    gp.BASIS, gp.AUX = basis, aux
    try:
        sysm = gp.build_system(label)
    finally:
        gp.BASIS, gp.AUX = b0, a0
    return sysm, [np.zeros(len(c.e)) for c in sysm.chans]


def truncate(sysm, thresh):
    """The PDEP truncation: eigenvectors V of eps(0) = I + c sum_ia L_ia L_ia^T / D_ia
    (c = 4 closed, 2 per spin), keep |lambda - 1| > thresh, L -> V^T L."""
    pref = 4.0 if sysm.closed else 2.0
    naux = sysm.chans[0].L.shape[0]
    eps0 = np.eye(naux)
    for c in sysm.chans:
        lia = c.L[:, : c.nocc, c.nocc :].reshape(naux, -1)
        d = (c.e[c.nocc :][None, :] - c.e[: c.nocc][:, None]).ravel()
        eps0 += pref * (lia / d) @ lia.T
    lam, V = np.linalg.eigh(eps0)
    keep = np.abs(lam - 1.0) > thresh
    V = V[:, keep]
    chans = [
        gp.Channel(c.e, c.nocc, np.einsum("Pa,Ppq->apq", V, c.L)) for c in sysm.chans
    ]
    return gp.System(sysm.label, sysm.closed, chans, sysm.mol, sysm.e_scf), int(
        keep.sum()
    )


def exact_qp(st, shift):
    P, W = st.poles().ravel(), st.w.ravel()
    roots = gp.gen_gw.exact_real_axis_roots(
        lambda z: st.sigma_exact(z), P, W, float(st.e[st.p]), shift, half=1.5
    )
    return roots[0] if roots else (float("nan"), float("nan"))


def thiele_qp_and_A(st, ctx, shift):
    """Thiele-18 QP root under ferric's rule and the fit's own A at it."""
    zn = st.ef + 1j * gp.ac_grid()[gp.ac_idx(18)]
    fn = ctx.sampler(zn)
    c = gp.thiele(zn, fn)

    def S(x):
        return c(x).real

    with np.errstate(all="ignore"):
        x, _ = gp.gen_gw.ferric_qp_rule(S, float(st.e[st.p]), shift)
    if not np.isfinite(x):
        return x, float("nan")
    h = 1e-6
    z = 1.0 / (1.0 - (S(x + h) - S(x - h)) / (2 * h))
    return x, gp.amplification_estimate(zn, fn, x, z)


def cd_qp(st, ctx, shift):
    S = gp.continuation("cd", ctx)
    x, rule = gp.solve("cd", S, float(st.e[st.p]) + shift, 0.0, ctx.counts)
    return x, rule, dict(ctx.counts)


def run(sysm, shifts, data, tag, log):
    prs = {20: gp.ProductRule(20), 100: gp.ProductRule(100)}
    om, rho = gp.rpa(sysm)
    spins = ["r"] if sysm.closed else ["a", "b"]
    rows = []
    for si, chan in enumerate(sysm.chans):
        for p in range(len(chan.e)):
            st = gp.State.of(chan, om, rho, p)
            sh = float(shifts[si][p])
            dist = abs(chan.e[p] - st.ef)
            x_ex, z_ex = exact_qp(st, sh)
            xt, A = thiele_qp_and_A(st, gp.make_ctx(st, data, prs), sh)
            t0 = time.perf_counter()
            xc, rule, counts = cd_qp(st, gp.make_ctx(st, data, prs), sh)
            dt = time.perf_counter() - t0
            gate = dist > gp.WINDOW_HA or not (A <= gp.A_MAX)
            rows.append(
                dict(
                    tag=tag,
                    spin=spins[si],
                    mo=p,
                    dist=dist,
                    qp_exact=x_ex,
                    z_exact=z_ex,
                    thiele_err=xt - x_ex,
                    A=A,
                    cd_err=xc - x_ex,
                    cd_rule=rule,
                    w_real=counts.get("w_real", 0),
                    cd_s=dt,
                    gate_cd=bool(gate),
                    qp_thiele=xt,
                    qp_cd=xc,
                )
            )
            log(
                f"{tag} {spins[si]} mo{p:2d} d={dist:.3f} Z={z_ex:.2f} "
                f"thiele {xt - x_ex:+.1e} A {A:.1e} cd {xc - x_ex:+.1e} ({rule}, "
                f"{counts.get('w_real', 0)} W) gate={'CD' if gate else 'pade'}"
            )
    return rows


def summarize(rows, log):
    tags = sorted({r["tag"] for r in rows})
    for t in tags:
        rs = [r for r in rows if r["tag"] == t]
        inside = [r for r in rs if r["dist"] <= gp.WINDOW_HA]
        caught = [r for r in inside if r["gate_cd"]]
        kept = [r for r in rs if not r["gate_cd"]]
        moved = [r for r in rs if r["gate_cd"]]

        def mx(v):
            v = [abs(x) for x in v if np.isfinite(x)]
            return max(v) if v else float("nan")

        log(
            f"{t}: {len(rs)} states, {len(inside)} inside 0.6 Ha; "
            f"max A inside {mx([r['A'] for r in inside]):.1e}; inside states the A "
            f"trigger sends to CD: {[(r['spin'], r['mo']) for r in caught]}"
        )
        log(
            f"  kept on Thiele: max |err| {mx([r['thiele_err'] for r in kept]):.1e}; "
            f"sent to CD: max |cd err| {mx([r['cd_err'] for r in moved]):.1e}; "
            f"max |thiele - cd| inside {mx([r['qp_thiele'] - r['qp_cd'] for r in inside]):.1e}"
        )
        w = [r["w_real"] for r in moved]
        if w:
            log(
                f"  CD cost: median {np.median(w):.0f}, max {max(w)} W(nu) per moved state"
            )


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("check", choices=["ks", "trunc", "basis"])
    ap.add_argument("--data", default="pr100")
    ap.add_argument("--out", default="scripts/queue/out/gwcont/precheck.json")
    a = ap.parse_args(argv)
    out = Path(a.out).with_name(f"precheck_{a.check}.json")
    logf = open(out.with_suffix(".log"), "w")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    rows = []
    if a.check == "ks":
        for label in ("h2o", "oh"):
            for xc in ("pbe", "pbe0"):
                sysm, sh = build_ks(label, xc)
                rows += run(sysm, sh, a.data, f"{label}@{xc}", log)
    elif a.check == "trunc":
        for label in ("h2o", "oh"):
            sysm, sh = build_hf(label)
            for thresh in (1e-4, 1e-2):
                ts, m = truncate(sysm, thresh)
                log(
                    f"{label} trunc {thresh:g}: {m} of {sysm.chans[0].L.shape[0]} modes"
                )
                rows += run(ts, sh, a.data, f"{label}@trunc{thresh:g}", log)
        sysm, sh = build_ks("h2o", "pbe")
        ts, m = truncate(sysm, 1e-4)
        log(f"h2o@pbe trunc 1e-4: {m} modes")
        rows += run(ts, sh, a.data, "h2o@pbe@trunc1e-4", log)
    else:
        sysm, sh = build_hf("h2o", "aug-cc-pvdz", "aug-cc-pvdz-rifit")
        log(
            f"h2o aug-cc-pVDZ: nmo {len(sysm.chans[0].e)}, naux {sysm.chans[0].L.shape[0]}"
        )
        rows += run(sysm, sh, a.data, "h2o@augdz", log)
    summarize(rows, log)
    out.write_text(json.dumps(rows, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
