"""Markdown tables for the README, computed from results/*.json (nothing typed by hand)."""

import json, numpy as np
from kept import kept, table
from size_dep import run as size_run


def first_ok(rows, key, tol):
    """rows ordered coarse -> fine; first row whose |err| and every finer row's |err| <= tol."""
    k = len(rows)
    while k > 0 and abs(rows[k - 1][key]) <= tol:
        k -= 1
    return rows[k] if k < len(rows) else None


def fmt(x, p=2):
    return "-" if x is None else f"{x:.{p}f}"


def t_h2o_kept(name="h2o", basis="cc-pvdz", tols=(1e-4, 1e-5, 1e-6)):
    r, out = table(f"results/exp1_{name}_{basis}.json", tols)
    L = [
        f"{name} {basis}: naux = {r['naux']}, {r['nocc']} occupied, {r['nvir']} virtual. Entries: smallest M with |dE| <= tol for every scanned M' >= M "
        f"(tolerances {', '.join(f'{t:.0e}' for t in tols)} Eh).",
        "",
        "| basis | MP2 direct | MP2 exchange | MP2 total | dRPA |",
        "|---|---|---|---|---|",
    ]
    names = {
        "pdep_static": "PDEP static (omega=0)",
        "pdep_w0.5": "PDEP i*0.5",
        "pdep_w2.0": "PDEP i*2.0",
        "naf(p=0)": "NAF (ov Gram)",
        "w=eps^-2": "Gram weight eps^-2",
        "frobenius": "Frobenius SVD (all blocks)",
        "pdep_union(0,.5,2)": "PDEP union (0, .5, 2; M/3 each)",
    }
    for lab in names:
        if lab in out:
            L.append(
                f"| {names[lab]} | "
                + " | ".join(
                    "/".join(str(out[lab][c][t]) for t in tols)
                    for c in ("dir", "exch", "mp2", "rpa")
                )
                + " |"
            )
    return "\n".join(L)


def t_size(comp="mp2", per_occ=(2e-4, 2e-5, 2e-6), lab="pdep_static"):
    rows = size_run(labs=(lab,), per_occ=per_occ, comp=comp)
    L = [
        "| system | occ | naux | "
        + " | ".join(f"M at {t:.0e}/occ" for t in per_occ)
        + " |",
        "|---|---|---|" + "---|" * len(per_occ),
    ]
    for r in rows:
        L.append(
            f"| {r['sys']} | {r['o']} | {r['naux']} | "
            + " | ".join(
                f"{r[(lab, t)]} ({r[(lab, t)] / r['naux']:.2f}; {r[(lab, t)] / r['o']:.1f}/occ)"
                for t in per_occ
            )
            + " |"
        )
    return "\n".join(L)


def t_basis(tols=(1e-4, 1e-5)):
    L = [
        "| system | basis | naux | nvir | "
        + " | ".join(f"PDEP M at {t:.0e}" for t in tols)
        + " | "
        + " | ".join(f"NAF M at {t:.0e}" for t in tols)
        + " |",
        "|---|---|---|---|" + "---|" * (2 * len(tols)),
    ]
    for s, b in (
        ("h2o", "cc-pvdz"),
        ("h2o", "cc-pvtz"),
        ("h2o", "cc-pvqz"),
        ("nh3", "cc-pvdz"),
        ("nh3", "cc-pvtz"),
        ("water2", "cc-pvdz"),
        ("water2", "cc-pvtz"),
    ):
        try:
            r, out = table(f"results/exp1_{s}_{b}.json", tols)
        except FileNotFoundError:
            continue
        L.append(
            f"| {s} | {b} | {r['naux']} | {r['nvir']} | "
            + " | ".join(
                f"{out['pdep_static']['mp2'][t]} ({out['pdep_static']['mp2'][t] / r['naux']:.2f})"
                for t in tols
            )
            + " | "
            + " | ".join(
                f"{out['naf(p=0)']['mp2'][t]} ({out['naf(p=0)']['mp2'][t] / r['naux']:.2f})"
                for t in tols
            )
            + " |"
        )
    return "\n".join(L)


def t_ccd(tols=(1e-4, 1e-5, 1e-6), systems=(("h2o", "cc-pvdz"), ("nh3", "cc-pvdz"))):
    L = []
    for n, bas in systems:
        try:
            r = json.load(open(f"results/exp2_{n}_{bas}.json"))
        except FileNotFoundError:
            continue
        L += [
            f"**{n} {bas}** (naux {r['naux']}, CCD corr {r['ref_cc']:.6f}): smallest M with |dE_CCD| <= tol at every larger scanned M (MP2 alongside, same projector on the ov block).",
            "",
            "| projected blocks (aux basis) | CCD "
            + " / ".join(f"{t:.0e}" for t in tols)
            + " | MP2 "
            + " / ".join(f"{t:.0e}" for t in tols)
            + " |",
            "|---|---|---|",
        ]
        labs = []
        for x in r["rows"]:
            if (x["basis"], x["scope"]) not in labs:
                labs.append((x["basis"], x["scope"]))
        desc = {
            "pdep_static": "ov only, static PDEP",
            "naf": "ov only, NAF",
            "pdep_static|own-oo,vv": "ov: static PDEP; oo, vv: each its own Frobenius SVD",
            "naf|own-oo,vv": "ov: NAF; oo, vv: own SVD",
            "frobenius(all blocks)": "all blocks, one Frobenius basis",
            "pdep_static|common(oo,vv)": "all blocks, the ov static PDEP basis",
            "exact-ov|own-oo": "oo only (own SVD), ov/vv exact",
            "exact-ov|own-vv": "vv only (own SVD), ov/oo exact (the ladder block)",
        }
        for lab in labs:
            rows = [x for x in r["rows"] if (x["basis"], x["scope"]) == lab]
            Ms = [x["M"] for x in rows]
            kf = lambda errs, t: (
                lambda k: "<=%d (scan floor)" % Ms[0] if k == Ms[0] else k
            )(kept(Ms, errs, t))
            c = [kf([x["d_cc"] for x in rows], t) for t in tols]
            m = [kf([x["d_mp2"] for x in rows], t) for t in tols]
            L.append(
                f"| {desc[lab[0]]} | "
                + " / ".join(map(str, c))
                + " | "
                + " / ".join(map(str, m))
                + " |"
            )
        L.append("")
    return "\n".join(L)


def t_matched(name, basis="cc-pvdz", tols=(1e-3, 1e-4, 1e-5)):
    r = json.load(open(f"results/exp3_{name}_{basis}.json"))
    o, v, naux = r["o"], r["v"], r["naux"]
    L = [
        f"**{name} {basis}** (o={o}, v={v}, naux={naux}; RI-MP2 corr {r['ref']:.5f}). Error = |E_trunc - E_RI-MP2|, rule: smallest setting meeting the tolerance at all finer settings. "
        "dim = compressed dimension / full; form = DF-formation cost model (below) / full; lad = o^2 v^4 ladder-contraction cost model / full.",
        "",
        "| tol (Eh) | method | setting | dim | form | lad |",
        "|---|---|---|---|---|---|",
    ]
    pno = sorted(r["pno"], key=lambda x: -x["tcut"])
    for t in tols:
        for lab, rows, f in (
            (
                "PDEP static",
                r["pdep"],
                lambda x: (f"M={x['M']}", x["frac"], x["frac"], 1.0),
            ),
            ("NAF", r["naf"], lambda x: (f"M={x['M']}", x["frac"], x["frac"], 1.0)),
            (
                "FNO",
                r["fno"],
                lambda x: (f"nv={x['nv']}", x["frac"], x["frac"] ** 2, x["frac"] ** 4),
            ),
        ):
            row = first_ok(rows, "err", t)
            if row is None:
                L.append(f"| {t:.0e} | {lab} | not reached | - | - | - |")
            else:
                s, dim, form, lad = f(row)
                L.append(
                    f"| {t:.0e} | {lab} | {s} | {dim:.2f} | {form:.2f} | {lad:.2f} |"
                )
        for key, lab in (("err", "PNO-LMP2"), ("err_corr", "PNO-LMP2 + pair corr.")):
            row = first_ok(pno, key, t)
            if row is None:
                L.append(
                    f"| {t:.0e} | {lab} | not reached (tcut >= 1e-11) | - | - | - |"
                )
            else:
                dim = row["n_mean"] / v
                form = 2 * row["n_mean"] / v + row["s2"] / row["full2"]
                L.append(
                    f"| {t:.0e} | {lab} | tcut={row['tcut']:.0e}, mean n={row['n_mean']:.1f} | {dim:.2f} | {form:.2f} | {row['s4'] / row['full4']:.3f} |"
                )
    return "\n".join(L)


def t_combo(name="water4", basis="cc-pvdz"):
    r = json.load(open(f"results/exp3_{name}_{basis}.json"))
    L = [
        f"**{name} {basis}**: PNO-LMP2 built on PDEP-projected B (errors vs full RI-MP2, Eh).",
        "",
        "| M/naux | tcut | PDEP alone | PNO alone | combined | sum of the two |",
        "|---|---|---|---|---|---|",
    ]
    for x in r["combo"]:
        L.append(
            f"| {x['frac']} | {x['tcut']:.0e} | {x['err_pdep']:+.2e} | {x['err_pno']:+.2e} | {x['err']:+.2e} | {x['err_pdep'] + x['err_pno']:+.2e} |"
        )
    return "\n".join(L)


def t_cc_compare(tols=(1e-3, 1e-4), systems=(("h2o", "cc-pvdz"), ("nh3", "cc-pvdz"))):
    L = []
    for n, bas in systems:
        try:
            r = json.load(open(f"results/exp4_{n}_{bas}.json"))
            r2 = json.load(open(f"results/exp2_{n}_{bas}.json"))
        except FileNotFoundError:
            continue
        v = r["v"]
        naux = r["naux"]
        L += [
            f"**{n} {bas} CCD** (v={v}, naux={naux}): matched-accuracy compression, |E - E_DF-CCD| <= tol.",
            "",
            "| tol | PDEP ov-only M/naux | PDEP ov + own-SVD oo,vv M/naux | FNO nv/v | FNO + dMP2 nv/v | PNO-CCD mean n/v | PNO-CCD + pair corr. mean n/v |",
            "|---|---|---|---|---|---|---|",
        ]
        pno = sorted(r["pno"], key=lambda x: -x["tcut"])
        for t in tols:

            def kk(label, scope):
                rows = [
                    x for x in r2["rows"] if x["basis"] == label and x["scope"] == scope
                ]
                if not rows:
                    return "n/a"
                m = kept([x["M"] for x in rows], [x["d_cc"] for x in rows], t)
                return "-" if m is None else f"{m / naux:.2f}"

            fno = first_ok(r["fno"], "err", t)
            fnod = first_ok(r["fno"], "err_dmp2", t)
            p = first_ok(pno, "err", t)
            pc = first_ok(pno, "err_corr", t)
            L.append(
                f"| {t:.0e} | {kk('pdep_static', 'ov')} | {kk('pdep_static|own-oo,vv', 'all')} | {fmt(fno and fno['frac'])} | {fmt(fnod and fnod['frac'])} | "
                f"{fmt(p and p['n_mean'] / v)} | {fmt(pc and pc['n_mean'] / v)} |"
            )
        L.append("")
    return "\n".join(L)


def t_binding():
    L = []
    for b in ("cc-pvdz", "cc-pvtz"):
        r = json.load(open(f"results/exp5_water_{b}.json"))
        L += [
            f"**water dimer {b}** (correlation part of the interaction energy, monomers in the dimer geometry, no CP): MP2 {r['ref_bind']['mp2']:.3f}, "
            f"direct {r['ref_bind']['dir']:.3f}, exchange {r['ref_bind']['exch']:.3f}, dRPA {r['ref_bind']['rpa']:.3f} kcal/mol. Errors in kcal/mol; total = dimer correlation energy error in uEh.",
            "",
            "| basis | selection | M (AB/A/B) | dE_total MP2 (uEh) | dBind MP2 | dBind dRPA | dBind/dE_total MP2 (abs. ratio, Eh/Eh) |",
            "|---|---|---|---|---|---|---|",
        ]
        for x in r["rows"]:
            tot = x["d_tot_mp2"] * 1e6
            kc = 627.5094740631
            ratio = (
                abs(x["d_bind_mp2"]) / abs(x["d_tot_mp2"])
                if x["d_tot_mp2"]
                else float("nan")
            )
            L.append(
                f"| {x['basis']} | {x['mode']} {x['param']} | {x['M']['AB']}/{x['M']['A']}/{x['M']['B']} | {tot:+.1f} | {x['d_bind_mp2'] * kc:+.1e} | {x['d_bind_rpa'] * kc:+.1e} | {ratio:.2f} |"
            )
        L.append("")
    r = json.load(open("results/exp5_hf_cc-pvdz.json"))
    L += [
        f"**HF dimer cc-pVDZ CCD** (model geometry): CCD correlation contribution to the interaction energy {r['ref_bind_cc_kcal']:.3f} kcal/mol.",
        "",
        "| projection | M/naux | dE_total CCD (uEh) | dBind CCD (kcal/mol) |",
        "|---|---|---|---|",
    ]
    for x in r["rows"]:
        L.append(
            f"| {x['variant']} | {x['frac']} | {x['d_tot'] * 1e6:+.1f} | {x['d_bind'] * 627.5094740631:+.1e} |"
        )
    return "\n".join(L)


if __name__ == "__main__":
    for f in (
        t_h2o_kept,
        t_size,
        t_basis,
        t_ccd,
        lambda: t_matched("water4"),
        lambda: t_matched("h2o", "cc-pvtz"),
        t_combo,
        t_cc_compare,
        t_binding,
    ):
        print(f() if callable(f) else f)
        print()


def t_pno_size(tcuts=(1e-7, 1e-8)):
    L = [
        "| system | o | v | naux | "
        + " | ".join(f"tcut {t:.0e}: mean n (max), error/occ (uEh)" for t in tcuts)
        + " | static-PDEP M at 20 uEh/occ |",
        "|---|---|---|---|" + "---|" * len(tcuts) + "---|",
    ]
    ks = {
        r["sys"]: r
        for r in size_run(labs=("pdep_static",), per_occ=(2e-5,), comp="mp2")
    }
    for s in ("h2o", "water2", "water3", "water4", "alk2", "alk4"):
        r = json.load(open(f"results/exp3_{s}_cc-pvdz.json"))
        cells = []
        for t in tcuts:
            x = [y for y in r["pno"] if abs(y["tcut"] - t) < 1e-15][0]
            cells.append(
                f"{x['n_mean']:.1f} ({x['n_max']}), {abs(x['err']) / r['o'] * 1e6:.0f}"
            )
        L.append(
            f"| {s} | {r['o']} | {r['v']} | {r['naux']} | "
            + " | ".join(cells)
            + f" | {ks[s][('pdep_static', 2e-5)]} |"
        )
    return "\n".join(L)


def t_locality():
    d = json.load(open("results/locality.json"))
    L = [
        "| system | basis | share of ||Pi||^2 on atom pairs > 4 / 6 A | rms radius of a mode, mean / max (A) | rms element of Pi block at 1.3-2.2 / 3.5-5 / 5-7 A (on-site 1.6e-1) |",
        "|---|---|---|---|---|",
    ]
    for s, v in d.items():
        for lab, o in v.items():
            rr = {(lo, hi): x for lo, hi, x, _ in o["rows"]}
            L.append(
                f"| {s} | {lab} | {o['far']['4.0']:.4f} / {o['far']['6.0']:.4f} | {o['mode_rms_radius_mean']:.2f} / {o['mode_rms_radius_max']:.2f} | "
                f"{rr.get((1.3, 2.2), float('nan')):.1e} / {rr.get((3.5, 5.0), float('nan')):.1e} / {rr.get((5.0, 7.0), float('nan')):.1e} |"
            )
    return "\n".join(L)


def binding_ratio():
    rat = []
    for b in ("cc-pvdz", "cc-pvtz"):
        r = json.load(open(f"results/exp5_water_{b}.json"))
        for x in r["rows"]:
            if x["basis"] == "pdep_static" and (
                x["mode"] == "threshold" or x["param"] >= 0.6
            ):
                rat.append(abs(x["d_bind_mp2"]) / abs(x["d_tot_mp2"]))
    return (
        len(rat),
        float(np.median(rat)),
        [float(v) for v in np.percentile(rat, [25, 75])],
        float(np.max(rat)),
        float(np.min(rat)),
    )


def t_spectrum():
    rows = json.load(open("results/spectrum.json"))
    ks = [k for k in rows[0] if k.startswith("n(")]
    L = [
        "| system | basis | naux | x_max | " + " | ".join(ks) + " |",
        "|---|---|---|---|" + "---|" * len(ks),
    ]
    for r in rows:
        L.append(
            f"| {r['system']} | {r['basis']} | {r['naux']} | {r['x_max']:.2f} | "
            + " | ".join(str(r[k]) for k in ks)
            + " |"
        )
    return "\n".join(L)
