"""Pair-Poisson stage 0: pair statistics, box volumes and the projected cost.

Reads .cache/boxes_<name>.npz (boxes.py), .cache/e_<name>_1e-11.npy (pairs.py),
results_fftrate.jsonl (fftrate.py) and the exact LinK time (.cache/link_<name>.json, link.py,
or hpx/.cache/exact_<name>.json), and appends rows to results_pairs.jsonl.

Conventions: e_ij = (ij|erf_0.3|ij) >= 0, E_K = -Σ_ij e_ij over ORDERED pairs (D = 2CCᵀ).
Partners of LMO i at cut τ: #{j : e_ij >= τ} (i included). Dropped energy: -Σ over ordered
pairs below τ (µEh). One Poisson solve per UNORDERED kept pair (u_ij serves W_i and W_j).

Box of a kept pair, value cut c, spacing h (snapped to a global lattice through the origin):
  ρ box: bbox{|φ_iφ_j| >= c} ± HV/2 sampling cell, + margin m = sqrt(ln(s_ij(β/π)^1.5/c)/β)
  W box: bbox{s_ij|φ_i| >= c} ∪ bbox{s_ij|φ_j| >= c} ± HV/2, + the same m
  n_a = floor(hi_a/h) - ceil(lo_a/h) + 1; Hockney padded points Π 2 n_a.
Cost per kept unordered pair (2 threads):
  FFT  = RATE_NS · Np log2 Np  (forward r2c + kernel multiply + inverse c2r)
  spread (XC grid -> box, separable G_β stencil of side L = 2m/h + 1): 2 L³ flops per Becke
  point in supp_c(ρ_ij); gather (box -> Becke points of the W support): 2 L³ per point.
  Flops at FLOPS (10 GFLOP/s, the sparse rate hpx used).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

import common

HERE = common.HERE
TWO_OMEGA_SQRTPI = 2 * common.OMEGA / np.sqrt(np.pi)
B32 = (common.BETA / np.pi) ** 1.5
FLOPS = 10e9
PAIR_CUTS = (1e-9, 1e-10, 1e-11)
HS = (1.0, 1.2)
TARGET_PER_WATER = 0.05    # µEh, brainstorm #3 kill criterion 1


def fft_rates():
    rows = [json.loads(x) for x in (HERE / "results_fftrate.jsonl").read_text().splitlines()]
    sc = [r["ns_per_nlogn"] for r in rows if r["kind"] == "scipy_fft" and r["n"] >= 24]
    fe = [r["ns_per_nlogn"] for r in rows if r["kind"] == "ferric_fft"]
    return dict(scipy=float(np.median(sc)), ferric=float(np.median(fe)))


def link_time(name):
    p = common.CACHE / f"link_{name}.json"
    if p.exists():
        return json.loads(p.read_text())["t_link"]
    p = Path(__file__).parents[1] / "hpx/.cache" / f"exact_{name}.json"
    return json.loads(p.read_text()).get("t_link") if p.exists() else None


def exact_E(name):
    for p in (common.CACHE / f"link_{name}.json",
              Path(__file__).parents[1] / "hpx/.cache" / f"exact_{name}.json"):
        if p.exists():
            d = json.loads(p.read_text())
            return d.get("E", d.get("E_link"))
    return None


def pair_stats(name, e, units):
    nocc = e.shape[0]
    rows = []
    for cut in PAIR_CUTS:
        keep = e >= cut
        rows.append(dict(name=name, kind="pairs", e_cut=cut, nocc=nocc,
                         partners_mean=float(keep.sum(1).mean()),
                         partners_max=int(keep.sum(1).max()),
                         unordered_kept=int((np.triu(keep | keep.T)).sum()),
                         dropped_uEh=-1e6 * float(e[~keep].sum()),
                         dropped_uEh_per_unit=-1e6 * float(e[~keep].sum()) / units))
    # cut that meets TARGET_PER_WATER: scan a fine log grid, largest cut that still meets it
    cuts = 10.0 ** np.arange(-8, -13.01, -0.05)
    for c in cuts:
        drop = -1e6 * float(e[e < c].sum()) / units
        if abs(drop) <= TARGET_PER_WATER:
            keep = e >= c
            rows.append(dict(name=name, kind="target_cut", target_uEh_per_unit=TARGET_PER_WATER,
                             e_cut=float(c), dropped_uEh_per_unit=drop,
                             partners_mean=float(keep.sum(1).mean()),
                             unordered_kept=int(np.triu(keep | keep.T).sum())))
            break
    return rows


def bound_stats(name, s, e, units):
    b = TWO_OMEGA_SQRTPI * s**2
    rows = []
    for cut in PAIR_CUTS:
        keep = b >= cut
        rows.append(dict(name=name, kind="bound_pairs", e_cut=cut,
                         partners_mean=float(keep.sum(1).mean()),
                         dropped_bound_uEh=-1e6 * float(b[~keep].sum()),
                         dropped_true_uEh=-1e6 * float(e[~keep].sum()),
                         bound_over_true_median=float(np.median(b[e > 1e-14] / e[e > 1e-14]))))
    return rows


def boxes(z, cut, c_idx, h, kind):
    lo = z["sup_lo" if kind == "rho" else "wlo"][:, c_idx]
    hi = z["sup_hi" if kind == "rho" else "whi"][:, c_idx]
    s = z["s_ij"]
    c = float(z["vcuts"][c_idx])
    hv = float(z["hv"])
    m = np.sqrt(np.maximum(np.log(np.maximum(s, 1e-300) * B32 / c), 0.0) / common.BETA)
    ok = ~np.isnan(lo[:, 0])
    lo_b = lo - hv / 2 - m[:, None]
    hi_b = hi + hv / 2 + m[:, None]
    n = np.where(ok[:, None], np.floor(hi_b / h) - np.ceil(lo_b / h) + 1, 0).astype(np.int64)
    n = np.maximum(n, 0)
    pts = n.prod(1)
    padded = (2 * n).prod(1)
    side = np.where(ok, (hi_b - lo_b).max(1), 0.0)
    L = 2 * m / h + 1
    return dict(ok=ok, pts=pts, padded=padded, side=side, L=L, m=m)


def main(names):
    rates = fft_rates()
    out = []
    for name in names:
        units = common.nwater_units(name)
        z = np.load(common.CACHE / f"boxes_{name}.npz")
        e = z["e_full"]
        e = 0.5 * (e + e.T)
        s = z["s_full"]
        out += pair_stats(name, e, units)
        out += bound_stats(name, s, e, units)
        E_ex = exact_E(name)
        meta = dict(name=name, kind="meta", nocc=e.shape[0], units=units,
                    E_pairs=-float(e.sum()), E_exact=E_ex,
                    dE_pairs_uEh=1e6 * (-float(e.sum()) - E_ex) if E_ex else None,
                    t_link_2thr=link_time(name), fft_ns_per_nlogn=rates)
        out.append(meta)
        tl = meta["t_link_2thr"]
        ez = np.maximum(z["e_ij"], 0)
        pair_e = np.maximum(e[z["i"], z["j"]], e[z["j"], z["i"]])
        for cut in PAIR_CUTS:
            sel = pair_e >= cut
            for ci, c in enumerate(z["vcuts"]):
                # value truncation: first-order energy lost (monopole+dipole estimate, boxes.py)
                # and the rigorous bound on what remains once that term is corrected, (δ|v|δ)
                dm = z["out_mass"][sel, ci]
                mult = np.where(z["i"][sel] == z["j"][sel], 1.0, 2.0)
                first = z["dE_trunc"][sel, ci]
                second = TWO_OMEGA_SQRTPI * dm**2 * mult
                for h in HS:
                    rb = boxes(z, cut, ci, h, "rho")
                    wb = boxes(z, cut, ci, h, "W")
                    row = dict(name=name, kind="boxes", e_cut=cut, vcut=float(c), h=h,
                               n_pairs=int(sel.sum()),
                               missing_support=int((~rb["ok"][sel]).sum()),
                               rho_side_mean=float(rb["side"][sel].mean()),
                               rho_side_max=float(rb["side"][sel].max()),
                               rho_pts_mean=float(rb["pts"][sel].mean()),
                               rho_padded_mean=float(rb["padded"][sel].mean()),
                               W_side_mean=float(wb["side"][sel].mean()),
                               W_side_max=float(wb["side"][sel].max()),
                               W_pts_mean=float(wb["pts"][sel].mean()),
                               W_padded_mean=float(wb["padded"][sel].mean()),
                               margin_mean=float(rb["m"][sel].mean()),
                               becke_supp_mean=float(z["nbecke"][sel, ci].mean()),
                               becke_W_mean=float(z["wbecke"][sel, ci].mean()),
                               edge_pairs=int(z["edge"][sel, ci].sum()),
                               trunc_first_uEh_per_unit=1e6 * float(first.sum()) / units,
                               trunc_first_self_uEh_per_unit=1e6 * float(
                                   first[z["i"][sel] == z["j"][sel]].sum()) / units,
                               trunc_second_bound_uEh_per_unit=1e6 * float(second.sum()) / units)
                    for kind, bx in (("rho", rb), ("W", wb)):
                        npd = bx["padded"][sel].astype(float)
                        nlogn = float((npd * np.log2(np.maximum(npd, 2))).sum())
                        L3 = bx["L"][sel] ** 3
                        spread = float((2 * L3 * z["nbecke"][sel, ci]).sum())
                        gather = float((2 * L3 * z["wbecke"][sel, ci]).sum()) if kind == "W" \
                            else spread
                        t_fft = {k: v * 1e-9 * nlogn for k, v in rates.items()}
                        t_col = (spread + gather) / FLOPS
                        row[f"{kind}_sum_padded"] = float(npd.sum())
                        row[f"{kind}_sum_nlogn"] = nlogn
                        row[f"{kind}_t_fft_scipy"] = t_fft["scipy"]
                        row[f"{kind}_t_fft_ferric"] = t_fft["ferric"]
                        row[f"{kind}_t_colloc"] = t_col
                        row[f"{kind}_t_total"] = t_fft["scipy"] + t_col
                        if tl:
                            row[f"{kind}_ratio_link"] = (t_fft["scipy"] + t_col) / tl
                    out.append(row)
    with open(HERE / "results_pairs.jsonl", "a") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    for r in out:
        if r["kind"] in ("pairs", "target_cut", "meta"):
            print(json.dumps(r))
        elif r["kind"] == "boxes" and r["h"] == 1.0:
            print(f"{r['name']} e>={r['e_cut']:.0e} c={r['vcut']:.0e} h=1.0 pairs={r['n_pairs']} "
                  f"rho side {r['rho_side_mean']:.1f} pts {r['rho_pts_mean']:.0f} "
                  f"pad {r['rho_padded_mean']:.0f} | W side {r['W_side_mean']:.1f} "
                  f"pts {r['W_pts_mean']:.0f} | m {r['margin_mean']:.1f} becke {r['becke_supp_mean']:.0f}"
                  f"/{r['becke_W_mean']:.0f} | t_fft rho {r['rho_t_fft_scipy']:.1f}s W "
                  f"{r['W_t_fft_scipy']:.1f}s colloc rho {r['rho_t_colloc']:.1f} W "
                  f"{r['W_t_colloc']:.1f} | link {meta['t_link_2thr']:.0f} | trunc 1st "
                  f"{r['trunc_first_uEh_per_unit']:.3g} 2nd<= {r['trunc_second_bound_uEh_per_unit']:.2g}"
                  f" /unit edge {r['edge_pairs']}")


if __name__ == "__main__":
    main(sys.argv[1:])
