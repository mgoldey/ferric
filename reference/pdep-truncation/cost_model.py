"""Flop model for RI-MP2 (closed shell, all electrons) with and without PDEP/NAF compression.
exact  = AO->MO transformation of B + 2 naux o^2 v^2 (pair integrals)
PDEP   = same transformation + Gram 2 naux^2 o v + eigh ~10 naux^3 + projection 2 naux M o v + 2 M o^2 v^2
(M = static-PDEP modes kept at 2e-5 Eh per occupied orbital; nao from o+v.)  A MODEL, not a timing."""

import json
from size_dep import run as size_run


def model(o, v, naux, M):
    nao = o + v
    tr = (
        2 * naux * nao * nao * o + 2 * naux * nao * o * v
    )  # (P|mu nu) -> (P|i nu) -> (P|ia)
    ex = tr + 2 * naux * o * o * v * v
    pd = (
        tr
        + 2 * naux**2 * o * v
        + 10 * naux**3
        + 2 * naux * M * o * v
        + 2 * M * o * o * v * v
    )
    pd_reuse = (
        tr + 2 * naux * M * o * v + 2 * M * o * o * v * v
    )  # modes already available (e.g. from a previous geometry/step)
    return ex, pd, pd_reuse


def table():
    rows = size_run(labs=("pdep_static",), per_occ=(2e-5,), comp="mp2")
    L = [
        "| system | o | v | naux | M (2e-5/occ) | exact RI-MP2 (GFlop) | PDEP incl. building modes | speed-up | PDEP, modes reused | speed-up |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        M = r[("pdep_static", 2e-5)]
        ex, pd, pr = model(r["o"], r["v"], r["naux"], M)
        L.append(
            f"| {r['sys']} | {r['o']} | {r['v']} | {r['naux']} | {M} | {ex / 1e9:.2f} | {pd / 1e9:.2f} | {ex / pd:.2f}x | {pr / 1e9:.2f} | {ex / pr:.2f}x |"
        )
    return "\n".join(L)


if __name__ == "__main__":
    print(table())
