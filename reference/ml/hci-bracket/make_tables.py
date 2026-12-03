"""Markdown tables from results/<system>.json (all numbers in mEh unless noted)."""

import json
import sys

m = 1000.0


def f(x, p=3):
    if x is None:
        return "n/a"
    return f"{x:.{p}f}" if abs(x) >= 10 ** (-p) or x == 0 else f"{x:.2e}"


def main(name):
    R = json.load(open(f"results/{name}.json"))
    lam = R["fci_roots"]
    ef = lam[0]
    N, neff = R["n_dets"], R["n_eff"]
    rows = R["rows"]
    out = []
    out.append(
        f"### {name}: FCI space {N} dets (Ms=0, no symmetry), {neff} of them carry weight in the FCI "
        f"ground state (>1e-9); FCI roots {', '.join(f'{x:.6f}' for x in lam)}  (gap E1-E0 = "
        f"{(lam[1] - lam[0]) * m:.1f} mEh)\n"
    )
    out.append(
        "**T1. Variational / PT2 / Temple (oracle E1).** err = E - E_FCI; width = E - L (mEh). "
        "`n_fo` = determinants in H|psi> (first-order space, what HCI touches).\n"
    )
    out.append(
        "| delta | n_det | % of FCI | % of eff. | n_fo % | err_var | var (Eh^2) | err_var+PT2 | "
        "Temple L-E_FCI | width | width/err | PT2 pos |"
    )
    out.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        if r["E"] >= lam[1]:
            out.append(
                f"| {r['tag']} | {r['nS']} | {100 * r['nS'] / N:.2f} | {100 * r['nS'] / neff:.2f} | "
                f"{100 * r['n_first_order'] / N:.1f} | {f(r['err'] * m)} | {r['var']:.2e} | "
                f"{f(r['err_pt2'] * m)} | invalid (E >= E1) | - | - | - |"
            )
            continue
        L = r["temple_oracle"]
        w = r["E"] - L
        pos = (r["E"] + r["pt2"] - L) / w if w > 0 else None
        out.append(
            f"| {r['tag']} | {r['nS']} | {100 * r['nS'] / N:.2f} | {100 * r['nS'] / neff:.2f} | "
            f"{100 * r['n_first_order'] / N:.1f} | {f(r['err'] * m)} | {r['var']:.2e} | "
            f"{f(r['err_pt2'] * m)} | {f((L - ef) * m)} | {f(w * m)} | "
            f"{f(w / r['err'], 1) if r['err'] > 1e-12 else 'n/a'} | {f(pos, 2)} |"
        )
    out.append(
        "\nPT2 pos = (E_var + PT2 - L)/(E_var - L): 0 = on the lower bound, 1 = on E_var, "
        ">1 above E_var (wrong sign), <0 below the lower bound.\n"
    )
    ks = ["2", "3", "4", "5", "6"]
    for j, title in (
        (
            1,
            "Lehmann j=1 (Temple on the k-step Lanczos Ritz vector), seed rho = oracle E1",
        ),
        (2, "Lehmann j=2 (two lowest Ritz vectors), seed rho = oracle E2 (third root)"),
        (3, "Lehmann j=3, seed rho = oracle E3 (fourth root)"),
    ):
        key = f"lm_j{j}_oracle"
        out.append(
            f"**T2.{j}. {title}.** Entry: L - E_FCI (mEh) / bracket width theta1(k) - L (mEh) (x ratio to the true error theta1(k) - E_FCI); "
            "n/a = condition theta_j < rho not met. Cost row: % of FCI space in the k-th Krylov vector.\n"
        )
        out.append("| delta | n_det | " + " | ".join(f"k={k}" for k in ks) + " |")
        out.append("|---|---:|" + "---:|" * len(ks))
        for r in rows:
            cells = []
            for k in ks:
                d = r["lanczos_k"].get(k, {})
                L = d.get(key)
                if L is None:
                    cells.append("n/a")
                else:
                    wd = d["theta1_err"] + ef - L
                    cells.append(
                        f"{(L - ef) * m:.3f} / {wd * m:.3f} (x{wd / d['theta1_err']:.1f})"
                    )
            out.append(f"| {r['tag']} | {r['nS']} | " + " | ".join(cells) + " |")
        sup = rows[-1]["lanczos_k"]
        out.append(
            "| support % (last row) | | "
            + " | ".join(f"{100 * sup[k]['support'] / N:.1f}" for k in ks)
            + " |\n"
        )
    out.append(
        "**T3. PM-style self-consistent chain (seed at oracle E_{m+1}, chain down to level 1).** "
        "L - E_FCI (mEh).\n"
    )
    out.append(
        "| delta | n_det | "
        + " | ".join(f"m={m_},k={k}" for m_ in (2, 3) for k in ("3", "4", "6"))
        + " |"
    )
    out.append("|---|---:|" + "---:|" * 6)
    for r in rows:
        cells = []
        for m_ in (2, 3):
            for k in ("3", "4", "6"):
                v = r["lanczos_k"].get(k, {}).get(f"pm_chain_m{m_}_oracle")
                cells.append("n/a" if v is None else f"{(v - ef) * m:.3f}")
        out.append(f"| {r['tag']} | {r['nS']} | " + " | ".join(cells) + " |")
    out.append(
        "\n**T4. Non-oracle seeds (NOT rigorous).** L - E_FCI (mEh); a positive entry = bound VIOLATED. "
        "S-seed: rho = 2nd root of H restricted to the selected space (an upper bound of E1). "
        "Ritz-seed: rho = 2nd Ritz value of the same k-step Krylov space.\n"
    )
    out.append(
        "| delta | n_det | Temple S-seed | LM k=3 S | LM k=6 S | LM k=3 Ritz | LM k=6 Ritz | E1 err of S seed |"
    )
    out.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    viol = 0
    tot = 0
    for r in rows:
        t = r["temple_S2"]
        c3, c6 = r["lanczos_k"]["3"], r["lanczos_k"]["6"]
        vals = [
            t,
            c3.get("lm_j1_Sseed"),
            c6.get("lm_j1_Sseed"),
            c3.get("lm_j1_ritzseed"),
            c6.get("lm_j1_ritzseed"),
        ]
        for v in vals:
            if v is not None:
                tot += 1
                viol += v > ef + 1e-12
        out.append(
            f"| {r['tag']} | {r['nS']} | "
            + " | ".join("n/a" if v is None else f"{(v - ef) * m:.3f}" for v in vals)
            + f" | {f(r['theta2_S_err'] * m, 1)} |"
        )
    out.append(f"\nviolations among the {tot} non-oracle entries above: {viol}\n")
    # oracle-seed violation scan
    tv = tt = 0
    for r in rows:
        tt += 1
        tv += r["temple_oracle"] > ef + 1e-12
        for d in r["lanczos_k"].values():
            for k_, v in d.items():
                if ("oracle" in k_) and v is not None:
                    tt += 1
                    tv += v > ef + 1e-12
    out.append(f"Oracle-seeded bounds checked: {tt}, violations: {tv}.\n")
    open(f"results/tables_{name}.md", "w").write("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main(sys.argv[1])
