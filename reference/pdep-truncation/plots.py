import json, numpy as np, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from size_dep import run as size_run
from summarize3 import env_kept

COL = {
    "pdep_static": "#1f77b4",
    "naf(p=0)": "#d62728",
    "frobenius": "#7f7f7f",
    "w=eps^-2": "#2ca02c",
    "pdep_w2.0": "#9467bd",
}
LAB = {
    "pdep_static": "PDEP static (w=0)",
    "naf(p=0)": "NAF (= int PDEP dw)",
    "frobenius": "Frobenius SVD (all blocks)",
    "w=eps^-2": "weight eps^-2",
    "pdep_w2.0": "PDEP at i*2.0",
}


def fig1():
    fig, ax = plt.subplots(2, 4, figsize=(15, 6.5), sharey=True)
    for r, name in enumerate(("h2o", "water4")):
        d = json.load(open(f"results/exp1_{name}_cc-pvdz.json"))
        for c, (k, t) in enumerate(
            ((1, "MP2 direct"), (2, "MP2 exchange"), (3, "MP2 total"), (4, "dRPA"))
        ):
            for lab in ("pdep_static", "naf(p=0)", "w=eps^-2", "frobenius"):
                cur = np.array(d["curves"][lab])
                ax[r, c].semilogy(
                    cur[:, 0] / d["naux"],
                    np.abs(cur[:, k]) + 1e-13,
                    "o-",
                    ms=3,
                    color=COL[lab],
                    label=LAB[lab],
                )
            ax[r, c].axhline(1e-5, color="k", lw=0.5, ls=":")
            ax[r, c].set_title(f"{name} {t}", fontsize=10)
            ax[r, c].set_xlabel("M / naux")
        ax[r, 0].set_ylabel("|dE| (Eh)")
    ax[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig("fig1_mp2_components.png", dpi=110)


def fig2():
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for lab, ls in (("pdep_static", "-"), ("naf(p=0)", "--")):
        rows = size_run(labs=(lab,))
        for t, cc in zip((2e-4, 2e-5, 2e-6), ("#aec7e8", "#1f77b4", "#08306b")):
            for fam, mk in (("h2o", "o"), ("water", "o"), ("alk", "s")):
                pass
        for fam, mk in (("water", "o"), ("alk", "s")):
            sel = [
                r
                for r in rows
                if r["sys"].startswith(fam) or (fam == "water" and r["sys"] == "h2o")
            ]
            for t, cc in zip((2e-4, 2e-5, 2e-6), ("#aec7e8", "#1f77b4", "#08306b")):
                o = [r["o"] for r in sel]
                m = [r[(lab, t)] for r in sel]
                if lab == "pdep_static":
                    ax[0].plot(
                        o,
                        m,
                        mk + "-",
                        color=cc,
                        label=f"{fam} {t:.0e}/occ" if True else None,
                    )
                    ax[1].plot(
                        o,
                        np.array(m) / np.array([r["naux"] for r in sel]),
                        mk + "-",
                        color=cc,
                    )
    ax[0].set_xlabel("occupied orbitals")
    ax[0].set_ylabel("M kept (static PDEP)")
    ax[1].set_ylabel("M kept / naux")
    ax[1].set_xlabel("occupied orbitals")
    ax[1].set_ylim(0, 1)
    ax[0].legend(fontsize=6)
    ax[0].set_title("modes needed at fixed error per occupied orbital")
    fig.tight_layout()
    fig.savefig("fig2_size.png", dpi=110)


def fig3():
    d = json.load(open("results/exp2_h2o_cc-pvdz.json"))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    labs = []
    for x in d["rows"]:
        if x["basis"] not in labs:
            labs.append(x["basis"])
    for lab in labs:
        rows = [x for x in d["rows"] if x["basis"] == lab]
        ax[0].semilogy(
            [x["M"] / d["naux"] for x in rows],
            np.abs([x["d_cc"] for x in rows]) + 1e-13,
            "o-",
            ms=3,
            label=lab,
        )
    ax[0].set_title("H2O CCD, |dE_CCD|")
    ax[0].legend(fontsize=6)
    ax[0].set_xlabel("M / naux")
    ax[0].set_ylabel("|dE| (Eh)")
    rows = [x for x in d["rows"] if x["basis"] == "pdep_static"]
    ax[1].semilogy(
        [x["M"] / d["naux"] for x in rows],
        np.abs([x["d_cc"] for x in rows]) + 1e-13,
        "o-",
        label="CCD (ov only)",
    )
    ax[1].semilogy(
        [x["M"] / d["naux"] for x in rows],
        np.abs([x["d_mp2"] for x in rows]) + 1e-13,
        "s-",
        label="MP2",
    )
    ax[1].semilogy(
        [x["M"] / d["naux"] for x in rows],
        np.abs([x["d_rpa"] for x in rows]) + 1e-13,
        "^-",
        label="dRPA",
    )
    ax[1].legend()
    ax[1].set_xlabel("M / naux")
    ax[1].set_title("static PDEP on the ov block only")
    fig.tight_layout()
    fig.savefig("fig3_ccd.png", dpi=110)


def fig4():
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3), sharey=True)
    for a, name in zip(ax, ("water4", "alk4", "h2o")):
        basis = "cc-pvtz" if name == "h2o" and False else "cc-pvdz"
        r = json.load(open(f"results/exp3_{name}_{basis}.json"))
        a.semilogy(
            [x["frac"] for x in r["pdep"]],
            np.abs([x["err"] for x in r["pdep"]]) + 1e-13,
            "o-",
            label="PDEP (M/naux)",
        )
        a.semilogy(
            [x["frac"] for x in r["naf"]],
            np.abs([x["err"] for x in r["naf"]]) + 1e-13,
            "s--",
            label="NAF (M/naux)",
        )
        a.semilogy(
            [x["frac"] for x in r["fno"]],
            np.abs([x["err"] for x in r["fno"]]) + 1e-13,
            "^-",
            label="FNO (nv/v)",
        )
        a.semilogy(
            [x["n_mean"] / r["v"] for x in r["pno"]],
            np.abs([x["err"] for x in r["pno"]]) + 1e-13,
            "v-",
            label="PNO-LMP2 (mean n/v)",
        )
        a.semilogy(
            [x["n_mean"] / r["v"] for x in r["pno"]],
            np.abs([x["err_corr"] for x in r["pno"]]) + 1e-13,
            "v:",
            label="PNO + pair corr.",
        )
        a.set_title(f"{name} {basis} RI-MP2")
        a.set_xlabel("compressed dimension / full")
        a.axhline(1e-5, color="k", lw=0.5, ls=":")
    ax[0].set_ylabel("|dE_MP2| (Eh)")
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig("fig4_compare.png", dpi=110)


if __name__ == "__main__":
    fig1()
    fig2()
    fig3()
    fig4()
