"""Render results/*.json into results/tables.md (markdown used by README.md)."""

import json, sys, numpy as np
import geoms

lvl = sys.argv[1] if len(sys.argv) > 1 else "tq"
o = json.load(open(f"results/fit_{lvl}.json"))
COLS = [
    "raw",
    "B1_global_scale",
    "B2_type_scale",
    "B2b_type_os_ss_scale",
    "B3_global_ontop",
    "ours_full",
]
SHORT = [
    "raw DZ",
    "B1 global scale",
    "B2 type scale",
    "B2b type OS/SS",
    "B3 global on-top",
    "**ours**",
]
out = []
w = out.append

# per-molecule table (FC), error = model - CBS in mEh
w(f"### Held-out molecules, valence (frozen-core) correlation energy, CBS = {lvl}\n")
w("| mol | E_corr(DZ) | E_corr(CBS) | increment | " + " | ".join(SHORT) + " |")
w("|---|---|---|---|" + "---|" * len(COLS))
for n in geoms.TEST:
    t = o["tot_FC"]["raw"][n]
    errs = [o["test_FC"]["mols"][n][c] * 1e3 for c in COLS]
    w(
        f"| {n} | {t['dz']:.5f} | {t['cbs']:.5f} | {1e3 * (t['cbs'] - t['dz']):.1f} mEh | "
        + " | ".join(f"{e:+.2f}" for e in errs)
        + " |"
    )
w("\n(errors = model - CBS in mEh; negative = over-corrected)\n")
for lab, nm in (
    ("FC", "valence (frozen-core) pairs"),
    ("AE", "all-electron incl. core pairs (CAVEAT: see README)"),
):
    w(f"\n**Aggregate, test set, {nm}**\n")
    w(
        "| method | MAE mEh | residual as % of CBS increment (pooled) | x better than B1 |"
    )
    w("|---|---|---|---|")
    S = o[f"test_{lab}"]["mols"]["_summary"]
    b1 = S["B1_global_scale"]["mae_mEh"]
    for c, s in zip(
        COLS + ["ours_noZ", "ours_noP", "ours_P_only", "ours_full_dist"],
        SHORT
        + [
            "ours, no Z feature",
            "CONTROL: ours with on-top P removed",
            "ours, P only",
            "ours + pair distance",
        ],
    ):
        v = S[c]
        w(
            f"| {s} | {v['mae_mEh']:.2f} | {v['pct_of_increment']:.2f}% | {b1 / v['mae_mEh']:.1f} |"
        )
rx = o["test_FC"]["rxn"]
w("\n### Reaction energies (valence/FC), error vs CBS reaction energy, mEh\n")
w("| reaction | CBS dE | " + " | ".join(SHORT) + " |")
w("|---|---|" + "---|" * len(COLS))
for rn, v in rx.items():
    w(
        f"| {rn} | {v['cbs_mEh']:+.2f} | "
        + " | ".join(f"{v[c]:+.2f}" for c in COLS)
        + " |"
    )
mae = {
    c: float(np.mean([abs(v[c]) for v in rx.values()]))
    for c in COLS + ["ours_noZ", "ours_noP", "ours_P_only"]
}
w("| **MAE** | | " + " | ".join(f"**{mae[c]:.2f}**" for c in COLS) + " |")
rng = np.random.default_rng(0)
keys = list(rx)
ratios = []
for _ in range(4000):
    idx = rng.integers(0, len(keys), len(keys))
    num = np.mean([abs(rx[keys[i]]["raw"]) for i in idx])
    den = np.mean([abs(rx[keys[i]]["ours_full"]) for i in idx])
    ratios.append(num / den)
w(
    f"\nreaction-MAE improvement raw/ours = {mae['raw'] / mae['ours_full']:.2f}x (bootstrap over the {len(keys)} reactions, 95% CI "
    f"[{np.percentile(ratios, 2.5):.2f}, {np.percentile(ratios, 97.5):.2f}]); ours vs B1: {mae['B1_global_scale'] / mae['ours_full']:.2f}x\n"
)
w("\n### Leave-one-molecule-out (refit without the molecule), valence energy\n")
for key, nm in (
    ("lomo_train_FC", "23 training molecules"),
    ("lomo_all_FC", "all 31 molecules (all 11 reactions)"),
):
    w(f"\n**{nm}**\n")
    w("| method | mol MAE mEh | % of increment | reaction MAE (raw DZ) |")
    w("|---|---|---|---|")
    for m, v in o[key].items():
        r = (
            "n/a"
            if v["rxn_mae_mEh"] is None
            else f"{v['rxn_mae_mEh']:.2f} ({v['rxn_raw_mae_mEh']:.2f})"
        )
        w(f"| {m} | {v['mae_mEh']:.2f} | {v['pct_of_increment']:.2f}% | {r} |")
w("\n### Fitted parameters (ours_full; per pair type)\n")
w("```\n" + json.dumps(o["params"]["ours_full"], indent=1) + "\n```")
w(
    f"\nglobal scale s (FC) = {o['s_global_fc']:.4f}, (AE) = {o['s_global_ae']:.4f}; B3 c = {o['B3_c']:.4f}"
)
w(f"\nP_dz/P_qz on vv pairs (P_qz>1e-3): {o['P_dz_over_P_qz_vv']}")
w(
    f"\nmax |sum pair - canonical MP2| over all 31x3 calcs = {o['oracle_pairsum_max_abs']:.1e} Eh; min pair-matching overlap = {o['min_match']:.4f}"
)
open(f"results/tables_{lvl}.md", "w").write("\n".join(out))
print("\n".join(out))
