"""DQG, DQG+T2 (M1,M2 full), and FCI for one system/geometry (Loewdin frame)."""

import sys, json, time, numpy as np
import systems as S, dualcert as dc, nrep


def run(name, x, full=("M1", "M2")):
    s = S.system(name, x, frame="lowdin")
    prob = S.problem(s)
    T2 = nrep.T2Space(prob.sp)
    r0 = nrep.solve_master(prob, T2, spin_resolved=False)  # = dual-cert DQG
    rb = nrep.solve_master(
        prob, T2
    )  # DQG + Gamma3 with spin-resolved contraction, no T2
    r1 = nrep.solve_master(prob, T2, full=full)
    d = dict(
        system=name,
        x=x,
        e_fci=s["e_fci"],
        e_dqg=r0["e"],
        e_dqg_sr=rb["e"],
        e_t2=r1["e"],
        st_sr=rb["status"],
        t_dqg=r0["time"],
        t_t2=r1["time"],
        st0=r0["status"],
        st1=r1["status"],
        dims=T2.dims(),
    )
    d["gap_dqg_mEh"] = 1e3 * (d["e_fci"] - d["e_dqg"])
    d["gap_t2_mEh"] = 1e3 * (d["e_fci"] - d["e_t2"])
    d["dqg_to_t2_mEh"] = 1e3 * (d["e_t2"] - d["e_dqg"])
    return d


if __name__ == "__main__":
    d = run(
        sys.argv[1],
        float(sys.argv[2]),
        full=tuple(sys.argv[3].split(",")) if len(sys.argv) > 3 else ("M1", "M2"),
    )
    print(json.dumps(d))
