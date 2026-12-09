"""HF / CISD / CCSD / CCSD(T) / FCI reference energies for every point of the study (same active space:
CISD is in the determinant space of the SAME active-space integrals; CCSD(T) is ferric's, density-fitted
reference integrals with the def2-universal-jkfit auxiliary basis, frozen core as in the active space)."""

import sys, json
import ferric
from hsj_systems import load, make_mol, N_CORE
from hsj_ref import cisd

out = "data/refs.jsonl"
for spec in sys.argv[1:]:
    name, basis = spec.split(":")
    for sc in (1.0, 2.0):
        s = load(name, basis, sc)
        rec = dict(
            sys=name,
            basis=basis,
            scale=sc,
            n=s["n"],
            nocc=s["na"],
            E_hf=s["E_hf"],
            E_fci=s["E_fci"],
        )
        rec["E_cisd"] = cisd(s)
        mol = make_mol(name, sc)
        bs = ferric.BasisSet.bundled(basis)
        aux = ferric.BasisSet.bundled("def2-universal-jkfit")
        try:
            r = ferric.run_ccsd_t(mol, bs, aux, frozen_core=N_CORE[name])
            rec["E_ccsd"] = s["E_hf"] + r.correlation_energy
            rec["E_ccsd_t"] = rec["E_ccsd"] + r.t_correction
        except Exception as e:
            rec["ccsd_error"] = str(e)[:200]
        c = rec["E_fci"] - rec["E_hf"]
        for k in ("cisd", "ccsd", "ccsd_t"):
            if "E_" + k in rec:
                rec["pct_" + k] = 100 * (rec["E_" + k] - rec["E_hf"]) / c
        print(json.dumps(rec), flush=True)
        open(out, "a").write(json.dumps(rec) + "\n")
