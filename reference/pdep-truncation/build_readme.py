import re, tables, cost_model, json, os, pdep_vs_naf

T = {
    "h2o_kept": tables.t_h2o_kept(),
    "size_mp2": tables.t_size(),
    "basis": tables.t_basis(),
    "ccd": tables.t_ccd(),
    "ccd_tz": tables.t_ccd(systems=(("hf", "cc-pvtz"), ("h2o", "cc-pvtz"))),
    "matched_water4": tables.t_matched("water4"),
    "matched_alk4": tables.t_matched("alk4"),
    "matched_h2o_tz": tables.t_matched("h2o", "cc-pvtz"),
    "combo": tables.t_combo(),
    "cc_compare": tables.t_cc_compare(),
    "cc_compare_tz": tables.t_cc_compare(
        systems=(("hf", "cc-pvtz"), ("h2o", "cc-pvtz"))
    ),
    "pno_size": tables.t_pno_size(),
    "binding": tables.t_binding(),
    "cost": cost_model.table(),
    "locality": tables.t_locality(),
    "spectrum": tables.t_spectrum(),
    "pdep_vs_naf": pdep_vs_naf.table(),
}
n, med, iqr, mx, mn = tables.binding_ratio()
T["bind_med"] = f"{med:.2f}"
T["bind_iqr"] = f"{iqr[0]:.2f}-{iqr[1]:.2f}"
T["bind_max"] = f"{mx:.2f}"
T["bind_min"] = f"{mn:.2f}"
T["n_basis"] = "python3 exp1_mp2.py <sys> <basis>"
s = open("README_template.md").read()
for k, v in T.items():
    s = s.replace("{{" + k + "}}", v)
assert "{{" not in s, re.findall(r"\{\{\w+\}\}", s)
open("README.md", "w").write(s)
print("README.md", len(s))
