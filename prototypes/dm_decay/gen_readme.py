"""README.md = README.tmpl.md with {{table}} placeholders filled from results/*.json."""
import re
from pathlib import Path

import report as R

alk = ["alkane_16_def2-svp", "alkane_32_def2-svp", "alkane_64_def2-svp"]
wat = ["water_16_def2-svp", "water_32_def2-svp"]
cc = ["alkane_16_cc-pvdz"]


def binned(stem, step=4, maxd=64):
    return R.table_binned(R.load(stem), step=step, maxd=maxd)


T = {
    "counts_alk": R.table_counts(alk),
    "counts_wat": R.table_counts(wat),
    "growth": R.growth(alk) + "\n\n" + R.growth(wat),
    "reach": R.table_reach(alk) + "\n\n" + R.table_reach(wat),
    "binned_c64": binned("alkane_64_def2-svp"),
    "binned_w32": binned("water_32_def2-svp", step=2, maxd=26),
    "errors_c64": R.table_errors(["alkane_64_def2-svp"]),
    "errors_w32": R.table_errors(["water_32_def2-svp"]),
    "errors_c16": R.table_errors(["alkane_16_def2-svp"]),
    "matched": R.table_matched(alk + wat + cc),
    "extents": R.table_extent(alk + wat + cc),
    "backtransform": R.table_backtransform(),
}
tmpl = Path(__file__).with_name("README.tmpl.md").read_text()
out = re.sub(r"\{\{(\w+)\}\}", lambda m: T[m.group(1)].strip("\n"), tmpl)
Path(__file__).with_name("README.md").write_text(out)
print("README.md", len(out))
