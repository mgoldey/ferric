import os

H = os.path.dirname(os.path.abspath(__file__))
t = (
    open(os.path.join(H, "README_template.md"))
    .read()
    .replace("@@TABLES@@", open(os.path.join(H, "results/tables.md")).read())
)
open(os.path.join(H, "README.md"), "w").write(t)
