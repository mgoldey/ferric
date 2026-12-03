import subprocess, re

t = open("README.in").read()
gate = subprocess.run(
    ["python3", "summarize.py"], capture_output=True, text=True
).stdout
tables = subprocess.run(
    ["python3", "make_tables.py"], capture_output=True, text=True
).stdout
hs = subprocess.run(
    ["python3", "summarize_hs.py"], capture_output=True, text=True
).stdout
verdict = (
    open("VERDICT.md").read()
    if __import__("os").path.exists("VERDICT.md")
    else "(verdict pending)"
)
open("README.md", "w").write(
    t.replace("{{GATE}}", gate)
    .replace("{{TABLES}}", tables)
    .replace("{{HS}}", hs)
    .replace("{{VERDICT}}", verdict)
)
