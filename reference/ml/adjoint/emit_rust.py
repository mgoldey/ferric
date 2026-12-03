"""Emit the adjoint programs as Rust (NOT compiled here: no cargo in this lane).

python reference/ml/adjoint/emit_rust.py   -> reference/ml/adjoint/emitted/*.rs
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import methods
from ferric import tensor_adjoint as ta
from ferric.tensor_program import Program, contract

out = Path(__file__).parent / "emitted"
out.mkdir(exist_ok=True)

chain = Program.trace(
    lambda a, b, c: contract("ij,jk,kl->il", a, b, c),
    (4, 5),
    (5, 6),
    (6, 3),
    name="chain",
)
(out / "chain.rs").write_text(chain.to_rust("chain"))
(out / "chain_vjp.rs").write_text(ta.vjp(chain, primal=True).to_rust("chain_vjp"))
res, obj = methods.lccd_programs(4, 6)
(out / "lccd_residual_vjp.rs").write_text(ta.vjp(res).to_rust("lccd_residual_vjp"))
_, _, hyl = methods.rimp2_programs(24, 5, 19, 84)
(out / "rimp2_energy_vjp.rs").write_text(
    ta.vjp(hyl, wrt=range(1, 7), primal=True).to_rust("rimp2_energy_vjp")
)
for f in sorted(out.glob("*.rs")):
    print(f.name, len(f.read_text().splitlines()), "lines")
