"""Sympy check of the long-range local fit (`ferric-rpa/src/lr_local_fit.rs`, book section
"A local fit without steps", subsection "Local fit of the long range").

Claims, on a symbolic 3-function metric and one column of integrals:
 1. window holds everything (u = 0): c = V^-1 B, fitted integrals V c = B, factor F V c = F B.
 2. the penalty fit c = g (g V g + u V_0)^-1 g B with g^2 = 1 - u has the diagonal-block
    identity  g V g + u V_0 = V on the diagonal shell blocks (g^2 + u = 1).
 3. a shell with u = 1 (outside the window) has g = 0, so its coefficient is 0: the fit equals
    the fit on the remaining shells alone.
"""
import sympy as sp

a, b, c, d, e, f = sp.symbols("a b c d e f", positive=True)
V = sp.Matrix([[a, d, e], [d, b, f], [e, f, c]])
B = sp.Matrix(sp.symbols("B0 B1 B2"))
Fv = sp.eye(3)  # any factor F: the claim is linear in F

def fit(u):
    g = sp.diag(*[sp.sqrt(1 - x) for x in u])
    V0 = sp.diag(*[V[i, i] for i in range(3)])
    U = sp.diag(*u)
    M = g * V * g + U * V0
    return g * M.inv() * g * B, M

c0, _ = fit([0, 0, 0])
assert sp.simplify(c0 - V.inv() * B) == sp.zeros(3, 1), "claim 1: c = V^-1 B"
assert sp.simplify(V * c0 - B) == sp.zeros(3, 1), "claim 1: V c = B"

u1 = sp.symbols("u1", positive=True)
_, M = fit([0, u1, 0])
assert sp.simplify(M[1, 1] - V[1, 1]) == 0, "claim 2: diagonal block is V_PP"

c3, _ = fit([0, 0, 1])
keep = V[:2, :2].inv() * B[:2, :]
assert sp.simplify(c3[2]) == 0 and sp.simplify(c3[:2, :] - keep) == sp.zeros(2, 1), "claim 3"
print("lr_local_fit claims: ok")
