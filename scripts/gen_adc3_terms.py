#!/usr/bin/env python3
"""Generate crates/ferric-cc/src/adc3_terms.rs from PySCF's restricted EE-ADC.

The strict ADC(3) singlet matrix of a closed-shell reference is a long list of
contractions, which PySCF's `pyscf/adc/radc_ee.py` (`get_imds` for the singles
block M11, `matvec` for the rest) spells out one einsum per term. This script
reads that file with `ast`, follows only the in-core branches (`eris.ovvv` and
`eris.vvvv` held densely, method "adc(3)"), and writes each einsum as one Rust
call. Every statement that holds an einsum is either translated or a hard
error: nothing is dropped silently, and the counts printed at the end are the
review surface.

    python scripts/gen_adc3_terms.py [path/to/radc_ee.py]

With no argument it reads the installed PySCF. The PySCF version and the
SHA-256 of the file read are written into the generated header; the file is
Apache-2.0 (Copyright 2014-2022 The PySCF Developers; authors Terrence Stahl,
Ning-Yuan Chen, Alexander Sokolov).
"""

from __future__ import annotations

import ast
import hashlib
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "crates" / "ferric-cc" / "src" / "adc3_terms.rs"

# PySCF local name -> field of the Rust `Adc3Ints` (`g`). PySCF names spaces
# c (core = occupied) and e (external = virtual); eris blocks are chemist
# (pq|rs) except vvvv, which is <ab|cd> = (ac|bd).
OPERANDS = {
    "t1_ccee": "g.t2_1",  # first-order doubles t_ijab
    "t2_ccee": "g.t2_2",  # second-order doubles
    "t2_ce": "g.t1_2",  # second-order singles t_ia
    "v_ccee": "g.oovv",
    "v_cece": "g.ovvo",
    "v_ceec": "g.ovvo",
    "v_cccc": "g.oooo",
    "v_cecc": "g.ovoo",
    "v_ccce": "g.ovoo",
    "v_ceee": "g.ovvv",
    "v_eeee": "g.vvvv",
    "e_extern": "g.ev",
    "e_core": "g.eo",
}

# The same operands as `Op` variants, for the M11 term table.
OP_VARIANT = {
    "g.t2_1": "T2_1",
    "g.t2_2": "T2_2",
    "g.t1_2": "T1_2",
    "g.oovv": "Oovv",
    "g.ovvo": "Ovvo",
    "g.oooo": "Oooo",
    "g.ovoo": "Ovoo",
    "g.ovvv": "Ovvv",
    "g.vvvv": "Vvvv",
    "g.ev": "Ev",
    "g.eo": "Eo",
}
TARGET_VARIANT = {"full": "Full", "vir_diag": "VirDiag", "occ_diag": "OccDiag"}

# Branch tests: value taken for an in-core ADC(3) run.
TESTS = {
    "adc.method not in ('adc(2)', 'adc(2)-x', 'adc(3)')": False,
    "adc.method == 'adc(3)'": True,
    "adc.method == 'adc(2)-x' or adc.method == 'adc(3)'": True,
    "eris.ovvv is None": False,
    "eris.vvvv is None": False,
    "isinstance(eris.vvvv, list)": False,
    "M_ab is None": False,
    "eris is None": False,
}


def fail(node: ast.AST, msg: str) -> None:
    raise SystemExit(f"gen_adc3_terms: line {getattr(node, 'lineno', '?')}: {msg}")


def has_einsum(node: ast.AST) -> bool:
    return any(
        isinstance(n, ast.Attribute)
        and n.attr == "einsum"
        or isinstance(n, ast.Name)
        and n.id == "einsum"
        for n in ast.walk(node)
    )


def coef_and_call(node: ast.expr) -> tuple[Fraction, ast.Call]:
    """`c * einsum(...)`, `-einsum(...)`, `einsum(...).copy()/.reshape(-1)`."""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        c, call = coef_and_call(node.operand)
        return -c, call
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        return const(node.left) * coef_and_call(node.right)[0], coef_and_call(
            node.right
        )[1]
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        if node.func.attr in ("copy", "reshape"):
            return coef_and_call(node.func.value)
        if node.func.attr == "einsum":
            return Fraction(1), node
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "einsum"
    ):
        return Fraction(1), node
    fail(node, f"unrecognised einsum term: {ast.unparse(node)}")
    raise AssertionError


def const(node: ast.expr) -> Fraction:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return Fraction(node.value)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        return const(node.left) / const(node.right)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -const(node.operand)
    fail(node, f"not a constant: {ast.unparse(node)}")
    raise AssertionError


def rust_f64(c: Fraction) -> str:
    v = float(c)
    s = repr(v)
    return s if "." in s or "e" in s else s + ".0"


class Gen:
    def __init__(self, func: str) -> None:
        self.func = func
        self.lines: list[str] = []
        self.locals: set[str] = set()
        self.y = None  # what `Y` is bound to in matvec
        self.count = 0
        self.skipped: list[str] = []
        self.table: list[str] = []  # M11 terms as `Term` literals

    # --------------------------------------------------------------- operands
    def operand(self, node: ast.expr) -> str:
        if isinstance(node, ast.Name):
            if node.id in OPERANDS:
                return OPERANDS[node.id]
            if node.id == "Y":
                if self.y is None:
                    fail(node, "Y used before it is bound")
                return self.y
            if node.id in ("r2",):
                return "r2"
            if node.id in self.locals:
                return node.id.lower()
        fail(node, f"unknown operand {ast.unparse(node)}")
        raise AssertionError

    def ein(self, call: ast.Call) -> str:
        spec = call.args[0]
        if not (isinstance(spec, ast.Constant) and isinstance(spec.value, str)):
            fail(call, "einsum spec is not a literal")
        # r1 and r2 are `&ArrayD` parameters already; everything else is owned.
        ops = ", ".join(
            o if o in ("r1", "r2") else f"&{o}"
            for o in (self.operand(a) for a in call.args[1:])
        )
        return f'ein_n("{spec.value}", &[{ops}])?'

    # ---------------------------------------------------------------- walking
    def walk(self, body: list[ast.stmt]) -> None:
        for st in body:
            self.stmt(st)

    def stmt(self, st: ast.stmt) -> None:
        if isinstance(st, ast.If):
            key = ast.unparse(st.test).replace('"', "'")
            if key not in TESTS:
                fail(st, f"unknown branch test {key}")
            self.walk(st.body if TESTS[key] else st.orelse)
            return
        if isinstance(st, ast.FunctionDef):
            if st.name == "sigma_":
                self.walk(st.body)
                return
            fail(st, f"nested def {st.name}")
        if isinstance(st, (ast.For, ast.While)):
            if has_einsum(st):
                fail(st, "einsum inside a loop on the in-core path")
            return
        if isinstance(st, ast.AugAssign):
            self.aug(st)
            return
        if isinstance(st, ast.Assign):
            self.assign(st)
            return
        if isinstance(st, ast.Expr) and has_einsum(st):
            fail(st, f"bare einsum statement {ast.unparse(st)}")
        if isinstance(st, ast.Return) and has_einsum(st):
            fail(st, "einsum in return")
        self.skipped.append(ast.unparse(st).splitlines()[0])

    def target(self, t: ast.expr) -> str:
        src = ast.unparse(t)
        table = {
            "M_ab": "full",
            "M_ab[:, vir_list, :, vir_list]": "vir_diag",
            "M_ab[occ_list, :, occ_list, :]": "occ_diag",
            "s[s1:f1]": "s1",
            "s[s2:f2]": "s2",
        }
        if src in table:
            return table[src]
        if isinstance(t, ast.Name) and t.id in self.locals:
            return "local:" + t.id
        fail(t, f"unknown target {src}")
        raise AssertionError

    def emit_add(self, tgt: str, coef: Fraction, expr: str) -> None:
        c = rust_f64(coef)
        if tgt in ("full", "vir_diag", "occ_diag"):
            self.lines.append(f"m.{tgt}({c}, &{expr});")
        elif tgt in ("s1", "s2"):
            self.lines.append(f"{tgt}.scaled_add({c}, &{expr});")
        else:
            self.lines.append(f"{tgt[6:].lower()}.scaled_add({c}, &{expr});")
        self.count += 1

    def aug(self, st: ast.AugAssign) -> None:
        tgt = self.target(st.target)
        sign = {ast.Add: 1, ast.Sub: -1}.get(type(st.op))
        if sign is None:
            fail(st, "augmented op other than += / -=")
        v = st.value
        # `s[s2:f2] += M_11Y0.reshape(-1)`: add a local.
        if (
            isinstance(v, ast.Call)
            and isinstance(v.func, ast.Attribute)
            and v.func.attr == "reshape"
        ):
            inner = v.func.value
            if isinstance(inner, ast.Name) and inner.id in self.locals:
                self.lines.append(
                    f"{tgt}.scaled_add({float(sign)!r}, &{inner.id.lower()});"
                )
                return
        if isinstance(v, ast.Name) and v.id in self.locals:
            self.lines.append(f"{tgt}.scaled_add({float(sign)!r}, &{v.id.lower()});")
            return
        # The ladder `np.dot(temp, eris.vvvv)`: temp = Y as (oo, vv).
        src = ast.unparse(v)
        if "np.dot(temp, eris.vvvv)" in src:
            if self.y != "r2":
                fail(st, "ladder on a non-doubles Y")
            self.emit_add(
                tgt, Fraction(sign), 'ein_n("ijab,abcd->ijcd", &[r2, &g.vvvv])?'
            )
            return
        if tgt == "s1" and "M_" in src:
            fail(st, "M11 product is not augmented in PySCF")
        if not has_einsum(v):
            fail(st, f"non-einsum update {src}")
        coef, call = coef_and_call(v)
        if tgt in TARGET_VARIANT:
            self.add_term(tgt, coef * sign, call)
            return
        self.emit_add(tgt, coef * sign, self.ein(call))

    def add_term(self, tgt: str, coef: Fraction, call: ast.Call) -> None:
        """One M11 term as a `Term` literal of the table."""
        spec = call.args[0]
        if not (isinstance(spec, ast.Constant) and isinstance(spec.value, str)):
            fail(call, "einsum spec is not a literal")
        ops = []
        for a in call.args[1:]:
            o = self.operand(a)
            if o not in OP_VARIANT:
                fail(a, f"M11 operand {o} has no Op variant")
            ops.append(f"Op::{OP_VARIANT[o]}")
        self.table.append(
            f"    Term {{ target: Target::{TARGET_VARIANT[tgt]}, coef: {rust_f64(coef)}, "
            f'spec: "{spec.value}", ops: &[{", ".join(ops)}] }},'
        )
        self.count += 1

    def assign(self, st: ast.Assign) -> None:
        if len(st.targets) != 1:
            fail(st, "multiple assignment")
        t = st.targets[0]
        src = ast.unparse(st)
        if isinstance(t, ast.Name) and t.id == "Y":
            rhs = ast.unparse(st.value)
            if rhs.startswith("r1.reshape"):
                self.y = "r1"
            elif rhs == "r2":
                self.y = "r2"
            else:
                fail(st, f"unknown binding of Y: {rhs}")
            return
        if not has_einsum(st.value) or ast.unparse(st.value) == "lib.einsum":
            self.skipped.append(src.splitlines()[0])
            return
        if isinstance(t, ast.Subscript):
            # `s[s1:f1] = lib.einsum('ab,b->a', M_, r1)`: the M11 product,
            # written by hand in adc3.rs.
            if ast.unparse(t) == "s[s1:f1]" and "'ab,b->a', M_, r1" in ast.unparse(
                st.value
            ):
                self.skipped.append(src + "   [M11 product: adc3.rs]")
                return
            fail(st, f"einsum assigned to a subscript {src}")
        if not isinstance(t, ast.Name):
            fail(st, "assignment target")
        coef, call = coef_and_call(st.value)
        expr = self.ein(call)
        if coef != 1:
            expr = f"{expr} * {rust_f64(coef)}"
        name = t.id.lower()
        if t.id in self.locals:
            self.lines.append(f"{name} = {expr};")
        else:
            self.locals.add(t.id)
            self.lines.append(f"let mut {name} = {expr};")
        self.count += 1


def function(tree: ast.Module, name: str) -> ast.FunctionDef:
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise SystemExit(f"gen_adc3_terms: no function {name}")


def main() -> None:
    if len(sys.argv) > 1:
        path = Path(sys.argv[1])
        version = "unknown (path given)"
    else:
        import pyscf

        path = Path(pyscf.__file__).parent / "adc" / "radc_ee.py"
        version = pyscf.__version__
    text = path.read_text()
    digest = hashlib.sha256(text.encode()).hexdigest()
    tree = ast.parse(text)

    imds = Gen("get_imds")
    imds.walk(function(tree, "get_imds").body)
    sigma = Gen("matvec")
    sigma.walk(function(tree, "matvec").body)

    def body(g: Gen) -> str:
        return "\n".join("    " + ln for ln in g.lines)

    if imds.lines:
        raise SystemExit(
            "gen_adc3_terms: get_imds produced statements outside the table"
        )
    table = "\n".join(imds.table)

    locals_note = ", ".join(sorted(n.lower() for n in sigma.locals)) or "none"
    out = f"""\
// SPDX-License-Identifier: Apache-2.0
//
// This file alone is licensed under Apache-2.0 only, not under Ferric's
// "MIT OR Apache-2.0": it is derived from PySCF's pyscf/adc/radc_ee.py, which
// is Apache-2.0 (Ferric ships the license text as LICENSE-APACHE).
//
// Attribution notices from PySCF's NOTICE file that pertain to this file:
//   Copyright 2014-2024 The PySCF Developers.
//   radc_ee.py: Copyright 2014-2022 The PySCF Developers; authors Terrence
//   Stahl, Ning-Yuan Chen and Alexander Sokolov.
//
// @generated by scripts/gen_adc3_terms.py from PySCF {version}
// pyscf/adc/radc_ee.py sha256 {digest}
// Do not edit by hand: regenerate. The contractions are PySCF's, one Rust
// call per einsum, in-core branches of `get_imds` ({imds.count} terms) and
// `matvec` ({sigma.count} terms; locals {locals_note}).
#![allow(clippy::too_many_lines)]

use super::adc3::{{ein_n, Adc3Ints, Op, Target, Term}};
use ferric_core::FerricError;
use ndarray::ArrayD;

/// Every term of PySCF `get_imds` past the zeroth order (the orbital-energy
/// diagonal is set by `M11Builder::new`), in PySCF's order; evaluated by
/// `adc3::m11_from_terms`.
pub(super) const M11_TERMS: &[Term] = &[
{table}
];

/// Every term of PySCF `matvec` past the M11 product and the doubles
/// diagonal: adds into `s1` (o, v) and `s2` (o, o, v, v) for the singles part
/// `r1` and doubles part `r2` of a trial vector.
pub(super) fn sigma_terms(
    g: &Adc3Ints,
    r1: &ArrayD<f64>,
    r2: &ArrayD<f64>,
    s1: &mut ArrayD<f64>,
    s2: &mut ArrayD<f64>,
) -> Result<(), FerricError> {{
{body(sigma)}
    Ok(())
}}
"""
    OUT.write_text(out)
    import shutil
    import subprocess

    if shutil.which("rustfmt"):
        subprocess.run(["rustfmt", "--edition", "2021", str(OUT)], check=True)
    print(
        f"wrote {OUT.relative_to(ROOT)}: get_imds {imds.count} terms, matvec {sigma.count} terms"
    )
    print(f"PySCF {version}, sha256 {digest}")
    for g in (imds, sigma):
        print(f"-- statements without an einsum skipped in {g.func}:")
        for s in g.skipped:
            print("   ", s)


if __name__ == "__main__":
    main()
