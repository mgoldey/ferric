#!/usr/bin/env python3
"""Strict ADC(3) singlets: every coded term against second-quantised operators.

Derivation and notation: `book/src/16-coupled-cluster/11-adc3.md#adc3-derivation`.

The code side is read from the Rust sources: the 470 rows of `M11_TERMS` and the
105 einsum statements of `sigma_terms` (crates/ferric-cc/src/adc3_terms.rs), and
the integral layouts and the 18 amplitude terms of crates/ferric-cc/src/adc3.rs.
A statement that does not parse is an error, so no term is skipped.

The reference side knows no term list. It holds H0 and V as matrices over all
Ms = 0 determinants of `no` doubly occupied and `nv` virtual orbitals, finds the
amplitudes of S from the condition that exp(-S) H exp(S) does not couple the
reference to excited determinants, and expands exp(-S) H exp(S) on singlet
singles and doubles order by order in V. The integrals come from random
symmetric RI factors and the orbital energies are random, so nothing but the
permutational symmetry of real orbitals is assumed.

Checks:
  bch-orders      (sympy, noncommuting) orders 1-3 of exp(-S) H exp(S) after
                  [H0, S1] = -V2 is used.
  singlet-metric  (sympy) norm of a singlet doubles state = 2 <y, (1 - P_ab/2) y>.
  code-text       the hand-written lines of adc3.rs (diagonals, denominators,
                  delta targets) are the ones evaluated here.
  amplitudes      t2(1), t1(2), t2(2) of the code = the amplitudes of S, and = the
                  spin-orbital formulas of the book.
  m11-zeroth .. m11-third, m12-first, m12-second, m21-first, m21-second,
  m22-first       each block at each order, code = definition.
  block-orders    no coded term has an order the strict scheme leaves out.
  rank-formulas   the block expressions of the book, by change of excitation rank.
  terms-visible   dropping any single coded term changes its block by far more
                  than the tolerance.
  pair-symmetry   the product keeps y_ijab = y_jiba.
  isr             the intermediate states built from the perturbed ground state by
                  Gram-Schmidt give the same matrix.
  exact-limit     lambda -> 0: the error of the lowest singlet root against full
                  CI falls as lambda^4.
  all-lines       the blocks again at (no, nv) = (5,3), (3,5), (4,4): as many
                  orbitals as any term has occupied and virtual lines, so no
                  combination of terms can vanish by running out of orbitals.

Mutations (each turns the named check red):
  one M11 row with two output indices exchanged                 [m11-third]
  one M11 row of second order at half weight                    [m11-second]
  the sign of one t1 t1 M11 term that sigma_terms applies       [m11-third]
  the coefficient -3 of a t2(1) ovoo term of M12 -> -2          [m12-second]
  the sign of one t2(1) ovvv term of M21                        [m21-second]
  the vvvv ladder of the doubles at half weight                 [m22-first]
  one ring of the second-order doubles with the wrong weight    [amplitudes]
  vvvv built as (ab|cd)                                         [amplitudes]
  the second-order singles left out of S                        [m12-second]
  the doubles intermediate states not projected on the singles  [isr]
  the 1/2 of the double commutator -> 1                         [bch-orders]
  the metric 1 - P/2 -> 1 - P                                   [singlet-metric]

Run: python3 scripts/cc_adc3_singlets_sympy.py    (about 30 s, 0.5 GB)
"""

import itertools
import os
import re
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sps
import sympy as sp

TOL = 1e-11
ORDER = 3
FAILED = []


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} [{name}] {detail}", flush=True)
    if not ok:
        FAILED.append(name)


def stop_if_failed():
    if FAILED:
        print(f"\n{len(FAILED)} check(s) failed: {FAILED}")
        sys.exit(1)


def ein(spec, *ops):
    return np.einsum(spec, *ops, optimize=True)


def largest(pairs):
    return max(float(np.abs(x - y).max()) for x, y in pairs)


# ------------------------------------------------------------- symbolic steps
HALF = sp.Rational(1, 2)  # of the double commutator
SWAP = sp.Rational(1, 2)  # of G = 1 - P_ab / 2


def symbolic(half=HALF, swap=SWAP):
    h0, v, v2, s1, s2, s3 = sp.symbols("H0 V V2 S1 S2 S3", commutative=False)
    lam = sp.Symbol("lam")

    def com(a, b):
        return sp.expand(a * b - b * a)

    s = lam * s1 + lam**2 * s2 + lam**3 * s3
    total, term = h0 + lam * v, h0 + lam * v
    for k in range(1, 4):
        term = sp.expand(com(term, s) / k)
        term = sum(term.coeff(lam, n) * lam**n for n in range(4))
        total += term
    total = sp.expand(total)
    # [H0, S1] = -V2 defines S1; V2 is the part of V that changes the rank by 2.
    v2_def = -com(h0, s1)
    want = {
        1: v - v2,
        2: com(v, s1) - half * com(v2, s1) + com(h0, s2),
        3: com(v, s2)
        - half * com(v2, s2)
        + half * com(com(h0, s2), s1)
        + half * com(com(v, s1), s1)
        - sp.Rational(1, 6) * com(com(v2, s1), s1)
        + com(h0, s3),
    }
    ok = all(
        sp.expand(total.coeff(lam, n) - sp.expand(w.subs(v2, v2_def))) == 0
        for n, w in want.items()
    )
    check("bch-orders", ok, "orders 1, 2, 3 of exp(-S) H exp(S)")

    # Pair-symmetric y on 2 occupied and 2 virtual orbitals.
    y = {}
    for i, j, a, b in itertools.product(range(2), repeat=4):
        key = min((i, a, j, b), (j, b, i, a))
        y[i, j, a, b] = sp.Symbol("y" + "".join(map(str, key)))
    r = list(itertools.product(range(2), repeat=4))
    mixed = sum(y[k] ** 2 for k in r)
    same = (y[0, 1, 0, 1] - y[0, 1, 1, 0]) ** 2  # the one pair i<j, a<b
    metric = sum(
        y[i, j, a, b] * (y[i, j, a, b] - swap * y[i, j, b, a]) for i, j, a, b in r
    )
    check(
        "singlet-metric",
        sp.expand(mixed + 2 * same - 2 * metric) == 0,
        "alpha-beta + 2 alpha-alpha = 2 <y, G y>",
    )


# ------------------------------------------------------------- the Rust sources
def rust(name):
    rel = Path("crates") / "ferric-cc" / "src" / name
    cands = [Path(__file__).resolve().parents[1], Path.cwd(), *Path.cwd().parents]
    if os.environ.get("FERRIC_ROOT"):
        cands.insert(0, Path(os.environ["FERRIC_ROOT"]))
    for c in cands:
        if (c / rel).is_file():
            return (c / rel).read_text(encoding="utf-8")
    sys.exit(f"FAIL [code-text] {rel} not found (set FERRIC_ROOT)")


TERMS_RS = rust("adc3_terms.rs")
ADC3_RS = rust("adc3.rs")

# Perturbation order of each operand, and its occupied and virtual index slots.
# An orbital energy counts as a diagonal matrix (two slots).
KIND = {
    "eo": (0, 2, 0),
    "ev": (0, 0, 2),
    "oooo": (1, 4, 0),
    "ovoo": (1, 3, 1),
    "oovv": (1, 2, 2),
    "ovvo": (1, 2, 2),
    "ovvv": (1, 1, 3),
    "vvvv": (1, 0, 4),
    "t2_1": (1, 2, 2),
    "t2_2": (2, 2, 2),
    "t1_2": (2, 1, 1),
    "r1": (0, 1, 1),
    "r2": (0, 2, 2),
}
S_SLOTS = {"s1": (0, 1, 1), "s2": (0, 2, 2)}
NUM = r"-?[\d.]+(?:e-?\d+)?"


def add(*kinds):
    return tuple(map(sum, zip(*kinds)))


def parse_m11():
    row = re.compile(
        r"Term \{\s*target: Target::(\w+),\s*coef: (" + NUM + r"),\s*"
        r'spec: "([^"]+)",\s*ops: &\[([^\]]*)\],?\s*\}'
    )
    table = TERMS_RS[TERMS_RS.index("M11_TERMS: &[Term]") :]
    table = table[: table.index("\n];")]
    rows = [
        (t, float(c), spec, [o.lower() for o in re.findall(r"Op::(\w+)", ops)])
        for t, c, spec, ops in row.findall(table)
    ]
    if len(rows) != table.count("Term {"):
        sys.exit("FAIL [code-text] an M11 row does not parse")
    return rows


def parse_sigma():
    """(kind, target, coefficient, spec, operands) of each statement."""
    body = TERMS_RS[TERMS_RS.index("pub(super) fn sigma_terms(") :]
    body = body[body.index("{\n") + 1 : body.index("Ok(())")]
    call = r'ein_n\("([^"]+)", &\[([^\]]*)\]\)\?'
    out = []
    for raw in body.split(";"):
        st = re.sub(r",\s*([\])])", r"\1", " ".join(raw.split()))
        st = st.replace("( ", "(").replace("[ ", "[")
        if not st:
            continue
        if m := re.fullmatch(rf"(?:let mut )?(\w+) = {call}(?: \* ({NUM}))?", st):
            out.append(("set", m[1], float(m[4] or 1), m[2], m[3]))
        elif m := re.fullmatch(rf"(\w+)\.scaled_add\(({NUM}), &{call}\)", st):
            out.append(("add", m[1], float(m[2]), m[3], m[4]))
        elif m := re.fullmatch(rf"(\w+)\.scaled_add\(({NUM}), &(\w+)\)", st):
            out.append(("use", m[1], float(m[2]), None, m[3]))
        else:
            sys.exit(f"FAIL [code-text] statement of sigma_terms does not parse: {st}")
    names = lambda ops: [
        o.strip().lstrip("&").removeprefix("g.") for o in ops.split(",")
    ]
    return [(k, t, c, s, names(o)) for k, t, c, s, o in out]


M11_ROWS = parse_m11()
SIGMA = parse_sigma()


def code_text():
    lines = [
        "m[[i, a, i, a]] = ev[a] - eo[i];",
        "*val *= ev[idx[2]] + ev[idx[3]] - eo[idx[0]] - eo[idx[1]];",
        "if k < n_occ_axes { d += eo[p]; } else { d -= ev[p]; }",
        "let mut blk = self.m.slice_mut(s![.., a, .., a]);",
        "let mut blk = self.m.slice_mut(s![i, .., i, ..]);",
        'let ovov = ein("Pia,Pjb->ijab", &b_ov, &b_ov)?;',
        "divide_by_denominator(&mut t2_1, &eo, &ev, 2);",
        "divide_by_denominator(&mut t1, eo, ev, 1);",
        "divide_by_denominator(&mut t2, eo, ev, 2);",
        "Target::Full => m.full(t.coef, &x),",
        "Target::VirDiag => m.vir_diag(t.coef, &x),",
        "Target::OccDiag => m.occ_diag(t.coef, &x),",
        "sigma_terms(&self.g, &r1, &r2, &mut s1, &mut s2)?;",
    ]
    flat = " ".join(ADC3_RS.split())
    missing = [ln for ln in lines if ln not in flat]
    n = sum(k != "use" for k, *_ in SIGMA)
    check(
        "code-text",
        not missing and len(M11_ROWS) == 470 and n == 105,
        f"{len(M11_ROWS)} M11 rows, {n} sigma einsums; missing {missing}",
    )


# ------------------------------------------------------------- the code side
class Code:
    def __init__(self, no, nv, b, eps):
        self.no, self.nv = no, nv
        o, v = slice(0, no), slice(no, None)
        eo, ev = eps[o], eps[v]
        fac = {"b_oo": b[:, o, o], "b_ov": b[:, o, v], "b_vv": b[:, v, v]}
        fac["b_vo"] = fac["b_ov"].transpose(0, 2, 1)
        g = {"eo": eo, "ev": ev}
        blocks = r'\b([ov]{4}): ein\("([^"]+)", &(\w+), &(\w+)\)\?'
        for name, spec, x, y in re.findall(blocks, ADC3_RS):
            g[name] = ein(spec, fac[x], fac[y])
        d1 = eo[:, None] - ev
        self.d2 = d1[:, None, :, None] + d1[None, :, None, :]
        g["t2_1"] = ein("Pia,Pjb->ijab", fac["b_ov"], fac["b_ov"]) / self.d2
        body = ADC3_RS[ADC3_RS.index("fn second_order_amplitudes(") :]
        body = body[: body.index("Ok((t1, t2))")]
        sums, count = {"t1": 0.0, "t2": 0.0}, 0
        term = (
            r'let mut (t[12]) = ein\("([^"]+)", (?:&g\.)?(\w+), (?:&g\.)?(\w+)\)\?'
            rf"(?: \* ({NUM}))?;"
            rf"|(t[12])\.scaled_add\(({NUM}), "
            r'&ein\("([^"]+)", (?:&g\.)?(\w+), (?:&g\.)?(\w+)\)\?\);'
        )
        for m in re.finditer(term, body):
            if m[1]:
                name, spec, x, y, c = m[1], m[2], m[3], m[4], float(m[5] or 1)
            else:
                name, c, spec, x, y = m[6], float(m[7]), m[8], m[9], m[10]
            ops = [g["t2_1" if q == "t" else q] for q in (x, y)]
            sums[name] = sums[name] + c * ein(spec, *ops)
            count += 1
        if count != body.count("ein(") or count != 18:
            sys.exit("FAIL [code-text] an amplitude term does not parse")
        g["t1_2"], g["t2_2"] = sums["t1"] / d1, sums["t2"] / self.d2
        self.g = g

    def m11(self):
        """The coded table by order, and the smallest single-term contribution."""
        no, nv, g = self.no, self.nv, self.g
        io, iv = np.eye(no), np.eye(nv)
        m = np.zeros((ORDER + 1, no, nv, no, nv))
        m[0] = ein("il,ad,ia->iald", io, iv, g["ev"] - g["eo"][:, None])
        small, slots = np.inf, []
        for target, c, spec, ops in M11_ROWS:
            n, so, sv = add(*(KIND[p] for p in ops), (0, 2, 2))
            x = c * ein(spec, *(g[p] for p in ops))
            if target == "VirDiag":
                x = ein("il,ad->iald", x, iv)
            elif target == "OccDiag":
                x = ein("il,ad->iald", io, x)
            m[n] += x
            small = min(small, float(np.abs(x).max()))
            slots.append((so // 2, sv // 2))
        return m, small, slots

    def sigma(self, r1, r2, drop=None):
        """sigma_terms by order, without statement `drop`; also the line counts."""
        out = {s: np.zeros((ORDER + 1, *r.shape)) for s, r in (("s1", r1), ("s2", r2))}
        val = dict(self.g, r1=r1, r2=r2)
        kind, slots = dict(KIND), []
        for k, (what, target, c, spec, ops) in enumerate(SIGMA):
            if k == drop:
                c = 0.0
            q = add(*(kind[p] for p in ops))
            x = c * (
                val[ops[0]] if what == "use" else ein(spec, *(val[p] for p in ops))
            )
            if target in out:
                out[target][q[0]] += x
                line = add(q, S_SLOTS[target])
                slots.append((line[1] // 2, line[2] // 2))
            elif what == "set":
                val[target], kind[target] = x, q
            else:
                if kind[target] != q:
                    sys.exit("FAIL [block-orders] a local mixes orders")
                val[target] = val[target] + x
        return out["s1"], out["s2"], slots


# ------------------------------------------------------------- the definition
class Fock:
    """Ms = 0 determinants |alpha string, beta string>, excitation operators as
    sparse matrices. E[p][q] = a_p^+ a_q on the strings of one spin."""

    def __init__(self, no, nv):
        n = no + nv
        self.no, self.nv, self.n = no, nv, n
        st = [sum(1 << p for p in c) for c in itertools.combinations(range(n), no)]
        ix = {d: k for k, d in enumerate(st)}
        self.st, self.m = st, len(st)
        self.E = [[self._hop(p, q, ix) for q in range(n)] for p in range(n)]
        self.one = sps.identity(self.m, format="csr")
        self.ref = ix[(1 << no) - 1]
        self.r0 = self.ref * self.m + self.ref
        exc = np.array([(d >> no).bit_count() for d in st])
        self.rank = (exc[:, None] + exc).ravel()
        # P[i, a] = E_ai |reference string>
        self.P = np.array(
            [
                [self.E[a + no][i][:, [self.ref]].toarray()[:, 0] for a in range(nv)]
                for i in range(no)
            ]
        )

    def _hop(self, p, q, ix):
        r, c, v = [], [], []
        for k, d in enumerate(self.st):
            if not d >> q & 1:
                continue
            e = d ^ (1 << q)
            if e >> p & 1:
                continue
            sign = (e & ((1 << q) - 1)).bit_count() + (e & ((1 << p) - 1)).bit_count()
            r.append(ix[e | 1 << p])
            c.append(k)
            v.append((-1.0) ** sign)
        return sps.csr_matrix((v, (r, c)), shape=(self.m, self.m))

    def hamiltonian(self, eps, g):
        """H0 (diagonal, reference at zero) and V = H - H0, chemist g, f = diag eps."""
        n, no, m = self.n, self.no, self.m
        e = np.array([[self.E[p][q].toarray() for q in range(n)] for p in range(n)])
        h = np.diag(eps) - 2 * ein("pqii->pq", g[:, :, :no, :no])
        h += ein("piiq->pq", g[:, :no, :no, :])
        w = np.tensordot(g, e, 2)
        same = np.tensordot(h - 0.5 * ein("pqqs->ps", g), e, 2)
        same += 0.5 * ein("pqxy,pqyz->xz", e, w)
        mixed = e.reshape(n * n, -1).T @ w.reshape(n * n, -1)
        mixed = mixed.reshape(m, m, m, m).transpose(0, 2, 1, 3).reshape(m * m, m * m)
        mixed[np.abs(mixed) < 1e-15] = 0.0
        same = sps.csr_matrix(same)
        v = sps.csr_matrix(mixed)
        v = v + sps.kron(same, self.one, "csr") + sps.kron(self.one, same, "csr")
        occ = np.array([[d >> p & 1 for p in range(n)] for d in self.st], float) @ eps
        h0 = (occ[:, None] + occ).ravel()
        return h0 - h0[self.r0], (v - sps.diags(h0)).tocsr()

    def cluster(self, c, ranks):
        """T with T|ref> = the components of c of the given ranks."""
        t = sps.csr_matrix((self.m**2,) * 2)
        for k in np.nonzero(np.isin(self.rank, ranks) & (np.abs(c) > 1e-15))[0]:
            ops = []
            for d in (self.st[k // self.m], self.st[k % self.m]):
                x = self.one
                holes = [i for i in range(self.no) if not d >> i & 1]
                parts = [a for a in range(self.no, self.n) if d >> a & 1]
                for i, a in zip(holes, parts):
                    x = self.E[a][i] @ x
                ops.append(x)
            x = sps.kron(*ops, "csr")
            t = t + c[k] / x[k, self.r0] * x
        return t

    def state(self, x=None, y=None):
        """The singlet with alpha singles x_ia and alpha-beta doubles y_ijab."""
        out = np.zeros((self.m, self.m))
        single = np.zeros(self.m)
        if x is not None:
            single += ein("ia,iax->x", x, self.P)
        if y is not None:
            out += ein("ijab,iax,jby->xy", y, self.P, self.P)
            ov = itertools.product(range(self.no), range(self.nv))
            for i, a in ov:
                w = ein("jb,jbx->x", y[i, :, a, :], self.P)
                single += 0.5 * (self.E[a + self.no][i] @ w)
        out[:, self.ref] += single
        out[self.ref, :] += single
        return out.ravel()

    def parts(self, v):
        """alpha singles and alpha-beta doubles of each column of v."""
        v = v.reshape(self.m, self.m, -1)
        s = ein("iax,xk->iak", self.P, v[:, self.ref])
        return s, ein("iax,jby,xyk->ijabk", self.P, self.P, v)


def exp_s(s, vs, sign):
    """exp(sign S) on a vector given by its orders; s = [None, S1, S2]."""
    out, term = list(vs), vs
    for k in range(1, ORDER + 1):
        new = [np.zeros_like(vs[0]) for _ in range(ORDER + 1)]
        for n in range(1, ORDER + 1):
            for j in range(1, min(n, len(s) - 1) + 1):
                new[n] += sign / k * (s[j] @ term[n - j])
        term = new
        out = [a + b for a, b in zip(out, term)]
    return out


def transformed(f, h0, v, s, vecs):
    """(exp(-S) H exp(S) - its reference value) on the columns of vecs, by order."""
    zero = np.zeros_like(vecs)

    def raw(x):
        w = exp_s(s, [x] + [np.zeros_like(x)] * ORDER, 1.0)
        h = [h0[:, None] * w[n] + (v @ w[n - 1] if n else 0) for n in range(ORDER + 1)]
        return exp_s(s, h, -1.0)

    ref = np.zeros((len(h0), 1))
    ref[f.r0] = 1.0
    e = [x[f.r0, 0] for x in raw(ref)]
    return [x - (e[n] * vecs if e[n] else zero) for n, x in enumerate(raw(vecs))]


S2_RANKS = (1, 2)


def generator(f, h0, v, ranks2):
    """S1 and S2 from: orders 1 and 2 of exp(-S) H exp(S)|ref> have no excited part."""
    ref = np.zeros((len(h0), 1))
    ref[f.r0] = 1.0
    d = np.where(f.rank == 0, 1.0, h0)
    s, amps = [None], []
    for n, ranks in ((1, (1, 2)), (2, ranks2)):
        r = transformed(f, h0, v, s, ref)[n][:, 0]
        amps.append(-r / d)
        t = f.cluster(amps[-1], ranks)
        s.append((t - t.T).tocsr())
    return s, amps


def system(no, nv, seed=20261224):
    rng = np.random.default_rng(seed)
    n = no + nv
    b = rng.normal(size=(n * n, n, n))
    b = (b + b.transpose(0, 2, 1)) / (2 * n)
    eps = np.concatenate([-1 - rng.random(no), 0.5 + rng.random(nv)])
    return b, eps, rng


# ------------------------------------------------------------- comparisons
def compare(no, nv, detailed):
    b, eps, rng = system(no, nv)
    code = Code(no, nv, b, eps)
    g = ein("Ppq,Prs->pqrs", b, b)
    f = Fock(no, nv)
    h0, v = f.hamiltonian(eps, g)
    s, (c1, c2) = generator(f, h0, v, S2_RANKS)
    pairs = [
        (f.parts(c1)[1][..., 0], code.g["t2_1"]),
        (f.parts(c2)[0][..., 0], code.g["t1_2"]),
        (f.parts(c2)[1][..., 0], code.g["t2_2"]),
    ]
    amp = largest(pairs)
    if detailed:
        book = max(amp, largest(zip(spin_orbital(no, g, eps), [p[1] for p in pairs])))
        check("amplitudes", book < TOL, f"max |d| {book:.1e}")

    r1 = rng.normal(size=(no, nv))
    r2 = rng.normal(size=(no, no, nv, nv))
    r2 = r2 + r2.transpose(1, 0, 3, 2)
    vecs = np.array([f.state(x=r1), f.state(y=r2)]).T
    h = transformed(f, h0, v, s, vecs)
    m, small, slots = code.m11()
    from_x = code.sigma(r1, 0 * r2)
    from_y = code.sigma(0 * r1, r2)
    slots += from_x[2]
    got = {}  # (block, order) -> |code - definition|, size
    for n in range(ORDER + 1):
        singles, doubles = f.parts(h[n])
        c11 = ein("iald,ld->ia", m[n], r1) + from_x[0][n]
        diag = -code.d2 * r2 if n == 0 else 0.0
        coded = {
            "m11": (c11, singles[..., 0]),
            "m21": (from_x[1][n], doubles[..., 0]),
            "m12": (from_y[0][n], singles[..., 1]),
            "m22": (from_y[1][n] + diag, doubles[..., 1]),
        }
        for blk, (c, d) in coded.items():
            got[blk, n] = (float(np.abs(c - d).max()), float(np.abs(c).max()))
    kept = {"m11": 3, "m12": 2, "m21": 2, "m22": 1}
    orders = ("zeroth", "first", "second", "third")
    if not detailed:
        worst = max(got[b, n][0] for b, top in kept.items() for n in range(top + 1))
        return max(worst, amp), slots
    for blk, top in kept.items():
        for n in range(top + 1):
            if blk in ("m12", "m21") and n == 0:
                continue
            d, size = got[blk, n]
            ok = d < TOL and size > 1e-2
            check(
                f"{blk}-{orders[n]}",
                ok,
                f"max |d| {d:.1e} on elements up to {size:.2f}",
            )
    extra = max(got[b, n][1] for b, top in kept.items() for n in range(top + 1, 4))
    extra = max(extra, got["m12", 0][1], got["m21", 0][1])
    check("block-orders", extra == 0.0, f"largest coded element outside {extra}")
    stop_if_failed()

    # A pair-symmetric trial vector everywhere above; its image must be one too.
    sym = [x[1].sum(0) for x in (from_x, from_y)]
    d = largest([(x, x.transpose(1, 0, 3, 2)) for x in sym])
    check("pair-symmetry", d < TOL, f"max |d| {d:.1e}")
    full = code.sigma(r1, r2)
    for k, (what, *_) in enumerate(SIGMA):
        if what != "use":
            less = code.sigma(r1, r2, drop=k)
            small = min(small, max(np.abs(full[q] - less[q]).max() for q in (0, 1)))
    check("terms-visible", small > 1e-6, f"smallest effect of one term {small:.1e}")
    rank_formulas(f, h0, v, s, vecs, h)
    return max(x[0] for x in got.values()), slots


def spin_orbital(no, g, eps):
    """t2(1), t1(2), t2(2) from the book's spin-orbital formulas, as spatial
    alpha-beta (and alpha) blocks. Even spin orbitals are alpha."""
    n = 2 * len(eps)
    s = np.eye(2)
    gs = g.transpose(0, 2, 1, 3)  # <pq|rs>
    w = ein("pqrs,ac,bd->paqbrcsd", gs, s, s).reshape(n, n, n, n)
    w = w - w.transpose(0, 1, 3, 2)
    e = np.repeat(eps, 2)
    o, v = slice(0, 2 * no), slice(2 * no, None)
    d1 = e[o][:, None] - e[v]
    d2 = d1[:, None, :, None] + d1[None, :, None, :]
    t = w[o, o, v, v] / d2
    t1 = 0.5 * ein("akcd,ikcd->ia", w[v, o, v, v], t)
    t1 -= 0.5 * ein("klic,klac->ia", w[o, o, o, v], t)
    t2 = 0.5 * ein("abcd,ijcd->ijab", w[v, v, v, v], t)
    t2 += 0.5 * ein("klij,klab->ijab", w[o, o, o, o], t)
    x = ein("kbcj,ikac->ijab", w[o, v, v, o], t)
    x = x - x.transpose(1, 0, 2, 3)
    t2 += x - x.transpose(0, 1, 3, 2)
    a, b = slice(0, None, 2), slice(1, None, 2)
    return t[a, b, a, b], (t1 / d1)[a, a], (t2 / d2)[a, b, a, b]


def rank_formulas(f, h0, v, s, vecs, h):
    """The book's block expressions: only the parts of V and S that change the
    excitation rank by the right amount enter each block."""

    def part(x, k):
        x = x.tocoo()
        keep = np.abs(f.rank[x.row] - f.rank[x.col]) == k
        return sps.csr_matrix((x.data[keep], (x.row[keep], x.col[keep])), x.shape)

    v0, v1, v2 = (part(v, k) for k in range(3))
    h0 = sps.diags(h0).tocsr()
    s1, sa, sb = s[1], part(s[2], 1), part(s[2], 2)

    def com(a, b):
        return a @ b - b @ a

    d = abs(com(h0, s1) + v2).max()
    m11 = {
        1: v0,
        2: 0.5 * com(v2, s1),
        3: com(v1, sa)
        + 0.5 * (com(v2, sb) + com(com(h0, sb), s1) + com(com(v0, s1), s1)),
    }
    m21 = {1: v1, 2: com(v1, s1) + com(h0, sa)}
    m22 = {1: v0}
    r0 = np.zeros(len(vecs))
    r0[f.r0] = 1.0
    for col, blocks in ((0, ((1, m11), (2, m21))), (1, ((1, m21), (2, m22)))):
        for rank, orders in blocks:
            for n, op in orders.items():
                x = op @ vecs[:, col] - (r0 @ (op @ r0)) * vecs[:, col]
                d = max(d, np.abs(x - h[n][:, col])[f.rank == rank].max())
    check(
        "rank-formulas",
        d < TOL,
        f"[H0, S1] = -V2 and six block expressions, max |d| {d:.1e}",
    )


# ------------------------------------------------------------- the ISR route
def series(a, b):
    """Orders of A^T B."""
    return [sum(a[j].T @ b[n - j] for j in range(n + 1)) for n in range(ORDER + 1)]


def times(a, r):
    return [sum(a[j] @ r[n - j] for j in range(n + 1)) for n in range(ORDER + 1)]


def orthonormal(x, against):
    """Project the states x(lambda) off the orthonormal sets in `against`, then
    multiply by overlap^(-1/2), order by order."""
    for q in against:
        x = [a - b for a, b in zip(x, times(q, series(q, x)))]
    ov = series(x, x)
    r = [np.eye(len(ov[0]))]
    for n in range(1, ORDER + 1):  # r r ov = 1, r[0] = ov[0] = 1
        known = [*r, np.zeros_like(r[0])]
        rr = [sum(known[j] @ known[k - j] for j in range(k + 1)) for k in range(n + 1)]
        r.append(-0.5 * sum(rr[k] @ ov[n - k] for k in range(n + 1)))
    return times(x, r)


def intermediate_states(no, nv):
    b, eps, _ = system(no, nv)
    f = Fock(no, nv)
    h0, v = f.hamiltonian(eps, ein("Ppq,Prs->pqrs", b, b))
    d = np.where(f.rank == 0, 1.0, h0)
    psi, e = [np.eye(len(h0))[f.r0]], [0.0]
    for n in range(1, ORDER + 1):
        w = v @ psi[-1]
        e.append(w[f.r0])
        w = -w + sum(e[k] * psi[n - k] for k in range(1, n + 1))
        w[f.r0] = 0.0
        psi.append(w / d)
    ground = orthonormal([p[:, None] for p in psi], [])
    index, corr = [], []
    for rank in (1, 2):
        index.append(np.nonzero(f.rank == rank)[0])
        ops = [f.cluster(np.eye(len(h0))[k], (rank,)) for k in index[-1]]
        corr.append([np.array([c @ p for c in ops]).T for p in psi])
    x1 = orthonormal(corr[0], [ground])
    x2 = orthonormal(corr[1], [ground, x1])
    x = [np.hstack(p) for p in zip(x1, x2)]
    hx = [
        h0[:, None] * x[n]
        + (v @ x[n - 1] if n else 0.0)
        - sum(e[k] * x[n - k] for k in range(n + 1))
        for n in range(ORDER + 1)
    ]
    isr = series(x, hx)
    idx = np.concatenate(index)
    s, _ = generator(f, h0, v, (1, 2, 3))
    h = transformed(f, h0, v, s, np.eye(len(h0))[:, idx])
    k = len(index[0])
    worst = 0.0
    for n in range(ORDER + 1):
        diff = np.abs(isr[n] - h[n][idx])
        worst = max(worst, diff[:k, :k].max())
        if n <= 2:
            worst = max(worst, diff[k:, :k].max(), diff[:k, k:].max())
        if n <= 1:
            worst = max(worst, diff[k:, k:].max())
    return worst


# ------------------------------------------------------------- the exact limit
def exact_limit(no=2, nv=2):
    b, eps, _ = system(no, nv)
    code = Code(no, nv, b, eps)
    f = Fock(no, nv)
    h0, v = f.hamiltonian(eps, ein("Ppq,Prs->pqrs", b, b))
    nov = no * nv
    m = np.zeros((ORDER + 1, nov + nov**2, nov + nov**2))
    m[:, :nov, :nov] = code.m11()[0].reshape(ORDER + 1, nov, nov)
    for k, e in enumerate(np.eye(nov + nov**2)):
        s1, s2, _ = code.sigma(e[:nov].reshape(no, nv), e[nov:].reshape(no, no, nv, nv))
        m[:, :nov, k] += s1.reshape(ORDER + 1, -1)
        m[:, nov:, k] += s2.reshape(ORDER + 1, -1)
    m[0][range(nov, len(m[0])), range(nov, len(m[0]))] = -code.d2.ravel()
    errors = []
    k = int(np.argmin(np.diag(m[0])[:nov]))
    x0 = f.state(x=np.eye(nov)[k].reshape(no, nv)) / np.sqrt(2)
    for lam in (0.08, 0.04, 0.02):
        w, u = np.linalg.eig(sum(lam**n * m[n] for n in range(ORDER + 1)))
        adc = w[np.argmax(np.abs(u[k]))].real
        e, c = np.linalg.eigh(np.diag(h0) + lam * v.toarray())
        errors.append(abs(adc - (e[np.argmax(np.abs(x0 @ c))] - e[0])))
    ratio = [errors[0] / errors[1], errors[1] / errors[2]]
    check(
        "exact-limit",
        all(12.0 < r < 21.0 for r in ratio),
        f"halving lambda divides the error by {ratio[0]:.1f}, {ratio[1]:.1f} (2^4 = 16)",
    )


def main():
    symbolic()
    code_text()
    stop_if_failed()
    _, slots = compare(3, 3, detailed=True)
    d = max(intermediate_states(2, 2), intermediate_states(3, 2))
    check("isr", d < TOL, f"max |d| {d:.1e}")
    exact_limit()
    stop_if_failed()
    sizes = ((5, 3), (3, 5), (4, 4))
    fits = all(any(o <= a and w <= b for a, b in sizes) for o, w in slots)
    d = max(compare(*size, detailed=False)[0] for size in sizes)
    check(
        "all-lines",
        fits and d < TOL,
        f"(occupied, virtual) lines {sorted(set(slots))}, max |d| {d:.1e}",
    )
    stop_if_failed()
    print("\nevery coded ADC(3) term is the one the definition gives, block by block")


main()
