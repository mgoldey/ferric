"""T2-type positivity (operators B[p,q,r] = a+_p a+_q a_r, p<q) as linear maps of (D, Gamma3), plus a
DQG(+T2/cuts) master SDP in cvxpy/Clarabel.

Cone definition used here ("T2" in this study; every constraint is valid for any N-electron state):
    M1[a,b] = <B_a^+ B_b> >= 0      M2[a,b] = <B_a B_b^+> >= 0
both are linear in the 3-RDM, 2-RDM, 1-RDM.  (Zhao/Mazziotti's T2 is a *sum* of two such matrices on a
different index layout, so this cone is at least as strong; see README.)  Any vector c in the operator
space gives a scalar cut  c^T M c >= 0  (= <O^+ O> >= 0 for O = sum c B  resp. <O O^+>).

Gamma3[pqr,stu] = <a+_p a+_q a+_r a_u a_t a_s>  (real symmetric; antisymmetric in pqr and stu).
The map from (D, Gamma3) to M1/M2 is built by a symbolic normal ordering of the 6-operator word
(index-independent), then evaluated as sparse gathers.
"""

import sys, time
import numpy as np, scipy.sparse as sps
from itertools import combinations
import dualcert as dc


# ---------------------------------------------------------------------------------------------
# symbolic normal ordering
# ---------------------------------------------------------------------------------------------
def normal_order(word):
    """word: list of 'C'/'A' (position = slot).  Returns list of (coef, deltas, creators, annihs):
    the operator string equals sum coef * prod delta(slot_i, slot_j) * a+_{c1}..a+_{cm} a_{a1}..a_{am}
    with creators/annihs the slot lists in order of appearance."""
    out = []

    def rec(ops, coef, deltas):
        for i in range(len(ops) - 1):
            if ops[i][0] == "A" and ops[i + 1][0] == "C":
                swapped = ops[:i] + [ops[i + 1], ops[i]] + ops[i + 2 :]
                rec(swapped, -coef, deltas)
                rec(ops[:i] + ops[i + 2 :], coef, deltas + [(ops[i][1], ops[i + 1][1])])
                return
        out.append(
            (
                coef,
                deltas,
                [s for t, s in ops if t == "C"],
                [s for t, s in ops if t == "A"],
            )
        )

    rec([(t, s) for s, t in enumerate(word)], 1, [])
    return out


# word layouts.  M1 = B_a^+ B_b = a+_r a_q a_p a+_p' a+_q' a_r'   M2 = B_a B_b^+ = a+_p a+_q a_r a+_r' a_q' a_p'
SPEC = {
    "M1": dict(word=list("CAACCA"), row=(2, 1, 0), col=(3, 4, 5)),
    "M2": dict(word=list("CCACAA"), row=(0, 1, 2), col=(5, 4, 3)),
}
TERMS = {k: normal_order(v["word"]) for k, v in SPEC.items()}


# ---------------------------------------------------------------------------------------------
class T2Space:
    def __init__(self, sp, reduce=None):
        import os

        self.reduce = reduce or os.environ.get("NREP_REDUCE", "orth")
        self.sp = sp
        n, r = sp.n, sp.r
        self.n = n
        self.N = sp.N
        spin = sp.spin
        # --- operator index space B[p<q, r]
        ops = [(p, q, rr) for p, q in sp.pairs for rr in range(n)]
        self.ops = np.array(ops)
        dNa = (
            (spin[self.ops[:, 0]] == 0).astype(int)
            + (spin[self.ops[:, 1]] == 0)
            - (spin[self.ops[:, 2]] == 0)
        )
        self.classes = [np.where(dNa == t)[0] for t in sorted(set(dNa))]
        self.class_dna = sorted(set(dNa))
        # --- D variable layout (upper triangle of each geminal block)
        self.dvar = -np.ones((sp.ng, sp.ng), dtype=np.int64)
        off = 0
        for idx in sp.gblocks:
            m = len(idx)
            iu = np.triu_indices(m)
            for k, (i, j) in enumerate(zip(*iu)):
                self.dvar[idx[i], idx[j]] = off + k
                self.dvar[idx[j], idx[i]] = off + k
            off += len(iu[0])
        self.nD = off
        # --- Gamma3 variable layout
        self.triples = list(combinations(range(n), 3))
        self.NT = len(self.triples)
        self.tri_id = -np.ones((n, n, n), dtype=np.int64)
        for k, t in enumerate(self.triples):
            self.tri_id[t] = k
        tri_cls = np.array([int((spin[list(t)] == 0).sum()) for t in self.triples])
        self.v3 = -np.ones((self.NT, self.NT), dtype=np.int64)
        k = 0
        for c in range(4):
            idx = np.where(tri_cls == c)[0]
            for a, i in enumerate(idx):
                for j in idx[a:]:
                    self.v3[i, j] = self.v3[j, i] = k
                    k += 1
        self.n3 = k
        self.nz = self.nD + self.n3
        self._maps = {}
        self._build_nulls()

    def _build_nulls(self):
        """State-independent null vectors of M1 and M2 on a fixed-(Na,Nb) sector:
        sum_{k in s} a+_p a+_k a_k = a+_p n_s -> N_s a+_p, so  Nb*sum_{k in alpha} B[p,k,k] - Na*sum_{k in beta} B[p,k,k] = 0.
        Without removing them the PSD cones have no interior and the interior-point solver stalls."""
        from scipy.linalg import null_space

        sp, n = self.sp, self.n
        pos = {tuple(o): i for i, o in enumerate(self.ops)}
        self.W = []
        self.nnull = 0
        for ci, idx in enumerate(self.classes):
            loc = {g: j for j, g in enumerate(idx)}
            vs = []
            for p in range(n):
                v = np.zeros(len(idx))
                for k in range(n):
                    if k == p:
                        continue
                    w = sp.nb if sp.spin[k] == 0 else -sp.na
                    key, sgn = ((p, k, k), 1.0) if p < k else ((k, p, k), -1.0)
                    g = pos[key]
                    if g in loc:
                        v[loc[g]] += w * sgn
                if np.abs(v).max() > 0:
                    vs.append(v)
            if vs and self.reduce == "pivot":
                # keep the principal submatrix on all coordinates but one pivot per null vector (sparse, memory-light;
                # M >= 0 and M v = 0 imply the submatrix >= 0 and conversely)
                V = np.array(vs)
                piv = []
                Vw = V.copy()
                for row in range(len(Vw)):
                    cand = np.argsort(-np.abs(Vw[row]))
                    j = next(
                        c for c in cand if c not in piv and abs(Vw[row, c]) > 1e-12
                    )
                    piv.append(j)
                    for r2 in range(row + 1, len(Vw)):
                        Vw[r2] -= Vw[r2, j] / Vw[row, j] * Vw[row]
                keep = np.array([i for i in range(len(idx)) if i not in set(piv)])
                W = np.eye(len(idx))[:, keep]
                self.nnull += len(piv)
            elif vs:
                W = null_space(np.array(vs))
                self.nnull += len(idx) - W.shape[1]
            else:
                W = np.eye(len(idx))
            self.W.append(W)

    # ---- vectorised element lookups -> (z index, sign); index -1 / sign 0 when the element is 0
    def look2(self, c, b):
        sp = self.sp
        ok = (c[:, 0] != c[:, 1]) & (b[:, 0] != b[:, 1])
        s = sp.sg[c[:, 0], c[:, 1]] * sp.sg[b[:, 0], b[:, 1]]
        v = self.dvar[sp.gi[c[:, 0], c[:, 1]], sp.gi[b[:, 0], b[:, 1]]]
        ok &= v >= 0
        return np.where(ok, v, -1), np.where(ok, s, 0.0)

    def _sort3(self, c):
        ok = (c[:, 0] != c[:, 1]) & (c[:, 0] != c[:, 2]) & (c[:, 1] != c[:, 2])
        inv = (
            (c[:, 0] > c[:, 1]).astype(int) + (c[:, 0] > c[:, 2]) + (c[:, 1] > c[:, 2])
        )
        s = 1.0 - 2.0 * (inv % 2)
        cs = np.sort(c, axis=1)
        t = np.where(ok, self.tri_id[cs[:, 0], cs[:, 1], cs[:, 2]], 0)
        return ok, s, t

    def look3(self, c, b):
        ok1, s1, t1 = self._sort3(c)
        ok2, s2, t2 = self._sort3(b)
        v = self.v3[t1, t2]
        ok = ok1 & ok2 & (v >= 0)
        return np.where(ok, v + self.nD, -1), np.where(ok, s1 * s2, 0.0)

    # ---- contraction constraint  sum_k G3[pqk,rsk] = (N-2) D[pq,rs]   (rows over unique (g1<=g2) pairs)
    def contraction(self, spin_resolved=True):
        """sum_{k in s} Gamma3[pqk,rsk] = (N_s - n_s(pq)) D[pq,rs] for s = alpha, beta (their sum is the total-N
        contraction; the spin-resolved pair is valid for a fixed (Na,Nb) sector and strictly stronger)."""
        sp, n = self.sp, self.n
        groups = (
            [(0, range(0, sp.r), sp.na), (1, range(sp.r, n), sp.nb)]
            if spin_resolved
            else [(None, range(n), sp.N - 2)]
        )
        pairs = []
        for idx in sp.gblocks:
            for a, i in enumerate(idx):
                for j in idx[a:]:
                    pairs.append((i, j))
        pairs = np.array(pairs)
        P = len(pairs)
        blocks = []
        for sgrp, ks, Ns in groups:
            rows, cols, vals = [], [], []
            for k in ks:
                c = np.stack(
                    [sp.pp[pairs[:, 0]], sp.pq[pairs[:, 0]], np.full(P, k)], axis=1
                )
                b = np.stack(
                    [sp.pp[pairs[:, 1]], sp.pq[pairs[:, 1]], np.full(P, k)], axis=1
                )
                v, s = self.look3(c, b)
                m = v >= 0
                rows.append(np.where(m)[0])
                cols.append(v[m])
                vals.append(s[m])
            v = self.dvar[pairs[:, 0], pairs[:, 1]]
            if sgrp is None:
                coef = np.full(P, -(self.N - 2.0))
            else:
                nsp = (sp.spin[sp.pp[pairs[:, 0]]] == sgrp).astype(int) + (
                    sp.spin[sp.pq[pairs[:, 0]]] == sgrp
                )
                coef = -(Ns - nsp).astype(float)
            rows.append(np.arange(P))
            cols.append(v)
            vals.append(coef)
            blocks.append(
                sps.coo_matrix(
                    (
                        np.concatenate(vals),
                        (np.concatenate(rows), np.concatenate(cols)),
                    ),
                    shape=(P, self.nz),
                ).tocsr()
            )
        return sps.vstack(blocks).tocsr()

    # ---- the M1 / M2 affine maps per class:  vec(M) = A z + c
    def map(self, kind, ci):
        key = (kind, ci)
        if key in self._maps:
            return self._maps[key]
        spec, terms = SPEC[kind], TERMS[kind]
        idx = self.classes[ci]
        d = len(idx)
        o = self.ops[idx]  # (d,3)
        ri, cj = np.meshgrid(np.arange(d), np.arange(d), indexing="ij")
        ri, cj = ri.ravel(), cj.ravel()
        S = {}
        for a, s in enumerate(spec["row"]):
            S[s] = o[ri, a]
        for a, s in enumerate(spec["col"]):
            S[s] = o[cj, a]
        flat = ri * d + cj
        const = np.zeros(d * d)
        R, C, V = [], [], []
        n = self.n
        for coef, deltas, cre, ann in terms:
            mask = np.ones(len(flat), bool)
            for i, j in deltas:
                mask &= S[i] == S[j]
            m = len(cre)
            if not mask.any():
                continue
            f = flat[mask]
            Sm = {s: S[s][mask] for s in S}
            if m == 0:
                np.add.at(const, f, coef)
            elif m == 1:
                for k in range(n):
                    kk = np.full(len(f), k)
                    c = np.stack([Sm[cre[0]], kk], axis=1)
                    b = np.stack([Sm[ann[0]], kk], axis=1)
                    v, s = self.look2(c, b)
                    ok = v >= 0
                    R.append(f[ok])
                    C.append(v[ok])
                    V.append(coef * s[ok] / (self.N - 1))
            elif m == 2:
                c = np.stack([Sm[x] for x in cre], axis=1)
                b = np.stack([Sm[x] for x in ann[::-1]], axis=1)
                v, s = self.look2(c, b)
                ok = v >= 0
                R.append(f[ok])
                C.append(v[ok])
                V.append(coef * s[ok])
            else:
                c = np.stack([Sm[x] for x in cre], axis=1)
                b = np.stack([Sm[x] for x in ann[::-1]], axis=1)
                v, s = self.look3(c, b)
                ok = v >= 0
                R.append(f[ok])
                C.append(v[ok])
                V.append(coef * s[ok])
        A = sps.coo_matrix(
            (np.concatenate(V), (np.concatenate(R), np.concatenate(C))),
            shape=(d * d, self.nz),
        ).tocsr()
        self._maps[key] = (A, const)
        return A, const

    # ---- z from exact RDM tensors (for verification and diagnostics)
    def z_from_rdms(self, Gam2, Gam3):
        sp = self.sp
        z = np.zeros(self.nz)
        Dg = sp.gem_from_full(Gam2)
        iu = np.where(self.dvar >= 0)
        z[self.dvar[iu]] = Dg[iu]
        for t1 in range(self.NT):
            for t2 in range(self.NT):
                v = self.v3[t1, t2]
                if v >= 0:
                    z[self.nD + v] = Gam3[
                        tuple(self.triples[t1]) + tuple(self.triples[t2])
                    ]
        return z

    def M_blocks(self, z):
        out = {}
        for kind in SPEC:
            for ci, idx in enumerate(self.classes):
                A, c = self.map(kind, ci)
                d = len(idx)
                M = (A @ z + c).reshape(d, d)
                out[(kind, ci)] = 0.5 * (M + M.T)  # full (unreduced) matrix
        return out

    def dims(self):
        return [len(i) for i in self.classes]


# ---------------------------------------------------------------------------------------------
# master SDP
# ---------------------------------------------------------------------------------------------
_probe_cache = {}


def _qg_maps(prob):
    import refsdp

    key = id(prob)
    if key not in _probe_cache:
        _probe_cache.clear()
        _probe_cache[key] = refsdp.build_maps(prob.sp, prob.sp.N)
    return _probe_cache[key]


def sub_map(A, c, V):
    """Affine map of the slice matrix V^T M V (flattened row-major) without forming kron(V, V):
    row (i,j) = v_i^T (A z + c)_{mat} v_j."""
    d, m = V.shape
    nz = A.shape[1]
    S = np.zeros((m, m, nz))
    A3 = A.tocsr()
    for j in range(m):
        P = sps.kron(
            sps.identity(d), sps.csr_matrix(V[:, j][None, :]), format="csr"
        )  # (d, d*d)
        PA = P @ A3  # (d, nz): sum_b A[(a,b),k] v_j[b]
        S[:, j, :] = V.T @ PA.toarray() if sps.issparse(PA) else V.T @ PA
    C = c.reshape(d, d)
    return S.reshape(m * m, nz), (V.T @ C @ V).reshape(-1)


def cut_rows(T2, kind, ci, vecs):
    """Rows R (m x nz) and constants k (m,) with  <O_i^+ O_i> = R_i z + k_i  for unit vectors vecs (m x d)."""
    A, c = T2.map(kind, ci)
    V = np.atleast_2d(vecs)
    W = np.einsum("ia,ib->iab", V, V).reshape(
        len(V), -1
    )  # vec(v v^T), row-major like (d,d).ravel()
    R = (sps.csr_matrix(W) @ A) if False else (A.T @ W.T).T
    return np.asarray(R), W @ c


def solve_master(
    prob,
    T2,
    cuts=(),
    subspaces=(),
    full=(),
    spin_resolved=True,
    solver=None,
    verbose=False,
    tol=None,
    max_iter=500,
    **kw,
):
    import os

    solver = solver or os.environ.get("NREP_SOLVER", "CLARABEL")
    tol = tol or float(
        os.environ.get("NREP_TOL", "1e-9" if solver == "CLARABEL" else "1e-5")
    )
    """min tr(K D) s.t. DQG cone, Gamma3 contraction, plus
       cuts:      list of (kind, ci, vec)       scalar  vec^T M vec >= 0
       subspaces: list of (kind, ci, Vmat d x m)  PSD   V^T M V >> 0
       full:      iterable of 'M1'/'M2' : whole matrix PSD (every class)."""
    import cvxpy as cp

    sp = prob.sp
    n = sp.n
    t0 = time.time()
    Q0, G0, cQ, cG = _qg_maps(prob)
    TQ = sps.hstack(cQ, format="csc")
    TG = sps.hstack(cG, format="csc")
    Dvars = [cp.Variable((len(idx), len(idx)), PSD=True) for idx in sp.gblocks]
    x = cp.hstack(
        [
            Dv[np.triu_indices(len(idx))[0], np.triu_indices(len(idx))[1]]
            for Dv, idx in zip(Dvars, sp.gblocks)
        ]
    )
    v3 = cp.Variable(T2.n3)
    z = cp.hstack([x, v3])
    cons = [cp.trace(Dvars[b]) == sp.tau[b] for b in range(3)]
    ng = sp.ng
    Qm = cp.reshape(Q0.ravel() + TQ @ x, (ng, ng), order="C")
    Gm = cp.reshape(G0.ravel() + TG @ x, (n * n, n * n), order="C")
    for idx in sp.gblocks:
        if len(idx):
            E = Qm[idx][:, idx]
            cons.append((E + E.T) / 2 >> 0)
    for idx in sp.hblocks:
        E = Gm[idx][:, idx]
        cons.append((E + E.T) / 2 >> 0)
    cons.append(T2.contraction(spin_resolved) @ z == 0)
    fullcons = {}
    for kc in full:
        kind, only = (kc, None) if isinstance(kc, str) else kc
        for ci, idx in enumerate(T2.classes):
            if only is not None and ci != only:
                continue
            A, c = T2.map(kind, ci)
            d = len(idx)
            Mx = cp.reshape(A @ z + c, (d, d), order="C")
            Wc = T2.W[ci]
            if T2.reduce == "pivot":
                kp = np.where(np.abs(Wc).sum(1) > 0)[0]
                Mr = ((Mx + Mx.T) / 2)[kp][:, kp]
            else:
                Mr = Wc.T @ ((Mx + Mx.T) / 2) @ Wc
            cfull = (Mr + Mr.T) / 2 >> 0
            cons.append(cfull)
            fullcons[(kind, ci)] = cfull
    if cuts:
        rows, ks = [], []
        by = {}
        for kind, ci, vec in cuts:
            by.setdefault((kind, ci), []).append(vec)
        for (kind, ci), vs in by.items():
            R, k = cut_rows(T2, kind, ci, np.array(vs))
            rows.append(R)
            ks.append(k)
        R = np.vstack(rows)
        k = np.concatenate(ks)
        cons.append(R @ z + k >= 0)
    for kind, ci, V in subspaces:
        A, c = T2.map(kind, ci)
        d = len(T2.classes[ci])
        m = V.shape[1]
        Ssub, csub = sub_map(A, c, V)
        iu = np.triu_indices(m)
        sel = iu[0] * m + iu[1]
        P = cp.Variable((m, m), PSD=True)
        cons.append(P[iu[0], iu[1]] == Ssub[sel] @ z + csub[sel])
    obj = 0
    for b, idx in enumerate(sp.gblocks):
        obj = obj + cp.sum(cp.multiply(prob.Kg[np.ix_(idx, idx)], Dvars[b]))
    pr = cp.Problem(cp.Minimize(obj), cons)
    pr.solve(
        solver=solver,
        verbose=verbose,
        **(
            dict(tol_gap_abs=tol, tol_gap_rel=tol, tol_feas=tol, max_iter=max_iter)
            if solver == "CLARABEL"
            else dict(eps=tol, max_iters=200000)
        ),
        **kw,
    )
    zval = np.asarray(z.value) if z.value is not None else None
    duals = (
        {k: np.asarray(c.dual_value) for k, c in fullcons.items()} if fullcons else {}
    )
    return dict(
        e=prob.e_core + pr.value if pr.value is not None else None,
        z=zval,
        status=pr.status,
        time=time.time() - t0,
        duals=duals,
    )


def min_eigs(T2, z):
    """per (kind, class): eigenvalues and eigenvectors of the null-space-reduced matrix, vectors lifted to the operator space."""
    out = {}
    for (kind, ci), M in T2.M_blocks(z).items():
        W = T2.W[ci]
        w, U = np.linalg.eigh(W.T @ M @ W)
        out[(kind, ci)] = (w, W @ U)
    return out
