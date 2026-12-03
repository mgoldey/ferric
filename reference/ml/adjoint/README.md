# Tensor-program adjoints (lane C)

Reverse- and forward-mode differentiation **on the `Program` IR**
(`ferric.tensor_program`). A method written once as a traced tensor program gets
derivatives that are themselves programs: they run through the same native
executor and emit through the same `to_rust`. An implicit wrapper
(`FixedPoint`) turns a converged amplitude equation `R(t, x) = 0` into
Lambda / Z-vector equations solved with `ferric.solvers.solve_linear`, each
matrix-vector product being a VJP program. No derivation is written by hand and
nothing is unrolled.

**Verdict: GO** for the prototype's question (an IR-level adjoint is correct,
general across methods, within the 3x cost envelope in FLOPs, and emits
Rust). **PARTIAL** on the headline: the RI-MP2 nuclear gradient is reproduced
to 5e-11 Eh/Bohr against finite differences of energies, but the contractions of
derivative integrals with the adjoint tensors use finite differences *of the
integrals* because ferric does not expose them to Python (see "What Rust must
expose").

## Code

| file | what |
|---|---|
| `crates/ferric-python/python/ferric/tensor_adjoint.py` | `vjp`, `jvp`, `FixedPoint`, `solve_linear_residual`, `flops`, `peak_words`, `tape_words`; `Program.vjp` / `Program.jvp` are thin methods in `tensor_program.py` (additive) |
| `crates/ferric-python/tests/test_tensor_adjoint.py` | IR-level tests (dot-product identity, FD of the eager function, random programs, fixed point) |
| `crates/ferric-python/tests/test_tensor_adjoint_methods.py` | LCCD and RI-MP2 numbers below, pinned |
| `reference/ml/adjoint/methods.py` | LCCD and RI-MP2 as traced programs |
| `verify_lccd.py`, `rimp2_gradient.py`, `cost.py`, `emit_rust.py` | reproduce each table; output in `results/`, Rust in `emitted/` |

Reproduce (own package copy, as COMMON.md describes):
`source /home/user/ferric-ml/lane-c/env.sh` then
`$PY reference/ml/adjoint/verify_lccd.py`,
`$PY reference/ml/adjoint/rimp2_gradient.py --fd` (about 4 min, 72 SCF+MP2 runs),
`$PY reference/ml/adjoint/cost.py`, `$PY reference/ml/adjoint/emit_rust.py`,
`$PY -m pytest crates/ferric-python/tests/test_tensor_adjoint*.py`.

## Design

`Program` records ops of four kinds over values with view chains
(transpose / reshape): `bin` (a pairwise contraction with a scale), `lin` (a
linear combination, numpy-broadcasting), `mul` and `div` (element-wise). The
transform walks that op list.

* **Replay.** The forward ops are re-recorded into a new trace, so forward
  intermediates are shared with the reverse pass (one program, no tape object).
* **Reverse rules.** `bin "L,R->O"`: `ct_L = contract("O,R->L", ct, R)`,
  `ct_R = contract("O,L->R", ct, L)`, same scale. This works unchanged for
  batch indices (an index in both operands and the output). `lin`: each operand
  gets `c * ct`, summed over broadcast axes. `mul`/`div`: the usual product and
  quotient rules (`div` reuses the forward value: `-ct*out/b`). Views are
  inverted (inverse permutation, reshape back). Contributions to one value are
  accumulated into a single `lin` op.
* **Broadcast sums.** A `Program` cannot record a single-operand sum, so a sum
  over broadcast axes is a contraction against all-ones vectors; those are extra
  program inputs the `Adjoint` wrapper supplies (`Adjoint.consts`; trailing
  arguments in the emitted Rust). Scalar sides (0-d contractions) become
  element-wise products.
* **Forward mode** (`jvp`) is the independent second transform; the
  dot-product test pairs the two.
* **Implicit adjoint.** `FixedPoint(residual, objective)`: with `lam` solving
  `(dR/dt)^T lam = -dL/dt` (CG on the VJP program of `R` w.r.t. `t`),
  `dL/dx = dL/dx|_t + (dR/dx)^T lam`. `symmetric=False` solves the normal
  equations from the JVP and VJP programs instead.
* **Not supported (inherited from the IR):** repeated/diagonal indices, traces
  and single-operand sums in a spec raise `ProgramError` at trace time, so they
  cannot appear in a program to be differentiated (eager `contract` supports
  them; the adjoint does not see them). Batched-dot ("naive" engine) steps
  differentiate fine but `to_rust` already refuses them. No checkpointing:
  the tape is every forward intermediate (see Cost).

## Verification

### 1. Dot-product identity <VJP(ct), dx> = <ct, JVP(dx)>

`tests/test_tensor_adjoint.py`: six hand-written programs (chains, 3-operand
paths with `scale=`, batch indices, broadcast `+ - * /`, transposes+reshapes,
reuse of one value with an input returned as an output) and 60 random programs
(random contractions with 0-2 shared indices, an optional batch index, random
output order, linear combinations, products, transposes, reshapes, broadcast
vectors; at least 40 trace successfully, all kinds present). Every one agrees to
**1e-12 relative** (asserted; typical 1e-15). Diagonal/repeated-index
contractions: not in the IR (above).

### 2. Finite differences of the eager function

Central differences (h = 1e-5) of the *numpy-eager* function (not the IR) vs the
adjoint program: all six hand programs agree to **1e-8** (asserted).

### 3. LCCD with the implicit wrapper (`results/lccd.txt`)

Spin-orbital LCCD, residual and energy traced from ~10 lines
(`methods.lccd_residual_fn`), random 8-fold-symmetric integrals and a
non-canonical Fock matrix. Amplitudes by CG on a JVP program; Lambda by
`FixedPoint`. The program projects onto the (ij)(ab)-antisymmetric subspace
(otherwise the Jacobian is only symmetric on it).

| | no=4, nv=6 | no=6, nv=10 |
|---|---|---|
| amplitude residual | 1.9e-15 | 8.0e-15 |
| Jacobian symmetry (full-space) | 2.2e-16 | |
| `max|4*lam - T| / max|T|` (energy functional) | 5.8e-14 | 2.1e-13 |
| implicit grad vs FD (re-solved), energy | 1.8e-11 | 1.3e-10 |
| non-symmetric functional `sum w t`: implicit grad vs FD | 6.3e-12 | 2.7e-11 |
| non-symmetric functional: `lam` vs `T/4` (must differ) | O(100) | O(100) |

(FD errors are relative to the largest gradient entry, 8 random entries per
input tensor, h = 1e-5.) With `E = 1/4 <ij||ab> t`, Lambda = T arrives as
`4*lam = T`, i.e. the usual normalisation. The integrals are random, not from a
molecule: this verifies the machinery, not LCCD chemistry.

### 4. Headline: RI-MP2 nuclear gradient (`results/rimp2_gradient.txt`)

Energy program: `E_HF + <K,t> + <t,R(t)>` (Hylleraas, stationary in `t`) over
`Co, Cv, h, g (nao^4 ERI), T=(P|mn), Jinv=(P|Q)^-1`, with the full non-diagonal
occupied/virtual Fock blocks; `E_HF` and `F` are in the program, so the
Lagrangian w.r.t. `Co` includes the SCF-energy terms. The adjoint program at the
converged `t*` returns `dE/d(Co, Cv, h, g, T, Jinv)`. Assembly (all in
`rimp2_gradient.assemble`, ~40 lines):

* orbital rotations: `M = C^T [dE/dCo, dE/dCv]`; overlap term
  `-1/2 <C M C^T, dS/dx>`; Z-vector `z = Cphf.solve(M_ai - M_ia)` with the
  **native `ao.cphf`**; response term `-<z, rhs(x)>` with the first-order Fock
  from `hcore_deriv`, `jk_deriv`, `overlap_deriv`, `jk`.
* explicit integral derivatives: `hcore_deriv`, `overlap_deriv`,
  `grad_nuclear_repulsion` analytic; the `g`, `T`, `Jinv` contractions by
  4-point central difference of the **integrals** (`eri`, `eri3`, `eri2` at
  displaced geometries, h = 3e-4 Bohr; never of energies, no SCF re-converged).
  Measured integral-FD error vs the analytic derivative integrals: 1e-10 abs.

Water and ammonia, cc-pVDZ / cc-pVDZ-RI, exact 4-centre RHF, no frozen core,
`scf_density_conv=1e-12`. `FD(E)` is a 4-point central difference of
`run_rimp2` total energies (h = 2e-3 Bohr), all 3N coordinates.

| molecule | route | energy vs run_rimp2 | max abs err vs FD(E) | max abs err vs `run_rimp2` analytic gradient |
|---|---|---|---|---|
| H2O (24 AO, 84 aux) | Hylleraas-stationary program | 1.4e-14 | **4.8e-11** | 4.3e-9 |
| H2O | implicit wrapper on plain `E = E_HF + <K,t~>` | 1.4e-14 | **5.0e-11** | 4.3e-9 |
| NH3 (29 AO, 98 aux) | stationary | -8.5e-14 | **6.8e-11** | 1.1e-9 |
| NH3 | implicit | -8.5e-14 | **7.1e-11** | 1.1e-9 |

The two routes agree with each other to 1e-12: the implicit wrapper reproduced
the Hylleraas stationarity automatically (Lambda for MP2 is T). Dropping the
Z-vector term changes the gradient by 2.6e-2 (H2O): the response is exercised.
Translational invariance of the assembled gradient: 4.7e-12.

**The native analytic gradient (`run_rimp2(with_gradient=True)`) differs from
FD(E) by 4.3e-9 (H2O) and 1.1e-9 (NH3), independent of `scf_density_conv`
(1e-9 .. 1e-12) and of my integral-FD step; the adjoint gradient is the closer
of the two to FD(E).** I did not chase the cause (not in the lane's scope:
possibly a screening threshold or Z-vector tolerance in the native path), so
the agreement with it is quoted as measured: 4.3e-9, not the requested 1e-7
shortfall but well inside it.

### 5. Cost (`results/cost.txt`; load average was ~11 on 4 cores, so wall times are noisy; min of 25)

"fwd+adj" is the whole derivative program (it contains the forward ops once).

| program | FLOPs fwd | FLOPs fwd+adj | ratio | wall ratio | tape (all intermediates) | peak live fwd -> fwd+adj |
|---|---|---|---|---|---|---|
| RI-MP2 energy, water/DZ (30 -> 74 ops) | 6.1e6 | 1.73e7 | **2.83** | 3.3 | 1.04 MB | 3.2 -> 8.4 MB |
| LCCD residual 6/10 | 1.65e6 | 4.79e6 | **2.90** | 2.7 | 0.66 MB | 0.26 -> 0.41 MB |
| LCCD residual 8/24 | 6.5e7 | 1.93e8 | **2.98** | 2.1 | 6.8 MB | 4.5 -> 5.9 MB |
| matmul chain 400x500x600x300 | 3.0e8 | 9.0e8 | **3.00** | 2.9 | 2.2 MB | 6.6 -> 10.2 MB |

FLOP ratios (read off the op list, one count per contraction as the engine's
plan reports it) are all <= 3. Wall ratios are <= 3 except RI-MP2 on this
1.3 ms toy at 3.3x (3.1-4.6x across runs on the loaded box): the reverse pass
writes an `nao^4` gradient tensor and many small ops, so it is memory/overhead
bound at this size. Memory: the adjoint program keeps the forward values it
needs live (peak 1.3-2.6x forward); there is **no checkpointing** (the whole
forward is the tape). A recompute-the-cheap-ops policy is the obvious
extension and the replay structure supports it.

### Rust emission (`emitted/*.rs`)

`Adjoint.to_rust` works unchanged on every derivative program here (matmul
chain 65 lines, LCCD residual VJP 105, RI-MP2 energy VJP 150: `einsum!` calls
plus the existing helpers). **Not compiled** (no cargo allowed in this lane);
the emitter is the existing `to_rust`, whose golden test compiles elsewhere,
but the emitted derivative files are untested beyond being produced and having
the expected `einsum!` count. Programs needing the ones-vectors (broadcast
adjoints) take them as trailing arguments.

## Novelty position

PySCFAD (arXiv:2207.13836) differentiates CC implicitly in JAX;
Pavosevic and Hammes-Schiffer (arXiv:2011.11690) generate derivative code
automatically; SeQuant/TCE/GeCCo/MRCC derive the equations symbolically. This
prototype's claim is narrow: a framework-free AD over an IR that already lowers
to native code, **program-generic** (the same transform did LCCD, RI-MP2 energy
and a matmul chain, and the implicit wrapper did both) and emitting its
derivative as Rust. It is not new mathematics; the Lambda/Z-vector equations
are the standard implicit-function theorem, and PySCFAD does the equivalent in
JAX. The measured value here is the generality and the native emission, not
the accuracy of one gradient.

## What Rust must expose for a fully native gradient (and productization)

1. Derivative-integral *contractions* with arbitrary tensors:
   `sum G[P,m,n] d(P|mn)/dx`, `sum G[P,Q] d(P|Q)/dx`, and a 4-index
   `sum G[mnls] d(mn|ls)/dx` (an `AoIntegrals.grad_contract_eri3/eri2/eri`
   family). Today only the density-structured `grad_jk`/`jk_deriv` exist;
   everything else here is FD of integrals (1e-10 abs, `3N x 4` integral builds).
2. A Rust executor for the derivative programs (the `to_rust` output compiled
   into `ferric-tensors`) and moving `tensor_adjoint` into the Rust `Program`
   so derivatives are produced where the IR lives.
3. CSE (the transform emits duplicate ops for symmetric contractions, e.g.
   `Pia,PQ->iaQ` twice), view-aware `to_rust` (it materialises views), and
   optional checkpointing; sparse/batched ops for the local-correlation paths.
4. Frozen core, open shell, and an SCF-response that is not Cphf-only (DFT
   needs the same Lagrangian with `xc.response`); nothing here is specific to
   closed-shell RHF except the assembly code, which would move behind the
   same `Cphf`/`Ucphf` objects.
5. Nonlinear residuals (CCSD/CCD): `FixedPoint` already takes any `R(t, x)`;
   the `t`-Jacobian must be SPD for CG (`symmetric=False` otherwise); CCD/CCSD
   Lambda equations were *not* run here, only linear LCCD and MP2.

Caveats: single-geometry water/ammonia in cc-pVDZ only; RHF closed-shell,
exact SCF JK; the assembly uses dense `nao^4` tensors (fine at 24-29 AOs,
not a production path); the dense `Cphf` solve tolerance was 1e-12.
