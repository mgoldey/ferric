<!-- status: ready; registry: ri-mp2 -->

# Streaming the MO transform and the dressing {#streaming-transform}

| Entry point | Location |
|---|---|
| Rust | `ferric-mo/src/mo_stream.rs::stream_dressed_mo_band` |
| Other callers | `ferric-mo/src/mo_stream.rs::eri3_mo_block_dressed_band` (MPI, section @sec:distributed-rimp2); the GW $B$ build in `ferric-gw/src/mo_b.rs` |

Steps 2 and 3 of section @sec:four-step-algorithm turn the raw AO integrals into $B$. Done
naively, they hold two full MO tensors at once: the undressed $(P|ia)$ and
the dressed $B$, both $N_{\mathrm{aux}} n_o n_v$ doubles. The code runs the
two steps in one pass over the raw tensor, a few auxiliary rows at a time,
so the undressed $(P|ia)$ never exists whole. The plan: write the pass,
count its memory, fix the chunk width, then state what keeps the last digits
independent of the budget.

## The pass {#streaming-transform-pass}

The source delivers the raw integrals in blocks of auxiliary rows. Inside a
block the code walks chunks $\mathcal{C}$ of at most $k$ rows. For each chunk
it transforms the rows to the MO basis, then adds their contribution to
every row of $B$:

$$ (Q|ia) = \sum_{\mu} C_{\mu i} \Big( \sum_{\nu} (Q|\mu\nu)\,C_{\nu a} \Big), \qquad Q \in \mathcal{C}, \label{eq:streaming-transform-1} $$

$$ B^P_{ia} \;\mathrel{+}=\; \sum_{Q \in \mathcal{C}} M_{PQ}\,(Q|ia) \qquad \text{for every } P \text{ in the output band.} \label{eq:rimp2alg-chunked-dressing} $$

Sum (@eq:rimp2alg-chunked-dressing) over all chunks and the chunks tile the full range of $Q$, which
gives equation @eq:four-step-algorithm-2. The order of the chunks fixes the order of the
floating-point sum over $Q$.

> **Verified equation @eq:rimp2alg-chunked-dressing** · chunked dressing equals the full dressing
>
> For any partition of the auxiliary rows into chunks, the sum of (@eq:rimp2alg-chunked-dressing) over
> the chunks equals $B = M\,(Q|ia)$ in exact arithmetic, and an output band
> $[p_0, p_1)$ gives those rows of $B$. In floating point the results differ
> by summation order only.
>
> | | |
> |---|---|
> | Proof | `scripts/mp2_variant_identities.py`, claim 9: chunk widths 1, 7, 32 and the full width on a random model, transform and dressing chunk by chunk |
> | Negative control | one chunk dropped must differ |
> | Runner | `crates/ferric-python/tests/test_derivation_scripts.py` |
> | Code | `ferric-mo/src/mo_stream.rs::stream_dressed_mo_band` |
> | Code tests | `tests/mwe_mo_stream_chunk_budget.rs` pins the fixed width (@sec:streaming-transform-chunk-width), not the identity |
>
> <!-- verified: id=rimp2alg.chunked-dressing; script=scripts/mp2_variant_identities.py; claim=9; runner=crates/ferric-python/tests/test_derivation_scripts.py; code=ferric-mo/src/mo_stream.rs::stream_dressed_mo_band -->

In outline (`ferric-mo/src/mo_rows.rs::mo_transform_pairs_into` forms the rows
of a chunk, `ferric-mo/src/mo_rows.rs::DressRows` dresses it):

```text
for each chunk C = [q0, q1) of the auxiliary rows:
    for each Q in C, in parallel:
        half = C_o^T (Q|mu nu)            # n_o x N:    N^2 n_o
        mo[Q, :] = half C_v               # n_o x n_v:  N n_o n_v
    B += M[:, C] mo                       # one product per block of rows and columns
```

**Order of the quarter-transforms.** Equation @eq:streaming-transform-1 contracts the occupied
index first. Per auxiliary row, `half` costs
$N^2 n_o$, and the second product costs $N n_o n_v$. Contracting the
virtual index first would cost $N^2 n_v$ for the first product, a factor
$n_v/n_o$ more. Over both products the ratio is

$$ \frac{N^2 n_v + N n_o n_v}{N^2 n_o + N n_o n_v} , $$

which for benzene in aug-cc-pVTZ with a frozen core ($N = 414$,
$n_o = 15$, $n_v = 393$) is 13.9, against $n_v/n_o = 26.2$ for the first
product alone.

**Parallelism.** Each auxiliary row of the chunk is an independent pair of
matrix products with a disjoint output row. Below
`PAR_MO_TRANSFORM_WORK_THRESHOLD` (200 000 output elements per chunk) the
rows run serially. Above it they run as rayon tasks, with BLAS pinned to one
thread inside each task. The dressing (@eq:rimp2alg-chunked-dressing)
goes through `ferric-core/src/linalg.rs::par_columns` with $\beta = 1$, which
splits the output into fixed column blocks, so its result does not depend on the thread
count.

**Why the dressing is one GEMM per chunk.** The dressing costs
$2\,(p_1 - p_0)\,k\,n_o n_v$ flops per chunk, $2N_{\mathrm{aux}}^2 n_o n_v$
over the whole pass for the full band. A matrix product runs near the
peak rate of the core only when it does many flops per byte it moves.
Suppose each operand of one chunk's product crosses the memory bus once: $M$
restricted to the chunk ($N_{\mathrm{aux}} \times k$), the MO chunk
($k \times n_o n_v$), and $B$, which $\beta = 1$ reads and writes
($2 N_{\mathrm{aux}} n_o n_v$). Then

$$ \frac{\text{flops}}{\text{bytes}} = \frac{2 N_{\mathrm{aux}}\, k\, n_o n_v}{8\,\big(N_{\mathrm{aux}} k + k\, n_o n_v + 2 N_{\mathrm{aux}} n_o n_v\big)} \;\longrightarrow\; \frac{k}{8} \qquad (N_{\mathrm{aux}},\, n_o n_v \gg k) . $$

The intensity is set by the chunk width alone: 32 flops per byte at
$k = 256$, 4 at $k = 32$ (@sec:streaming-transform-chunk-width).

**The output band.** `output_band = Some((p0, p1))` keeps only the rows
$P \in [p_0, p_1)$ of $B$. The pass still reads every raw auxiliary row,
because every $Q$ contributes to every $P$ through $M_{PQ}$. Section @sec:distributed-rimp2
uses this.

## Memory of the pass {#streaming-transform-memory-pass}

| Quantity | Size in doubles | Lifetime |
|---|---|---|
| Output $B$ (band) | $(p_1 - p_0)\,n_o n_v$ | returned to the caller |
| MO chunk $(Q\vert ia)$, $Q \in \mathcal{C}$ | $k\,n_o n_v$ | one chunk |
| Per-row half transform | $n_o N$ per active task | one row |
| Raw block from the source | set by the source tier (section @sec:memory-budget) | one block |

Only the first row grows as $N^3$. The MO chunk is $k/N_{\mathrm{aux}}$ of
it, at most 256 rows. A two-tensor pass would hold the undressed
$(P|ia)$ beside $B$, doubling the first row.

## The chunk width {#streaming-transform-chunk-width}

The width is one constant, `ferric-mo/src/mo_rows.rs::MO_STREAM_CHUNK` $= 256$,
or $N_{\mathrm{aux}}$ when that is smaller. It does not follow the memory
budget. The chunk holds $k\,n_o n_v$ doubles beside an output of
$N_{\mathrm{aux}}\,n_o n_v$, so it never exceeds the output and shrinks
against it as the molecule grows: a narrower chunk would save little, and it
would make the last digits of $B$ depend on the budget. At $k = 256$ the
product also keeps its 32 flops per byte.

## Reproducibility {#streaming-transform-reproducibility}

Because (@eq:rimp2alg-chunked-dressing) accumulates with $\beta = 1$, the
chunk is the blocking of a floating-point sum over $Q$: change it and the
partial sums change, and with them the rounding. A matrix-product kernel can
also round an element differently when the extents of the product change. So
every product of the pass covers a block of a grid that depends on the shape
alone (`ferric-tensors/src/grid.rs::Grid`):

| Axis | Block |
|---|---|
| $Q$, summed in the dressing | 256 rows, from row 0 of the whole auxiliary basis |
| $P$, the output rows | 128 rows, from row 0 |
| $ia$, the output columns | whole occupied orbitals, at least 128 columns |
| $i$, in the MO transform of one row | 64 orbitals |

A budget decides how many blocks are held at once and where the tensors live.
When $B$ is held in panels of occupied orbitals, a panel that ends inside a
block computes the whole block and keeps its part.

- Two runs give the same $B$ bit for bit at any `[memory] budget_gb`, any free
  memory and any number of rayon threads.
- One dependence is left. The metric factor $M$ is built under the serial BLAS
  count, which defaults to the smaller of the physical cores and the rayon
  pool size (section
  @sec:determinism-and-memory-blas-thread-counts). Two runs share their bits
  when `[parallel] blas_threads = 1` (`ferric.set_blas_threads(1)` from
  Python), or when they also share the thread count.

`crates/ferric-mp2/tests/mwe_mo_stream_chunk_budget.rs` runs water in cc-pVDZ
at 1 GB, 1 MB and 60 kB (the last holds $B$ in panels), and
`crates/ferric-mp2/tests/mwe_mp2_widths_do_not_read_the_ledger.rs` runs
benzene, where $N_{\mathrm{aux}} = 420$ takes more than one chunk. Both compare
the energies bit for bit.

## Sources

| Source | Used for |
|---|---|
| `crates/ferric-mp2/src/rimp2.rs`, doc comments of `MO_STREAM_CHUNK` and `stream_dressed_mo_band`, and the loop body | equations @eq:streaming-transform-1 and @eq:rimp2alg-chunked-dressing and the rules in @sec:streaming-transform-reproducibility |
| `crates/ferric-tensors/src/grid.rs` | the grid table |
| `crates/ferric-mp2/tests/mwe_mo_stream_chunk_budget.rs` | the comparison over budgets |
| section @sec:closed-shell-ri-mp2-density-fitting-making-affordable | the definition of $B$ |

Changes from the sources: the code's `v_inv_sqrt` is written $M$; the code's
`c_left`, `c_right` are $C_o$, $C_v$ for RI-MP2. The quarter-transform
ratio and the flops-per-byte limit are derived for this section.
