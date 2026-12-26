#ifndef SCF_LIBINTSHIM_H
#define SCF_LIBINTSHIM_H

#ifdef __cplusplus
extern "C" {
#endif

/* Status codes returned by shim functions. */
#define SCF_OK         0
#define SCF_EINVAL    -1
#define SCF_ENOTIMPL  -2
#define SCF_EINTERNAL -3
/* The linked libint2 was generated without the requested derivative order
 * (LIBINT2_MAX_DERIV_ORDER too small); the call did nothing. */
#define SCF_EUNSUPPORTED -4

/* Opaque handles. */
typedef struct scf_engine scf_engine;
typedef struct scf_basis  scf_basis;

/* Shell description passed from Go to C when building a basis set.
 * Contraction coefficients are libint-normalized by the shim before use. */
typedef struct {
    int     L;            /* angular momentum */
    int     nprim;        /* number of primitives */
    int     atom_index;   /* index into the scf_atom array (which atomic center) */
    int     pure;         /* 0 = Cartesian, 1 = spherical harmonics */
    double *exponents;    /* length nprim, owned by caller for the duration of the create call */
    double *coefficients; /* length nprim, owned by caller for the duration of the create call */
} scf_shell;

typedef struct {
    double Z;             /* atomic number (fractional for external point charges) */
    double x, y, z;       /* Bohr */
} scf_atom;

/* libint init/finalize must be called once per process. Idempotent. */
void scf_libint_init(void);
void scf_libint_finalize(void);

/* The LIBINT_VERSION string of the libint2 headers this shim was compiled
   against (e.g. "2.7.2"), or "unknown" if the headers define none. Static
   storage; never NULL; cannot fail. */
const char *scf_libint_version(void);

/* Boys function F_0..F_mmax(x) via libint2's FmEval_Chebyshev7 (test hook for
   the T_crit table edge, issue #433). out holds mmax+1 doubles. Returns
   mmax+1, SCF_EINVAL on a null pointer / x < 0 or non-finite / mmax outside
   [0, 40], SCF_EINTERNAL on a libint2 exception. */
int scf_boys_fm(double x, int mmax, double *out);

/* Yukawa (kind 0) / Slater-geminal (kind 1) core integrals via libint2's
   TennoGmEval::eval_yukawa / eval_slater (test hook for the T == 1024 and
   U == 1000 table edges, issue #436). U = 0.25 * zeta * zeta * one_over_rho.
   out holds mmax+1 doubles. Returns mmax+1, SCF_EINVAL on a bad pointer / kind /
   non-finite argument / one_over_rho or zeta not positive / T negative (T == 0
   is accepted) / mmax outside [0, 40], SCF_EINTERNAL on a libint2 exception. */
int scf_tenno_gm(int kind, double one_over_rho, double T, int mmax, double zeta,
                 double *out);

/* Build a basis set from caller-owned arrays. Returns NULL on error. */
scf_basis *scf_basis_create(const scf_shell *shells, int nshells,
                                const scf_atom *atoms, int natoms);
void         scf_basis_destroy(scf_basis *bs);
int          scf_basis_nbasis(const scf_basis *bs);
int          scf_basis_nshells(const scf_basis *bs);
/* Writes nfunc per shell into out_nfunc_per_shell, length scf_basis_nshells.
 * nfunc = (2L+1) for pure/spherical shells, (L+1)(L+2)/2 for Cartesian. */
void         scf_basis_shell_dims(const scf_basis *bs, int *out_nfunc_per_shell);
/* Writes the maximum primitive count and maximum L across all shells. */
void         scf_basis_max_dims(const scf_basis *bs, int *out_max_nprim, int *out_max_L);

/* Engine creation. op_kind:
 *   0 = Coulomb            (1/r12)                 -- libint2 Operator::coulomb
 *   1 = ErfCoulomb         (erf(omega r)/r)        -- libint2 Operator::erf_coulomb
 *   2 = ErfcCoulomb        (erfc(omega r)/r)       -- libint2 Operator::erfc_coulomb
 *   3 = Yukawa             (exp(-zeta r)/r)        -- libint2 Operator::stg_x_coulomb
 *                                                     (aliased Operator::yukawa)
 *   4 = SlaterGeminal      (exp(-zeta r))          -- libint2 Operator::stg
 * For op_kinds 1-4 the scalar parameter (omega or zeta) is passed as `omega` and
 * threaded to Engine::set_params (see op_needs_scalar_param in shim.cc). Yukawa
 * and SlaterGeminal use libint2's TennoGmEval core -- exact kernels, not the
 * Gaussian-fit geminal engine (scf_engine_create_geminal, op_kinds 200-202).
 * For one-electron integrals, op_kind is one of:
 *   100 = Overlap, 101 = Kinetic, 102 = Nuclear
 * (Two-electron and one-electron engines are constructed via the same factory.)
 */
scf_engine *scf_engine_create(int op_kind, double omega,
                                  int max_nprim, int max_L, double precision);
/* deriv_order=1 derivative engine. Returns NULL if libint2 was built without derivative support. */
scf_engine *scf_engine_create_deriv(int op_kind, double omega,
                                        int max_nprim, int max_L, double precision);

/* Geminal (F12 / MP2-F12) two-electron engine. op_kind:
 *   200 = cgtg            (contracted Gaussian geminal  f12)
 *   201 = cgtg_x_coulomb  (f12 / r12)
 *   202 = delcgtg2        ([Ti,f12] kinetic commutator: |∇f12|^2)
 * The geminal is supplied as `ngauss` (exponent, coefficient) pairs
 * approximating the Slater geminal exp(-gamma r12). Arrays are caller-owned.
 * Returns NULL if libint2 was built without the G12 integral class
 * (config.h: G12_MAX_AM undefined) or op_kind is unknown. */
scf_engine *scf_engine_create_geminal(int op_kind, int ngauss,
                                          const double *exps, const double *coefs,
                                          int max_nprim, int max_L, double precision);
void          scf_engine_destroy(scf_engine *eng);

/* For Nuclear-attraction engines, set the array of point charges.
 * Centers and Z values are caller-owned. */
int  scf_engine_set_point_charges(scf_engine *eng,
                                    const scf_atom *atoms, int natoms);

/* All scf_compute_* functions catch C++ exceptions from libint (an exception
 * must never unwind across the C ABI) and return SCF_EINTERNAL (negative). */

/* Compute one shell-pair block of a one-electron operator. Writes into out
 * (caller-allocated, sized n1*n2 doubles where n1, n2 are the shells'
 * function counts). Returns the number of doubles written, or SCF_EINTERNAL. */
int scf_compute_1e_block(scf_engine *eng, const scf_basis *bs,
                           int sh1, int sh2, double *out);

/* As scf_compute_1e_block, with shell sh2 translated by shift[3] (Bohr):
 * <sh1 | op | sh2 moved to O_sh2 + shift>. shift = {0,0,0} is bitwise equal to
 * scf_compute_1e_block. Returns n1*n2, SCF_EINVAL on a null pointer, an
 * out-of-range shell or a non-finite shift, or SCF_EINTERNAL. */
int scf_compute_1e_block_shifted(scf_engine *eng, const scf_basis *bs,
                                   int sh1, int sh2, const double *shift,
                                   double *out);

/* Compute one shell-quartet (sh1 sh2 | sh3 sh4). Writes n1*n2*n3*n4 doubles
 * into out in row-major (i j k l). Returns n_written, 0 if libint screened,
 * or SCF_EINTERNAL. */
int scf_compute_eri_quartet(scf_engine *eng, const scf_basis *bs,
                              int sh1, int sh2, int sh3, int sh4,
                              double *out);

/* scf_compute_eri_quartet without the copy: on success *out points at the
 * engine's own result buffer (n1*n2*n3*n4 doubles, same layout), valid until
 * the next compute call on this engine. Returns the count, 0 if libint
 * screened the quartet (*out = NULL), SCF_EINVAL for out == NULL, or
 * SCF_EINTERNAL. */
int scf_compute_eri_quartet_view(scf_engine *eng, const scf_basis *bs,
                                 int sh1, int sh2, int sh3, int sh4,
                                 const double **out);

/* Enable/disable the per-engine shell-pair (ShellPair::init) cache used by
 * scf_compute_eri_quartet. Cache is lazily populated (one entry per unique
 * (shell,shell) pair actually requested, triangular: (i,j) and (j,i) share
 * the same slot). Enabled by default; controlled by the FERRIC_SHELLPAIR_CACHE
 * environment variable ("0"/"off"/"false" disables) read once at first use.
 * This setter exists so tests can force the cache on/off within a single
 * process without depending on environment mutation ordering. Passing a
 * nonzero `enabled` re-enables; the cache itself is invalidated (rebuilt) if
 * `bs` differs from the basis last used to populate it. */
void scf_engine_set_shellpair_cache_enabled(scf_engine *eng, int enabled);
/* Returns 1 if the cache is currently enabled for this engine, 0 otherwise. */
int  scf_engine_shellpair_cache_enabled(const scf_engine *eng);

/* The primitive-pair screen of a 2-body engine: log(precision) as libint2
 * holds it and the libint2 ScreeningMethod. Read only. Returns SCF_OK, or
 * SCF_EINVAL for a null argument or a 1-body engine. */
int scf_engine_shell_pair_screen(const scf_engine *eng, double *ln_prec, int *method);
/* empty[i(i+1)/2 + j] = 1, j <= i, when libint2's own ShellPair of shells i
 * and j holds no primitive pair at (ln_prec, method), else 0. A 2-body engine
 * with that screen then returns null for every integral with this pair on one
 * side. empty is caller-allocated, nshells(nshells+1)/2 bytes. Returns SCF_OK,
 * SCF_EINVAL (null argument, or a method that needs Schwarz factors) or
 * SCF_EINTERNAL. */
int scf_basis_empty_shell_pairs(const scf_basis *bs, double ln_prec, int method,
                                unsigned char *empty);

/* Compute the shell-pair Schwarz Q matrix, Q[i,j] = sqrt(max |(ij|ij)|).
 * out is caller-allocated row-major (nshells, nshells).
 * Returns SCF_OK or SCF_EINTERNAL. */
int scf_compute_schwarz(scf_engine *eng, const scf_basis *bs, double *qmat);

/* --- 3-center and 2-center ERIs for density fitting / RI --- */

scf_engine *scf_engine_create_3center(int op_kind, double omega,
                                          int max_nprim, int max_L, double precision);
scf_engine *scf_engine_create_2center(int op_kind, double omega,
                                          int max_nprim, int max_L, double precision);

/* Compute (shP | sh1 sh2) 3-center ERI. obs = orbital basis, dfbs = auxiliary basis.
 * Writes nP*n1*n2 doubles. Returns n_written or 0 if screened. */
int scf_compute_eri3(scf_engine *eng, const scf_basis *obs,
                       const scf_basis *dfbs,
                       int shP, int sh1, int sh2, double *out);

/* As scf_compute_eri3 with shells translated: (shP(r-sP) | sh1(r-s1) sh2(r-s2)),
 * shifts = {sP[3], s1[3], s2[3]} (Bohr). All-zero shifts are bitwise equal to
 * scf_compute_eri3. Returns nP*n1*n2, 0 if screened, SCF_EINVAL on a null
 * pointer / out-of-range shell / non-finite shift, or SCF_EINTERNAL. */
int scf_compute_eri3_shifted(scf_engine *eng, const scf_basis *obs,
                               const scf_basis *dfbs,
                               int shP, int sh1, int sh2,
                               const double *shifts, double *out);

/* Compute (shP | shQ) 2-center ERI. Returns nP*nQ. */
int scf_compute_eri2(scf_engine *eng, const scf_basis *dfbs,
                       int shP, int shQ, double *out);

/* As scf_compute_eri2 with the ket shell translated: (shP | shQ(r - sQ)),
 * shiftQ = sQ[3] (Bohr). A zero shift is bitwise equal to scf_compute_eri2.
 * Always writes nP*nQ values (zeros if screened). Returns nP*nQ, SCF_EINVAL
 * on a null pointer / out-of-range shell / non-finite shift, or
 * SCF_EINTERNAL. */
int scf_compute_eri2_shifted(scf_engine *eng, const scf_basis *dfbs,
                               int shP, int shQ, const double *shiftQ,
                               double *out);

/* --- 3-center and 2-center ERI derivative engines (deriv_order=1) --- */

scf_engine *scf_engine_create_3center_deriv(int op_kind, double omega,
                                                int max_nprim, int max_L, double precision);
scf_engine *scf_engine_create_2center_deriv(int op_kind, double omega,
                                                int max_nprim, int max_L, double precision);

/* Compute first derivative of (shP | sh1 sh2) 3-center ERI. Writes 9 blocks
 * (3 centers × 3 coords) of nP*n1*n2 doubles each. Returns 9*nP*n1*n2 on success, 0 if screened. */
int scf_compute_eri3_deriv(scf_engine *eng, const scf_basis *obs,
                             const scf_basis *dfbs,
                             int shP, int sh1, int sh2, double *out);

/* As scf_compute_eri3_deriv with shells translated (shifts = {sP, s1, s2},
 * 9 doubles, Bohr; layout [d/d(shP), d/d(sh1), d/d(sh2)] x [x, y, z]).
 * out_len = capacity of out in doubles; a result that would not fit returns
 * SCF_EINVAL before writing. Returns nderiv*nP*n1*n2, 0 if screened,
 * SCF_EINVAL or SCF_EINTERNAL. */
int scf_compute_eri3_deriv_shifted(scf_engine *eng, const scf_basis *obs,
                                     const scf_basis *dfbs,
                                     int shP, int sh1, int sh2,
                                     const double *shifts, double *out,
                                     int out_len);

/* Compute first derivative of (shP | shQ) 2-center ERI. Writes 6 blocks
 * (2 centers × 3 coords) of nP*nQ doubles each. Returns 6*nP*nQ on success, 0 if screened. */
int scf_compute_eri2_deriv(scf_engine *eng, const scf_basis *dfbs,
                             int shP, int shQ, double *out);

/* As scf_compute_eri2_deriv with the ket shell translated:
 * d/dR of (shP | shQ(r - sQ)), shiftQ = sQ[3] (Bohr), laid out
 * [d/d(shP), d/d(shQ)] x [x, y, z], each block nP*nQ doubles. A zero shift is
 * bitwise equal to scf_compute_eri2_deriv. out_len = capacity of out in
 * doubles; a result that would not fit returns SCF_EINVAL before writing.
 * Returns nderiv*nP*nQ, 0 if screened, SCF_EINVAL (null pointer /
 * out-of-range shell / non-finite shift / short buffer) or SCF_EINTERNAL. */
int scf_compute_eri2_deriv_shifted(scf_engine *eng, const scf_basis *dfbs,
                                     int shP, int shQ, const double *shiftQ,
                                     double *out, int out_len);

/* --- Electric dipole integrals via emultipole1 --- */

/* Compute electric dipole integrals ⟨μ|(r - origin)|ν⟩ for all shell pairs.
 * Returns the 3 dipole matrices (x, y, z) each of size nbas×nbas,
 * packed as out[0..nbas*nbas] = x-component, out[nbas*nbas..2*nbas*nbas] = y, etc.
 * origin[3] = {ox, oy, oz} in Bohr. Returns nbas*nbas*3 on success, -1 on error. */
int scf_compute_dipole(const scf_basis *bs, const double *origin,
                         int nbas, double *out);

/* --- Cartesian second-moment integrals via emultipole2 --- */

/* Compute second-moment integrals ⟨μ|(r-origin)_p (r-origin)_q|ν⟩ for all
 * shell pairs. Returns the 6 matrices (xx, xy, xz, yy, yz, zz), each
 * nbas×nbas, packed consecutively in `out` in that order.
 * origin[3] in Bohr. Returns 6*nbas*nbas on success, -1 on error. */
int scf_compute_second_moment(const scf_basis *bs, const double *origin,
                              int nbas, double *out);

/* --- First derivative integrals (requires libint2 with LIBINT2_MAX_DERIV_ORDER >= 1) --- */

/* Compute first derivative of a 1e shell-pair block. The engine must have been
 * created with scf_engine_create_deriv(). Writes 6 blocks (dx1,dy1,dz1,dx2,dy2,dz2)
 * of n1*n2 doubles each into out (total 6*n1*n2). Returns 6*n1*n2 on success, 0 if screened. */
int scf_compute_1e_deriv_block(scf_engine *eng, const scf_basis *bs,
                                 int sh1, int sh2, double *out);

/* As scf_compute_1e_deriv_block with shell sh2 translated by shift[3]
 * (Bohr). out_len = capacity of out in doubles; libint2's derivative count
 * times n1*n2 must fit, else SCF_EINVAL before writing. Returns
 * nderiv*n1*n2 (6*n1*n2 for overlap/kinetic), 0 if screened (zeros written),
 * SCF_EINVAL or SCF_EINTERNAL. */
int scf_compute_1e_deriv_block_shifted(scf_engine *eng, const scf_basis *bs,
                                         int sh1, int sh2, const double *shift,
                                         double *out, int out_len);

/* Compute first derivative of a 2e shell quartet. Writes 12 blocks
 * (dx1,dy1,dz1,dx2,dy2,dz2,dx3,dy3,dz3,dx4,dy4,dz4) of n1*n2*n3*n4 doubles each.
 * Returns 12*n1*n2*n3*n4 on success, 0 if screened. */
int scf_compute_eri_deriv_quartet(scf_engine *eng, const scf_basis *bs,
                                    int sh1, int sh2, int sh3, int sh4, double *out);

/* --- Second derivative integrals (requires LIBINT2_MAX_DERIV_ORDER >= 2) --- */

/* LIBINT2_MAX_DERIV_ORDER of the libint2 this shim was compiled against. */
int scf_libint_max_deriv_order(void);

/* Max angular momentum the linked libint2 was generated for, by integral
 * class and derivative order: cls 0 = 4-centre ERI (LIBINT2_MAX_AM_eri*),
 * 1 = 3-centre ERI (LIBINT2_MAX_AM_3eri*), 2 = 2-centre ERI
 * (LIBINT2_MAX_AM_2eri*), 3 = one-body (LIBINT2_MAX_AM_overlap*); deriv 0..2.
 * For 1 and 2 this is the bra (auxiliary) shell's limit; cls 4 and 5 are the
 * KET shells' limits of the 3- and 2-centre classes (libint2's default-class
 * limit when the class is centre-dependent, else the same as 1 / 2).
 * Returns -1 when the macro is undefined, the class's task was not generated
 * (LIBINT2_TASK_EXISTS_<task> 0), or the arguments are out of range.
 * Compile-time constants: cannot fail, needs no libint init. */
int scf_libint_max_am(int cls, int deriv);

/* 1 when the libint2 this shim was compiled against was generated for
 * solid-harmonic auxiliary shells only (--enable-eri3-pure-sh for cls 1 = the
 * 3-centre ERI, --enable-eri2-pure-sh for cls 2 = the 2-centre ERI, at every
 * derivative order), else 0. Such a build ASSERTS on a Cartesian auxiliary
 * shell with l > 1. Compile-time constant. */
int scf_libint_spherical_aux_only(int cls);

/* LIBINT2_MAX_AM_R12kG12 (geminal / F12 integrals), or -1 when the build
 * lacks LIBINT2_SUPPORT_G12 or that macro. */
int scf_libint_g12_max_am(void);

/* deriv_order=2 engine for the same op_kinds as scf_engine_create (1e: 100,
 * 101, 102; 2e: 0-4). Returns NULL if libint2 was generated without second
 * derivatives, or if max_L exceeds the second-derivative AM limit of the
 * linked library (libint2 throws lmax_exceeded, caught here). */
scf_engine *scf_engine_create_deriv2(int op_kind, double omega,
                                       int max_nprim, int max_L, double precision);

/* Second geometric derivatives of a 1e shell-pair block. The engine must come
 * from scf_engine_create_deriv2. With ncoord = 3 * ncenters differentiable
 * coordinates (ncenters = 2 for overlap/kinetic, 2 + ncharges for nuclear:
 * the two basis-function centres, then every point-charge centre in the
 * order passed to scf_engine_set_point_charges), libint2 returns the
 * ncoord*(ncoord+1)/2 UNIQUE blocks (i <= j) in row-major upper-triangle
 * order: block(i,j) = i*(2*ncoord - i - 1)/2 + j, coordinate index =
 * 3*centre + xyz. Each block is n1*n2 doubles, row-major.
 * `out_len` is the capacity of `out` in doubles; if the result does not fit,
 * nothing is written and SCF_EINVAL is returned. Returns the number of
 * doubles written, SCF_EUNSUPPORTED without second-derivative support, or
 * SCF_EINTERNAL. */
int scf_compute_1e_deriv2_block(scf_engine *eng, const scf_basis *bs,
                                  int sh1, int sh2, double *out, int out_len);

/* Second geometric derivatives of a 2e shell quartet (sh1 sh2|sh3 sh4): 12
 * coordinates (3 per shell centre, in shell order), 78 unique blocks in the
 * same row-major upper-triangle order as above, each n1*n2*n3*n4 doubles.
 * Returns 78*n1*n2*n3*n4, 0 if libint2 screened the quartet, SCF_EINVAL if
 * `out_len` is too small, SCF_EUNSUPPORTED, or SCF_EINTERNAL. */
int scf_compute_eri_deriv2_quartet(scf_engine *eng, const scf_basis *bs,
                                     int sh1, int sh2, int sh3, int sh4,
                                     double *out, int out_len);

/* --- terfc(r,r0)/r attenuated integrals via 2D interpolation tables --- *
 *
 * Exact terfc(r,r0)/r integrals using precomputed G_{m,n}(S,s) auxiliary function
 * tables and Obara-Saika recurrences. No fitting; same approach as Q-Chem.
 * (Dutoi & Head-Gordon, JPCA 2008; Goldey PhD thesis 2014.)
 *
 * table_dir: path to directory with binary table files generated by
 *            terf-tables/generate_tables.py
 *            (16_4_2.bin, 8_10_5.bin, 4_20_20.bin, 2_20_80.bin); null or
 *            empty is an error (the lookup is in src/terf_tables.rs)
 *
 * omega must satisfy the curvature constraint: r0 * omega = 1/sqrt(2).
 *
 * precision: the largest absolute error the primitive screen of the 3-center
 * values may put into one contracted integral (a proven bound; 0 evaluates every
 * primitive). The 2- and 4-center values and the derivatives are not screened.
 */

scf_engine *scf_engine_create_terfc_3center(double r0, double omega,
                                               int max_nprim, int max_L,
                                               double precision,
                                               const char *table_dir);

scf_engine *scf_engine_create_terfc_2center(double r0, double omega,
                                               int max_nprim, int max_L,
                                               double precision,
                                               const char *table_dir);

/* Compute (shP|terfc|sh1 sh2). Returns nP*n1*n2, 0 if screened, SCF_EINTERNAL on error. */
int scf_compute_terfc_eri3(scf_engine *eng, const scf_basis *obs,
                              const scf_basis *dfbs,
                              int shP, int sh1, int sh2, double *out);

/* Compute (shP|terfc|shQ). Returns nP*nQ or SCF_EINTERNAL on error. */
int scf_compute_terfc_eri2(scf_engine *eng, const scf_basis *dfbs,
                              int shP, int shQ, double *out);

/* Compute the 4-center quartet (sh1 sh2|terfc|sh3 sh4). All four shells are
 * drawn from `obs` (a Schwarz/CSB (PQ|PQ) quartet lives in ONE basis), so there
 * is no dfbs argument. Output is row-major [n1][n2][n3][n4] (sh1 slowest,
 * sh4 fastest), spherical where the shell is pure. Returns n1*n2*n3*n4, 0 if
 * fully screened, or a negative SCF_E* code on error. */
int scf_compute_terfc_eri4(scf_engine *eng, const scf_basis *obs,
                              int sh1, int sh2, int sh3, int sh4, double *out);

/* --- terf(r,r0)/r = tempered LONG-RANGE complement of terfc, via the SAME
 * 2D interpolation tables --- *
 *
 * Exact identity: terf(r,r0)/r + terfc(r,r0)/r = 1/r (Coulomb), verified to
 * machine precision because both share the identical table lookup / OS
 * recurrence / cart->pure transform; only the final combine step differs
 * (terfc subtracts this same block from Coulomb, terf returns it directly).
 *
 * Same r0/omega curvature constraint as terfc: r0 * omega = 1/sqrt(2).
 */

scf_engine *scf_engine_create_terf_3center(double r0, double omega,
                                              int max_nprim, int max_L,
                                              double precision,
                                              const char *table_dir);

scf_engine *scf_engine_create_terf_2center(double r0, double omega,
                                              int max_nprim, int max_L,
                                              double precision,
                                              const char *table_dir);

/* Compute (shP|terf|sh1 sh2). Returns nP*n1*n2, 0 if screened, SCF_EINTERNAL on error. */
int scf_compute_terf_eri3(scf_engine *eng, const scf_basis *obs,
                             const scf_basis *dfbs,
                             int shP, int sh1, int sh2, double *out);

/* Compute (shP|terf|shQ). Returns nP*nQ or SCF_EINTERNAL on error. */
int scf_compute_terf_eri2(scf_engine *eng, const scf_basis *dfbs,
                             int shP, int shQ, double *out);

/* Compute the 4-center quartet (sh1 sh2|terf|sh3 sh4). All four shells are
 * drawn from `obs`, as for scf_compute_terfc_eri4. Output is row-major
 * [n1][n2][n3][n4] (sh1 slowest, sh4 fastest), spherical where the shell is
 * pure. Returns n1*n2*n3*n4, 0 if fully screened, or a negative SCF_E* code on
 * error. terf_eri4 + terfc_eri4 = the Coulomb quartet, element-wise. */
int scf_compute_terf_eri4(scf_engine *eng, const scf_basis *obs,
                             int sh1, int sh2, int sh3, int sh4, double *out);

/* First nuclear derivatives of the terf / terfc table integrals (the MD
 * kernel of scf_compute_terf{,c}_eri3/2 differentiated through
 * d/dA x_A^i e^{-a x_A^2} = 2a x_A^{i+1} e - i x_A^{i-1} e). `eng` is a terf or
 * terfc table engine; which kernel is the engine's. 3-center: 9 blocks
 * [dP, d1, d2] x [x, y, z] of nP*n1*n2, 2-center: 6 blocks [dP, dQ] x [x, y, z]
 * of nP*nQ, the order of libint2's derivative engines. `out_len` is the
 * capacity of `out` in doubles. Returns the count written, SCF_EINVAL (bad
 * engine, null pointer, shell out of range, short buffer, or total angular
 * momentum + 1 at the table depth) or SCF_EINTERNAL. */
int scf_compute_terf_table_eri3_deriv(scf_engine *eng, const scf_basis *obs,
                                      const scf_basis *dfbs, int shP, int sh1,
                                      int sh2, double *out, int out_len);
int scf_compute_terf_table_eri2_deriv(scf_engine *eng, const scf_basis *dfbs,
                                      int shP, int shQ, double *out, int out_len);

/* Validation hooks: the same derivative kernels with the plain Coulomb
 * kernel (no engine, no tables), for comparison with libint2's derivative
 * engines. Same layout and return contract. */
int scf_debug_md_coulomb_eri3_deriv(const scf_basis *obs, const scf_basis *dfbs,
                                    int shP, int sh1, int sh2, double *out,
                                    int out_len);
int scf_debug_md_coulomb_eri2_deriv(const scf_basis *dfbs, int shP, int shQ,
                                    double *out, int out_len);

/* Validation hooks: the reference MD kernels of a terf/terfc table engine
 * (compute_cart_eri3, two passes subtracted for terfc; compute_cart_eri3_deriv),
 * for comparison with scf_compute_terf{,c}_eri3 and
 * scf_compute_terf_table_eri3_deriv. Same layouts and return contracts. */
int scf_debug_md_reference_eri3(scf_engine *eng, const scf_basis *obs,
                                const scf_basis *dfbs, int shP, int sh1, int sh2,
                                double *out);
/* Validation hook: how many primitive triples scf_compute_terf{,c}_eri3
 * evaluates for (shP|sh1 sh2) at the engine's precision (the rest are dropped by
 * the primitive screen); *total receives how many there are. Negative on error. */
int scf_debug_md_eri3_prims(scf_engine *eng, const scf_basis *obs,
                            const scf_basis *dfbs, int shP, int sh1, int sh2,
                            int *total);
int scf_debug_md_reference_eri3_deriv(scf_engine *eng, const scf_basis *obs,
                                      const scf_basis *dfbs, int shP, int sh1,
                                      int sh2, double *out, int out_len);
/* Process-wide test switch: nonzero routes scf_compute_terf{,c}_eri3 and
 * scf_compute_terf_table_eri3_deriv through the reference kernels above. */
void scf_debug_md_use_reference(int on);

/* Validation hook: the 4-center MD path with the plain Coulomb kernel, for
 * cross-checking against libint2's scf_compute_eri_quartet. Needs no engine.
 * Same [n1][n2][n3][n4] layout and return contract as the eri4 entry points. */
int scf_debug_coulomb_eri4(const scf_basis *obs, int sh1, int sh2, int sh3,
                           int sh4, double *out);

#ifdef __cplusplus
}
#endif
#endif
