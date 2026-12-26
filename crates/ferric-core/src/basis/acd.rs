//! Auxiliary (RI) basis sets generated from an orbital basis by atomic
//! Cholesky decomposition: aCD ([`Kind::Acd`]) and its compact form acCD
//! ([`Kind::Accd`]).
//!
//! The candidates of an element are the products of its orbital shells on one
//! centre. Products are picked by a pivoted Cholesky decomposition of their
//! Coulomb matrix until every one is reproduced to the threshold. A product of
//! shells `la` and `lb` has the radial part `r^(la+lb) exp(-(a+b) r^2)`, which
//! a Cartesian shell of `l = la + lb` holds in every angular channel
//! `L = l, l-2, ...`; so a picked product becomes one whole Cartesian shell
//! (a spherical one when a partner is an s shell and the only channel is
//! `L = l`), and the set does not depend on the axes.
//!
//! One-centre Coulomb integrals are block diagonal in `L` and have a finite
//! closed form without cancellation (`radial_coulomb`), so no integral
//! library is needed here. Derivation:
//! `book/src/06-density-fitting/06-atomic-cholesky.md`; proof:
//! `scripts/acd_auxiliary_sympy.py`.
//!
//! The method is that of Aquilante, Lindh and Pedersen, J. Chem. Phys. 127,
//! 114107 (2007) and Aquilante, Gagliardi, Pedersen and Lindh, J. Chem. Phys.
//! 130, 154107 (2009). Two choices are ferric's own: a pivot removes its whole
//! shell from the residual, and the pivot is the shell pair with the largest
//! summed residual (an upper bound of each component's), not the largest
//! single component.

use super::{canonical_name, num_functions, renormalize_contraction, BasisSet, Shell};
use crate::FerricError;
use std::collections::HashMap;
use std::f64::consts::PI;

/// The threshold used when none is given, in Hartree: the largest Coulomb
/// self-energy a product of two normalised orbital shells may keep outside
/// the auxiliary space.
pub const DEFAULT_THRESHOLD: f64 = 1e-5;

/// The accepted thresholds. Below the lower end the contractions grow and
/// rounding decides which products are kept.
pub const THRESHOLD_RANGE: (f64, f64) = (1e-10, 1e-2);

/// acCD refits a picked product in fewer primitives, to this fraction of the
/// threshold.
const REFIT_FRACTION: f64 = 0.2;

/// Pivots within this relative distance of the largest are ties; the first
/// product wins, so rounding does not choose.
const TIE: f64 = 1e-10;

/// A residual below this fraction of its starting value is rounding: the
/// function is already in the space.
const DEPENDENT: f64 = 1e-13;

/// Which generated set.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// aCD: the picked products with every primitive product.
    Acd,
    /// acCD: the same functions refitted in fewer primitives.
    Accd,
}

impl Kind {
    /// The input spelling, `"acd"` or `"accd"`.
    pub fn as_str(self) -> &'static str {
        match self {
            Kind::Acd => "acd",
            Kind::Accd => "accd",
        }
    }

    /// The kind an auxiliary-basis key spells (case-insensitive, trimmed);
    /// `None` for any other name.
    pub fn parse(name: &str) -> Option<Self> {
        let name = name.trim();
        [Kind::Acd, Kind::Accd]
            .into_iter()
            .find(|k| name.eq_ignore_ascii_case(k.as_str()))
    }
}

/// The kind of the generated set called `name` (`"accd(cc-pvdz,1e-5)#..."`),
/// `None` for any other set.
pub fn kind_of_name(name: &str) -> Option<Kind> {
    Kind::parse(name.split_once('(')?.0)
}

/// What a record says of the fitting basis `name`: the name, and for a
/// generated set of this process its functions per atom, which no
/// publication lists.
pub fn describe(name: &str) -> String {
    let Some(set) = super::generated(name) else {
        return name.to_string();
    };
    let sizes: Vec<String> = set
        .elements()
        .into_iter()
        .map(|z| {
            let symbol = crate::elements::z_to_symbol(z).unwrap_or("?");
            format!("{symbol} {}", functions_per_atom(&set.shells[&z]))
        })
        .collect();
    format!("{name} (functions per atom: {})", sizes.join(", "))
}

/// The auxiliary set of `orbital` for the elements `zs`, to `threshold`
/// Hartree. `max_l` is the largest auxiliary angular momentum the integral
/// code has: a picked product above it is an error, because dropping it would
/// break the threshold.
///
/// The set depends on the element's orbital shells and the threshold only,
/// not on the geometry, the axes or the other elements. An effective core
/// potential changes nothing here: the products are those of the orbital
/// shells the basis has. The returned set carries no core potentials. Its name
/// states the kind, the orbital basis, the threshold and the content
/// fingerprint, so every record of a run names the one set it used.
///
/// ```
/// use ferric_core::basis::{acd, bundled};
/// let orbital = bundled("cc-pvdz").unwrap();
/// let aux = acd::generate(&orbital, &[1, 8], acd::Kind::Accd, 1e-5, 7).unwrap();
/// let fingerprint = aux.content_fingerprint();
/// assert_eq!(aux.name, format!("accd(cc-pvdz,1e-5)#{fingerprint}"));
/// assert_eq!(aux.elements(), [1, 8]);
/// ```
pub fn generate(
    orbital: &BasisSet,
    zs: &[i32],
    kind: Kind,
    threshold: f64,
    max_l: i32,
) -> Result<BasisSet, FerricError> {
    let (lo, hi) = THRESHOLD_RANGE;
    if !(lo..=hi).contains(&threshold) {
        return Err(FerricError::Basis(format!(
            "aux_threshold must be between {lo:e} and {hi:e} Hartree, got {threshold:e}"
        )));
    }
    let mut shells = HashMap::new();
    for &z in zs {
        if shells.contains_key(&z) {
            continue;
        }
        let orb = orbital
            .for_element(z)
            .ok_or_else(|| orbital.missing_element_error(z))?;
        let aux = element_shells(orb, kind, threshold);
        if let Some(s) = aux.iter().find(|s| s.l > max_l) {
            let element =
                crate::elements::z_to_symbol(z).map_or_else(|| format!("Z={z}"), str::to_string);
            return Err(FerricError::Basis(format!(
                "\"{}\" for {element} in {} needs an auxiliary shell with l = {}, and the linked \
                 integral library stops at l = {max_l}; use an orbital basis with a smaller l, or \
                 a bundled auxiliary set",
                kind.as_str(),
                orbital.name,
                s.l
            )));
        }
        shells.insert(z, aux);
    }
    let mut set = BasisSet {
        name: String::new(),
        shells,
        ecps: HashMap::new(),
    };
    set.name = canonical_name(&format!(
        "{}({},{threshold:e})#{}",
        kind.as_str(),
        orbital.name,
        set.content_fingerprint()
    ));
    Ok(set)
}

/// A product of two orbital shells on one centre.
struct Product {
    /// `la + lb`, the power of r.
    l: i32,
    /// `(smaller l, its pure flag, larger l, its pure flag)`: products with
    /// the same key have the same angular part.
    key: (i32, bool, i32, bool),
    /// The auxiliary shell is spherical.
    pure: bool,
    /// Share of each angular channel in the summed self-energy.
    weights: Vec<(i32, f64)>,
    /// `(index into the exponents of this l, coefficient of r^l exp(-e r^2))`.
    terms: Vec<(usize, f64)>,
}

impl Product {
    /// The channels the auxiliary shell of this product spans.
    fn channels(&self) -> impl Iterator<Item = i32> {
        let last = if self.pure { self.l } else { self.l % 2 };
        (last..=self.l).rev().step_by(2)
    }
}

/// The products of one element and, per `l`, their distinct exponents
/// (descending).
struct Products {
    list: Vec<Product>,
    exponents: Vec<Vec<f64>>,
}

impl Products {
    fn of(orbital: &[Shell]) -> Self {
        let lmax = orbital.iter().map(|s| s.l).max().unwrap_or(0);
        let mut exponents: Vec<Vec<f64>> = vec![Vec::new(); 2 * lmax as usize + 1];
        let pairs = || (0..orbital.len()).flat_map(|b| (0..=b).map(move |a| (a, b)));
        for (a, b) in pairs() {
            let (a, b) = (&orbital[a], &orbital[b]);
            let sums = &mut exponents[(a.l + b.l) as usize];
            for x in &a.exponents {
                sums.extend(b.exponents.iter().map(|y| x + y));
            }
        }
        for sums in &mut exponents {
            sums.sort_by(|x, y| y.total_cmp(x));
            sums.dedup();
        }
        let list = pairs()
            .map(|(a, b)| product(&orbital[a], &orbital[b], &exponents))
            .collect();
        Self { list, exponents }
    }

    /// `(exponent, coefficient of r^l exp(-e r^2))` of product `k`.
    fn contraction(&self, k: usize) -> Vec<(f64, f64)> {
        let q = &self.list[k];
        let exps = &self.exponents[q.l as usize];
        q.terms.iter().map(|&(i, c)| (exps[i], c)).collect()
    }

    /// `(k|q)` in `channel` for every product `q` (0 where `q` lacks it).
    fn column(&self, k: usize, channel: i32) -> Vec<f64> {
        let pivot = &self.list[k];
        let own = &self.exponents[pivot.l as usize];
        let has = |l: i32| l >= channel && (l - channel) % 2 == 0;
        // The Coulomb integral of the pivot with every primitive.
        let potential: Vec<Vec<f64>> = (0i32..)
            .zip(&self.exponents)
            .map(|(l, exps)| {
                if !has(l) {
                    return Vec::new();
                }
                let j = RadialCoulomb::new(channel, pivot.l, l);
                exps.iter()
                    .map(|&q| {
                        pivot
                            .terms
                            .iter()
                            .map(|&(i, c)| c * j.value(own[i], q))
                            .sum()
                    })
                    .collect()
            })
            .collect();
        self.list
            .iter()
            .map(|q| {
                if q.channels().any(|c| c == channel) {
                    let v = &potential[q.l as usize];
                    q.terms.iter().map(|&(i, c)| c * v[i]).sum()
                } else {
                    0.0
                }
            })
            .collect()
    }

    /// `(q|q)` in `channel`.
    fn self_energy(&self, q: &Product, channel: i32) -> f64 {
        let j = RadialCoulomb::new(channel, q.l, q.l);
        let exps = &self.exponents[q.l as usize];
        q.terms
            .iter()
            .map(|&(a, ca)| {
                let row: f64 = q
                    .terms
                    .iter()
                    .map(|&(b, cb)| cb * j.value(exps[a], exps[b]))
                    .sum();
                ca * row
            })
            .sum()
    }
}

fn product(a: &Shell, b: &Shell, exponents: &[Vec<f64>]) -> Product {
    let l = a.l + b.l;
    let exps = &exponents[l as usize];
    let mut dense = vec![0.0; exps.len()];
    for (x, cx) in a.exponents.iter().zip(&a.coefficients) {
        for (y, cy) in b.exponents.iter().zip(&b.coefficients) {
            let e = x + y;
            let at = exps.partition_point(|&p| p > e);
            dense[at] += cx * radial_norm(a.l, *x) * cy * radial_norm(b.l, *y);
        }
    }
    let (s, t) = if (a.l, a.pure) <= (b.l, b.pure) {
        (a, b)
    } else {
        (b, a)
    };
    Product {
        l,
        key: (s.l, s.pure, t.l, t.pure),
        pure: l >= 2 && s.l == 0 && t.pure,
        weights: channel_weights(a, b),
        terms: dense
            .into_iter()
            .enumerate()
            .filter(|&(_, c)| c != 0.0)
            .collect(),
    }
}

/// `Gamma(n + 1/2)`.
fn gamma_half(n: i32) -> f64 {
    (0..n).fold(PI.sqrt(), |g, k| g * (f64::from(k) + 0.5))
}

fn factorial(n: i32) -> f64 {
    (1..=n).map(f64::from).product()
}

/// `N` with `int_0^oo N^2 r^(2l+2) exp(-2 a r^2) dr = 1`.
fn radial_norm(l: i32, a: f64) -> f64 {
    let x = 2.0 * a;
    (2.0 * x.powi(l + 1) * x.sqrt() / gamma_half(l + 1)).sqrt()
}

/// The spherical parts of a shell: `l` alone, or `l, l-2, ...` for a
/// Cartesian one.
fn angular_parts(s: &Shell) -> impl Iterator<Item = i32> {
    let last = if s.pure || s.l < 2 { s.l } else { s.l % 2 };
    (last..=s.l).rev().step_by(2)
}

/// `<a 0 b 0 | L 0>^2` for `a + b + L` even.
fn clebsch_gordan_000_squared(a: i32, b: i32, big_l: i32) -> f64 {
    let j = a + b + big_l;
    let g = j / 2;
    let ratio = factorial(g) / (factorial(g - a) * factorial(g - b) * factorial(g - big_l));
    f64::from(2 * big_l + 1)
        * factorial(j - 2 * a)
        * factorial(j - 2 * b)
        * factorial(j - 2 * big_l)
        / factorial(j + 1)
        * ratio
        * ratio
}

/// `sum_{ma, mb, M} <Y_LM | Y_a,ma Y_b,mb>^2` per channel `L`, ascending.
fn channel_weights(a: &Shell, b: &Shell) -> Vec<(i32, f64)> {
    let mut w = std::collections::BTreeMap::new();
    for la in angular_parts(a) {
        for lb in angular_parts(b) {
            for big_l in ((la - lb).abs()..=la + lb).step_by(2) {
                *w.entry(big_l).or_insert(0.0) += f64::from((2 * la + 1) * (2 * lb + 1))
                    / (4.0 * PI)
                    * clebsch_gordan_000_squared(la, lb, big_l);
            }
        }
    }
    w.into_iter().collect()
}

/// The Coulomb integral of `r^l exp(-p r^2) Y_LM` with
/// `r^m exp(-q r^2) Y_LM`, a finite sum of positive terms
/// (`eq:atomic-cholesky-radial` in the book).
struct RadialCoulomb {
    /// `(coefficient, power of 1/p, power of 1/q, power of 1/(p+q))`, the
    /// last next to a factor `(p+q)^(-1/2)`.
    terms: Vec<(f64, i32, i32, i32)>,
}

impl RadialCoulomb {
    fn new(channel: i32, l: i32, m: i32) -> Self {
        let (i, j) = ((l - channel) / 2, (m - channel) / 2);
        let mut terms = Vec::new();
        for s in 0..=i {
            for t in 0..=j {
                let c = factorial(i) / factorial(s) * factorial(j) / factorial(t);
                terms.push((
                    0.5 * PI * gamma_half(channel + s + t) * c,
                    i - s + 1,
                    j - t + 1,
                    channel + s + t,
                ));
            }
        }
        Self { terms }
    }

    fn value(&self, p: f64, q: f64) -> f64 {
        let (ip, iq, is) = (1.0 / p, 1.0 / q, 1.0 / (p + q));
        let sum: f64 = self
            .terms
            .iter()
            .map(|&(c, a, b, n)| c * ip.powi(a) * iq.powi(b) * is.powi(n))
            .sum();
        sum * is.sqrt()
    }
}

/// The first index whose value is the largest up to [`TIE`], and that value.
fn first_largest(values: impl Iterator<Item = f64> + Clone) -> Option<(usize, f64)> {
    let max = values.clone().fold(0.0, f64::max);
    values
        .enumerate()
        .find(|&(_, v)| max > 0.0 && v >= max * (1.0 - TIE))
}

/// One angular channel of the decomposition of the products.
struct Channel {
    big_l: i32,
    initial: Vec<f64>,
    residual: Vec<f64>,
    vectors: Vec<Vec<f64>>,
}

impl Channel {
    /// Take product `k` into the space of this channel.
    fn eliminate(&mut self, products: &Products, k: usize) {
        if self.residual[k] <= DEPENDENT * self.initial[k] {
            return;
        }
        let mut v = products.column(k, self.big_l);
        for u in &self.vectors {
            let f = u[k];
            v.iter_mut().zip(u).for_each(|(x, y)| *x -= f * y);
        }
        let scale = 1.0 / self.residual[k].sqrt();
        for (x, d) in v.iter_mut().zip(&mut self.residual) {
            *x *= scale;
            *d = (*d - *x * *x).max(0.0);
        }
        self.vectors.push(v);
    }
}

/// The products kept at `threshold`, in pivot order.
fn select(products: &Products, threshold: f64) -> Vec<usize> {
    let mut channels: Vec<Channel> = (0i32..)
        .take(products.exponents.len())
        .map(|big_l| {
            let initial: Vec<f64> = products
                .list
                .iter()
                .map(|q| {
                    if q.channels().any(|c| c == big_l) {
                        products.self_energy(q, big_l)
                    } else {
                        0.0
                    }
                })
                .collect();
            Channel {
                big_l,
                residual: initial.clone(),
                initial,
                vectors: Vec::new(),
            }
        })
        .collect();
    let mut kept: Vec<usize> = Vec::new();
    loop {
        let summed: Vec<f64> = products
            .list
            .iter()
            .enumerate()
            .map(|(k, q)| {
                if kept.contains(&k) {
                    return 0.0;
                }
                q.weights
                    .iter()
                    .map(|&(c, w)| w * channels[c as usize].residual[k])
                    .sum()
            })
            .collect();
        match first_largest(summed.iter().copied()) {
            Some((k, largest)) if largest > threshold => {
                for c in products.list[k].channels() {
                    channels[c as usize].eliminate(products, k);
                }
                kept.push(k);
            }
            _ => return kept,
        }
    }
}

/// The primitives products with one angular part may be refitted in.
struct PrimitivePool<'a> {
    products: &'a Products,
    /// The exponents of the products' `l`.
    exponents: &'a [f64],
    /// The exponents any product with this angular part uses, as indices.
    used: Vec<usize>,
    /// Per primitive of `used`: the scale of a product of two normalised
    /// primitives.
    scale: Vec<f64>,
    /// Weight and Coulomb integral of each angular channel.
    kernels: Vec<(f64, RadialCoulomb)>,
}

impl<'a> PrimitivePool<'a> {
    /// The pool of the products with the angular part of product `k`.
    fn of(products: &'a Products, k: usize) -> Self {
        let first = &products.list[k];
        let exponents = &products.exponents[first.l as usize];
        let mut used = vec![false; exponents.len()];
        for q in products.list.iter().filter(|q| q.key == first.key) {
            q.terms.iter().for_each(|&(i, _)| used[i] = true);
        }
        let used: Vec<usize> = (0..exponents.len()).filter(|&i| used[i]).collect();
        let norm = |l: i32, i: usize| radial_norm(l, 0.5 * exponents[i]);
        let (la, _, lb, _) = first.key;
        Self {
            products,
            exponents,
            scale: used.iter().map(|&i| norm(la, i) * norm(lb, i)).collect(),
            used,
            kernels: first
                .weights
                .iter()
                .map(|&(c, w)| (w, RadialCoulomb::new(c, first.l, first.l)))
                .collect(),
        }
    }

    /// Coulomb integral of two unscaled primitives, summed over the channels.
    fn metric(&self, a: usize, b: usize) -> f64 {
        let (a, b) = (self.exponents[a], self.exponents[b]);
        self.kernels.iter().map(|(w, j)| w * j.value(a, b)).sum()
    }

    /// Coulomb integral of the scaled primitives `a` and `b` of the pool.
    fn element(&self, a: usize, b: usize) -> f64 {
        self.scale[a] * self.scale[b] * self.metric(self.used[a], self.used[b])
    }

    /// `(primitive | k)` for every primitive of the pool, and `(k | k)`.
    fn overlap(&self, k: usize) -> (Vec<f64>, f64) {
        let terms = &self.products.list[k].terms;
        let with = |e: usize| -> f64 { terms.iter().map(|&(i, c)| c * self.metric(e, i)).sum() };
        let pool = self.used.iter().zip(&self.scale);
        (
            pool.map(|(&e, s)| s * with(e)).collect(),
            terms.iter().map(|&(i, c)| c * with(i)).sum(),
        )
    }
}

/// Primitives of a [`PrimitivePool`] picked by pivoted Cholesky
/// decomposition, and the products projected on them.
struct PrimitiveFit<'a> {
    pool: PrimitivePool<'a>,
    pivots: Vec<usize>,
    vectors: Vec<Vec<f64>>,
    /// `projections[c][n]`: product `c` on the n-th orthonormal vector.
    projections: Vec<Vec<f64>>,
    /// What each product keeps outside the picked primitives.
    errors: Vec<f64>,
}

impl<'a> PrimitiveFit<'a> {
    /// Pick primitives until no product of `kept` keeps more than `target`
    /// outside them, or until they run out, to rounding.
    fn choose(pool: PrimitivePool<'a>, kept: &[usize], target: f64) -> Self {
        let (mut overlaps, errors): (Vec<_>, Vec<_>) =
            kept.iter().map(|&k| pool.overlap(k)).unzip();
        let mut residual: Vec<f64> = (0..pool.used.len()).map(|a| pool.element(a, a)).collect();
        let floor = DEPENDENT * residual.iter().copied().fold(0.0, f64::max);
        let mut fit = Self {
            pool,
            pivots: Vec::new(),
            vectors: Vec::new(),
            projections: vec![Vec::new(); kept.len()],
            errors,
        };
        while fit.errors.iter().any(|&e| e > target) {
            match first_largest(residual.iter().copied()) {
                Some((p, d)) if d > floor => fit.add(p, &mut residual, &mut overlaps),
                _ => break,
            }
        }
        fit
    }

    /// Take primitive `p` into the fit; `residual` and `overlaps` lose their
    /// part along it.
    fn add(&mut self, p: usize, residual: &mut [f64], overlaps: &mut [Vec<f64>]) {
        let root = residual[p].sqrt();
        let mut v: Vec<f64> = (0..residual.len())
            .map(|a| self.pool.element(a, p))
            .collect();
        for u in &self.vectors {
            let f = u[p];
            v.iter_mut().zip(u).for_each(|(x, z)| *x -= f * z);
        }
        for (x, r) in v.iter_mut().zip(residual.iter_mut()) {
            *x /= root;
            *r = (*r - *x * *x).max(0.0);
        }
        residual[p] = 0.0;
        let products = overlaps.iter_mut().zip(&mut self.errors);
        for ((o, e), y) in products.zip(&mut self.projections) {
            let f = o[p] / root;
            o.iter_mut().zip(&v).for_each(|(x, z)| *x -= f * z);
            *e -= f * f;
            y.push(f);
        }
        self.pivots.push(p);
        self.vectors.push(v);
    }

    /// The least-squares contraction of product `c` in the picked primitives,
    /// by back substitution: `L^T x = y`, `L[m][n] = vectors[n][pivots[m]]`.
    fn contraction(&self, c: usize) -> Vec<(f64, f64)> {
        let mut x = self.projections[c].clone();
        for n in (0..x.len()).rev() {
            let v = &self.vectors[n];
            let later: f64 = (n + 1..x.len()).map(|m| v[self.pivots[m]] * x[m]).sum();
            x[n] = (x[n] - later) / v[self.pivots[n]];
        }
        let pool = &self.pool;
        let primitive = |(&p, x): (&usize, &f64)| (pool.exponents[pool.used[p]], x * pool.scale[p]);
        let mut out: Vec<(f64, f64)> = self.pivots.iter().zip(&x).map(primitive).collect();
        out.sort_by(|a, b| b.0.total_cmp(&a.0));
        out
    }
}

/// The contractions `(exponent, coefficient of r^l exp(-e r^2))` of the
/// products `kept`, all of one key, refitted in the primitives a pivoted
/// Cholesky decomposition of the primitive products picks. The fit is least
/// squares in the Coulomb norm summed over the angular channels of the
/// product, and stops when each residual is at most `target`. A product keeps
/// its own contraction where that is no longer than the refit, or where the
/// primitives run out, to rounding, before the target is met.
fn refit(products: &Products, kept: &[usize], target: f64) -> Vec<Vec<(f64, f64)>> {
    let fit = PrimitiveFit::choose(PrimitivePool::of(products, kept[0]), kept, target);
    let missed = |c: usize| fit.errors[c] > target;
    let no_shorter = |k: usize| products.list[k].terms.len() <= fit.pivots.len();
    kept.iter()
        .enumerate()
        .map(|(c, &k)| {
            if missed(c) || no_shorter(k) {
                products.contraction(k)
            } else {
                fit.contraction(c)
            }
        })
        .collect()
}

/// The auxiliary shells of one element, by `l`, then by the shells they come
/// from.
fn element_shells(orbital: &[Shell], kind: Kind, threshold: f64) -> Vec<Shell> {
    let products = Products::of(orbital);
    let mut kept = select(&products, threshold);
    kept.sort_by_key(|&k| (products.list[k].l, products.list[k].key, k));
    let mut out = Vec::with_capacity(kept.len());
    for group in kept.chunk_by(|&a, &b| products.list[a].key == products.list[b].key) {
        let contractions = match kind {
            Kind::Accd => refit(&products, group, REFIT_FRACTION * threshold),
            Kind::Acd => group.iter().map(|&k| products.contraction(k)).collect(),
        };
        let q = &products.list[group[0]];
        for contraction in contractions {
            let exponents: Vec<f64> = contraction.iter().map(|&(e, _)| e).collect();
            let mut coefficients: Vec<f64> = contraction
                .iter()
                .map(|&(e, c)| c / radial_norm(q.l, e))
                .collect();
            renormalize_contraction(&exponents, &mut coefficients, q.l);
            out.push(Shell {
                l: q.l,
                pure: q.pure,
                exponents,
                coefficients,
            });
        }
    }
    out
}

/// Auxiliary functions `shells` place on one atom.
pub fn functions_per_atom(shells: &[Shell]) -> usize {
    shells.iter().map(|s| num_functions(s.l, s.pure)).sum()
}

#[cfg(test)]
mod tests;
