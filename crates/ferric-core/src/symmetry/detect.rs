//! Detection of the highest Abelian point group, reorientation, symmetrization.

use super::{AbelianGroup, OP_SIGNS};
use crate::mol::Molecule;
use crate::FerricError;

type V3 = [f64; 3];
type M3 = [V3; 3];

/// A molecule with at most this many atoms is searched exhaustively: axes and
/// normals are proposed from every atom pair. Larger molecules use the
/// class-based proposals described on `proposed_directions`.
const CANDIDATE_ATOM_CAP: usize = 60;
/// Within one atom class, all pairs are proposed up to this size; larger
/// classes propose the first member against every other, plus neighbours.
const CLASS_PAIR_CAP: usize = 24;
/// At most this many classes (rarest first) contribute a representative to
/// the cross-class proposals.
const CLASS_REP_CAP: usize = 100;
/// Two proposed directions closer than this (1 - |cos|) are one direction.
const DIRECTION_MERGE: f64 = 5e-7;
/// Two directions with |cos| below this are treated as orthogonal.
const ORTHOGONAL_COS: f64 = 1e-3;
/// Frames whose moments ([`FrameResult::moments`], at most 1 per unit charge)
/// differ by less than this are equivalent. Rounding is below 1e-13; the two
/// kinds of frame of a regular 12-gon, the closest case, differ by 1e-3.
const MOMENT_MARGIN: f64 = 1e-6;

/// Result of [`detect`].
#[derive(Debug, Clone)]
pub struct SymmetryDetection {
    /// The detected Abelian group.
    pub group: AbelianGroup,
    /// Ascending indices (into [`super::OP_SIGNS`]) of the operations in the group.
    pub ops: Vec<usize>,
    /// The input molecule translated to its nuclear-charge centroid, rotated
    /// into the symmetry frame and symmetrized. Atom order is the input's.
    pub molecule: Molecule,
    /// Rows are the symmetry-frame x, y, z axes in the input frame:
    /// `r_new = rotation * (r_old - origin)`.
    pub rotation: [[f64; 3]; 3],
    /// Nuclear-charge centroid of the input geometry (Bohr, input frame).
    pub origin: [f64; 3],
    /// For each operation in `ops`, `atom_perms[k][i]` is the atom that atom
    /// `i` is carried onto.
    pub atom_perms: Vec<Vec<usize>>,
    /// Largest atom displacement (Bohr) made by symmetrizing the geometry.
    /// Every accepted operation maps each atom within `tol` of its image, so
    /// this never exceeds `tol`; [`detect`] returns an error if it does.
    pub max_symmetrization_shift: f64,
    /// The tolerance (Bohr) the detection ran with.
    pub tol: f64,
}

type AtomKey = (i32, bool, i32);

struct Cloud {
    pts: Vec<V3>,
    keys: Vec<AtomKey>,
    /// Match order: atoms of the rarest classes first, so a wrong operation
    /// fails after few comparisons.
    order: Vec<usize>,
    classes: Vec<Vec<usize>>,
}

/// Detect the highest Abelian subgroup of `mol`'s point group.
///
/// `tol` is the atom-matching distance in Bohr (see the module docs); use
/// [`super::DEFAULT_SYMMETRY_TOL`] unless there is a reason not to.
pub fn detect(mol: &Molecule, tol: f64) -> Result<SymmetryDetection, FerricError> {
    if mol.atoms.is_empty() {
        return Err(FerricError::General("symmetry detection: no atoms".into()));
    }
    if !(tol > 0.0 && tol.is_finite()) {
        return Err(FerricError::General(format!(
            "symmetry detection: tolerance must be positive and finite, got {tol}"
        )));
    }
    let origin = charge_centroid(mol);
    let cloud = Cloud::new(mol, origin, tol);
    cloud.check_resolvable(tol)?;
    let dirs = symmetry_directions(&cloud, tol);
    let best = canonical_c2v(&cloud, best_frame(&cloud, &dirs, tol), tol);
    let group = AbelianGroup::from_ops(&best.ops)?;
    let (molecule, shift) = symmetrized_molecule(mol, &cloud, &best);
    if shift > tol * (1.0 + 1e-9) {
        return Err(FerricError::General(format!(
            "symmetry detection: symmetrization moved an atom {shift:.3e} Bohr, more than the \
             tolerance {tol:.1e}; this is a bug, not a user error"
        )));
    }
    Ok(SymmetryDetection {
        group,
        ops: best.ops,
        molecule,
        rotation: best.axes,
        origin,
        atom_perms: best.perms,
        max_symmetrization_shift: shift,
        tol,
    })
}

fn charge_centroid(mol: &Molecule) -> V3 {
    let mut c = [0.0; 3];
    let mut w = 0.0;
    for a in &mol.atoms {
        let z = a.z as f64;
        c[0] += z * a.x;
        c[1] += z * a.y;
        c[2] += z * a.zpos;
        w += z;
    }
    [c[0] / w, c[1] / w, c[2] / w]
}

impl Cloud {
    fn new(mol: &Molecule, origin: V3, tol: f64) -> Self {
        let pts: Vec<V3> = mol
            .atoms
            .iter()
            .map(|a| [a.x - origin[0], a.y - origin[1], a.zpos - origin[2]])
            .collect();
        let keys: Vec<AtomKey> = mol
            .atoms
            .iter()
            .map(|a| (a.z, a.ghost, a.n_core_ecp))
            .collect();
        let mut classes: Vec<Vec<usize>> = Vec::new();
        for i in 0..pts.len() {
            let r = norm(pts[i]);
            let home = classes.iter_mut().find(|c| {
                let j = c[0];
                keys[j] == keys[i] && (norm(pts[j]) - r).abs() < 4.0 * tol
            });
            match home {
                Some(c) => c.push(i),
                None => classes.push(vec![i]),
            }
        }
        classes.sort_by_key(|c| c.len());
        let order = classes.iter().flatten().copied().collect();
        Cloud {
            pts,
            keys,
            order,
            classes,
        }
    }

    /// Same-species atoms closer than `2 tol` cannot be told apart by the
    /// tolerance-ball matching, so the permutation would be ambiguous.
    fn check_resolvable(&self, tol: f64) -> Result<(), FerricError> {
        for i in 0..self.pts.len() {
            for j in (i + 1)..self.pts.len() {
                let d = dist(self.pts[i], self.pts[j]);
                if self.keys[i] == self.keys[j] && d <= 2.0 * tol {
                    return Err(FerricError::General(format!(
                        "symmetry detection: atoms {i} and {j} are the same species and only {d:.2e} \
                         Bohr apart (<= 2 tol = {:.1e}); the atom permutation would be ambiguous. \
                         Reduce the tolerance or fix the geometry",
                        2.0 * tol
                    )));
                }
            }
        }
        Ok(())
    }

    /// Atom permutation induced by the linear map `m`, if it is a symmetry.
    fn find_perm(&self, m: &M3, tol: f64) -> Option<Vec<usize>> {
        let n = self.pts.len();
        let mut perm = vec![usize::MAX; n];
        let mut used = vec![false; n];
        for &i in &self.order {
            let q = matvec(m, self.pts[i]);
            let (d, j) = (0..n)
                .filter(|&j| self.keys[j] == self.keys[i])
                .map(|j| (dist(q, self.pts[j]), j))
                .fold((f64::MAX, usize::MAX), |a, b| if b.0 < a.0 { b } else { a });
            if d > tol || used[j] {
                return None;
            }
            used[j] = true;
            perm[i] = j;
        }
        Some(perm)
    }
}

/// Rotational symmetry number of a molecule: the number of proper rotations
/// (identity included) of the full point group, non-Abelian groups included.
/// 1 for C1/Cs/Ci/Cnv-infinity, 2 for C2v and D-infinity-h, 3 for C3v, 12 for
/// Td and D6h, 24 for Oh, 60 for Ih.
///
/// `tol` is the atom-matching distance in Bohr (see
/// [`super::SYMMETRY_NUMBER_TOL`]) and `masses`, one per atom, tells isotopes
/// apart: HDO has 1. Ghost atoms are ignored.
///
/// A rotation of a nonlinear molecule is fixed by where it sends two atoms
/// that are not collinear with the centre. So each pair of atoms that could be
/// the image of one such pair gives one candidate rotation, and the ones that
/// map every atom onto its like are counted. Nothing is assumed about the
/// axes. Near the edge of `tol` the accepted rotations may fail to form a
/// group; the tolerance is then halved until they do, so the result is always
/// the order of a rotation group.
pub fn rotational_symmetry_number(
    mol: &Molecule,
    masses: &[f64],
    tol: f64,
) -> Result<u32, FerricError> {
    if masses.len() != mol.atoms.len() || !(tol > 0.0 && tol.is_finite()) {
        return Err(FerricError::General(format!(
            "rotational symmetry number: {} masses for {} atoms, tolerance {tol} (one mass per \
             atom and a positive tolerance are needed)",
            masses.len(),
            mol.atoms.len()
        )));
    }
    let mut real = mol.clone();
    real.atoms.retain(|a| !a.ghost);
    let masses: Vec<f64> = mol
        .atoms
        .iter()
        .zip(masses)
        .filter(|(a, _)| !a.ghost)
        .map(|(_, &m)| m)
        .collect();
    if real.atoms.is_empty() {
        return Err(FerricError::General(
            "rotational symmetry number: no atoms".into(),
        ));
    }
    let cloud = Cloud::new(&real, charge_centroid(&real), tol);
    let mut tol = tol;
    loop {
        let perms = proper_rotations(&cloud, &masses, tol);
        let set: std::collections::HashSet<&Vec<usize>> = perms.iter().collect();
        let closed = perms.iter().all(|p| {
            perms
                .iter()
                .all(|q| set.contains(&p.iter().map(|&i| q[i]).collect::<Vec<_>>()))
        });
        if closed {
            return Ok(perms.len() as u32);
        }
        tol *= 0.5;
    }
}

/// Atom permutations of the proper rotations that map `cloud` onto itself
/// within `tol`. An atom has one (the identity) and a linear molecule one or
/// two; the turns about the axis of a linear molecule move no atom.
fn proper_rotations(cloud: &Cloud, masses: &[f64], tol: f64) -> Vec<Vec<usize>> {
    let n = cloud.pts.len();
    let keeps_masses = |p: &Vec<usize>| (0..n).all(|i| masses[p[i]] == masses[i]);
    let identity: Vec<usize> = (0..n).collect();
    // The farthest atom and the one farthest from its axis: no other atom has a
    // longer lever arm, so an error in placing these two is not magnified.
    let farthest = |f: &dyn Fn(V3) -> f64| {
        (0..n)
            .max_by(|&i, &j| f(cloud.pts[i]).total_cmp(&f(cloud.pts[j])))
            .expect("at least one atom")
    };
    let a = farthest(&norm);
    let pa = cloud.pts[a];
    if norm(pa) <= tol {
        return vec![identity];
    }
    let b = farthest(&|p| norm(cross(pa, p)));
    let pb = cloud.pts[b];
    if norm(cross(pa, pb)) <= tol * norm(pa) {
        // Linear: a turn about a perpendicular axis acts as the inversion.
        let inversion = [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]];
        let turned = cloud.find_perm(&inversion, tol).filter(keeps_masses);
        return std::iter::once(identity).chain(turned).collect();
    }
    let unit = |v: V3| scale(v, 1.0 / norm(v));
    let from = frame_from(unit(pa), pb);
    // A rotation that moves no atom by more than `tol` from its image changes
    // no distance used here by more than `2 tol`.
    let near = |x: f64, y: f64| (x - y).abs() <= 2.0 * tol;
    let mut perms = Vec::new();
    for (i, &pi) in cloud.pts.iter().enumerate() {
        if cloud.keys[i] != cloud.keys[a] || !near(norm(pi), norm(pa)) {
            continue;
        }
        for (j, &pj) in cloud.pts.iter().enumerate() {
            if j == i
                || cloud.keys[j] != cloud.keys[b]
                || !near(norm(pj), norm(pb))
                || !near(dist(pi, pj), dist(pa, pb))
            {
                continue;
            }
            // R = to^T from takes the frame of (a, b) to the frame of (i, j).
            let to = frame_from(unit(pi), pj);
            let mut r = [[0.0; 3]; 3];
            for (row, out) in r.iter_mut().enumerate() {
                for (col, e) in out.iter_mut().enumerate() {
                    *e = (0..3).map(|k| to[k][row] * from[k][col]).sum();
                }
            }
            if let Some(p) = cloud.find_perm(&r, tol).filter(keeps_masses) {
                if !perms.contains(&p) {
                    perms.push(p);
                }
            }
        }
    }
    perms
}

fn is_symmetry_direction(cloud: &Cloud, v: V3, tol: f64) -> bool {
    cloud.find_perm(&c2_matrix(v), tol).is_some()
        || cloud.find_perm(&mirror_matrix(v), tol).is_some()
}

/// Directions that carry a C2 axis or a mirror normal of the molecule.
fn symmetry_directions(cloud: &Cloud, tol: f64) -> Vec<V3> {
    let mut accepted: Vec<V3> = Vec::new();
    for v in proposed_directions(cloud, tol) {
        if accepted
            .iter()
            .any(|u| 1.0 - dot(*u, v).abs() < DIRECTION_MERGE)
        {
            continue;
        }
        if is_symmetry_direction(cloud, v, tol) {
            accepted.push(v);
        }
    }
    accepted
}

/// Unit directions that C2 axes and mirror normals must be among: inertia
/// axes, atom vectors, and pair sums (C2 axis through a pair midpoint),
/// differences (normal of the plane bisecting a pair) and cross products
/// (normal of the plane through two atoms and the centre).
///
/// Up to `CANDIDATE_ATOM_CAP` atoms every pair is used (exhaustive). Beyond
/// it a symmetry element is found whenever it moves two members of one atom
/// class (all pairs within every class) or is visible to a pair of class
/// representatives (their cross product). This is a heuristic, not a proof: a
/// large molecule whose elements are revealed only by atom pairs that share no
/// class and are not representatives can be missed.
fn proposed_directions(cloud: &Cloud, tol: f64) -> Vec<V3> {
    let mut raw: Vec<V3> = inertia_axes(&cloud.pts, &cloud.keys).to_vec();
    raw.extend(cloud.pts.iter().copied());
    let pts = &cloud.pts;
    let mut pair = |i: usize, j: usize| {
        let (p, q) = (pts[i], pts[j]);
        raw.push(add(p, q));
        raw.push(sub(p, q));
        raw.push(cross(p, q));
    };
    if pts.len() <= CANDIDATE_ATOM_CAP {
        for i in 0..pts.len() {
            for j in (i + 1)..pts.len() {
                pair(i, j);
            }
        }
    } else {
        for c in &cloud.classes {
            if c.len() <= CLASS_PAIR_CAP {
                for (a, &i) in c.iter().enumerate() {
                    c[a + 1..].iter().for_each(|&j| pair(i, j));
                }
            } else {
                c[1..].iter().for_each(|&j| pair(c[0], j));
                c.windows(2).for_each(|w| pair(w[0], w[1]));
            }
        }
        let reps: Vec<usize> = cloud
            .classes
            .iter()
            .take(CLASS_REP_CAP)
            .map(|c| c[0])
            .collect();
        for (a, &i) in reps.iter().enumerate() {
            reps[a + 1..].iter().for_each(|&j| pair(i, j));
        }
    }
    raw.into_iter()
        .filter(|v| norm(*v) > tol)
        .map(|v| scale(v, 1.0 / norm(v)))
        .collect()
}

/// A frame (rows = x, y, z) and the operations that survive in it.
struct FrameResult {
    axes: M3,
    ops: Vec<usize>,
    perms: Vec<Vec<usize>>,
}

impl FrameResult {
    /// Ranking: more operations; then more C2 axes (so D2 beats C2v and C2h
    /// among equal-order subgroups of e.g. Td or D2d, whatever the input
    /// orientation); then C2(z) present; then sigma(xy) present.
    fn score(&self) -> (usize, usize, bool, bool) {
        let n_c2 = self.ops.iter().filter(|k| (1..=3).contains(*k)).count();
        (
            self.ops.len(),
            n_c2,
            self.ops.contains(&1),
            self.ops.contains(&5),
        )
    }
}

impl FrameResult {
    /// The axes that carry a C2 rotation or a mirror normal. The others are
    /// not fixed by the symmetry.
    fn fixed_axes(&self) -> impl Iterator<Item = V3> + '_ {
        (0..3)
            .filter(|&x| self.ops.contains(&(3 - x)) || self.ops.contains(&(7 - x)))
            .map(|x| self.axes[x])
    }

    fn atoms_on_axes(&self, cloud: &Cloud, tol: f64) -> usize {
        let on = |p: &V3| self.fixed_axes().any(|a| norm(cross(a, *p)) <= tol);
        cloud.pts.iter().filter(|p| on(p)).count()
    }

    /// Charge-weighted means of `sum_a (a.r)^p` over the fixed axes `a`, for
    /// p = 4, 8, 12 with `r` in units of the farthest atom's distance: the
    /// same for frames that a symmetry of the molecule, a sign or a
    /// permutation of the axes relates. The two kinds of D2h frame of an
    /// n-fold axis exist for n = 4, 8, 12, ..., and p = n is the first power
    /// that tells them apart.
    fn moments(&self, cloud: &Cloud) -> [f64; 3] {
        let far = cloud.pts.iter().map(|p| norm(*p)).fold(0.0, f64::max);
        let charge: f64 = cloud.keys.iter().map(|k| f64::from(k.0)).sum();
        let mut m = [0.0; 3];
        if far == 0.0 || charge == 0.0 {
            return m;
        }
        for (p, k) in cloud.pts.iter().zip(&cloud.keys) {
            for a in self.fixed_axes() {
                let u4 = (dot(a, *p) / far).powi(4);
                for (m, x) in m.iter_mut().zip([u4, u4 * u4, u4 * u4 * u4]) {
                    *m += f64::from(k.0) / charge * x;
                }
            }
        }
        m
    }

    /// Whether this frame ranks above `other`: the higher score; then fewer
    /// atoms on the fixed axes (bond midpoints rather than atoms for a square,
    /// the frame of the rectangle it is the limit of); then the smaller
    /// moment. Equivalent frames rank equal.
    fn beats(&self, other: &FrameResult, cloud: &Cloud, tol: f64) -> bool {
        let by_score = self.score().cmp(&other.score());
        let ranked = by_score.then_with(|| {
            let on = |f: &FrameResult| f.atoms_on_axes(cloud, tol);
            on(other).cmp(&on(self))
        });
        if ranked.is_ne() {
            return ranked.is_gt();
        }
        self.moments(cloud)
            .into_iter()
            .zip(other.moments(cloud))
            .find(|(a, b)| (a - b).abs() > MOMENT_MARGIN)
            .is_some_and(|(a, b)| a < b)
    }
}

fn evaluate_frame(cloud: &Cloud, axes: M3, tol: f64) -> FrameResult {
    let mut ops = Vec::new();
    let mut perms = Vec::new();
    for (k, s) in OP_SIGNS.iter().enumerate() {
        if let Some(p) = cloud.find_perm(&op_matrix(&axes, s), tol) {
            ops.push(k);
            perms.push(p);
        }
    }
    FrameResult { axes, ops, perms }
}

/// Frame (rows x, y, z) with z along `z` and x the part of `x` orthogonal to it.
fn frame_from(z: V3, x: V3) -> M3 {
    let xo = sub(x, scale(z, dot(x, z)));
    let xo = scale(xo, 1.0 / norm(xo));
    [xo, cross(z, xo), z]
}

fn arbitrary_perpendicular(z: V3) -> V3 {
    let k = (0..3)
        .min_by(|&a, &b| z[a].abs().total_cmp(&z[b].abs()))
        .unwrap();
    let mut e = [0.0; 3];
    e[k] = 1.0;
    e
}

/// Mulliken convention for C2v: put the plane that holds more atoms in yz
/// (a planar molecule lies in yz), so B1 is symmetric under sigma(xz) and B2
/// under sigma(yz) irrespective of the input orientation. When both planes
/// hold the same number of atoms the labels B1/B2 are not determined by the
/// geometry and the detection order decides.
fn canonical_c2v(cloud: &Cloud, best: FrameResult, tol: f64) -> FrameResult {
    if best.ops != [0, 1, 6, 7] {
        return best;
    }
    let held = |k: usize| {
        best.perms[k]
            .iter()
            .enumerate()
            .filter(|(i, j)| i == *j)
            .count()
    };
    if held(2) > held(3) {
        // sigma(xz) is the richer plane: x' = y, y' = -x swaps xz <-> yz.
        let a = best.axes;
        return evaluate_frame(cloud, [a[1], scale(a[0], -1.0), a[2]], tol);
    }
    best
}

/// Every frame with z along one of `dirs` and x along another one
/// perpendicular to it, or along an arbitrary one.
fn candidate_frames(dirs: &[V3]) -> Vec<M3> {
    let z_choices: Vec<V3> = if dirs.is_empty() {
        vec![[0.0, 0.0, 1.0]]
    } else {
        dirs.to_vec()
    };
    let mut frames = Vec::new();
    for &z in &z_choices {
        let mut xs: Vec<V3> = dirs
            .iter()
            .copied()
            .filter(|u| dot(*u, z).abs() < ORTHOGONAL_COS)
            .collect();
        xs.push(arbitrary_perpendicular(z));
        frames.extend(xs.into_iter().map(|x| frame_from(z, x)));
    }
    frames
}

/// The highest-ranking candidate frame ([`FrameResult::beats`]); the first of
/// equivalent ones. A non-Abelian group can have several kinds of largest
/// Abelian subgroup frame (D4h: in-plane axes through the atoms or through the
/// bond midpoints of a square), so every candidate is compared: the kind is
/// then a property of the geometry, not of the input axes or of rounding.
fn best_frame(cloud: &Cloud, dirs: &[V3], tol: f64) -> FrameResult {
    candidate_frames(dirs)
        .into_iter()
        .map(|axes| evaluate_frame(cloud, axes, tol))
        .reduce(|best, cand| {
            if cand.beats(&best, cloud, tol) {
                cand
            } else {
                best
            }
        })
        .expect("at least one frame is evaluated")
}

/// Replace each atom by the average of the images that land on it, in the
/// symmetry frame; return the molecule and the largest displacement.
fn symmetrized_molecule(mol: &Molecule, cloud: &Cloud, best: &FrameResult) -> (Molecule, f64) {
    let n = mol.atoms.len();
    let framed: Vec<V3> = cloud.pts.iter().map(|p| matvec(&best.axes, *p)).collect();
    let mut acc = vec![[0.0; 3]; n];
    for (&g, perm) in best.ops.iter().zip(&best.perms) {
        for i in 0..n {
            for ax in 0..3 {
                acc[perm[i]][ax] += OP_SIGNS[g][ax] as f64 * framed[i][ax];
            }
        }
    }
    let mut out = mol.clone();
    let mut shift = 0.0f64;
    let order = best.ops.len() as f64;
    for i in 0..n {
        let p = scale(acc[i], 1.0 / order);
        shift = shift.max(dist(p, framed[i]));
        let a = &mut out.atoms[i];
        a.x = p[0];
        a.y = p[1];
        a.zpos = p[2];
    }
    (out, shift)
}

fn op_matrix(axes: &M3, s: &[i8; 3]) -> M3 {
    // M = A^T diag(s) A
    let mut m = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            m[r][c] = (0..3).map(|k| axes[k][r] * s[k] as f64 * axes[k][c]).sum();
        }
    }
    m
}

fn c2_matrix(v: V3) -> M3 {
    let mut m = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            m[r][c] = 2.0 * v[r] * v[c] - if r == c { 1.0 } else { 0.0 };
        }
    }
    m
}

fn mirror_matrix(v: V3) -> M3 {
    let mut m = c2_matrix(v);
    for row in m.iter_mut() {
        for e in row.iter_mut() {
            *e = -*e;
        }
    }
    m
}

/// Principal axes of the charge-weighted inertia tensor (eigenvectors).
fn inertia_axes(pts: &[V3], keys: &[AtomKey]) -> [V3; 3] {
    let mut t = [[0.0; 3]; 3];
    for (p, k) in pts.iter().zip(keys) {
        let w = k.0 as f64;
        let r2 = dot(*p, *p);
        for a in 0..3 {
            for b in 0..3 {
                t[a][b] += w * (if a == b { r2 } else { 0.0 } - p[a] * p[b]);
            }
        }
    }
    jacobi_eigenvectors(t)
}

/// Eigenvectors of a symmetric 3x3 matrix by cyclic Jacobi rotations.
fn jacobi_eigenvectors(mut a: M3) -> [V3; 3] {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..50 {
        let off = a[0][1].abs() + a[0][2].abs() + a[1][2].abs();
        if off < 1e-15 {
            break;
        }
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            if a[p][q].abs() < 1e-300 {
                continue;
            }
            let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
            let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
            let c = 1.0 / (t * t + 1.0).sqrt();
            let s = t * c;
            for k in 0..3 {
                let (akp, akq) = (a[k][p], a[k][q]);
                a[k][p] = c * akp - s * akq;
                a[k][q] = s * akp + c * akq;
            }
            for k in 0..3 {
                let (apk, aqk) = (a[p][k], a[q][k]);
                a[p][k] = c * apk - s * aqk;
                a[q][k] = s * apk + c * aqk;
            }
            for row in v.iter_mut() {
                let (vkp, vkq) = (row[p], row[q]);
                row[p] = c * vkp - s * vkq;
                row[q] = s * vkp + c * vkq;
            }
        }
    }
    [
        [v[0][0], v[1][0], v[2][0]],
        [v[0][1], v[1][1], v[2][1]],
        [v[0][2], v[1][2], v[2][2]],
    ]
}

fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn scale(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
fn norm(a: V3) -> f64 {
    dot(a, a).sqrt()
}
fn dist(a: V3, b: V3) -> f64 {
    norm(sub(a, b))
}
fn matvec(m: &M3, v: V3) -> V3 {
    [dot(m[0], v), dot(m[1], v), dot(m[2], v)]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A D2h molecule offers three symmetry directions whatever its size, so
    /// the search compares nine frames.
    #[test]
    fn a_large_d2h_molecule_has_nine_candidate_frames() {
        let mut xyz = String::from("104\n\n");
        for i in 0..13 {
            let t = f64::from(i);
            let p = [
                1.0 + 1.1 * t,
                0.7 + 0.3 * (t * 1.7).sin().abs(),
                0.9 + 0.05 * t,
            ];
            for s in OP_SIGNS {
                let q: Vec<f64> = (0..3).map(|k| f64::from(s[k]) * p[k]).collect();
                xyz += &format!("C {} {} {}\n", q[0], q[1], q[2]);
            }
        }
        let mol = Molecule::parse_xyz(&xyz, 0, 1).unwrap();
        let tol = super::super::DEFAULT_SYMMETRY_TOL;
        let cloud = Cloud::new(&mol, charge_centroid(&mol), tol);
        let dirs = symmetry_directions(&cloud, tol);
        assert_eq!(dirs.len(), 3);
        assert_eq!(candidate_frames(&dirs).len(), 9);
        assert_eq!(best_frame(&cloud, &dirs, tol).ops.len(), 8);
    }
}
