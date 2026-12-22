//! Which eigenpairs a solver returns when it is not simply the lowest.

/// The pairs wanted, listed by decreasing distance from `centre`. For a
/// dielectric matrix `1 + Π` the centre is 1: an eigenvalue there contributes
/// nothing to the correlation energy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Wanted {
    /// The `count` farthest from `centre`.
    Farthest {
        /// Reference value.
        centre: f64,
        /// Pairs wanted.
        count: usize,
    },
    /// Every pair farther than `distance` from `centre`.
    Beyond {
        /// Reference value.
        centre: f64,
        /// Pairs at this distance or nearer are left out.
        distance: f64,
    },
}

impl Wanted {
    /// Indices of the wanted entries of `theta`, farthest first.
    pub(crate) fn pick(self, theta: &[f64]) -> Vec<usize> {
        let (centre, count, distance) = match self {
            Wanted::Farthest { centre, count } => (centre, count, None),
            Wanted::Beyond { centre, distance } => (centre, usize::MAX, Some(distance)),
        };
        let far = |k: usize| (theta[k] - centre).abs();
        let mut order: Vec<usize> = (0..theta.len())
            .filter(|&k| distance.is_none_or(|d| far(k) > d))
            .collect();
        order.sort_by(|&i, &j| far(j).total_cmp(&far(i)));
        order.truncate(count);
        order
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn picks_are_the_farthest_first_and_cut_where_asked() {
        let theta = [0.2, 0.9, 1.0, 1.5, 4.0];
        let farthest = |count| Wanted::Farthest { centre: 1.0, count }.pick(&theta);
        assert_eq!(farthest(3), [4, 0, 3]);
        assert_eq!(farthest(9), [4, 0, 3, 1, 2]);
        assert!(farthest(0).is_empty());
        let beyond = Wanted::Beyond {
            centre: 1.0,
            distance: 0.5,
        };
        // 1.5 is at the distance, not beyond it.
        assert_eq!(beyond.pick(&theta), [4, 0]);
    }
}
