//! Double-double arithmetic: about 32 digits from pairs of `f64`, for tables
//! and reference values that must be right to the last bit of an `f64`.
//!
//! Not for inner loops: a product costs about 20 operations.

/// An unevaluated sum of two `f64`, the second below the rounding of the first.
pub type Dd = (f64, f64);

/// `a + b` exactly (Knuth).
pub fn two_sum(a: f64, b: f64) -> Dd {
    let s = a + b;
    let t = s - a;
    (s, (a - (s - t)) + (b - t))
}

/// `a · b` exactly (Dekker). Not `mul_add`, which is a library call where the
/// target has no such instruction.
pub fn two_prod(a: f64, b: f64) -> Dd {
    let split = |x: f64| {
        let c = 134_217_729.0 * x; // 2^27 + 1
        let hi = c - (c - x);
        (hi, x - hi)
    };
    let p = a * b;
    let ((ah, al), (bh, bl)) = (split(a), split(b));
    (p, ((ah * bh - p) + ah * bl + al * bh) + al * bl)
}

/// `a + b`.
pub fn add(a: Dd, b: Dd) -> Dd {
    let (s, e) = two_sum(a.0, b.0);
    two_sum(s, e + (a.1 + b.1))
}

/// `a · b`.
pub fn mul(a: Dd, b: Dd) -> Dd {
    let (p, e) = two_prod(a.0, b.0);
    two_sum(p, e + (a.0 * b.1 + a.1 * b.0))
}

/// `a / k` for an `f64` divisor.
pub fn div(a: Dd, k: f64) -> Dd {
    let q = a.0 / k;
    let (p, e) = two_prod(q, k);
    two_sum(q, ((a.0 - p) - e + a.1) / k)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `(1/3 + 1/7) · 21 = 10`: in `f64` alone a last bit is lost on the way;
    /// here what is left is below 1e-30.
    #[test]
    fn thirds_and_sevenths_cancel_to_thirty_digits() {
        let third = div((1.0, 0.0), 3.0);
        assert!(third.1 != 0.0, "the low part carries the rounding of 1/3");
        let sum = add(third, div((1.0, 0.0), 7.0));
        let off = add(mul(sum, (21.0, 0.0)), (-10.0, 0.0));
        assert!(off.0.abs() < 1e-30, "{off:?}");
    }
}
