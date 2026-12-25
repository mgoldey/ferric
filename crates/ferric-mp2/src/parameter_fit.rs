//! Where the parameters of the attenuated MP2 methods were fitted, and the
//! notices a run prints when it uses them elsewhere.
//!
//! Every value here is empirical: it belongs to one basis set and, where the
//! source says so, to the frozen-core approximation. A run outside that
//! setting is allowed; it is told so once.

/// The setting one parameter set was fitted in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParameterFit {
    /// Method name as the notice prints it.
    pub method: &'static str,
    /// The parameters with their verb, e.g. `"(r0, b, C) were"`.
    pub parameters: &'static str,
    /// The basis of the fit; `None` when the parameters are tabulated per basis
    /// (then a run in an untabulated basis has no default to use).
    pub basis: Option<&'static str>,
    /// The source states the frozen-core approximation.
    pub frozen_core: bool,
}

/// MP2-V: r0, b and C (JCTC 11, 4159 (2015)).
pub const MP2_V: ParameterFit = ParameterFit {
    method: "MP2-V",
    parameters: "(r0, b, C) were",
    basis: Some("aug-cc-pVTZ"),
    frozen_core: true,
};

/// The notice of an MP2-V run on an open-shell reference
/// ([`crate::att_vv10::AttVv10Result::is_open_shell_extrapolation`]).
pub const MP2_V_OPEN_SHELL: &str =
    "MP2-V on an open-shell reference: (r0, b, C) were fitted on S66, which is entirely \
     CLOSED-SHELL dimers. There is no published open-shell MP2-V parameterization -- this is \
     unparameterized extrapolation.";

/// SCS-MP2(2terfc): both r0 and both spin factors
/// ([`crate::terfc_r0::SCS_2TERFC_TABLE`]).
pub const SCS_MP2_2TERFC: ParameterFit = ParameterFit {
    method: "SCS-MP2(2terfc)",
    parameters: "(r0(1), r0(2), c_os, c_ss) were",
    basis: Some("aug-cc-pVTZ"),
    frozen_core: true,
};

/// MP2(terfc): the tabulated r0 ([`crate::terfc_r0::TERFC_R0_TABLE`]).
pub const ATT_MP2_TERFC: ParameterFit = ParameterFit {
    method: "MP2(terfc)",
    parameters: "the tabulated r0 values were",
    basis: None,
    frozen_core: true,
};

/// MP2(erfc): the default omega = 0.420 1/A (Goldey and Head-Gordon 2012). The paper
/// names the basis and does not state the core treatment.
pub const ATT_MP2_ERFC: ParameterFit = ParameterFit {
    method: "MP2(erfc)",
    parameters: "the default omega = 0.420 1/A was",
    basis: Some("aug-cc-pVDZ"),
    frozen_core: false,
};

impl ParameterFit {
    /// The notices of a run in `basis` (`None`: a basis file) that freezes
    /// `frozen_core` orbitals of a molecule whose standard count is
    /// `standard_frozen_core`. Empty inside the fitted setting.
    pub fn notices(
        &self,
        basis: Option<&str>,
        frozen_core: usize,
        standard_frozen_core: usize,
    ) -> Vec<String> {
        let (method, parameters) = (self.method, self.parameters);
        let mut out = Vec::new();
        if self.frozen_core && frozen_core != standard_frozen_core {
            out.push(if frozen_core == 0 {
                format!(
                    "{method} with frozen_core = 0: {parameters} fitted with the frozen-core \
                     approximation; an all-electron run is unparameterized extrapolation."
                )
            } else {
                format!(
                    "{method} with frozen_core = {frozen_core}: {parameters} fitted with the \
                     standard frozen core of {standard_frozen_core} orbital(s) for this \
                     molecule; a different count is unparameterized extrapolation."
                )
            });
        }
        if let Some(fit) = self.basis {
            // Exactly the fitted set: aug-cc-pVTZ-PP / -DK are other bases.
            let stem = ferric_core::basis::bundled_stem;
            let same = basis.is_some_and(|b| {
                b.eq_ignore_ascii_case(fit) || (stem(b).is_some() && stem(b) == stem(fit))
            });
            if !same {
                out.push(format!(
                    "{method} in basis {}: {parameters} fitted for {fit}, no counterpoise; \
                     another basis is unparameterized extrapolation.",
                    basis.unwrap_or("<custom path>")
                ));
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_fitted_setting_is_silent() {
        assert!(MP2_V.notices(Some("aug-cc-pVTZ"), 1, 1).is_empty());
        assert!(SCS_MP2_2TERFC.notices(Some("aug-cc-pvtz"), 1, 1).is_empty());
        assert!(ATT_MP2_ERFC.notices(Some("aug-cc-pvdz"), 1, 1).is_empty());
        assert!(ATT_MP2_TERFC.notices(Some("6-31g*"), 1, 1).is_empty());
        // H2 has no core: 0 is its standard frozen core.
        assert!(MP2_V.notices(Some("aug-cc-pvtz"), 0, 0).is_empty());
    }

    #[test]
    fn nonzero_mismatch_warns() {
        let n = MP2_V.notices(Some("aug-cc-pvtz"), 2, 1);
        assert_eq!(n.len(), 1);
        assert!(n[0].contains("frozen_core = 2") && n[0].contains("of 1"));
    }

    #[test]
    fn pp_and_dk_variants_warn() {
        for b in ["aug-cc-pvtz-pp", "aug-cc-pVTZ-DK"] {
            let n = MP2_V.notices(Some(b), 1, 1);
            assert_eq!(n.len(), 1, "{b}");
            assert!(n[0].contains(b));
        }
    }

    #[test]
    fn all_electron_warns_where_the_source_froze_the_core() {
        for (fit, basis) in [
            (MP2_V, "aug-cc-pvtz"),
            (SCS_MP2_2TERFC, "aug-cc-pvtz"),
            (ATT_MP2_TERFC, "cc-pvdz"),
        ] {
            let n = fit.notices(Some(basis), 0, 1);
            assert_eq!(n.len(), 1, "{}", fit.method);
            assert!(n[0].contains("frozen_core = 0"));
        }
        assert!(ATT_MP2_ERFC.notices(Some("aug-cc-pvdz"), 0, 1).is_empty());
    }

    #[test]
    fn another_basis_warns() {
        assert!(ATT_MP2_ERFC.notices(Some("cc-pvtz"), 0, 1)[0].contains("aug-cc-pVDZ"));
        assert!(SCS_MP2_2TERFC.notices(Some("cc-pvdz"), 1, 1)[0].contains("aug-cc-pVTZ"));
        assert!(MP2_V.notices(None, 1, 1)[0].contains("<custom path>"));
    }
}
