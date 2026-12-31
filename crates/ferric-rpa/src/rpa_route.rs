//! The names of the evaluations of the one full-rank direct RPA energy, shared by the command
//! line (`[mp2] rpa_route`) and Python (`run_rpa(route=)`).

use crate::config::Chi0Backend;

/// How the full-rank dRPA energy is evaluated.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RpaRoute {
    /// The frequency integral of `ln det(1 + Pi) - tr Pi`.
    #[default]
    LogDet,
    /// The same integral with a Laplace energy denominator of this many points.
    Laplace(usize),
    /// The response function summed over imaginary times ([`crate::imaginary_time`]).
    ImaginaryTime,
    /// The plasmon formula ([`crate::plasmon`]).
    Plasmon,
}

impl RpaRoute {
    /// Parse a name strictly; case and outer blanks do not matter.
    ///
    /// # Errors
    /// An unknown name, with the names there are.
    pub fn parse(raw: &str) -> Result<Self, String> {
        let name = raw.trim().to_ascii_lowercase();
        match name.as_str() {
            "log-det" => return Ok(Self::LogDet),
            "imaginary-time" => return Ok(Self::ImaginaryTime),
            "plasmon" => return Ok(Self::Plasmon),
            _ => {}
        }
        if name.starts_with("laplace") {
            if let Ok(Chi0Backend::Laplace { n_quad }) = Chi0Backend::parse_config_str(Some(&name))
            {
                return Ok(Self::Laplace(n_quad));
            }
        }
        Err(format!(
            "unknown route {name:?}; expected \"log-det\", \"laplace\", \"laplace:N\" \
             (N = 3, 5 or 7), \"imaginary-time\" or \"plasmon\""
        ))
    }

    /// The name [`RpaRoute::parse`] reads.
    pub fn label(self) -> String {
        match self {
            Self::LogDet => "log-det".into(),
            Self::Laplace(n) => format!("laplace:{n}"),
            Self::ImaginaryTime => "imaginary-time".into(),
            Self::Plasmon => "plasmon".into(),
        }
    }

    /// The evaluator of the response function in the frequency integral.
    pub fn chi0_backend(self) -> Chi0Backend {
        match self {
            Self::Laplace(n_quad) => Chi0Backend::Laplace { n_quad },
            _ => Chi0Backend::Dense,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_label_parses_back_and_others_are_refused() {
        for r in [
            RpaRoute::LogDet,
            RpaRoute::Laplace(5),
            RpaRoute::ImaginaryTime,
            RpaRoute::Plasmon,
        ] {
            assert_eq!(RpaRoute::parse(&r.label()), Ok(r));
        }
        assert_eq!(RpaRoute::parse(" Laplace "), Ok(RpaRoute::Laplace(7)));
        assert_eq!(RpaRoute::default(), RpaRoute::LogDet);
        for bad in ["", "time", "laplace:4", "logdet", "dense"] {
            let e = RpaRoute::parse(bad).unwrap_err();
            assert!(e.contains("imaginary-time"), "{e}");
        }
    }
}
