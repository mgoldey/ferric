//! Uniform external fields in the length gauge: the electrons feel
//! `+E(t)·r`, the nuclei are fixed.

use ferric_core::FerricError;

/// Time dependence of the field, atomic units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Pulse {
    /// No field.
    Off,
    /// `E(t) = strength · δ(t)`, applied to the ground state at `t = 0`.
    Kick {
        /// Time integral of the field.
        strength: f64,
    },
    /// `E(t) = amplitude · sin(omega t + phase)` from `t = 0`.
    ContinuousWave {
        /// Peak field.
        amplitude: f64,
        /// Angular frequency.
        omega: f64,
        /// Phase in radians.
        phase: f64,
    },
    /// `E(t) = amplitude · exp(-(t - center)² / (2 width²)) · cos(omega (t - center) + phase)`.
    Gaussian {
        /// Peak of the envelope.
        amplitude: f64,
        /// Carrier angular frequency.
        omega: f64,
        /// Time of the envelope maximum.
        center: f64,
        /// Standard deviation of the envelope.
        width: f64,
        /// Carrier phase in radians.
        phase: f64,
    },
}

/// Strength of a kick whose strength is not given.
pub const DEFAULT_KICK_STRENGTH: f64 = 1e-3;

/// The settings a front end collects for a [`Pulse`]; `None` is "not given".
#[derive(Debug, Clone, Copy, Default)]
pub struct PulseSettings {
    /// Kick only.
    pub strength: Option<f64>,
    /// Continuous wave and Gaussian.
    pub amplitude: Option<f64>,
    /// Continuous wave and Gaussian.
    pub omega: Option<f64>,
    /// Gaussian only.
    pub center: Option<f64>,
    /// Gaussian only.
    pub width: Option<f64>,
    /// Continuous wave and Gaussian; default 0.
    pub phase: Option<f64>,
}

impl Pulse {
    /// The pulse named `"kick"`, `"cw"`, `"gaussian"` or `"off"`.
    ///
    /// # Errors
    ///
    /// An unknown name, a missing setting, or a setting the named pulse does
    /// not read.
    pub fn from_settings(name: &str, s: PulseSettings) -> Result<Self, FerricError> {
        let given = [
            ("strength", s.strength),
            ("amplitude", s.amplitude),
            ("omega", s.omega),
            ("center", s.center),
            ("width", s.width),
            ("phase", s.phase),
        ];
        let reads: &[&str] = match name {
            "off" => &[],
            "kick" => &["strength"],
            "cw" => &["amplitude", "omega", "phase"],
            "gaussian" => &["amplitude", "omega", "center", "width", "phase"],
            other => {
                return Err(FerricError::General(format!(
                    "rt: unknown field {other:?}; expected kick, cw, gaussian or off"
                )))
            }
        };
        if let Some((key, _)) = given
            .iter()
            .find(|(key, v)| v.is_some() && !reads.contains(key))
        {
            return Err(FerricError::General(format!(
                "rt: field {name:?} does not read {key}"
            )));
        }
        let need = |key: &str, v: Option<f64>| {
            v.ok_or_else(|| FerricError::General(format!("rt: field {name:?} needs {key}")))
        };
        let phase = s.phase.unwrap_or(0.0);
        Ok(match name {
            "off" => Self::Off,
            "kick" => Self::Kick {
                strength: s.strength.unwrap_or(DEFAULT_KICK_STRENGTH),
            },
            "cw" => Self::ContinuousWave {
                amplitude: need("amplitude", s.amplitude)?,
                omega: need("omega", s.omega)?,
                phase,
            },
            _ => Self::Gaussian {
                amplitude: need("amplitude", s.amplitude)?,
                omega: need("omega", s.omega)?,
                center: need("center", s.center)?,
                width: need("width", s.width)?,
                phase,
            },
        })
    }
}

/// A [`Pulse`] with a linear polarization.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExternalField {
    /// Time dependence.
    pub pulse: Pulse,
    /// Polarization unit vector.
    direction: [f64; 3],
}

impl ExternalField {
    /// The field `pulse` polarized along `direction` (normalized here).
    ///
    /// # Errors
    ///
    /// A zero or non-finite direction, a non-finite parameter, or a Gaussian
    /// width that is not positive.
    pub fn new(pulse: Pulse, direction: [f64; 3]) -> Result<Self, FerricError> {
        let norm = direction.iter().map(|x| x * x).sum::<f64>().sqrt();
        if !(norm.is_finite() && norm > 0.0) {
            return Err(FerricError::General(format!(
                "rt: the field direction must be a finite nonzero vector, got {direction:?}"
            )));
        }
        let params: &[f64] = match &pulse {
            Pulse::Off => &[],
            Pulse::Kick { strength } => &[*strength],
            Pulse::ContinuousWave {
                amplitude,
                omega,
                phase,
            } => &[*amplitude, *omega, *phase],
            Pulse::Gaussian {
                amplitude,
                omega,
                center,
                width,
                phase,
            } => {
                if !(*width > 0.0) {
                    return Err(FerricError::General(format!(
                        "rt: the Gaussian width must be positive, got {width}"
                    )));
                }
                &[*amplitude, *omega, *center, *width, *phase]
            }
        };
        if params.iter().any(|x| !x.is_finite()) {
            return Err(FerricError::General(format!(
                "rt: non-finite field parameter in {pulse:?}"
            )));
        }
        Ok(Self {
            pulse,
            direction: direction.map(|x| x / norm),
        })
    }

    /// No field.
    #[must_use]
    pub fn off() -> Self {
        Self {
            pulse: Pulse::Off,
            direction: [0.0, 0.0, 1.0],
        }
    }

    /// The polarization unit vector.
    #[must_use]
    pub fn direction(&self) -> [f64; 3] {
        self.direction
    }

    /// The field vector at time `t`. The delta kick is zero here: it is a
    /// unitary applied to the initial state, not part of `F(t)`.
    #[must_use]
    pub fn at(&self, t: f64) -> [f64; 3] {
        let e = match self.pulse {
            Pulse::Off | Pulse::Kick { .. } => 0.0,
            Pulse::ContinuousWave {
                amplitude,
                omega,
                phase,
            } => amplitude * (omega * t + phase).sin(),
            Pulse::Gaussian {
                amplitude,
                omega,
                center,
                width,
                phase,
            } => {
                let u = t - center;
                amplitude * (-0.5 * (u / width).powi(2)).exp() * (omega * u + phase).cos()
            }
        };
        self.direction.map(|n| n * e)
    }
}
