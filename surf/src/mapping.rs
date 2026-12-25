use std::f64::consts::FRAC_1_SQRT_2;

use num_complex::Complex64;

const ORTHO_TABLE: [[f64; 3]; 5] = [
    [FRAC_1_SQRT_2, 0.0, 0.5],
    [0.0, FRAC_1_SQRT_2, -0.5],
    [0.0, -FRAC_1_SQRT_2, -0.5],
    [-FRAC_1_SQRT_2, 0.0, 0.5],
    [0.0, 0.0, 0.0],
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComplexMapping {
    Mk,
    Ws,
    Ry,
}

impl ComplexMapping {
    #[inline]
    pub const fn map_base(self, code: u8) -> Complex64 {
        match (self, code) {
            (_, 0) => Complex64::new(1.0, 0.0),
            (Self::Mk, 1) => Complex64::new(-1.0, 0.0),
            (Self::Mk, 2) => Complex64::new(0.0, 1.0),
            (Self::Mk, 3) => Complex64::new(0.0, -1.0),
            (Self::Ws, 1) => Complex64::new(0.0, -1.0),
            (Self::Ws, 2) => Complex64::new(0.0, 1.0),
            (Self::Ws, 3) => Complex64::new(-1.0, 0.0),
            (Self::Ry, 1) => Complex64::new(0.0, 1.0),
            (Self::Ry, 2) => Complex64::new(-1.0, 0.0),
            (Self::Ry, 3) => Complex64::new(0.0, -1.0),
            _ => Complex64::new(0.0, 0.0),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MappingMode {
    Mk,
    Ws,
    Ry,
    Ortho,
}

impl MappingMode {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.to_ascii_uppercase().as_str() {
            "MK" => Some(Self::Mk),
            "WS" => Some(Self::Ws),
            "RY" => Some(Self::Ry),
            "ORTHO" => Some(Self::Ortho),
            _ => None,
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Mk => "MK",
            Self::Ws => "WS",
            Self::Ry => "RY",
            Self::Ortho => "ortho",
        }
    }

    #[inline]
    pub const fn as_complex(self) -> Option<ComplexMapping> {
        match self {
            Self::Mk => Some(ComplexMapping::Mk),
            Self::Ws => Some(ComplexMapping::Ws),
            Self::Ry => Some(ComplexMapping::Ry),
            Self::Ortho => None,
        }
    }

    #[inline]
    pub const fn channels(self) -> usize {
        match self {
            Self::Ortho => 3,
            Self::Mk | Self::Ws | Self::Ry => 1,
        }
    }
}

#[inline]
pub const fn ortho_base(code: u8) -> [f64; 3] {
    if code < 5 {
        ORTHO_TABLE[code as usize]
    } else {
        ORTHO_TABLE[4]
    }
}
