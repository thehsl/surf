use num_complex::Complex64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComplexMapping {
    Mk,
    Ws,
    Ry,
}

impl ComplexMapping {
    pub const ALL: [Self; 3] = [Self::Mk, Self::Ws, Self::Ry];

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
