#[derive(Clone, Copy, PartialEq, Debug)]
pub struct CellQuality([f32; 4]);

impl CellQuality {
    pub const ERASED: Self = Self([0.5; 4]);

    pub fn from_bits(probabilities: [f32; 4]) -> Self {
        Self(probabilities.map(|probability| probability.clamp(0.0, 0.5)))
    }

    pub fn bits(self) -> [f32; 4] {
        self.0
    }

    #[cfg(test)]
    pub fn is_erased(self) -> bool {
        self == Self::ERASED
    }
}
