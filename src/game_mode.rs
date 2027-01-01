#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GameMode {
    Creative,
    Spectator,
}

impl GameMode {
    #[inline]
    pub const fn is_creative(self) -> bool {
        matches!(self, Self::Creative)
    }

    #[inline]
    pub const fn is_spectator(self) -> bool {
        matches!(self, Self::Spectator)
    }

    #[inline]
    pub const fn toggled(self) -> Self {
        match self {
            Self::Creative => Self::Spectator,
            Self::Spectator => Self::Creative,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Creative => "CREATIVE",
            Self::Spectator => "SPECTATOR",
        }
    }
}
