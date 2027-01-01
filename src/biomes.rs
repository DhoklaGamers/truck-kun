#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Biome {
    Plains,
    Forest,
    BirchForest,
    Taiga,
    SnowyTaiga,
    Jungle,
    Savanna,
    DarkForest,
    Desert,
    Badlands,
    Mountains,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TreeKind {
    OakSmall,
    OakRound,
    OakTall,
    BirchRound,
    BirchTall,
    SpruceClassic,
    SpruceTall,
    SpruceSmall,
    JungleTall,
    JungleWide,
    AcaciaFlat,
    AcaciaTall,
    DarkOakWide,
    DarkOakDense,
}

#[inline]
pub fn classify_climate(
    height: i32,
    temperature: f64,
    moisture: f64,
    erosion: f64,
    peaks: f64,
) -> Biome {
    // Strong peaks produce mountains even before absolute altitude becomes extreme.
    if height >= 280 || (peaks > 0.82 && erosion < 0.38 && height >= 210) {
        Biome::Mountains
    } else if temperature > 0.80 && moisture < 0.24 {
        if height >= 220 { Biome::Badlands } else { Biome::Desert }
    } else if temperature < 0.24 && moisture > 0.46 {
        Biome::SnowyTaiga
    } else if temperature < 0.42 && moisture > 0.50 {
        Biome::Taiga
    } else if temperature > 0.70 && moisture > 0.67 {
        Biome::Jungle
    } else if temperature > 0.73 && moisture < 0.52 {
        Biome::Savanna
    } else if moisture > 0.79 && temperature < 0.56 {
        Biome::DarkForest
    } else if moisture > 0.64 && temperature < 0.66 {
        Biome::BirchForest
    } else if moisture > 0.53 {
        Biome::Forest
    } else {
        Biome::Plains
    }
}

#[inline]
pub fn tree_density(biome: Biome) -> u32 {
    match biome {
        Biome::Forest => 18,
        Biome::BirchForest => 16,
        Biome::Taiga => 20,
        Biome::SnowyTaiga => 13,
        Biome::Jungle => 24,
        Biome::Savanna => 9,
        Biome::DarkForest => 22,
        Biome::Plains => 6,
        Biome::Mountains => 3,
        Biome::Desert | Biome::Badlands => 0,
    }
}

#[inline]
pub fn choose_tree(biome: Biome, hash: u32) -> Option<TreeKind> {
    let roll = (hash >> 8) % 100;
    match biome {
        Biome::Plains => Some(match roll {
            0..=55 => TreeKind::OakSmall,
            56..=87 => TreeKind::OakRound,
            _ => TreeKind::OakTall,
        }),
        Biome::Forest => Some(match roll {
            0..=64 => TreeKind::OakRound,
            65..=87 => TreeKind::OakTall,
            _ => TreeKind::BirchRound,
        }),
        Biome::BirchForest => Some(if roll < 62 { TreeKind::BirchRound } else { TreeKind::BirchTall }),
        Biome::Taiga => Some(match roll {
            0..=58 => TreeKind::SpruceClassic,
            59..=88 => TreeKind::SpruceTall,
            _ => TreeKind::SpruceSmall,
        }),
        Biome::SnowyTaiga => Some(if roll < 70 { TreeKind::SpruceTall } else { TreeKind::SpruceClassic }),
        Biome::Jungle => Some(if roll < 58 { TreeKind::JungleTall } else { TreeKind::JungleWide }),
        Biome::Savanna => Some(if roll < 68 { TreeKind::AcaciaFlat } else { TreeKind::AcaciaTall }),
        Biome::DarkForest => Some(if roll < 60 { TreeKind::DarkOakWide } else { TreeKind::DarkOakDense }),
        Biome::Mountains => Some(TreeKind::SpruceSmall),
        Biome::Desert | Biome::Badlands => None,
    }
}

#[inline]
pub fn surface_block(biome: Biome) -> crate::chunk::BlockType {
    use crate::chunk::BlockType;
    match biome {
        Biome::Desert => BlockType::Sand,
        Biome::Badlands => BlockType::RedSand,
        Biome::SnowyTaiga => BlockType::Snow,
        Biome::Mountains => BlockType::Stone,
        Biome::Taiga | Biome::DarkForest => BlockType::Podzol,
        _ => BlockType::Grass,
    }
}

#[inline]
pub fn surface_block_at_height(biome: Biome, height: i32, temperature: f64) -> crate::chunk::BlockType {
    use crate::chunk::BlockType;

    // Alpine snow line: warmer mountain regions have a slightly higher snowline,
    // while cold mountain ranges receive snow farther down their slopes.
    if matches!(biome, Biome::Mountains) {
        let snowline = 326.0 + temperature.clamp(0.0, 1.0) * 38.0;
        if height as f64 >= snowline {
            return BlockType::Snow;
        }
    }

    surface_block(biome)
}

#[inline]
pub fn filler_block(biome: Biome) -> crate::chunk::BlockType {
    use crate::chunk::BlockType;
    match biome {
        Biome::Desert => BlockType::Sand,
        Biome::Badlands => BlockType::RedSand,
        Biome::SnowyTaiga | Biome::Taiga | Biome::DarkForest => BlockType::Dirt,
        Biome::Mountains => BlockType::Stone,
        _ => BlockType::Dirt,
    }
}
