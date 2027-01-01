use crate::chunk::BlockType;
use crate::textures::{
    TILE_ACACIA_LEAVES, TILE_ACACIA_LOG_SIDE, TILE_ACACIA_LOG_TOP, TILE_ACACIA_PLANKS,
    TILE_BEDROCK, TILE_BIRCH_LEAVES, TILE_BIRCH_LOG_SIDE, TILE_BIRCH_LOG_TOP, TILE_BIRCH_PLANKS,
    TILE_DARK_OAK_LEAVES, TILE_DARK_OAK_LOG_SIDE, TILE_DARK_OAK_LOG_TOP, TILE_DARK_OAK_PLANKS,
    TILE_DIRT, TILE_GRASS_SIDE, TILE_GRASS_TOP, TILE_JUNGLE_LEAVES, TILE_JUNGLE_LOG_SIDE,
    TILE_JUNGLE_LOG_TOP, TILE_JUNGLE_PLANKS, TILE_OAK_LEAVES, TILE_OAK_LOG_SIDE, TILE_OAK_LOG_TOP,
    TILE_OAK_PLANKS, TILE_PODZOL, TILE_RED_SAND, TILE_SAND, TILE_SNOW, TILE_SPRUCE_LEAVES,
    TILE_SPRUCE_LOG_SIDE, TILE_SPRUCE_LOG_TOP, TILE_SPRUCE_PLANKS, TILE_STONE,
};

#[derive(Clone, Copy, Debug)]
// `name`/`hardness` are reserved for inventory and mining UI; keep them as part
// of the block registry even though the current HUD does not display them yet.
#[allow(dead_code)]
pub struct BlockDefinition {
    pub id: BlockType,
    pub name: &'static str,
    pub solid: bool,
    pub transparent: bool,
    pub hardness: f32,
    pub top_tile: u32,
    pub side_tile: u32,
    pub bottom_tile: u32,
}

const SOLID: bool = true;
const OPAQUE: bool = false;

pub const BLOCK_DEFINITIONS: &[BlockDefinition] = &[
    BlockDefinition { id: BlockType::Air, name: "Air", solid: false, transparent: true, hardness: 0.0, top_tile: TILE_DIRT, side_tile: TILE_DIRT, bottom_tile: TILE_DIRT },
    BlockDefinition { id: BlockType::Grass, name: "Grass Block", solid: SOLID, transparent: OPAQUE, hardness: 0.6, top_tile: TILE_GRASS_TOP, side_tile: TILE_GRASS_SIDE, bottom_tile: TILE_DIRT },
    BlockDefinition { id: BlockType::Dirt, name: "Dirt", solid: SOLID, transparent: OPAQUE, hardness: 0.5, top_tile: TILE_DIRT, side_tile: TILE_DIRT, bottom_tile: TILE_DIRT },
    BlockDefinition { id: BlockType::Stone, name: "Stone", solid: SOLID, transparent: OPAQUE, hardness: 1.5, top_tile: TILE_STONE, side_tile: TILE_STONE, bottom_tile: TILE_STONE },
    BlockDefinition { id: BlockType::Bedrock, name: "Bedrock", solid: SOLID, transparent: OPAQUE, hardness: -1.0, top_tile: TILE_BEDROCK, side_tile: TILE_BEDROCK, bottom_tile: TILE_BEDROCK },

    BlockDefinition { id: BlockType::OakLog, name: "Oak Log", solid: SOLID, transparent: OPAQUE, hardness: 2.0, top_tile: TILE_OAK_LOG_TOP, side_tile: TILE_OAK_LOG_SIDE, bottom_tile: TILE_OAK_LOG_TOP },
    BlockDefinition { id: BlockType::OakPlanks, name: "Oak Planks", solid: SOLID, transparent: OPAQUE, hardness: 2.0, top_tile: TILE_OAK_PLANKS, side_tile: TILE_OAK_PLANKS, bottom_tile: TILE_OAK_PLANKS },
    BlockDefinition { id: BlockType::OakLeaves, name: "Oak Leaves", solid: SOLID, transparent: true, hardness: 0.2, top_tile: TILE_OAK_LEAVES, side_tile: TILE_OAK_LEAVES, bottom_tile: TILE_OAK_LEAVES },
    BlockDefinition { id: BlockType::SpruceLog, name: "Spruce Log", solid: SOLID, transparent: OPAQUE, hardness: 2.0, top_tile: TILE_SPRUCE_LOG_TOP, side_tile: TILE_SPRUCE_LOG_SIDE, bottom_tile: TILE_SPRUCE_LOG_TOP },
    BlockDefinition { id: BlockType::SprucePlanks, name: "Spruce Planks", solid: SOLID, transparent: OPAQUE, hardness: 2.0, top_tile: TILE_SPRUCE_PLANKS, side_tile: TILE_SPRUCE_PLANKS, bottom_tile: TILE_SPRUCE_PLANKS },
    BlockDefinition { id: BlockType::BirchLog, name: "Birch Log", solid: SOLID, transparent: OPAQUE, hardness: 2.0, top_tile: TILE_BIRCH_LOG_TOP, side_tile: TILE_BIRCH_LOG_SIDE, bottom_tile: TILE_BIRCH_LOG_TOP },
    BlockDefinition { id: BlockType::BirchPlanks, name: "Birch Planks", solid: SOLID, transparent: OPAQUE, hardness: 2.0, top_tile: TILE_BIRCH_PLANKS, side_tile: TILE_BIRCH_PLANKS, bottom_tile: TILE_BIRCH_PLANKS },
    BlockDefinition { id: BlockType::JungleLog, name: "Jungle Log", solid: SOLID, transparent: OPAQUE, hardness: 2.0, top_tile: TILE_JUNGLE_LOG_TOP, side_tile: TILE_JUNGLE_LOG_SIDE, bottom_tile: TILE_JUNGLE_LOG_TOP },
    BlockDefinition { id: BlockType::JunglePlanks, name: "Jungle Planks", solid: SOLID, transparent: OPAQUE, hardness: 2.0, top_tile: TILE_JUNGLE_PLANKS, side_tile: TILE_JUNGLE_PLANKS, bottom_tile: TILE_JUNGLE_PLANKS },
    BlockDefinition { id: BlockType::AcaciaLog, name: "Acacia Log", solid: SOLID, transparent: OPAQUE, hardness: 2.0, top_tile: TILE_ACACIA_LOG_TOP, side_tile: TILE_ACACIA_LOG_SIDE, bottom_tile: TILE_ACACIA_LOG_TOP },
    BlockDefinition { id: BlockType::AcaciaPlanks, name: "Acacia Planks", solid: SOLID, transparent: OPAQUE, hardness: 2.0, top_tile: TILE_ACACIA_PLANKS, side_tile: TILE_ACACIA_PLANKS, bottom_tile: TILE_ACACIA_PLANKS },
    BlockDefinition { id: BlockType::DarkOakLog, name: "Dark Oak Log", solid: SOLID, transparent: OPAQUE, hardness: 2.0, top_tile: TILE_DARK_OAK_LOG_TOP, side_tile: TILE_DARK_OAK_LOG_SIDE, bottom_tile: TILE_DARK_OAK_LOG_TOP },
    BlockDefinition { id: BlockType::DarkOakPlanks, name: "Dark Oak Planks", solid: SOLID, transparent: OPAQUE, hardness: 2.0, top_tile: TILE_DARK_OAK_PLANKS, side_tile: TILE_DARK_OAK_PLANKS, bottom_tile: TILE_DARK_OAK_PLANKS },
    BlockDefinition { id: BlockType::Sand, name: "Sand", solid: SOLID, transparent: OPAQUE, hardness: 0.5, top_tile: TILE_SAND, side_tile: TILE_SAND, bottom_tile: TILE_SAND },
    BlockDefinition { id: BlockType::Snow, name: "Snow", solid: SOLID, transparent: OPAQUE, hardness: 0.2, top_tile: TILE_SNOW, side_tile: TILE_SNOW, bottom_tile: TILE_SNOW },
    BlockDefinition { id: BlockType::Podzol, name: "Podzol", solid: SOLID, transparent: OPAQUE, hardness: 0.5, top_tile: TILE_PODZOL, side_tile: TILE_DIRT, bottom_tile: TILE_DIRT },
    BlockDefinition { id: BlockType::RedSand, name: "Red Sand", solid: SOLID, transparent: OPAQUE, hardness: 0.5, top_tile: TILE_RED_SAND, side_tile: TILE_RED_SAND, bottom_tile: TILE_RED_SAND },

    BlockDefinition { id: BlockType::SpruceLeaves, name: "Spruce Leaves", solid: SOLID, transparent: true, hardness: 0.2, top_tile: TILE_SPRUCE_LEAVES, side_tile: TILE_SPRUCE_LEAVES, bottom_tile: TILE_SPRUCE_LEAVES },
    BlockDefinition { id: BlockType::BirchLeaves, name: "Birch Leaves", solid: SOLID, transparent: true, hardness: 0.2, top_tile: TILE_BIRCH_LEAVES, side_tile: TILE_BIRCH_LEAVES, bottom_tile: TILE_BIRCH_LEAVES },
    BlockDefinition { id: BlockType::JungleLeaves, name: "Jungle Leaves", solid: SOLID, transparent: true, hardness: 0.2, top_tile: TILE_JUNGLE_LEAVES, side_tile: TILE_JUNGLE_LEAVES, bottom_tile: TILE_JUNGLE_LEAVES },
    BlockDefinition { id: BlockType::AcaciaLeaves, name: "Acacia Leaves", solid: SOLID, transparent: true, hardness: 0.2, top_tile: TILE_ACACIA_LEAVES, side_tile: TILE_ACACIA_LEAVES, bottom_tile: TILE_ACACIA_LEAVES },
    BlockDefinition { id: BlockType::DarkOakLeaves, name: "Dark Oak Leaves", solid: SOLID, transparent: true, hardness: 0.2, top_tile: TILE_DARK_OAK_LEAVES, side_tile: TILE_DARK_OAK_LEAVES, bottom_tile: TILE_DARK_OAK_LEAVES },
];

#[inline]
pub fn definition(block: BlockType) -> &'static BlockDefinition {
    // `BLOCK_DEFINITIONS` is ordered exactly like `BlockType` (0..=26), so the
    // hot meshing path can index directly instead of doing a linear search.
    let def = &BLOCK_DEFINITIONS[block as usize];
    debug_assert!(def.id == block, "BLOCK_DEFINITIONS order must match BlockType");
    def
}

#[inline]
pub fn is_transparent(block: BlockType) -> bool {
    definition(block).transparent
}

/// Render pass class for a block face. The blended/fluid pass is plumbed
/// through the mesher and command recording even though the current block set
/// has no fluid block yet, so adding water later only needs definitions/assets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum RenderLayer {
    Opaque = 0,
    Cutout = 1,
    Blended = 2,
}

#[inline]
pub fn is_fluid(_block: BlockType) -> bool {
    false
}

#[inline]
pub fn render_layer(block: BlockType) -> RenderLayer {
    if block == BlockType::Air {
        RenderLayer::Opaque
    } else if is_fluid(block) {
        RenderLayer::Blended
    } else if is_transparent(block) {
        RenderLayer::Cutout
    } else {
        RenderLayer::Opaque
    }
}

#[inline]
pub fn is_opaque(block: BlockType) -> bool {
    block != BlockType::Air && !is_transparent(block)
}

#[inline]
pub fn all() -> &'static [BlockDefinition] {
    BLOCK_DEFINITIONS
}
