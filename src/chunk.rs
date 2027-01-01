use std::sync::Arc;

use vulkano::buffer::BufferContents;
use vulkano::pipeline::graphics::vertex_input::Vertex;


pub const CHUNK_SIZE: usize = 16;
/// Vertical build height for the world.
pub const CHUNK_HEIGHT: usize = 512;
pub const SECTION_SIZE: usize = 16;
pub const SECTION_COUNT: usize = CHUNK_HEIGHT / SECTION_SIZE;
const COLUMN_COUNT: usize = CHUNK_SIZE * CHUNK_SIZE;

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
#[repr(u8)]
pub enum BlockType {
    Air = 0,
    Grass = 1,
    Dirt = 2,
    Stone = 3,
    Bedrock = 4,
    OakLog = 5,
    OakPlanks = 6,
    OakLeaves = 7,
    SpruceLog = 8,
    SprucePlanks = 9,
    BirchLog = 10,
    BirchPlanks = 11,
    JungleLog = 12,
    JunglePlanks = 13,
    AcaciaLog = 14,
    AcaciaPlanks = 15,
    DarkOakLog = 16,
    DarkOakPlanks = 17,
    Sand = 18,
    Snow = 19,
    Podzol = 20,
    RedSand = 21,
    SpruceLeaves = 22,
    BirchLeaves = 23,
    JungleLeaves = 24,
    AcaciaLeaves = 25,
    DarkOakLeaves = 26,
}

#[derive(BufferContents, Vertex, Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct PackedVertex {
    /// bits 0..4 x, 5..9 z (both chunk-local 0..=16)
    /// bits 10..19 y (chunk-local 0..=512)
    /// bits 20..22 face direction, 23..24 corner AO, 25..30 atlas tile
    #[format(R32_UINT)]
    pub data: u32,
}

impl PackedVertex {
    #[inline]
    pub fn pack(x: u32, y: u32, z: u32, dir: u32, ao: u32, tile: u32) -> Self {
        debug_assert!(
            x <= CHUNK_SIZE as u32
                && y <= CHUNK_HEIGHT as u32
                && z <= CHUNK_SIZE as u32
                && dir < 6
                && ao < 4
                && tile < 64
        );
        Self {
            data: x | (z << 5) | (y << 10) | (dir << 20) | (ao << 23) | (tile << 25),
        }
    }
}

#[derive(BufferContents, Vertex, Clone, Copy)]
#[repr(C)]
pub struct MyVertex {
    #[format(R32G32B32_SFLOAT)]
    pub position: [f32; 3],
    #[format(R32G32_SFLOAT)]
    pub uv: [f32; 2],
    #[format(R32G32B32_SFLOAT)]
    pub tint: [f32; 3],
    #[format(R32G32B32A32_SFLOAT)]
    pub tile_rect: [f32; 4],
}

#[derive(Clone, Copy, Default)]
pub struct IndexRange {
    pub first: u32,
    pub count: u32,
}

/// Every face of a 16x16x16 section is mutually connected/visible.
pub const ALL_FACE_BITS: u64 = (1u64 << 36) - 1;

/// Per-16x16x16-section mesh metadata. Index ranges point directly into the
/// owning chunk's index buffer. Pass 0 is opaque, pass 1 is alpha-cutout
/// foliage, pass 2 is reserved for blended/fluid geometry.
#[derive(Clone, Default)]
pub struct SectionMesh {
    /// One range per pass and face direction.
    pub ranges: [[IndexRange; 6]; 3],
    /// Whole-section range per pass (all six face directions together).
    pub full_ranges: [IndexRange; 3],
    /// 6x6 face-to-face air connectivity bitmask (row-major entry*6+exit).
    pub connectivity: u64,
    pub has_geometry: bool,
}

pub struct ChunkMesh {
    pub vertices: Vec<PackedVertex>,
    pub indices: Vec<u32>,
    /// Whole-chunk index range per render pass: 0 opaque, 1 alpha-cutout,
    /// 2 blended. Used by LOD chunks and by whole-chunk culling modes.
    pub ranges: [IndexRange; 3],
    /// Per-section metadata for full-detail meshes. Empty for LOD meshes.
    pub sections: Vec<SectionMesh>,
}

#[derive(Clone)]
pub struct Chunk {
    pub blocks: Vec<BlockType>,
    /// Highest solid block in each x/z column. Avoids scanning the large air volume
    /// during meshing.
    pub height_map: Vec<u16>,
    /// Highest non-air block in the whole chunk. Used by ray visibility culling
    /// to skip chunks whose terrain lies entirely below the ray.
    pub max_height: u16,
    /// Bumped on every block edit. Background remesh results carry the revision
    /// they were built from so stale meshes can be rejected.
    pub revision: u32,
}

/// Borrowed snapshot of the eight surrounding chunks (3x3 minus the centre).
/// Diagonal chunks are needed for correct voxel AO at chunk corners.
#[derive(Clone, Copy, Default)]
pub struct Neighbors<'a> {
    pub around: [Option<&'a Chunk>; 9],
}

/// Owned (Arc) neighbour snapshots that can be moved to a worker thread.
#[derive(Clone, Default)]
pub struct NeighborChunks {
    pub around: [Option<Arc<Chunk>>; 9],
}

impl NeighborChunks {
    #[inline]
    pub fn refs(&self) -> Neighbors<'_> {
        Neighbors {
            around: std::array::from_fn(|i| self.around[i].as_deref()),
        }
    }

    /// Bits 0..8: which surrounding chunks were present at snapshot time.
    #[inline]
    pub fn mask(&self) -> u16 {
        let mut m = 0u16;
        for (i, c) in self.around.iter().enumerate() {
            if c.is_some() { m |= 1 << i; }
        }
        m
    }
}

#[inline]
pub fn neighbor_slot(dx: i32, dz: i32) -> usize {
    ((dz + 1) * 3 + (dx + 1)) as usize
}

#[inline]
pub(crate) fn index(x: usize, y: usize, z: usize) -> usize {
    x + CHUNK_SIZE * (y + CHUNK_HEIGHT * z)
}

#[inline]
pub(crate) fn column_index(x: usize, z: usize) -> usize {
    x + CHUNK_SIZE * z
}

impl Chunk {
    pub fn generate_terrain(chunk_x: i32, chunk_z: i32) -> Self {
        let mut blocks = vec![BlockType::Air; CHUNK_SIZE * CHUNK_HEIGHT * CHUNK_SIZE];
        let mut height_map = vec![0u16; COLUMN_COUNT];
        let terrain = crate::terrain::global();
        // Keep the per-column samples so tree decoration can reuse them instead
        // of running the expensive noise sampler a second time for own columns.
        let mut column_samples = Vec::with_capacity(COLUMN_COUNT);

        for z in 0..CHUNK_SIZE {
            for x in 0..CHUNK_SIZE {
                let world_x = chunk_x * CHUNK_SIZE as i32 + x as i32;
                let world_z = chunk_z * CHUNK_SIZE as i32 + z as i32;
                let sample = terrain.sample(world_x, world_z);
                let final_height = sample.height;
                column_samples.push(sample);

                height_map[column_index(x, z)] = final_height as u16;

                let biome = crate::biomes::classify_climate(
                    final_height as i32,
                    sample.temperature,
                    sample.moisture,
                    sample.erosion,
                    sample.peaks,
                );

                // Only write the non-air section. The vector already starts filled with Air.
                for y in 0..=final_height {
                    let block = if y == 0 {
                        BlockType::Bedrock
                    } else if y < final_height.saturating_sub(3) {
                        BlockType::Stone
                    } else if y < final_height {
                        crate::biomes::filler_block(biome)
                    } else {
                        crate::biomes::surface_block_at_height(
                            biome,
                            final_height as i32,
                            sample.temperature,
                        )
                    };
                    blocks[index(x, y, z)] = block;
                }
            }
        }

        // Carve underground cave systems after the terrain column pass and before
        // vegetation/structures are placed. The ceiling depends only on x/z, so
        // compute it once per column and clamp the y loop to the range that can
        // possibly produce caves instead of testing every layer up to 183.
        let caves = crate::caves::CaveGenerator::global();
        for z in 0..CHUNK_SIZE {
            for x in 0..CHUNK_SIZE {
                let world_x = chunk_x * CHUNK_SIZE as i32 + x as i32;
                let world_z = chunk_z * CHUNK_SIZE as i32 + z as i32;
                let surface_y = height_map[column_index(x, z)] as i32;
                let ceiling = caves.local_ceiling(world_x, world_z);
                let min_y = crate::caves::CAVE_MIN_Y + 1;
                let max_y = surface_y
                    .saturating_sub(10)
                    .min(crate::caves::CAVE_SCAN_TOP_Y - 1)
                    .min((ceiling + 18.0).ceil() as i32);
                if max_y < min_y {
                    continue;
                }
                for y in min_y..=max_y {
                    if caves.should_carve_with_ceiling(world_x, y, world_z, surface_y, ceiling) {
                        let i = index(x, y as usize, z);
                        if blocks[i] != BlockType::Bedrock {
                            blocks[i] = BlockType::Air;
                        }
                    }
                }
            }
        }

        crate::worldgen::decorate_chunk(chunk_x, chunk_z, &mut blocks, &mut height_map, terrain, &column_samples);
        let max_height = height_map.iter().copied().max().unwrap_or(0);

        Self {
            blocks,
            height_map,
            max_height,
            revision: 0,
        }
    }

    #[inline]
    pub fn get_block(&self, x: i32, y: i32, z: i32) -> BlockType {
        if x < 0
            || x >= CHUNK_SIZE as i32
            || y < 0
            || y >= CHUNK_HEIGHT as i32
            || z < 0
            || z >= CHUNK_SIZE as i32
        {
            return BlockType::Air;
        }
        self.blocks[index(x as usize, y as usize, z as usize)]
    }

    #[inline]
    pub(crate) fn tile_for(block: BlockType, dir: [i32; 3]) -> u32 {
        let def = crate::blocks::definition(block);
        if dir == [0, 1, 0] {
            def.top_tile
        } else if dir == [0, -1, 0] {
            def.bottom_tile
        } else {
            def.side_tile
        }
    }

    #[inline]
    fn is_lod_surface(block: BlockType) -> bool {
        use BlockType::*;
        block != BlockType::Air
            && !crate::blocks::is_transparent(block)
            && !matches!(block, OakLog | SpruceLog | BirchLog | JungleLog | AcaciaLog | DarkOakLog)
    }

    /// Coarse top surface for a rectangle of this chunk's local columns.
    /// Returns `(top_y, block)` where `top_y` is the face plane (top block
    /// y + 1), matching the full-resolution mesher. Logs and leaves are skipped
    /// so far LOD terrain never turns trunks into spikes and stays consistent
    /// with player edits.
    pub(crate) fn coarse_top(&self, x0: usize, z0: usize, x1: usize, z1: usize) -> (i32, BlockType) {
        let mut best_top = -1i32;
        let mut best_block = BlockType::Grass;
        for z in z0..z1.min(CHUNK_SIZE) {
            for x in x0..x1.min(CHUNK_SIZE) {
                let col = column_index(x, z);
                let mut y = (self.height_map[col] as i32).min(CHUNK_HEIGHT as i32 - 1);
                while y >= 0 {
                    let b = self.blocks[index(x, y as usize, z)];
                    if Self::is_lod_surface(b) {
                        let top = y + 1;
                        if top > best_top {
                            best_top = top;
                            best_block = b;
                        }
                        break;
                    }
                    y -= 1;
                }
            }
        }
        if best_top <= 0 {
            (1, BlockType::Grass)
        } else {
            (best_top, best_block)
        }
    }

    /// Full-detail meshing entry point.
    pub fn generate_mesh(&self, neighbors: &Neighbors) -> ChunkMesh {
        crate::mesher::generate_full_mesh(self, neighbors)
    }

    /// LOD entry point. `stride` 1 is the normal voxel mesh. Farther chunks use
    /// a packed, greedily merged coarse surface with skirts.
    pub fn generate_mesh_lod(&self, stride: usize, neighbors: &Neighbors) -> ChunkMesh {
        if stride <= 1 {
            self.generate_mesh(neighbors)
        } else {
            crate::mesher::generate_lod_mesh(self, stride, neighbors)
        }
    }
}
