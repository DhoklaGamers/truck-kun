use crate::biomes::{self, TreeKind};
use crate::chunk::{BlockType, CHUNK_HEIGHT, CHUNK_SIZE};

const TREE_MARGIN: i32 = 12;
const MAX_CANOPY_RADIUS: i32 = 4;

// `can_place_tree`'s spacing scan never needs to look further than TREE_MARGIN
// from a candidate (every TreeSpec::spacing is <= TREE_MARGIN), so padding the
// cache by TREE_MARGIN twice covers both decorate_chunk's own candidate sweep
// and the full spacing scan each of those candidates performs.
const CACHE_PADDING: i32 = TREE_MARGIN * 2;

#[derive(Clone, Copy)]
struct TreeSpec {
    log: BlockType,
    leaves: BlockType,
    height: i32,
    spacing: i32,
}

#[inline]
fn idx(x: usize, y: usize, z: usize) -> usize {
    x + CHUNK_SIZE * (y + CHUNK_HEIGHT * z)
}

#[inline]
fn column_idx(x: usize, z: usize) -> usize {
    x + CHUNK_SIZE * z
}

#[inline]
fn hash2(x: i32, z: i32) -> u32 {
    let mut h = (x as u32).wrapping_mul(0x9E3779B9);
    h ^= (z as u32).wrapping_mul(0x85EBCA6B);
    h ^= h >> 16;
    h = h.wrapping_mul(0x7FEB352D);
    h ^= h >> 15;
    h
}

#[inline]
fn tree_spec(kind: TreeKind) -> TreeSpec {
    match kind {
        TreeKind::OakSmall => TreeSpec { log: BlockType::OakLog, leaves: BlockType::OakLeaves, height: 5, spacing: 7 },
        TreeKind::OakRound => TreeSpec { log: BlockType::OakLog, leaves: BlockType::OakLeaves, height: 6, spacing: 9 },
        TreeKind::OakTall => TreeSpec { log: BlockType::OakLog, leaves: BlockType::OakLeaves, height: 8, spacing: 10 },
        TreeKind::BirchRound => TreeSpec { log: BlockType::BirchLog, leaves: BlockType::BirchLeaves, height: 6, spacing: 8 },
        TreeKind::BirchTall => TreeSpec { log: BlockType::BirchLog, leaves: BlockType::BirchLeaves, height: 8, spacing: 9 },
        TreeKind::SpruceClassic => TreeSpec { log: BlockType::SpruceLog, leaves: BlockType::SpruceLeaves, height: 7, spacing: 8 },
        TreeKind::SpruceTall => TreeSpec { log: BlockType::SpruceLog, leaves: BlockType::SpruceLeaves, height: 10, spacing: 10 },
        TreeKind::SpruceSmall => TreeSpec { log: BlockType::SpruceLog, leaves: BlockType::SpruceLeaves, height: 5, spacing: 7 },
        TreeKind::JungleTall => TreeSpec { log: BlockType::JungleLog, leaves: BlockType::JungleLeaves, height: 11, spacing: 11 },
        TreeKind::JungleWide => TreeSpec { log: BlockType::JungleLog, leaves: BlockType::JungleLeaves, height: 8, spacing: 10 },
        TreeKind::AcaciaFlat => TreeSpec { log: BlockType::AcaciaLog, leaves: BlockType::AcaciaLeaves, height: 6, spacing: 9 },
        TreeKind::AcaciaTall => TreeSpec { log: BlockType::AcaciaLog, leaves: BlockType::AcaciaLeaves, height: 8, spacing: 10 },
        TreeKind::DarkOakWide => TreeSpec { log: BlockType::DarkOakLog, leaves: BlockType::DarkOakLeaves, height: 7, spacing: 11 },
        TreeKind::DarkOakDense => TreeSpec { log: BlockType::DarkOakLog, leaves: BlockType::DarkOakLeaves, height: 6, spacing: 10 },
    }
}

#[inline]
fn candidate_from_sample(
    world_x: i32,
    world_z: i32,
    sample: &crate::terrain::TerrainSample,
) -> Option<(TreeKind, i32, u32)> {
    let h = sample.height as i32;
    if h < 4 || h + 14 >= CHUNK_HEIGHT as i32 {
        return None;
    }

    let biome = biomes::classify_climate(
        h,
        sample.temperature,
        sample.moisture,
        sample.erosion,
        sample.peaks,
    );
    let density = biomes::tree_density(biome);
    if density == 0 {
        return None;
    }

    let hash = hash2(world_x, world_z);
    if hash % 100 >= density {
        return None;
    }

    let kind = biomes::choose_tree(biome, hash)?;
    Some((kind, h, hash))
}

/// The highest density any biome can request (Jungle). A column whose hash
/// roll is already above this can never become a tree candidate, so we can
/// skip the expensive terrain/climate sample entirely.
const MAX_TREE_DENSITY: u32 = 24;

#[inline]
fn candidate_at(world_x: i32, world_z: i32, terrain: &crate::terrain::TerrainGenerator) -> Option<(TreeKind, i32, u32)> {
    let hash = hash2(world_x, world_z);
    if hash % 100 >= MAX_TREE_DENSITY {
        return None;
    }
    let sample = terrain.sample(world_x, world_z);
    candidate_from_sample(world_x, world_z, &sample)
}

/// Cache for the columns `decorate_chunk` can possibly touch. Candidates are
/// computed up-front, but only for columns that pass the cheap hash filter;
/// heights are filled lazily because they are only read for the 5x5 footprint
/// checks around candidates that actually get placed. Own-chunk columns reuse
/// the samples the terrain column pass already computed.
struct GenCache {
    min_x: i32,
    min_z: i32,
    size: usize,
    heights: Vec<i32>,
    candidates: Vec<Option<(TreeKind, i32, u32)>>,
}

impl GenCache {
    fn build(
        chunk_x: i32,
        chunk_z: i32,
        terrain: &crate::terrain::TerrainGenerator,
        own_samples: &[crate::terrain::TerrainSample],
    ) -> Self {
        let min_x = chunk_x * CHUNK_SIZE as i32 - CACHE_PADDING;
        let min_z = chunk_z * CHUNK_SIZE as i32 - CACHE_PADDING;
        let size = CHUNK_SIZE + 2 * CACHE_PADDING as usize;
        let own_min_x = chunk_x * CHUNK_SIZE as i32;
        let own_min_z = chunk_z * CHUNK_SIZE as i32;

        let mut heights = vec![i32::MIN; size * size];
        let mut candidates = Vec::with_capacity(size * size);
        for gz in 0..size {
            let wz = min_z + gz as i32;
            for gx in 0..size {
                let wx = min_x + gx as i32;
                let own = wx >= own_min_x
                    && wx < own_min_x + CHUNK_SIZE as i32
                    && wz >= own_min_z
                    && wz < own_min_z + CHUNK_SIZE as i32;
                let candidate = if own {
                    let col = (wx - own_min_x) as usize + CHUNK_SIZE * (wz - own_min_z) as usize;
                    let sample = &own_samples[col];
                    let idx = gx + size * gz;
                    heights[idx] = sample.height as i32;
                    candidate_from_sample(wx, wz, sample)
                } else {
                    candidate_at(wx, wz, terrain)
                };
                candidates.push(candidate);
            }
        }

        Self {
            min_x,
            min_z,
            size,
            heights,
            candidates,
        }
    }

    #[inline]
    fn idx(&self, x: i32, z: i32) -> usize {
        (x - self.min_x) as usize + self.size * (z - self.min_z) as usize
    }

    #[inline]
    fn height(&mut self, x: i32, z: i32, terrain: &crate::terrain::TerrainGenerator) -> i32 {
        let idx = self.idx(x, z);
        let cached = self.heights[idx];
        if cached != i32::MIN {
            return cached;
        }
        // Own-column samples are always already cached above; this path is for
        // the padded margin around trees that actually get placed.
        let h = terrain.sample(x, z).height as i32;
        self.heights[idx] = h;
        h
    }

    #[inline]
    fn candidate(&self, x: i32, z: i32) -> Option<(TreeKind, i32, u32)> {
        self.candidates[self.idx(x, z)]
    }
}

fn can_place_tree(world_x: i32, world_z: i32, kind: TreeKind, cache: &GenCache) -> bool {
    let my_spec = tree_spec(kind);
    let my_hash = hash2(world_x, world_z);
    let scan = my_spec.spacing.max(TREE_MARGIN);

    for nx in (world_x - scan)..=(world_x + scan) {
        for nz in (world_z - scan)..=(world_z + scan) {
            if nx == world_x && nz == world_z {
                continue;
            }
            let dx = nx - world_x;
            let dz = nz - world_z;
            let dist2 = dx * dx + dz * dz;
            if dist2 > scan * scan {
                continue;
            }

            if let Some((other_kind, _other_h, other_hash)) = cache.candidate(nx, nz) {
                let other_spacing = tree_spec(other_kind).spacing;
                let separation = my_spec.spacing.max(other_spacing);
                if dist2 <= separation * separation && other_hash < my_hash {
                    return false;
                }
            }
        }
    }

    true
}

#[inline]
fn place_if_air(
    blocks: &mut [BlockType],
    height_map: &mut [u16],
    chunk_x: i32,
    chunk_z: i32,
    world_x: i32,
    y: i32,
    world_z: i32,
    block: BlockType,
) {
    if y < 0 || y >= CHUNK_HEIGHT as i32 {
        return;
    }
    let min_x = chunk_x * CHUNK_SIZE as i32;
    let min_z = chunk_z * CHUNK_SIZE as i32;
    let max_x = min_x + CHUNK_SIZE as i32;
    let max_z = min_z + CHUNK_SIZE as i32;
    if world_x < min_x || world_x >= max_x || world_z < min_z || world_z >= max_z {
        return;
    }
    let lx = (world_x - min_x) as usize;
    let lz = (world_z - min_z) as usize;
    let pos = idx(lx, y as usize, lz);
    if blocks[pos] == BlockType::Air {
        blocks[pos] = block;
        // Keep height_map exact for every placed block (including canopy
        // leaves that hang into this chunk from a neighbour's trunk). The
        // mesher and frustum culling rely on this being a true upper bound.
        let col = column_idx(lx, lz);
        if y as u16 > height_map[col] {
            height_map[col] = y as u16;
        }
    }
}

#[inline]
fn fill_canopy(
    blocks: &mut [BlockType],
    height_map: &mut [u16],
    chunk_x: i32,
    chunk_z: i32,
    center_x: i32,
    base_y: i32,
    center_z: i32,
    radius: i32,
    leaves: BlockType,
    hard_cut_corners: bool,
) {
    for dx in -radius..=radius {
        for dz in -radius..=radius {
            let dist = dx * dx + dz * dz;
            if dist > radius * radius + 1 {
                continue;
            }
            if hard_cut_corners && dx.abs() == radius && dz.abs() == radius {
                continue;
            }
            // Sparsify only the outermost rim. This gives the canopy an organic stepped
            // silhouette while keeping its inner volume dense and Minecraft-like.
            if radius >= 2 && dist >= radius * radius - 1 {
                let h = hash2(center_x + dx + base_y * 17, center_z + dz - base_y * 13);
                if h % 7 == 0 {
                    continue;
                }
            }
            place_if_air(blocks, height_map, chunk_x, chunk_z, center_x + dx, base_y, center_z + dz, leaves);
        }
    }
}

fn place_tree(
    kind: TreeKind,
    chunk_x: i32,
    chunk_z: i32,
    blocks: &mut [BlockType],
    height_map: &mut [u16],
    world_x: i32,
    ground_y: i32,
    world_z: i32,
) {
    let spec = tree_spec(kind);
    let base = ground_y + 1;

    match kind {
        TreeKind::OakSmall | TreeKind::OakRound | TreeKind::OakTall => {
            for y in base..base + spec.height {
                place_if_air(blocks, height_map, chunk_x, chunk_z, world_x, y, world_z, spec.log);
            }
            // The canopy is built around the actual top log, with a leaf cap above it.
            // The previous version ended the canopy one block too low, leaving the trunk
            // visibly sticking out of the crown on most oak variants.
            let top = base + spec.height - 1;
            let top_radius = match kind {
                TreeKind::OakTall => 2,
                TreeKind::OakRound => 2,
                TreeKind::OakSmall => 1,
                _ => 1,
            };
            fill_canopy(blocks, height_map, chunk_x, chunk_z, world_x, top - 2, world_z, 2, spec.leaves, true);
            fill_canopy(blocks, height_map, chunk_x, chunk_z, world_x, top - 1, world_z, 2, spec.leaves, true);
            fill_canopy(blocks, height_map, chunk_x, chunk_z, world_x, top, world_z, top_radius.min(MAX_CANOPY_RADIUS), spec.leaves, true);
            place_if_air(blocks, height_map, chunk_x, chunk_z, world_x, top + 1, world_z, spec.leaves);
        }
        TreeKind::BirchRound | TreeKind::BirchTall => {
            for y in base..base + spec.height {
                place_if_air(blocks, height_map, chunk_x, chunk_z, world_x, y, world_z, spec.log);
            }
            let top = base + spec.height - 1;
            let bottom_r = if matches!(kind, TreeKind::BirchTall) { 1 } else { 2 };
            fill_canopy(blocks, height_map, chunk_x, chunk_z, world_x, top - 1, world_z, bottom_r, spec.leaves, true);
            fill_canopy(blocks, height_map, chunk_x, chunk_z, world_x, top, world_z, 1, spec.leaves, true);
            place_if_air(blocks, height_map, chunk_x, chunk_z, world_x, top + 1, world_z, spec.leaves);
            if matches!(kind, TreeKind::BirchTall) {
                place_if_air(blocks, height_map, chunk_x, chunk_z, world_x + 1, top - 1, world_z, spec.leaves);
                place_if_air(blocks, height_map, chunk_x, chunk_z, world_x - 1, top - 2, world_z, spec.leaves);
            }
        }
        TreeKind::SpruceClassic | TreeKind::SpruceTall | TreeKind::SpruceSmall => {
            for y in base..base + spec.height {
                place_if_air(blocks, height_map, chunk_x, chunk_z, world_x, y, world_z, spec.log);
            }
            let top = base + spec.height - 1;
            let max_r = match kind {
                TreeKind::SpruceTall => 3,
                TreeKind::SpruceClassic => 2,
                TreeKind::SpruceSmall => 1,
                _ => 1,
            };
            for layer in 0..=max_r + 2 {
                let y = top - layer;
                if y < base + 1 { break; }
                // Keep a small leaf skirt around the terminal trunk block so the log
                // never sticks out of the spruce crown.
                let r = ((layer + 2) / 2).min(max_r);
                fill_canopy(blocks, height_map, chunk_x, chunk_z, world_x, y, world_z, r, spec.leaves, true);
            }
            place_if_air(blocks, height_map, chunk_x, chunk_z, world_x, top + 1, world_z, spec.leaves);
        }
        TreeKind::JungleTall | TreeKind::JungleWide => {
            for y in base..base + spec.height {
                place_if_air(blocks, height_map, chunk_x, chunk_z, world_x, y, world_z, spec.log);
            }
            let top = base + spec.height - 1;
            let r = if matches!(kind, TreeKind::JungleTall) { 3 } else { 2 };
            fill_canopy(blocks, height_map, chunk_x, chunk_z, world_x, top - 2, world_z, r, spec.leaves, true);
            fill_canopy(blocks, height_map, chunk_x, chunk_z, world_x, top - 1, world_z, r, spec.leaves, false);
            fill_canopy(blocks, height_map, chunk_x, chunk_z, world_x, top, world_z, 2, spec.leaves, true);
            place_if_air(blocks, height_map, chunk_x, chunk_z, world_x, top + 1, world_z, spec.leaves);
            if matches!(kind, TreeKind::JungleTall) {
                // Small hanging leaf clusters make tall jungle trees feel less uniform.
                for (dx, dz) in [(-3, 0), (3, 0), (0, -3), (0, 3)] {
                    place_if_air(blocks, height_map, chunk_x, chunk_z, world_x + dx, top - 2, world_z + dz, spec.leaves);
                    place_if_air(blocks, height_map, chunk_x, chunk_z, world_x + dx, top - 3, world_z + dz, spec.leaves);
                }
            }
        }
        TreeKind::AcaciaFlat | TreeKind::AcaciaTall => {
            for y in base..base + spec.height - 1 {
                place_if_air(blocks, height_map, chunk_x, chunk_z, world_x, y, world_z, spec.log);
            }
            let branch_y = base + spec.height - 2;
            let dir = if hash2(world_x, world_z) & 1 == 0 { 1 } else { -1 };
            place_if_air(blocks, height_map, chunk_x, chunk_z, world_x + dir, branch_y, world_z, spec.log);
            place_if_air(blocks, height_map, chunk_x, chunk_z, world_x + dir * 2, branch_y + 1, world_z, spec.log);
            place_if_air(blocks, height_map, chunk_x, chunk_z, world_x + dir * 3, branch_y + 1, world_z, spec.log);

            let canopy_x = world_x + dir * 2;
            let canopy_y = branch_y + 2;
            let r = if matches!(kind, TreeKind::AcaciaTall) { 2 } else { 1 };
            fill_canopy(blocks, height_map, chunk_x, chunk_z, canopy_x, canopy_y, world_z, r, spec.leaves, true);
            fill_canopy(blocks, height_map, chunk_x, chunk_z, canopy_x, canopy_y + 1, world_z, r.saturating_sub(1), spec.leaves, true);
        }
        TreeKind::DarkOakWide | TreeKind::DarkOakDense => {
            for dx in 0..2 {
                for dz in 0..2 {
                    for y in base..base + spec.height {
                        place_if_air(blocks, height_map, chunk_x, chunk_z, world_x + dx, y, world_z + dz, spec.log);
                    }
                }
            }
            let top = base + spec.height - 1;
            let r = if matches!(kind, TreeKind::DarkOakWide) { 3 } else { 2 };
            fill_canopy(blocks, height_map, chunk_x, chunk_z, world_x, top - 1, world_z, r, spec.leaves, false);
            fill_canopy(blocks, height_map, chunk_x, chunk_z, world_x + 1, top, world_z + 1, r, spec.leaves, false);
            fill_canopy(blocks, height_map, chunk_x, chunk_z, world_x, top + 1, world_z, r.saturating_sub(1), spec.leaves, true);
        }
    }

}

pub fn decorate_chunk(
    chunk_x: i32,
    chunk_z: i32,
    blocks: &mut [BlockType],
    height_map: &mut [u16],
    terrain: &crate::terrain::TerrainGenerator,
    own_samples: &[crate::terrain::TerrainSample],
) {

    let min_x = chunk_x * CHUNK_SIZE as i32;
    let min_z = chunk_z * CHUNK_SIZE as i32;
    let max_x = min_x + CHUNK_SIZE as i32 - 1;
    let max_z = min_z + CHUNK_SIZE as i32 - 1;

    let mut cache = GenCache::build(chunk_x, chunk_z, terrain, own_samples);

    for tx in (min_x - TREE_MARGIN)..=(max_x + TREE_MARGIN) {
        for tz in (min_z - TREE_MARGIN)..=(max_z + TREE_MARGIN) {
            let Some((kind, h, _hash)) = cache.candidate(tx, tz) else {
                continue;
            };

            if !can_place_tree(tx, tz, kind, &cache) {
                continue;
            }

            let mut min_h = h;
            let mut max_h = h;
            for ox in -2..=2 {
                for oz in -2..=2 {
                    let nh = cache.height(tx + ox, tz + oz, terrain);
                    min_h = min_h.min(nh);
                    max_h = max_h.max(nh);
                }
            }
            if max_h - min_h > 3 {
                continue;
            }

            place_tree(kind, chunk_x, chunk_z, blocks, height_map, tx, h, tz);
        }
    }
}
