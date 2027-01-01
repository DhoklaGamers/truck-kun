use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use crate::chunk::{Chunk, NeighborChunks, CHUNK_SIZE, CHUNK_HEIGHT, BlockType};

pub struct World {
    pub chunks: HashMap<(i32, i32), Arc<Chunk>>,
    pub render_distance: i32,
}

impl World {
    pub fn new(render_distance: i32) -> Self {
        Self {
            chunks: HashMap::new(),
            render_distance,
        }
    }

    /// Cheap Arc snapshots of the four face-adjacent chunks. Used by both the
    /// synchronous edit remesh and background workers so the mesher can cull
    /// faces against real neighbour blocks without cloning chunk data.
    pub fn neighbor_chunks(&self, pos: (i32, i32)) -> NeighborChunks {
        NeighborChunks {
            around: std::array::from_fn(|i| {
                let dx = (i % 3) as i32 - 1;
                let dz = (i / 3) as i32 - 1;
                if dx == 0 && dz == 0 {
                    None
                } else {
                    self.chunks.get(&(pos.0 + dx, pos.1 + dz)).cloned()
                }
            }),
        }
    }

    pub fn update(
        &mut self,
        player_x: f32,
        player_z: f32,
        loading_chunks: &HashSet<(i32, i32)>,
    ) -> (Vec<(i32, i32)>, Vec<(i32, i32)>, Vec<(i32, i32)>) {
        let current_chunk_x = (player_x / CHUNK_SIZE as f32).floor() as i32;
        let current_chunk_z = (player_z / CHUNK_SIZE as f32).floor() as i32;

        let mut to_load = Vec::new();
        let mut chunks_in_range = HashSet::new();
        let r_sq = self.render_distance * self.render_distance;

        // 1. Find chunks in the circular radius that need loading
        for cx in (current_chunk_x - self.render_distance)..=(current_chunk_x + self.render_distance) {
            for cz in (current_chunk_z - self.render_distance)..=(current_chunk_z + self.render_distance) {
                let dx = cx - current_chunk_x;
                let dz = cz - current_chunk_z;

                if dx * dx + dz * dz <= r_sq {
                    chunks_in_range.insert((cx, cz));

                    // If we don't have it yet and aren't already loading it, queue it up
                    if !self.chunks.contains_key(&(cx, cz)) && !loading_chunks.contains(&(cx, cz)) {
                        to_load.push((cx, cz));
                    }
                }
            }
        }

        // 2. Report chunks that fell outside the render circle, plus the ones
        // that are currently inside it (so a chunk whose unload fade started can
        // have its removal cancelled if the player walks back into range).
        // Out-of-range chunks stay alive briefly for a smooth dissolve before
        // their CPU/GPU resources are freed.
        let mut removed = Vec::new();
        let mut in_range = Vec::new();
        for &pos in self.chunks.keys() {
            if chunks_in_range.contains(&pos) {
                in_range.push(pos);
            } else {
                removed.push(pos);
            }
        }

        // Nearest-first so the worker pool fills in the area around the player
        // before far edge-of-view chunks, which is the order the player will
        // actually notice missing terrain in.
        to_load.sort_by_key(|&(cx, cz)| {
            let dx = cx - current_chunk_x;
            let dz = cz - current_chunk_z;
            dx * dx + dz * dz
        });

        (to_load, removed, in_range)
    }

    pub fn set_block(&mut self, x: i32, y: i32, z: i32, block: BlockType) -> Option<[i32; 2]> {
        if y < 0 || y >= crate::chunk::CHUNK_HEIGHT as i32 {
            return None;
        }

        let cx = (x as f32 / CHUNK_SIZE as f32).floor() as i32;
        let cz = (z as f32 / CHUNK_SIZE as f32).floor() as i32;
        let local_x = x.rem_euclid(CHUNK_SIZE as i32) as usize;
        let local_z = z.rem_euclid(CHUNK_SIZE as i32) as usize;
        let key = (cx, cz);

        // Copy-on-write: if a background worker still holds an Arc snapshot of
        // this chunk it keeps the old copy for meshing; our edit gets a fresh
        // chunk with a bumped revision so stale worker results are rejected.
        let chunk = Arc::make_mut(self.chunks.get_mut(&key)?);
        chunk.blocks[local_x + CHUNK_SIZE * (y as usize + crate::chunk::CHUNK_HEIGHT * local_z)] = block;
        chunk.revision = chunk.revision.wrapping_add(1);

        let column = local_x + CHUNK_SIZE * local_z;
        let mut top = chunk.height_map[column] as i32;
        if block != BlockType::Air && y > top {
            top = y;
        } else if block == BlockType::Air && y == top {
            top = 0;
            for yy in (0..=y).rev() {
                if chunk.get_block(local_x as i32, yy, local_z as i32) != BlockType::Air {
                    top = yy;
                    break;
                }
            }
        }
        chunk.height_map[column] = top.clamp(0, CHUNK_HEIGHT as i32 - 1) as u16;
        chunk.max_height = chunk.height_map.iter().copied().max().unwrap_or(0);
        Some([cx, cz])
    }

    pub fn affected_chunk_positions(&self, x: i32, z: i32) -> Vec<(i32, i32)> {
        let cx = (x as f32 / CHUNK_SIZE as f32).floor() as i32;
        let cz = (z as f32 / CHUNK_SIZE as f32).floor() as i32;
        let lx = x.rem_euclid(CHUNK_SIZE as i32);
        let lz = z.rem_euclid(CHUNK_SIZE as i32);

        // Corner edits also change AO in the diagonal neighbour, so the
        // affected set includes diagonals whenever both border flags are set.
        let mut result = vec![(cx, cz)];
        let x0 = lx == 0;
        let x1 = lx == CHUNK_SIZE as i32 - 1;
        let z0 = lz == 0;
        let z1 = lz == CHUNK_SIZE as i32 - 1;
        if x0 { result.push((cx - 1, cz)); }
        if x1 { result.push((cx + 1, cz)); }
        if z0 { result.push((cx, cz - 1)); }
        if z1 { result.push((cx, cz + 1)); }
        if x0 && z0 { result.push((cx - 1, cz - 1)); }
        if x0 && z1 { result.push((cx - 1, cz + 1)); }
        if x1 && z0 { result.push((cx + 1, cz - 1)); }
        if x1 && z1 { result.push((cx + 1, cz + 1)); }
        result
    }

    pub fn get_block(&self, x: i32, y: i32, z: i32) -> BlockType {
        let cx = (x as f32 / CHUNK_SIZE as f32).floor() as i32;
        let cz = (z as f32 / CHUNK_SIZE as f32).floor() as i32;

        let local_x = x.rem_euclid(CHUNK_SIZE as i32);
        let local_z = z.rem_euclid(CHUNK_SIZE as i32);

        if let Some(chunk) = self.chunks.get(&(cx, cz)) {
            chunk.get_block(local_x, y, local_z)
        } else {
            BlockType::Air
        }
    }
}
