use glam::Vec3;

use crate::blocks;
use crate::chunk::{BlockType, CHUNK_HEIGHT, CHUNK_SIZE};
use crate::world::World;

#[inline]
fn opaque(block: BlockType) -> bool {
    block != BlockType::Air && !blocks::definition(block).transparent
}

/// Camera-local air-space visibility mask.
///
/// When the camera is inside a genuinely enclosed air pocket (for example a small
/// room or sealed cave), only faces adjacent to the camera-reachable air component
/// need to be in that chunk's GPU mesh. If the component touches the chunk boundary,
/// we return None because visibility may continue into neighboring chunks and the
/// local-only mask would be unsafe.
pub struct LocalAirVisibility {
    pub chunk_pos: (i32, i32),
    pub min_y: i32,
    pub height: usize,
    pub signature: u64,
    visible: Vec<u8>,
}

impl LocalAirVisibility {
    #[inline]
    fn index(height: usize, x: usize, y: usize, z: usize) -> usize {
        x + CHUNK_SIZE * (y + height * z)
    }

    #[inline]
    pub fn contains_local(&self, x: i32, y: i32, z: i32) -> bool {
        if x < 0 || x >= CHUNK_SIZE as i32 || z < 0 || z >= CHUNK_SIZE as i32 {
            return false;
        }
        let local_y = y - self.min_y;
        if local_y < 0 || local_y >= self.height as i32 {
            return false;
        }
        self.visible[Self::index(self.height, x as usize, local_y as usize, z as usize)] != 0
    }
}

/// Builds a visibility mask only when the camera is inside a small enclosed
/// air component of the current chunk. Outdoor/large air regions deliberately
/// fall back to the normal mesh so we never accidentally hide terrain in an
/// open world or across a chunk seam.
pub fn build_local_air_visibility(world: &World, camera: Vec3) -> Option<LocalAirVisibility> {
    let cx = camera.x.floor() as i32;
    let cy = camera.y.floor() as i32;
    let cz = camera.z.floor() as i32;
    if cy < 0 || cy >= CHUNK_HEIGHT as i32 {
        return None;
    }

    let chunk_pos = (
        (cx as f32 / CHUNK_SIZE as f32).floor() as i32,
        (cz as f32 / CHUNK_SIZE as f32).floor() as i32,
    );
    let chunk = world.chunks.get(&chunk_pos)?;

    let lx = cx.rem_euclid(CHUNK_SIZE as i32) as usize;
    let lz = cz.rem_euclid(CHUNK_SIZE as i32) as usize;

    let camera_block = chunk.get_block(lx as i32, cy, lz as i32);
    if opaque(camera_block) {
        return None;
    }

    let max_chunk_y = chunk.height_map.iter().copied().max().unwrap_or(0) as i32;
    let min_y = 0i32;
    let max_y = max_chunk_y.min((CHUNK_HEIGHT - 1) as i32);
    // The chunk's height_map only covers generated terrain. The player can be
    // above that height in open air, so there is no local voxel volume to flood-fill.
    if cy > max_y {
        return None;
    }
    let height = (max_y - min_y + 1).max(1) as usize;

    // A truly enclosed room/cavity is normally tiny. If the reachable component
    // becomes large or touches a chunk edge, fall back to the normal mesh rather
    // than spending excessive CPU time or risking cross-chunk visibility errors.
    const MAX_LOCAL_COMPONENT: usize = 4096;
    let total = CHUNK_SIZE * height * CHUNK_SIZE;
    let mut visited = vec![0u8; total];
    let mut queue = std::collections::VecDeque::<(usize, usize, usize)>::new();

    let start_y = (cy - min_y) as usize;
    let start_idx = LocalAirVisibility::index(height, lx, start_y, lz);
    visited[start_idx] = 1;
    queue.push_back((lx, start_y, lz));

    let mut touches_boundary = false;
    let mut component_size = 0usize;
    let mut signature = 0xcbf29ce484222325u64;

    const DIRS: [(i32, i32, i32); 6] = [
        (1, 0, 0), (-1, 0, 0),
        (0, 1, 0), (0, -1, 0),
        (0, 0, 1), (0, 0, -1),
    ];

    while let Some((x, y_local, z)) = queue.pop_front() {
        component_size += 1;
        let flat = LocalAirVisibility::index(height, x, y_local, z) as u64;
        // XOR is commutative, making the signature depend on the reachable cell set,
        // not on the BFS queue order or the camera's exact starting cell.
        signature ^= flat.wrapping_mul(0x9e3779b97f4a7c15);
        if component_size > MAX_LOCAL_COMPONENT {
            return None;
        }

        if x == 0 || x == CHUNK_SIZE - 1 || z == 0 || z == CHUNK_SIZE - 1
            || y_local == 0 || y_local + 1 == height
        {
            touches_boundary = true;
            break;
        }

        let y = y_local as i32 + min_y;
        for (dx, dy, dz) in DIRS {
            let nx = x as i32 + dx;
            let ny = y + dy;
            let nz = z as i32 + dz;
            if nx < 0 || nx >= CHUNK_SIZE as i32 || nz < 0 || nz >= CHUNK_SIZE as i32 {
                touches_boundary = true;
                continue;
            }
            if ny < min_y || ny > max_y {
                touches_boundary = true;
                continue;
            }

            let nxl = nx as usize;
            let nyl = (ny - min_y) as usize;
            let nzl = nz as usize;
            let idx = LocalAirVisibility::index(height, nxl, nyl, nzl);
            if visited[idx] != 0 {
                continue;
            }

            let block = chunk.get_block(nx, ny, nz);
            if opaque(block) {
                continue;
            }

            visited[idx] = 1;
            queue.push_back((nxl, nyl, nzl));
        }
    }

    if touches_boundary {
        return None;
    }

    Some(LocalAirVisibility {
        chunk_pos,
        min_y,
        height,
        signature,
        visible: visited,
    })
}
