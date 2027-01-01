use std::collections::{HashSet, VecDeque};

use glam::Vec3;
use rayon::prelude::*;

use crate::blocks;
use crate::chunk::{
    BlockType, Chunk, SectionMesh, ALL_FACE_BITS, CHUNK_HEIGHT, CHUNK_SIZE, SECTION_COUNT,
};
use crate::world::World;

/// Low-resolution voxel ray grid used as a cheap coarse occlusion/depth test.
/// Chunks traversed by any ray are kept, plus a one-chunk conservative border
/// so small distant chunks cannot fall between grid rays. When the camera is
/// inside a shaft/cave/room, almost every ray stops on the surrounding walls
/// and the rest of the render-distance ring is culled.
const RAYS_Y_MAX: u32 = 26;
const RAYS_Y_MIN: u32 = 16;
const MAX_RD: i32 = 16;
const MAX_WIDTH: i32 = 2 * MAX_RD + 1;
const MAX_BITS: usize = (MAX_WIDTH * MAX_WIDTH) as usize;
const WORDS: usize = (MAX_BITS + 63) / 64;

#[derive(Clone, Copy)]
struct ChunkBitset {
    words: [u64; WORDS],
    origin: (i32, i32),
    width: i32,
}

impl ChunkBitset {
    fn new(player_chunk: (i32, i32), rd: i32) -> Self {
        Self {
            words: [0; WORDS],
            origin: (player_chunk.0 - rd, player_chunk.1 - rd),
            width: 2 * rd + 1,
        }
    }

    #[inline]
    fn mark(&mut self, cx: i32, cz: i32) {
        let lx = cx - self.origin.0;
        let lz = cz - self.origin.1;
        if lx < 0 || lz < 0 || lx >= self.width || lz >= self.width {
            return;
        }
        let idx = (lx + lz * self.width) as usize;
        self.words[idx >> 6] |= 1u64 << (idx & 63);
    }

    #[inline]
    fn test(&self, cx: i32, cz: i32) -> bool {
        let lx = cx - self.origin.0;
        let lz = cz - self.origin.1;
        if lx < 0 || lz < 0 || lx >= self.width || lz >= self.width {
            return false;
        }
        let idx = (lx + lz * self.width) as usize;
        self.words[idx >> 6] & (1u64 << (idx & 63)) != 0
    }

    #[inline]
    fn merge(&mut self, other: &Self) {
        for (dst, src) in self.words.iter_mut().zip(other.words.iter()) {
            *dst |= *src;
        }
    }
}

#[inline]
fn initial_t(origin: f32, voxel: i32, dir: f32) -> f32 {
    if dir > 1e-8 {
        ((voxel + 1) as f32 - origin) / dir
    } else if dir < -1e-8 {
        (voxel as f32 - origin) / dir
    } else {
        f32::INFINITY
    }
}

#[inline]
fn axis_step(dir: f32) -> i32 {
    if dir > 1e-8 { 1 } else if dir < -1e-8 { -1 } else { 0 }
}

fn trace_ray(
    world: &World,
    origin: Vec3,
    dir: Vec3,
    max_dist: f32,
    player_chunk: (i32, i32),
    rd: i32,
    bits: &mut ChunkBitset,
) {
    if dir.length_squared() < 0.5 {
        return;
    }

    let mut voxel = [
        origin.x.floor() as i32,
        origin.y.floor() as i32,
        origin.z.floor() as i32,
    ];
    let step = [axis_step(dir.x), axis_step(dir.y), axis_step(dir.z)];
    let t_delta = [
        if step[0] != 0 { 1.0 / dir.x.abs() } else { f32::INFINITY },
        if step[1] != 0 { 1.0 / dir.y.abs() } else { f32::INFINITY },
        if step[2] != 0 { 1.0 / dir.z.abs() } else { f32::INFINITY },
    ];
    let mut t_max = [
        initial_t(origin.x, voxel[0], dir.x),
        initial_t(origin.y, voxel[1], dir.y),
        initial_t(origin.z, voxel[2], dir.z),
    ];

    bits.mark(player_chunk.0, player_chunk.1);
    let mut last_chunk = (voxel[0] >> 4, voxel[2] >> 4);
    let mut chunk: Option<&Chunk> = world.chunks.get(&last_chunk).map(|c| &**c);
    let mut t = 0.0f32;
    let max_chunk_dist_sq = (rd + 1) * (rd + 1);

    while t <= max_dist {
        let y = voxel[1];
        if y >= CHUNK_HEIGHT as i32 && step[1] >= 0 {
            break;
        }
        if y < 0 && step[1] <= 0 {
            break;
        }

        let cx = voxel[0] >> 4;
        let cz = voxel[2] >> 4;
        if (cx, cz) != last_chunk {
            last_chunk = (cx, cz);
            let dx = cx - player_chunk.0;
            let dz = cz - player_chunk.1;
            if dx * dx + dz * dz > max_chunk_dist_sq {
                break;
            }
            chunk = world.chunks.get(&last_chunk).map(|c| &**c);
        }

        let chunk_top = chunk.map(|c| c.max_height as i32).unwrap_or(-1);
        if y >= 0 && y < CHUNK_HEIGHT as i32 && y <= chunk_top {
            if let Some(c) = chunk {
                // Leaves/water are not solid occluders: rays keep travelling
                // through them and only mark the chunk where they finally hit
                // opaque terrain. Chunks the ray merely flies over (sky rays)
                // are intentionally not marked.
                let block = c.get_block(voxel[0] & 15, y, voxel[2] & 15);
                if block != BlockType::Air && !blocks::definition(block).transparent {
                    bits.mark(cx, cz);
                    break;
                }
            }
        }

        // Fast path: the ray is above every block in this chunk (or the chunk
        // isn't loaded). Jump straight to the next chunk boundary or to the
        // height where it could enter this chunk's terrain instead of walking
        // voxel-by-voxel through empty sky. This is the common case when
        // looking up/out from a hole or flying above the landscape.
        if y > chunk_top {
            let eps = 1.0e-5f32;
            let min_x = (cx * CHUNK_SIZE as i32) as f32;
            let max_x = min_x + CHUNK_SIZE as f32;
            let min_z = (cz * CHUNK_SIZE as i32) as f32;
            let max_z = min_z + CHUNK_SIZE as f32;
            let tx = if dir.x > eps {
                (max_x - origin.x) / dir.x
            } else if dir.x < -eps {
                (min_x - origin.x) / dir.x
            } else {
                f32::INFINITY
            };
            let tz = if dir.z > eps {
                (max_z - origin.z) / dir.z
            } else if dir.z < -eps {
                (min_z - origin.z) / dir.z
            } else {
                f32::INFINITY
            };
            let ty = if dir.y < -eps {
                ((chunk_top + 1) as f32 - origin.y) / dir.y
            } else {
                f32::INFINITY
            };
            let mut t_skip = tx.min(tz).min(ty);
            if !t_skip.is_finite() {
                // Straight up above this chunk's highest block: nothing can be hit.
                break;
            }
            if t_skip <= t + eps {
                t_skip = t + 1.0e-4;
            }
            if t_skip > max_dist {
                break;
            }
            t = t_skip + 1.0e-4;
            voxel = [
                (origin.x + dir.x * t).floor() as i32,
                (origin.y + dir.y * t).floor() as i32,
                (origin.z + dir.z * t).floor() as i32,
            ];
            t_max = [
                initial_t(origin.x, voxel[0], dir.x),
                initial_t(origin.y, voxel[1], dir.y),
                initial_t(origin.z, voxel[2], dir.z),
            ];
            continue;
        }

        let axis = if t_max[0] <= t_max[1] && t_max[0] <= t_max[2] {
            0
        } else if t_max[1] <= t_max[2] {
            1
        } else {
            2
        };
        let next_t = t_max[axis];
        if next_t > max_dist {
            break;
        }
        t = next_t;
        voxel[axis] += step[axis];
        t_max[axis] += t_delta[axis];
    }
}

/// Returns the set of chunk columns that receive at least one ray passing
/// through their airspace before an opaque block, expanded by one chunk.
pub fn build_ray_visible_chunks(
    world: &World,
    eye: Vec3,
    inv_view_proj: glam::Mat4,
    player_chunk: (i32, i32),
    render_distance: i32,
    aspect: f32,
    far_plane: f32,
    pool: &rayon::ThreadPool,
) -> Option<HashSet<(i32, i32)>> {
    let rd = render_distance.clamp(1, MAX_RD);
    if rd <= 1 {
        return None;
    }
    // If the camera is inside a solid block (e.g. spectator no-clipping through
    // a mountain), every ray would stop immediately and hide the surrounding
    // world. Fall back to the normal frustum path instead.
    let eye_cell = [
        eye.x.floor() as i32,
        eye.y.floor() as i32,
        eye.z.floor() as i32,
    ];
    if eye_cell[1] >= 0 && eye_cell[1] < CHUNK_HEIGHT as i32 {
        let eye_chunk = (eye_cell[0] >> 4, eye_cell[2] >> 4);
        if let Some(chunk) = world.chunks.get(&eye_chunk) {
            let block = chunk.get_block(
                eye_cell[0] & 15,
                eye_cell[1],
                eye_cell[2] & 15,
            );
            if block != BlockType::Air && !blocks::definition(block).transparent {
                return None;
            }
        }
    }
    // Scale ray count with render distance: angular spacing stays below the
    // one-chunk conservative dilation margin while keeping the CPU cost low.
    let rays_y = ((rd * 2) as u32).clamp(RAYS_Y_MIN, RAYS_Y_MAX);
    let rays_x = ((rays_y as f32 * aspect.clamp(0.5, 4.0)).round() as u32).clamp(16, 128);
    let max_dist = far_plane.max(32.0);

    let bits = pool.install(|| {
        (0..rays_y)
            .into_par_iter()
            .fold(
                || {
                    let mut b = ChunkBitset::new(player_chunk, rd);
                    b.mark(player_chunk.0, player_chunk.1);
                    b
                },
                |mut local, gy| {
                    let ndc_y = 1.0 - 2.0 * (gy as f32 + 0.5) / rays_y as f32;
                    for gx in 0..rays_x {
                        let ndc_x = 2.0 * (gx as f32 + 0.5) / rays_x as f32 - 1.0;
                        let near = inv_view_proj.project_point3(Vec3::new(ndc_x, ndc_y, 0.0));
                        let far = inv_view_proj.project_point3(Vec3::new(ndc_x, ndc_y, 1.0));
                        let dir = (far - near).normalize_or_zero();
                        trace_ray(world, eye, dir, max_dist, player_chunk, rd, &mut local);
                    }
                    local
                },
            )
            .reduce(
                || {
                    let mut b = ChunkBitset::new(player_chunk, rd);
                    b.mark(player_chunk.0, player_chunk.1);
                    b
                },
                |mut a, b| {
                    a.merge(&b);
                    a
                },
            )
    });

    let mut visible = HashSet::with_capacity(64);
    for dz in -rd..=rd {
        for dx in -rd..=rd {
            let cx = player_chunk.0 + dx;
            let cz = player_chunk.1 + dz;
            if bits.test(cx, cz) {
                for oz in -1..=1 {
                    for ox in -1..=1 {
                        visible.insert((cx + ox, cz + oz));
                    }
                }
            }
        }
    }
    Some(visible)
}


#[inline]
pub fn nearest_aabb_distance_sq(eye: Vec3, min: Vec3, max: Vec3) -> f32 {
    let dx = (min.x - eye.x).max(0.0).max(eye.x - max.x);
    let dy = (min.y - eye.y).max(0.0).max(eye.y - max.y);
    let dz = (min.z - eye.z).max(0.0).max(eye.z - max.z);
    dx * dx + dy * dy + dz * dz
}

/// Conservative face-bucket mask for a section AABB. A face direction is
/// skipped only when the camera is strictly beyond the opposite side of the
/// AABB, so the face can only be back-facing over the whole section.
#[inline]
pub fn face_bucket_mask(eye: Vec3, min: Vec3, max: Vec3) -> u8 {
    let mut mask = 0b0011_1111u8;
    if eye.x > max.x {
        mask &= !(1 << 1);
    } else if eye.x < min.x {
        mask &= !(1 << 0);
    }
    if eye.y > max.y {
        mask &= !(1 << 3);
    } else if eye.y < min.y {
        mask &= !(1 << 2);
    }
    if eye.z > max.z {
        mask &= !(1 << 5);
    } else if eye.z < min.z {
        mask &= !(1 << 4);
    }
    mask
}

pub type SectionKey = (i32, i32, u8);

#[inline]
fn section_across(key: SectionKey, face: usize) -> Option<SectionKey> {
    let (cx, cz, sy) = key;
    match face {
        0 => Some((cx + 1, cz, sy)),
        1 => Some((cx - 1, cz, sy)),
        2 => Some((cx, cz, sy + 1)),
        3 => sy.checked_sub(1).map(|y| (cx, cz, y)),
        4 => Some((cx, cz + 1, sy)),
        _ => Some((cx, cz - 1, sy)),
    }
}

/// Dense bitset of visible 16x16x16 sections inside a finite box around the
/// camera. Dense storage avoids tens of thousands of SipHash allocations per
/// flood fill while streaming.
pub struct SectionVisibility {
    min_cx: i32,
    min_cz: i32,
    nx: usize,
    nz: usize,
    bits: Vec<u64>,
}

impl SectionVisibility {
    #[inline]
    pub fn contains(&self, section: SectionKey) -> bool {
        let (cx, cz, sy) = section;
        if sy as usize >= SECTION_COUNT {
            return false;
        }
        let ix = cx - self.min_cx;
        let iz = cz - self.min_cz;
        if ix < 0 || iz < 0 || ix as usize >= self.nx || iz as usize >= self.nz {
            return false;
        }
        let idx = (sy as usize * self.nz + iz as usize) * self.nx + ix as usize;
        self.bits[idx >> 6] & (1u64 << (idx & 63)) != 0
    }

    #[inline]
    fn set(&mut self, ix: usize, iz: usize, sy: usize) {
        let idx = (sy * self.nz + iz) * self.nx + ix;
        self.bits[idx >> 6] |= 1u64 << (idx & 63);
    }
}

/// Owned connectivity snapshot that can be moved to a worker thread. Sections
/// without full-detail mesh metadata are treated as fully open, which is
/// conservative (shows more geometry, never punches holes while streaming).
pub struct CaveSnapshot {
    camera_section: SectionKey,
    camera_in_opaque: bool,
    bounds: (i32, i32, i32, i32),
    nx: usize,
    nz: usize,
    connectivity: Vec<u64>,
}

impl CaveSnapshot {
    pub fn new(
        camera_section: SectionKey,
        camera_in_opaque: bool,
        bounds: (i32, i32, i32, i32),
    ) -> Self {
        let nx = (bounds.1 - bounds.0 + 1).max(0) as usize;
        let nz = (bounds.3 - bounds.2 + 1).max(0) as usize;
        Self {
            camera_section,
            camera_in_opaque,
            bounds,
            nx,
            nz,
            connectivity: vec![ALL_FACE_BITS; nx * nz * SECTION_COUNT],
        }
    }

    #[inline]
    pub fn contains_chunk(&self, cx: i32, cz: i32) -> bool {
        cx >= self.bounds.0
            && cx <= self.bounds.1
            && cz >= self.bounds.2
            && cz <= self.bounds.3
    }

    pub fn set_chunk(&mut self, cx: i32, cz: i32, sections: &[SectionMesh]) {
        if !self.contains_chunk(cx, cz) || sections.len() != SECTION_COUNT {
            return;
        }
        let ix = (cx - self.bounds.0) as usize;
        let iz = (cz - self.bounds.2) as usize;
        for (sy, section) in sections.iter().enumerate() {
            let idx = (sy * self.nz + iz) * self.nx + ix;
            self.connectivity[idx] = section.connectivity;
        }
    }

    #[inline]
    fn connectivity_at(&self, cx: i32, cz: i32, sy: u8) -> Option<u64> {
        if !self.contains_chunk(cx, cz) || sy as usize >= SECTION_COUNT {
            return None;
        }
        let ix = (cx - self.bounds.0) as usize;
        let iz = (cz - self.bounds.2) as usize;
        let idx = (sy as usize * self.nz + iz) * self.nx + ix;
        Some(self.connectivity[idx])
    }

    pub fn build(&self) -> Option<SectionVisibility> {
        build_reachable_sections(
            self.camera_section,
            self.camera_in_opaque,
            self.bounds,
            |cx, cz, sy| self.connectivity_at(cx, cz, sy),
        )
    }
}

/// Sodium-style section visibility graph shared by cave and enclosed-air
/// culling. Connections are 6x6 face-to-face air bitsets per section. The
/// flood starts at the camera section and marks both air-accessible sections
/// and neighbouring wall sections (which can contain visible cave geometry).
/// Returns None for cameras outside the vertical world, signalling a
/// conservative fallback to all frustum-visible sections.
pub fn build_reachable_sections<F>(
    camera_section: SectionKey,
    camera_in_opaque: bool,
    bounds: (i32, i32, i32, i32),
    mut connectivity: F,
) -> Option<SectionVisibility>
where
    F: FnMut(i32, i32, u8) -> Option<u64>,
{
    let (min_cx, max_cx, min_cz, max_cz) = bounds;
    let nx = (max_cx - min_cx + 1).max(0) as usize;
    let nz = (max_cz - min_cz + 1).max(0) as usize;
    let in_bounds = |section: SectionKey| {
        section.0 >= min_cx
            && section.0 <= max_cx
            && section.1 >= min_cz
            && section.1 <= max_cz
            && (section.2 as usize) < SECTION_COUNT
    };
    let local = |section: SectionKey| -> Option<(usize, usize, usize)> {
        if !in_bounds(section) {
            return None;
        }
        Some((
            (section.0 - min_cx) as usize,
            (section.1 - min_cz) as usize,
            section.2 as usize,
        ))
    };
    if camera_in_opaque || nx == 0 || nz == 0 || !in_bounds(camera_section) {
        return None;
    }
    connectivity(camera_section.0, camera_section.1, camera_section.2)?;

    let section_count = nx * nz * SECTION_COUNT;
    let mut visible = SectionVisibility {
        min_cx,
        min_cz,
        nx,
        nz,
        bits: vec![0u64; (section_count + 63) / 64],
    };
    // One visited bit per (section, entry-face) flood state.
    let mut seen = vec![0u64; (section_count * 6 + 63) / 64];
    let mut queue: VecDeque<(SectionKey, u8)> = VecDeque::new();
    for face in 0..6u8 {
        let Some((ix, iz, sy)) = local(camera_section) else {
            continue;
        };
        let node = ((sy * nz + iz) * nx + ix) * 6 + face as usize;
        seen[node >> 6] |= 1u64 << (node & 63);
        queue.push_back((camera_section, face));
    }
    while let Some((section, entry)) = queue.pop_front() {
        let Some((ix, iz, sy)) = local(section) else {
            continue;
        };
        visible.set(ix, iz, sy);
        let Some(conn) = connectivity(section.0, section.1, section.2) else {
            continue;
        };
        let row = (conn >> (entry as u32 * 6)) & 63;
        for exit in 0..6u8 {
            if row & (1 << exit) == 0 {
                continue;
            }
            let Some(neighbor) = section_across(section, exit as usize) else {
                continue;
            };
            let Some((nix, niz, nsy)) = local(neighbor) else {
                continue;
            };
            // Geometry across the air boundary (cave walls) is visible even when
            // the neighbour section contains no air of its own.
            visible.set(nix, niz, nsy);
            let neighbor_entry = exit ^ 1;
            let Some(nconn) = connectivity(neighbor.0, neighbor.1, neighbor.2) else {
                continue;
            };
            if ((nconn >> (neighbor_entry as u32 * 6)) & 63) == 0 {
                continue;
            }
            let node = ((nsy * nz + niz) * nx + nix) * 6 + neighbor_entry as usize;
            let word = node >> 6;
            let bit = 1u64 << (node & 63);
            if seen[word] & bit == 0 {
                seen[word] |= bit;
                queue.push_back((neighbor, neighbor_entry));
            }
        }
    }
    Some(visible)
}


