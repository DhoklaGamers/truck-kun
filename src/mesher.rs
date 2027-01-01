use crate::chunk::{
    index, BlockType, Chunk, ChunkMesh, IndexRange, Neighbors, PackedVertex, SectionMesh,
    CHUNK_HEIGHT, CHUNK_SIZE, SECTION_COUNT, SECTION_SIZE,
};
use crate::chunk::neighbor_slot;

pub const ALL_FACE_BITS: u64 = (1u64 << 36) - 1;
const DIRS: [[i32; 3]; 6] = [
    [1, 0, 0],
    [-1, 0, 0],
    [0, 1, 0],
    [0, -1, 0],
    [0, 0, 1],
    [0, 0, -1],
];
const TANGENT_AXES: [[usize; 2]; 6] = [[2, 1], [2, 1], [0, 2], [0, 2], [0, 1], [0, 1]];
const CORNER_OFFSETS: [[[i32; 3]; 4]; 6] = [
    [[0, 0, 0], [0, 1, 0], [0, 1, 1], [0, 0, 1]],
    [[0, 0, 1], [0, 1, 1], [0, 1, 0], [0, 0, 0]],
    [[0, 0, 0], [0, 0, 1], [1, 0, 1], [1, 0, 0]],
    [[0, 0, 1], [0, 0, 0], [1, 0, 0], [1, 0, 1]],
    [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]],
    [[1, 0, 0], [0, 0, 0], [0, 1, 0], [1, 1, 0]],
];

#[inline]
fn is_opaque(block: BlockType) -> bool {
    crate::blocks::is_opaque(block)
}

/// Face visibility with smart foliage/fluid culling. Opaque faces stay visible
/// behind transparent blocks; identical cutout/fluid neighbours hide their
/// shared internal face.
#[inline]
fn face_visible(block: BlockType, neighbor: BlockType) -> bool {
    if neighbor == BlockType::Air {
        true
    } else if is_opaque(neighbor) {
        false
    } else {
        neighbor != block
    }
}

struct Halo<'a> {
    center: &'a Chunk,
    around: [Option<&'a Chunk>; 9],
}

impl<'a> Halo<'a> {
    fn new(chunk: &'a Chunk, neighbors: &Neighbors<'a>) -> Self {
        Self { center: chunk, around: neighbors.around }
    }

    #[inline]
    fn get(&self, x: i32, y: i32, z: i32) -> BlockType {
        if y < 0 || y >= CHUNK_HEIGHT as i32 {
            return BlockType::Air;
        }
        if (0..CHUNK_SIZE as i32).contains(&x) && (0..CHUNK_SIZE as i32).contains(&z) {
            return self.center.blocks[index(x as usize, y as usize, z as usize)];
        }
        let dx = if x < 0 { -1 } else if x >= CHUNK_SIZE as i32 { 1 } else { 0 };
        let dz = if z < 0 { -1 } else if z >= CHUNK_SIZE as i32 { 1 } else { 0 };
        let Some(neighbor) = self.around[neighbor_slot(dx, dz)] else {
            return BlockType::Air;
        };
        neighbor.blocks[index(x.rem_euclid(CHUNK_SIZE as i32) as usize, y as usize, z.rem_euclid(CHUNK_SIZE as i32) as usize)]
    }
}

#[inline]
fn corner_ao(halo: &Halo, bx: i32, by: i32, bz: i32, dir: usize, corner: usize) -> u32 {
    let n = DIRS[dir];
    let axes = TANGENT_AXES[dir];
    let (ua, va) = (axes[0], axes[1]);
    let off = CORNER_OFFSETS[dir][corner];
    let su = if off[ua] == 0 { -1 } else { 1 };
    let sv = if off[va] == 0 { -1 } else { 1 };
    let mut base = [bx + n[0], by + n[1], bz + n[2]];
    let mut s1 = base;
    s1[ua] += su;
    let mut s2 = base;
    s2[va] += sv;
    base[ua] += su;
    base[va] += sv;
    let side1 = is_opaque(halo.get(s1[0], s1[1], s1[2]));
    let side2 = is_opaque(halo.get(s2[0], s2[1], s2[2]));
    let corner_occ = is_opaque(halo.get(base[0], base[1], base[2]));
    if side1 && side2 {
        0
    } else {
        3 - (side1 as u32 + side2 as u32 + corner_occ as u32)
    }
}

#[inline]
fn cell_coord(dir: usize, slice: usize, u: usize, v: usize) -> (usize, usize, usize) {
    match dir {
        0 | 1 => (slice, v, u),
        2 | 3 => (u, slice, v),
        _ => (u, v, slice),
    }
}

const PASS_COUNT: usize = 3;

#[derive(Default)]
struct RawSection {
    vertices: Vec<PackedVertex>,
    // [pass * 6 + face direction]
    buckets: [Vec<u32>; PASS_COUNT * 6],
}

impl RawSection {
    fn new() -> Self {
        Self {
            vertices: Vec::new(),
            buckets: std::array::from_fn(|_| Vec::new()),
        }
    }

    fn emit_quad(
        &mut self,
        dir: usize,
        pass: usize,
        corners: [[u32; 3]; 4],
        aos: [u32; 4],
        tile: u32,
        flip_diagonal: bool,
    ) {
        let base = self.vertices.len() as u32;
        for i in 0..4 {
            self.vertices.push(PackedVertex::pack(
                corners[i][0], corners[i][1], corners[i][2], dir as u32, aos[i], tile,
            ));
        }
        let bucket = &mut self.buckets[pass * 6 + dir];
        if flip_diagonal {
            bucket.extend_from_slice(&[base + 1, base + 2, base + 3, base + 1, base + 3, base]);
        } else {
            bucket.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
    }
}

/// Returns `(any_opaque, any_air_like, any_non_air)` for one section.
/// `any_non_air` keeps cutout-only sections (e.g. a leaf canopy above the
/// highest log block) from being skipped by the full-detail mesher.
fn section_bounds_solid(chunk: &Chunk, sy: usize) -> (bool, bool, bool) {
    let y0 = sy * SECTION_SIZE;
    let mut any_air_like = false;
    let mut any_opaque = false;
    let mut any_non_air = false;
    for z in 0..CHUNK_SIZE {
        for x in 0..CHUNK_SIZE {
            for ly in 0..SECTION_SIZE {
                let b = chunk.blocks[index(x, y0 + ly, z)];
                if b != BlockType::Air {
                    any_non_air = true;
                }
                if is_opaque(b) {
                    any_opaque = true;
                } else {
                    any_air_like = true;
                }
                if any_air_like && any_opaque && any_non_air {
                    return (true, true, true);
                }
            }
        }
    }
    (any_opaque, any_air_like, any_non_air)
}

/// 6x6 air face-connectivity mask for a 16x16x16 section. Leaves/fluids are
/// treated as air-like so cutout foliage never hides a valid cave sight line.
fn section_connectivity(chunk: &Chunk, sy: usize) -> u64 {
    let (any_opaque, any_air_like, _) = section_bounds_solid(chunk, sy);
    if !any_air_like {
        return 0;
    }
    if !any_opaque {
        return ALL_FACE_BITS;
    }
    const N: usize = SECTION_SIZE * SECTION_SIZE * SECTION_SIZE;
    let y0 = sy * SECTION_SIZE;
    let air_like = |lx: usize, ly: usize, lz: usize| -> bool {
        !is_opaque(chunk.blocks[index(lx, y0 + ly, lz)])
    };
    let mut visited = [false; N];
    let mut queue = [0u16; N];
    let mut result = 0u64;
    for start in 0..N {
        if visited[start] {
            continue;
        }
        let (sx, sy_l, sz) = (start & 15, (start >> 4) & 15, start >> 8);
        if !air_like(sx, sy_l, sz) {
            continue;
        }
        let mut touched = 0u8;
        let mut head = 0usize;
        let mut tail = 1usize;
        queue[0] = start as u16;
        visited[start] = true;
        while head < tail {
            let idx = queue[head] as usize;
            head += 1;
            let (x, y, z) = (idx & 15, (idx >> 4) & 15, idx >> 8);
            if x == 0 { touched |= 1 << 1; }
            if x == 15 { touched |= 1 << 0; }
            if y == 0 { touched |= 1 << 3; }
            if y == 15 { touched |= 1 << 2; }
            if z == 0 { touched |= 1 << 5; }
            if z == 15 { touched |= 1 << 4; }
            let mut push = |nx: usize, ny: usize, nz: usize, q: &mut [u16; N], t: &mut usize| {
                let ni = nx + SECTION_SIZE * (ny + SECTION_SIZE * nz);
                if !visited[ni] && air_like(nx, ny, nz) {
                    visited[ni] = true;
                    q[*t] = ni as u16;
                    *t += 1;
                }
            };
            if x > 0 { push(x - 1, y, z, &mut queue, &mut tail); }
            if x < 15 { push(x + 1, y, z, &mut queue, &mut tail); }
            if y > 0 { push(x, y - 1, z, &mut queue, &mut tail); }
            if y < 15 { push(x, y + 1, z, &mut queue, &mut tail); }
            if z > 0 { push(x, y, z - 1, &mut queue, &mut tail); }
            if z < 15 { push(x, y, z + 1, &mut queue, &mut tail); }
        }
        let mut component = 0u64;
        for a in 0..6 {
            if touched & (1 << a) != 0 {
                for b in 0..6 {
                    if touched & (1 << b) != 0 {
                        component |= 1u64 << (a * 6 + b);
                    }
                }
            }
        }
        result |= component;
    }
    result
}

fn finalize_mesh(chunk: &Chunk, mut raws: Vec<RawSection>, compute_connectivity: bool) -> ChunkMesh {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let mut sections = Vec::with_capacity(SECTION_COUNT);
    for sy in 0..SECTION_COUNT {
        let raw = &mut raws[sy];
        let vertex_base = vertices.len() as u32;
        let mut ranges = [[IndexRange::default(); 6]; PASS_COUNT];
        let mut has_geometry = false;
        for pass in 0..PASS_COUNT {
            for dir in 0..6 {
                let bucket = &mut raw.buckets[pass * 6 + dir];
                let first = indices.len() as u32;
                for &i in bucket.iter() {
                    indices.push(i + vertex_base);
                }
                let count = bucket.len() as u32;
                if count != 0 {
                    has_geometry = true;
                }
                ranges[pass][dir] = IndexRange { first, count };
                bucket.clear();
            }
        }
        vertices.extend(raw.vertices.drain(..));
        let connectivity = if compute_connectivity {
            section_connectivity(chunk, sy)
        } else {
            0
        };
        sections.push(SectionMesh {
            ranges,
            connectivity,
            has_geometry,
        });
    }
    ChunkMesh { vertices, indices, sections }
}

pub fn generate_full_mesh(chunk: &Chunk, neighbors: &Neighbors) -> ChunkMesh {
    let halo = Halo::new(chunk, neighbors);
    let mut raws: Vec<RawSection> = (0..SECTION_COUNT).map(|_| RawSection::new()).collect();
    let mut mask = [0u32; SECTION_SIZE * SECTION_SIZE];

    for sy in 0..SECTION_COUNT {
        let section_y = sy * SECTION_SIZE;
        let (_, _, any_non_air) = section_bounds_solid(chunk, sy);
        if !any_non_air {
            continue;
        }
        let raw = &mut raws[sy];
        for dir in 0..6 {
            for slice in 0..SECTION_SIZE {
                mask.fill(0u32);
                for v in 0..SECTION_SIZE {
                    for u in 0..SECTION_SIZE {
                        let (x, ly, z) = cell_coord(dir, slice, u, v);
                        let gy = section_y + ly;
                        let block = chunk.blocks[index(x, gy, z)];
                        if block == BlockType::Air {
                            continue;
                        }
                        let nb = halo.get(x as i32 + DIRS[dir][0], gy as i32 + DIRS[dir][1], z as i32 + DIRS[dir][2]);
                        if !face_visible(block, nb) {
                            continue;
                        }
                        let tile = Chunk::tile_for(block, DIRS[dir]);
                        let pass = crate::blocks::render_layer(block) as usize;
                        let aos = [
                            corner_ao(&halo, x as i32, gy as i32, z as i32, dir, 0),
                            corner_ao(&halo, x as i32, gy as i32, z as i32, dir, 1),
                            corner_ao(&halo, x as i32, gy as i32, z as i32, dir, 2),
                            corner_ao(&halo, x as i32, gy as i32, z as i32, dir, 3),
                        ];
                        let ao_bits = aos[0] | (aos[1] << 2) | (aos[2] << 4) | (aos[3] << 6);
                        let key = tile | ((pass as u32) << 6) | (ao_bits << 7) | ((block as u32) << 15);
                        mask[u + SECTION_SIZE * v] = key + 1;
                    }
                }

                let mut v0 = 0usize;
                while v0 < SECTION_SIZE {
                    let mut u0 = 0usize;
                    while u0 < SECTION_SIZE {
                        let cell = mask[u0 + SECTION_SIZE * v0];
                        if cell == 0 {
                            u0 += 1;
                            continue;
                        }
                        let mut width = 1usize;
                        while u0 + width < SECTION_SIZE && mask[u0 + width + SECTION_SIZE * v0] == cell {
                            width += 1;
                        }
                        let mut height = 1usize;
                        'grow: while v0 + height < SECTION_SIZE {
                            for du in 0..width {
                                if mask[u0 + du + SECTION_SIZE * (v0 + height)] != cell {
                                    break 'grow;
                                }
                            }
                            height += 1;
                        }
                        for dv in 0..height {
                            for du in 0..width {
                                mask[u0 + du + SECTION_SIZE * (v0 + dv)] = 0;
                            }
                        }
                        let key = cell - 1;
                        let tile = key & 63;
                        let pass = ((key >> 6) & 1) as usize;
                        let ao_bits = (key >> 7) & 255;
                        let aos = [ao_bits & 3, (ao_bits >> 2) & 3, (ao_bits >> 4) & 3, (ao_bits >> 6) & 3];
                        let (x, y, z) = cell_coord(dir, slice, u0, v0);
                        let (x, y, z) = (x as u32, y as u32, z as u32);
                        let w = width as u32;
                        let h = height as u32;
                        let corners = match dir {
                            0 => [[x + 1, y, z], [x + 1, y + h, z], [x + 1, y + h, z + w], [x + 1, y, z + w]],
                            1 => [[x, y, z + w], [x, y + h, z + w], [x, y + h, z], [x, y, z]],
                            2 => [[x, y + 1, z], [x, y + 1, z + h], [x + w, y + 1, z + h], [x + w, y + 1, z]],
                            3 => [[x, y, z + h], [x, y, z], [x + w, y, z], [x + w, y, z + h]],
                            4 => [[x, y, z + 1], [x + w, y, z + 1], [x + w, y + h, z + 1], [x, y + h, z + 1]],
                            _ => [[x + w, y, z], [x, y, z], [x, y + h, z], [x + w, y + h, z]],
                        };
                        let flip = aos[0] + aos[2] > aos[1] + aos[3];
                        raw.emit_quad(dir, pass, corners, aos, tile, flip);
                        u0 += width;
                    }
                    v0 += 1;
                }
            }
        }
    }

    finalize_mesh(chunk, raws, true)
}

pub fn generate_lod_mesh(chunk: &Chunk, stride: usize, neighbors: &Neighbors) -> ChunkMesh {
    let stride = stride.max(2);
    let cells = (CHUNK_SIZE + stride - 1) / stride;
    let mut raws: Vec<RawSection> = (0..SECTION_COUNT).map(|_| RawSection::new()).collect();
    let skirt_depth = (stride * 4) as i32;

    #[derive(Clone, Copy, PartialEq, Eq)]
    struct Cell {
        top: i32,
        block: BlockType,
    }
    let mut coarse = vec![Cell { top: 1, block: BlockType::Grass }; cells * cells];
    for cz in 0..cells {
        for cx in 0..cells {
            let x0 = cx * stride;
            let z0 = cz * stride;
            let x1 = ((cx + 1) * stride).min(CHUNK_SIZE);
            let z1 = ((cz + 1) * stride).min(CHUNK_SIZE);
            let (top, block) = chunk.coarse_top(x0, z0, x1, z1);
            coarse[cx + cells * cz] = Cell { top, block };
        }
    }

    let neighbor_top = |cx: usize, cz: usize, dir: usize| -> i32 {
        let x0 = cx * stride;
        let z0 = cz * stride;
        let x1 = ((cx + 1) * stride).min(CHUNK_SIZE);
        let z1 = ((cz + 1) * stride).min(CHUNK_SIZE);
        match dir {
            0 => {
                if cx == 0 {
                    let n = neighbors.around[neighbor_slot(-1, 0)];
                    n.map(|n| n.coarse_top(CHUNK_SIZE - (x1 - x0), z0, CHUNK_SIZE, z1).0).unwrap_or(0)
                } else { coarse[(cx - 1) + cells * cz].top }
            }
            1 => {
                if cx + 1 == cells {
                    let n = neighbors.around[neighbor_slot(1, 0)];
                    n.map(|n| n.coarse_top(0, z0, x1 - x0, z1).0).unwrap_or(0)
                } else { coarse[(cx + 1) + cells * cz].top }
            }
            2 => {
                if cz == 0 {
                    let n = neighbors.around[neighbor_slot(0, -1)];
                    n.map(|n| n.coarse_top(x0, CHUNK_SIZE - (z1 - z0), x1, CHUNK_SIZE).0).unwrap_or(0)
                } else { coarse[cx + cells * (cz - 1)].top }
            }
            _ => {
                if cz + 1 == cells {
                    let n = neighbors.around[neighbor_slot(0, 1)];
                    n.map(|n| n.coarse_top(x0, 0, x1, z1 - z0).0).unwrap_or(0)
                } else { coarse[cx + cells * (cz + 1)].top }
            }
        }
    };

    // Greedy top faces: same height, block and top tile.
    let mut top_mask = [0u32; 64];
    top_mask[..cells * cells].fill(0);
    for cz in 0..cells {
        for cx in 0..cells {
            let c = coarse[cx + cells * cz];
            let tile = Chunk::tile_for(c.block, [0, 1, 0]);
            let key = (c.top as u32) | ((c.block as u32) << 10) | (tile << 15);
            top_mask[cx + cells * cz] = key + 1;
        }
    }
    let mut cz0 = 0usize;
    while cz0 < cells {
        let mut cx0 = 0usize;
        while cx0 < cells {
            let cell = top_mask[cx0 + cells * cz0];
            if cell == 0 { cx0 += 1; continue; }
            let mut w = 1usize;
            while cx0 + w < cells && top_mask[cx0 + w + cells * cz0] == cell { w += 1; }
            let mut h = 1usize;
            'grow: while cz0 + h < cells {
                for dx in 0..w {
                    if top_mask[(cx0 + dx) + cells * (cz0 + h)] != cell { break 'grow; }
                }
                h += 1;
            }
            for dz in 0..h {
                for dx in 0..w { top_mask[(cx0 + dx) + cells * (cz0 + dz)] = 0; }
            }
            let key = cell - 1;
            let top_y = (key & 1023) as i32;
            let tile = (key >> 15) & 63;
            let sy = ((top_y - 1).div_euclid(SECTION_SIZE as i32)).clamp(0, SECTION_COUNT as i32 - 1) as usize;
            let ly = (top_y - sy as i32 * SECTION_SIZE as i32) as u32;
            let x0 = (cx0 * stride) as u32;
            let x1 = ((cx0 + w) * stride).min(CHUNK_SIZE) as u32;
            let z0 = (cz0 * stride) as u32;
            let z1 = ((cz0 + h) * stride).min(CHUNK_SIZE) as u32;
            raws[sy].emit_quad(2, 0, [[x0, ly, z0], [x0, ly, z1], [x1, ly, z1], [x1, ly, z0]], [3; 4], tile, false);
            cx0 += w;
        }
        cz0 += 1;
    }

    let wall_desc = |cx: usize, cz: usize, dir: usize| -> Option<(i32, i32, u32)> {
        let cell = coarse[cx + cells * cz];
        let h = cell.top;
        let neighbor_h = neighbor_top(cx, cz, dir);
        let boundary = match dir {
            0 => cx == 0,
            1 => cx + 1 == cells,
            2 => cz == 0,
            _ => cz + 1 == cells,
        };
        let base = if boundary {
            neighbor_h.min((h - skirt_depth).max(0))
        } else if h <= neighbor_h {
            return None;
        } else {
            neighbor_h
        };
        if h <= base { return None; }
        Some((base, h, Chunk::tile_for(cell.block, DIRS[dir])))
    };

    let emit_wall = |raws: &mut Vec<RawSection>, dir: usize, plane: i32, a0: i32, a1: i32, base: i32, top: i32, tile: u32| {
        if top <= base || a1 <= a0 { return; }
        let first_sy = base.div_euclid(SECTION_SIZE as i32);
        let last_sy = (top - 1).div_euclid(SECTION_SIZE as i32);
        for sy in first_sy..=last_sy {
            let s0 = sy * SECTION_SIZE as i32;
            let s1 = s0 + SECTION_SIZE as i32;
            let yb = base.max(s0) - s0;
            let yt = top.min(s1) - s0;
            if yt <= yb || sy < 0 || sy >= SECTION_COUNT as i32 { continue; }
            let (yb, yt, plane) = (yb as u32, yt as u32, plane as u32);
            let (a0, a1) = (a0 as u32, a1 as u32);
            let corners = match dir {
                0 => [[plane, yb, a0], [plane, yt, a0], [plane, yt, a1], [plane, yb, a1]],
                1 => [[plane, yb, a1], [plane, yt, a1], [plane, yt, a0], [plane, yb, a0]],
                4 => [[a0, yb, plane], [a1, yb, plane], [a1, yt, plane], [a0, yt, plane]],
                _ => [[a1, yb, plane], [a0, yb, plane], [a0, yt, plane], [a1, yt, plane]],
            };
            raws[sy as usize].emit_quad(dir, 0, corners, [3; 4], tile, false);
        }
    };

    // ±X walls: merge contiguous coarse cells along Z.
    for &dir in &[0usize, 1usize] {
        for cx in 0..cells {
            let mut cz = 0usize;
            while cz < cells {
                let Some(desc) = wall_desc(cx, cz, dir) else { cz += 1; continue; };
                let start = cz;
                while cz + 1 < cells && wall_desc(cx, cz + 1, dir) == Some(desc) { cz += 1; }
                let z0 = (start * stride) as i32;
                let z1 = ((cz + 1) * stride).min(CHUNK_SIZE) as i32;
                let plane = if dir == 0 { cx * stride } else { ((cx + 1) * stride).min(CHUNK_SIZE) } as i32;
                // `wall_desc` uses dir 0/1 for the -X/+X side query while the
                // emit pattern expects the outward face direction, so swap them.
                emit_wall(&mut raws, dir ^ 1, plane, z0, z1, desc.0, desc.1, desc.2);
                cz += 1;
            }
        }
    }
    // ±Z walls: merge contiguous coarse cells along X.
    for &dir in &[4usize, 5usize] {
        for cz in 0..cells {
            let mut cx = 0usize;
            while cx < cells {
                let Some(desc) = wall_desc(cx, cz, dir) else { cx += 1; continue; };
                let start = cx;
                while cx + 1 < cells && wall_desc(cx + 1, cz, dir) == Some(desc) { cx += 1; }
                let x0 = (start * stride) as i32;
                let x1 = ((cx + 1) * stride).min(CHUNK_SIZE) as i32;
                let plane = if dir == 4 { cz * stride } else { ((cz + 1) * stride).min(CHUNK_SIZE) } as i32;
                // Same side/outward-direction swap as the ±X walls.
                emit_wall(&mut raws, dir ^ 1, plane, x0, x1, desc.0, desc.1, desc.2);
                cx += 1;
            }
        }
    }
    finalize_mesh(chunk, raws, true)
}
