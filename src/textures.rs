use image::{Rgba, RgbaImage};
use noise::{NoiseFn, Perlin};

pub const TILE_SIZE: u32 = 16;
pub const ATLAS_TILES_X: u32 = 8;
pub const ATLAS_TILES_Y: u32 = 5;
pub const ATLAS_WIDTH: u32 = TILE_SIZE * ATLAS_TILES_X;
pub const ATLAS_HEIGHT: u32 = TILE_SIZE * ATLAS_TILES_Y;

pub const TILE_GRASS_TOP: u32 = 0;
pub const TILE_GRASS_SIDE: u32 = 1;
pub const TILE_DIRT: u32 = 2;
pub const TILE_STONE: u32 = 3;
pub const TILE_BEDROCK: u32 = 4;
pub const TILE_UI_WHITE: u32 = 5;

pub const TILE_OAK_LOG_SIDE: u32 = 6;
pub const TILE_OAK_LOG_TOP: u32 = 7;
pub const TILE_OAK_PLANKS: u32 = 8;
pub const TILE_SPRUCE_LOG_SIDE: u32 = 9;
pub const TILE_SPRUCE_LOG_TOP: u32 = 10;
pub const TILE_SPRUCE_PLANKS: u32 = 11;
pub const TILE_BIRCH_LOG_SIDE: u32 = 12;
pub const TILE_BIRCH_LOG_TOP: u32 = 13;
pub const TILE_BIRCH_PLANKS: u32 = 14;
pub const TILE_JUNGLE_LOG_SIDE: u32 = 15;
pub const TILE_JUNGLE_LOG_TOP: u32 = 16;
pub const TILE_JUNGLE_PLANKS: u32 = 17;
pub const TILE_ACACIA_LOG_SIDE: u32 = 18;
pub const TILE_ACACIA_LOG_TOP: u32 = 19;
pub const TILE_ACACIA_PLANKS: u32 = 20;
pub const TILE_DARK_OAK_LOG_SIDE: u32 = 21;
pub const TILE_DARK_OAK_LOG_TOP: u32 = 22;
pub const TILE_DARK_OAK_PLANKS: u32 = 23;
pub const TILE_OAK_LEAVES: u32 = 24;
pub const TILE_SAND: u32 = 25;
pub const TILE_SNOW: u32 = 26;
pub const TILE_PODZOL: u32 = 27;
pub const TILE_RED_SAND: u32 = 28;
pub const TILE_SPRUCE_LEAVES: u32 = 29;
pub const TILE_BIRCH_LEAVES: u32 = 30;
pub const TILE_JUNGLE_LEAVES: u32 = 31;
pub const TILE_ACACIA_LEAVES: u32 = 32;
pub const TILE_DARK_OAK_LEAVES: u32 = 33;

pub fn tile_uv_bounds(tile_index: u32) -> ([f32; 2], [f32; 2]) {
    let tx = tile_index % ATLAS_TILES_X;
    let ty = tile_index / ATLAS_TILES_X;
    let u0 = tx as f32 / ATLAS_TILES_X as f32;
    let v0 = ty as f32 / ATLAS_TILES_Y as f32;
    let u1 = (tx + 1) as f32 / ATLAS_TILES_X as f32;
    let v1 = (ty + 1) as f32 / ATLAS_TILES_Y as f32;
    ([u0, v0], [u1, v1])
}

fn speckle(perlin: &Perlin, tile_x: u32, tile_y: u32, px: u32, py: u32, scale: f64) -> f64 {
    let wx = (tile_x * TILE_SIZE + px) as f64 * scale;
    let wy = (tile_y * TILE_SIZE + py) as f64 * scale;
    perlin.get([wx, wy])
}

fn fill_tile(img: &mut RgbaImage, tile_index: u32, base: [u8; 3], variation: f64, perlin: &Perlin, noise_scale: f64) {
    let tx = tile_index % ATLAS_TILES_X;
    let ty = tile_index / ATLAS_TILES_X;
    let origin_x = tx * TILE_SIZE;
    let origin_y = ty * TILE_SIZE;

    for py in 0..TILE_SIZE {
        for px in 0..TILE_SIZE {
            let n = speckle(perlin, tx, ty, px, py, noise_scale);
            let mult = 1.0 + n * variation;
            let r = (base[0] as f64 * mult).clamp(0.0, 255.0) as u8;
            let g = (base[1] as f64 * mult).clamp(0.0, 255.0) as u8;
            let b = (base[2] as f64 * mult).clamp(0.0, 255.0) as u8;
            img.put_pixel(origin_x + px, origin_y + py, Rgba([r, g, b, 255]));
        }
    }
}

fn fill_log_side(img: &mut RgbaImage, tile_index: u32, bark: [u8; 3], perlin: &Perlin) {
    let tx = tile_index % ATLAS_TILES_X;
    let ty = tile_index / ATLAS_TILES_X;
    let ox = tx * TILE_SIZE;
    let oy = ty * TILE_SIZE;
    for py in 0..TILE_SIZE {
        for px in 0..TILE_SIZE {
            let n = speckle(perlin, tx, ty, px, py, 0.45);
            let stripe = ((px / 3) % 2) as f64 * 0.10;
            let mult = (1.0 + n * 0.16 + stripe).clamp(0.70, 1.25);
            let mut c = [0u8; 3];
            for i in 0..3 { c[i] = (bark[i] as f64 * mult).clamp(0.0, 255.0) as u8; }
            if px == 0 || px == TILE_SIZE - 1 { c = [c[0].saturating_sub(14), c[1].saturating_sub(14), c[2].saturating_sub(14)]; }
            img.put_pixel(ox + px, oy + py, Rgba([c[0], c[1], c[2], 255]));
        }
    }
}

fn fill_log_top(img: &mut RgbaImage, tile_index: u32, wood: [u8; 3], perlin: &Perlin) {
    let tx = tile_index % ATLAS_TILES_X;
    let ty = tile_index / ATLAS_TILES_X;
    let ox = tx * TILE_SIZE;
    let oy = ty * TILE_SIZE;
    let center = (TILE_SIZE as f32 - 1.0) * 0.5;
    for py in 0..TILE_SIZE {
        for px in 0..TILE_SIZE {
            let dx = px as f32 - center;
            let dy = py as f32 - center;
            let r = (dx * dx + dy * dy).sqrt();
            let ring = ((r / 2.1).floor() as i32 & 1) == 0;
            let n = speckle(perlin, tx, ty, px, py, 0.35) as f32;
            let mult = (1.0 + n * 0.08).clamp(0.82, 1.16);
            let base = if ring { wood } else { [wood[0].saturating_sub(28), wood[1].saturating_sub(24), wood[2].saturating_sub(18)] };
            let c = [
                (base[0] as f32 * mult).clamp(0.0, 255.0) as u8,
                (base[1] as f32 * mult).clamp(0.0, 255.0) as u8,
                (base[2] as f32 * mult).clamp(0.0, 255.0) as u8,
            ];
            img.put_pixel(ox + px, oy + py, Rgba([c[0], c[1], c[2], 255]));
        }
    }
}

fn fill_planks(img: &mut RgbaImage, tile_index: u32, base: [u8; 3], perlin: &Perlin) {
    let tx = tile_index % ATLAS_TILES_X;
    let ty = tile_index / ATLAS_TILES_X;
    let ox = tx * TILE_SIZE;
    let oy = ty * TILE_SIZE;
    for py in 0..TILE_SIZE {
        for px in 0..TILE_SIZE {
            let n = speckle(perlin, tx, ty, px, py, 0.5);
            let seam = py % 5 == 0;
            let grain = (px as f64 * 0.7 + n * 2.0).sin() * 0.04;
            let mult = (1.0 + grain).clamp(0.90, 1.10);
            let mut c = [
                (base[0] as f64 * mult).clamp(0.0, 255.0) as u8,
                (base[1] as f64 * mult).clamp(0.0, 255.0) as u8,
                (base[2] as f64 * mult).clamp(0.0, 255.0) as u8,
            ];
            if seam { c = [c[0].saturating_sub(18), c[1].saturating_sub(18), c[2].saturating_sub(18)]; }
            img.put_pixel(ox + px, oy + py, Rgba([c[0], c[1], c[2], 255]));
        }
    }
}

fn fill_leaves(img: &mut RgbaImage, tile_index: u32, base_color: [u8; 3], perlin: &Perlin) {
    let tx = tile_index % ATLAS_TILES_X;
    let ty = tile_index / ATLAS_TILES_X;
    let ox = tx * TILE_SIZE;
    let oy = ty * TILE_SIZE;
    for py in 0..TILE_SIZE {
        for px in 0..TILE_SIZE {
            let n = speckle(perlin, tx, ty, px, py, 0.7);
            let mult = (1.0 + n * 0.22).clamp(0.78, 1.22);
            let r = (base_color[0] as f64 * mult).clamp(0.0, 255.0) as u8;
            let g = (base_color[1] as f64 * mult).clamp(0.0, 255.0) as u8;
            let b = (base_color[2] as f64 * mult).clamp(0.0, 255.0) as u8;
            let alpha = if ((px * 13 + py * 7) % 19) == 0 { 0 } else { 255 };
            img.put_pixel(ox + px, oy + py, Rgba([r, g, b, alpha]));
        }
    }
}

pub fn generate_atlas() -> RgbaImage {
    let mut img = RgbaImage::new(ATLAS_WIDTH, ATLAS_HEIGHT);
    let perlin = Perlin::new(7);

    fill_tile(&mut img, TILE_GRASS_TOP, [86, 174, 76], 0.35, &perlin, 0.9);
    fill_tile(&mut img, TILE_GRASS_SIDE, [140, 97, 60], 0.30, &perlin, 0.9);
    fill_tile(&mut img, TILE_DIRT, [140, 97, 60], 0.30, &perlin, 0.7);
    fill_tile(&mut img, TILE_STONE, [128, 128, 132], 0.25, &perlin, 0.6);
    fill_tile(&mut img, TILE_BEDROCK, [38, 38, 44], 0.4, &perlin, 0.5);

    let grass_tx = TILE_GRASS_SIDE % ATLAS_TILES_X;
    let grass_ty = TILE_GRASS_SIDE / ATLAS_TILES_X;
    let grass_ox = grass_tx * TILE_SIZE;
    let grass_oy = grass_ty * TILE_SIZE;
    for py in 0..4 {
        for px in 0..TILE_SIZE {
            let n = speckle(&perlin, grass_tx, grass_ty, px, py, 0.9);
            let mult = 1.0 + n * 0.3;
            let g = (150.0 * mult).clamp(0.0, 255.0) as u8;
            img.put_pixel(grass_ox + px, grass_oy + py, Rgba([70, g, 60, 255]));
        }
    }

    let ui_tx = TILE_UI_WHITE % ATLAS_TILES_X;
    let ui_ty = TILE_UI_WHITE / ATLAS_TILES_X;
    for py in 0..TILE_SIZE { for px in 0..TILE_SIZE { img.put_pixel(ui_tx*TILE_SIZE+px, ui_ty*TILE_SIZE+py, Rgba([255,255,255,255])); } }

    // Wood palette: side, top, planks for six vanilla-style wood families.
    fill_log_side(&mut img, TILE_OAK_LOG_SIDE, [124, 84, 49], &perlin);
    fill_log_top(&mut img, TILE_OAK_LOG_TOP, [167, 120, 72], &perlin);
    fill_planks(&mut img, TILE_OAK_PLANKS, [184, 137, 83], &perlin);

    fill_log_side(&mut img, TILE_SPRUCE_LOG_SIDE, [83, 58, 39], &perlin);
    fill_log_top(&mut img, TILE_SPRUCE_LOG_TOP, [116, 81, 48], &perlin);
    fill_planks(&mut img, TILE_SPRUCE_PLANKS, [104, 76, 49], &perlin);

    fill_log_side(&mut img, TILE_BIRCH_LOG_SIDE, [194, 180, 149], &perlin);
    fill_log_top(&mut img, TILE_BIRCH_LOG_TOP, [215, 196, 151], &perlin);
    fill_planks(&mut img, TILE_BIRCH_PLANKS, [203, 189, 152], &perlin);

    fill_log_side(&mut img, TILE_JUNGLE_LOG_SIDE, [151, 96, 57], &perlin);
    fill_log_top(&mut img, TILE_JUNGLE_LOG_TOP, [184, 121, 76], &perlin);
    fill_planks(&mut img, TILE_JUNGLE_PLANKS, [166, 111, 68], &perlin);

    fill_log_side(&mut img, TILE_ACACIA_LOG_SIDE, [119, 75, 55], &perlin);
    fill_log_top(&mut img, TILE_ACACIA_LOG_TOP, [163, 97, 68], &perlin);
    fill_planks(&mut img, TILE_ACACIA_PLANKS, [171, 99, 70], &perlin);

    fill_log_side(&mut img, TILE_DARK_OAK_LOG_SIDE, [67, 49, 36], &perlin);
    fill_log_top(&mut img, TILE_DARK_OAK_LOG_TOP, [90, 62, 40], &perlin);
    fill_planks(&mut img, TILE_DARK_OAK_PLANKS, [81, 58, 41], &perlin);
    fill_leaves(&mut img, TILE_OAK_LEAVES, [62, 132, 58], &perlin);
    fill_tile(&mut img, TILE_SAND, [194, 178, 118], 0.22, &perlin, 0.65);
    fill_tile(&mut img, TILE_SNOW, [236, 241, 246], 0.10, &perlin, 0.75);
    fill_tile(&mut img, TILE_PODZOL, [98, 70, 45], 0.24, &perlin, 0.70);
    fill_tile(&mut img, TILE_RED_SAND, [186, 103, 60], 0.24, &perlin, 0.65);
    fill_leaves(&mut img, TILE_SPRUCE_LEAVES, [44, 92, 57], &perlin);
    fill_leaves(&mut img, TILE_BIRCH_LEAVES, [91, 153, 61], &perlin);
    fill_leaves(&mut img, TILE_JUNGLE_LEAVES, [54, 141, 63], &perlin);
    fill_leaves(&mut img, TILE_ACACIA_LEAVES, [104, 157, 70], &perlin);
    fill_leaves(&mut img, TILE_DARK_OAK_LEAVES, [42, 104, 45], &perlin);

    img
}
