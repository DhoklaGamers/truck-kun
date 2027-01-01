use noise::{NoiseFn, Simplex};
use std::sync::OnceLock;

pub const WORLD_SEED: u32 = 424242;

/// Shared generator: constructing the nine simplex permutation tables is
/// needless work when every chunk samples the same deterministic terrain.
pub fn global() -> &'static TerrainGenerator {
    static GENERATOR: OnceLock<TerrainGenerator> = OnceLock::new();
    GENERATOR.get_or_init(|| TerrainGenerator::new(WORLD_SEED))
}
/// Raised world scale for the 512-block vertical build limit.
pub const MIN_TERRAIN_HEIGHT: i32 = 72;
pub const MAX_TERRAIN_HEIGHT: i32 = 448;

#[derive(Debug, Clone, Copy)]
pub struct TerrainSample {
    pub height: usize,
    pub erosion: f64,
    pub peaks: f64,
    pub temperature: f64,
    pub moisture: f64,
}

pub struct TerrainGenerator {
    continental: Simplex,
    erosion: Simplex,
    peaks: Simplex,
    ridges: Simplex,
    detail: Simplex,
    warp_x: Simplex,
    warp_z: Simplex,
    temperature: Simplex,
    moisture: Simplex,
}

#[inline]
fn remap_01(v: f64) -> f64 {
    (0.5 + 0.5 * v).clamp(0.0, 1.0)
}

#[inline]
fn smoothstep(edge0: f64, edge1: f64, x: f64) -> f64 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

#[inline]
fn fbm(noise: &Simplex, x: f64, z: f64, frequency: f64, octaves: usize) -> f64 {
    let mut total = 0.0;
    let mut amplitude = 0.5;
    let mut freq = frequency;
    let mut amplitude_sum = 0.0;
    for _ in 0..octaves {
        total += noise.get([x * freq, z * freq]) * amplitude;
        amplitude_sum += amplitude;
        freq *= 2.0;
        amplitude *= 0.5;
    }
    if amplitude_sum > 0.0 { total / amplitude_sum } else { 0.0 }
}

#[inline]
fn ridged(noise: &Simplex, x: f64, z: f64, frequency: f64, octaves: usize) -> f64 {
    1.0 - fbm(noise, x, z, frequency, octaves).abs()
}

impl TerrainGenerator {
    pub fn new(seed: u32) -> Self {
        Self {
            continental: Simplex::new(seed.wrapping_add(11)),
            erosion: Simplex::new(seed.wrapping_add(23)),
            peaks: Simplex::new(seed.wrapping_add(37)),
            ridges: Simplex::new(seed.wrapping_add(53)),
            detail: Simplex::new(seed.wrapping_add(71)),
            warp_x: Simplex::new(seed.wrapping_add(89)),
            warp_z: Simplex::new(seed.wrapping_add(107)),
            temperature: Simplex::new(seed.wrapping_add(131)),
            moisture: Simplex::new(seed.wrapping_add(149)),
        }
    }

    #[inline]
    pub fn sample(&self, world_x: i32, world_z: i32) -> TerrainSample {
        let x = world_x as f64;
        let z = world_z as f64;

        // Large-domain warping makes continents and mountain ranges bend naturally.
        let warp_x = self.warp_x.get([x * 0.00038, z * 0.00038]) * 155.0;
        let warp_z = self.warp_z.get([x * 0.00038 + 41.0, z * 0.00038 - 37.0]) * 155.0;
        let sx = x + warp_x;
        let sz = z + warp_z;

        // Large-scale landmass fields.
        let continentalness = remap_01(fbm(&self.continental, sx, sz, 0.00072, 5));
        let erosion = remap_01(fbm(&self.erosion, sx, sz, 0.00185, 5));
        let peaks = ridged(&self.peaks, sx, sz, 0.00315, 5);
        let ridge_noise = ridged(&self.ridges, sx + 71.0, sz - 19.0, 0.0065, 4);
        let weirdness = fbm(&self.ridges, sx - 113.0, sz + 53.0, 0.00115, 4);
        // Broad, elongated range field. This creates mountain chains instead of
        // isolated steep spikes by giving the mountain system a large-scale backbone.
        let range_field = ridged(&self.ridges, sx + 307.0, sz - 221.0, 0.00052, 4);
        let range_secondary = ridged(&self.ridges, sx - 491.0, sz + 173.0, 0.00095, 3);
        let detail = fbm(&self.detail, sx, sz, 0.0125, 5);

        // Climate fields are deliberately slower than block-scale detail so biome areas
        // read as large continuous regions instead of noisy patches.
        let temperature = remap_01(fbm(&self.temperature, x + 170.0, z - 51.0, 0.00105, 5));
        let moisture = remap_01(fbm(&self.moisture, x - 91.0, z + 143.0, 0.00125, 5));

        let inland = smoothstep(0.20, 0.62, continentalness);
        let highland = smoothstep(0.44, 0.76, continentalness);
        let rugged = 1.0 - smoothstep(0.20, 0.80, erosion);

        // Blend two broad range fields. The first defines the major mountain belts,
        // while the second breaks them into long connected chains and valleys.
        let range_mask = (
            smoothstep(0.48, 0.68, range_field) * 0.72
                + smoothstep(0.46, 0.66, range_secondary) * 0.28
        )
            .clamp(0.0, 1.0)
            * highland;

        // Peak shaping is intentionally gradual. Raising the exponent keeps the
        // foothills broad instead of producing a sudden wall of terrain.
        let peak_shape = smoothstep(0.30, 0.88, peaks).powf(1.45);
        let mountain_mask = (range_mask * (0.38 + 0.62 * rugged) * peak_shape).clamp(0.0, 1.0);

        // Broad landform foundation: low valleys, rolling uplands and plateaus.
        let coastal_plain = lerp(78.0, 112.0, continentalness);
        let rolling = ((1.0 - erosion) * 0.62 + inland * 0.38) * 30.0;
        let broad_valleys = (0.5 - erosion) * 20.0;
        let plateau = smoothstep(0.42, 0.74, continentalness)
            * (1.0 - smoothstep(0.16, 0.58, erosion))
            * 32.0;

        // Mountain ranges are built from several correlated fields instead of a single
        // spike term, producing ridges, shoulders, plateaus and high peaks.
        // Mountains are built as a broad uplift + ridges + peaks. Every term is
        // masked by the same smooth range envelope, which avoids abrupt slope jumps.
        let range_base = range_mask * 48.0;
        let range_height = mountain_mask * (
            55.0
                + peak_shape * 125.0
                + rugged * 58.0
                + ridge_noise * 52.0
                + smoothstep(0.30, 0.88, weirdness.abs()) * 28.0
        );
        let ridge_shape = mountain_mask * (ridge_noise - 0.5) * 30.0;
        let high_altitude_plateau = mountain_mask
            * smoothstep(0.64, 0.92, peaks)
            * (1.0 - smoothstep(0.30, 0.72, erosion))
            * 22.0;

        // Detail is damped on lowlands and amplified on rugged terrain, keeping plains
        // calm while allowing mountain slopes to carry believable small variation.
        let fine_detail = detail * (3.0 + rugged * 11.0);
        let valley_cut = smoothstep(0.55, 0.98, erosion) * -10.0;

        let raw_height = coastal_plain
            + rolling
            + broad_valleys
            + plateau
            + range_base
            + range_height
            + ridge_shape
            + high_altitude_plateau
            + fine_detail
            + valley_cut;

        let height = raw_height
            .clamp(MIN_TERRAIN_HEIGHT as f64, MAX_TERRAIN_HEIGHT as f64)
            .round() as usize;

        TerrainSample {
            height,
            erosion,
            peaks,
            temperature,
            moisture,
        }
    }

}
