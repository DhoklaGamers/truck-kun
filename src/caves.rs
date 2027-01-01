use noise::{NoiseFn, Simplex};
use std::sync::OnceLock;

/// Cave systems occupy the deep underground only. Keeping a hard ceiling makes
/// surface terrain readable while allowing very large connected caverns below it.
pub const CAVE_START_Y: i32 = 128;
pub const CAVE_SCAN_TOP_Y: i32 = 184;
pub const CAVE_MIN_Y: i32 = 2;

pub struct CaveGenerator {
    cheese_large: Simplex,
    cheese_huge: Simplex,
    tunnel_a: Simplex,
    tunnel_b: Simplex,
    worm: Simplex,
    pillars: Simplex,
    ceiling_warp: Simplex,
}

impl CaveGenerator {
    pub fn new(seed: u32) -> Self {
        Self {
            cheese_large: Simplex::new(seed.wrapping_add(211)),
            cheese_huge: Simplex::new(seed.wrapping_add(223)),
            tunnel_a: Simplex::new(seed.wrapping_add(227)),
            tunnel_b: Simplex::new(seed.wrapping_add(239)),
            worm: Simplex::new(seed.wrapping_add(251)),
            pillars: Simplex::new(seed.wrapping_add(263)),
            ceiling_warp: Simplex::new(seed.wrapping_add(277)),
        }
    }

    pub fn global() -> &'static CaveGenerator {
        static GENERATOR: OnceLock<CaveGenerator> = OnceLock::new();
        GENERATOR.get_or_init(|| CaveGenerator::new(crate::terrain::WORLD_SEED))
    }

    /// The warped cave ceiling depends only on the horizontal column, so callers
    /// can compute it once per column and clamp their y loop to it.
    #[inline]
    pub fn local_ceiling(&self, x: i32, z: i32) -> f64 {
        let xf = x as f64;
        let zf = z as f64;
        let ceiling_noise = 0.5 + 0.5 * self.ceiling_warp.get([xf * 0.0032, zf * 0.0032]);
        106.0 + ceiling_noise * 48.0
    }

    #[inline]
    pub fn should_carve_with_ceiling(&self, x: i32, y: i32, z: i32, surface_y: i32, local_ceiling: f64) -> bool {
        if y <= CAVE_MIN_Y || surface_y - y < 10 {
            return false;
        }

        let xf = x as f64;
        let yf = y as f64;
        let zf = z as f64;
        let ceiling_fade = {
            let t = ((local_ceiling + 18.0 - yf) / 30.0).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        if ceiling_fade <= 0.01 || y >= CAVE_SCAN_TOP_Y {
            return false;
        }

        // Low frequency 3-D cheese fields make the rooms genuinely large, while the
        // higher-frequency tunnel fields connect the major chambers.
        let large = 0.5 + 0.5 * self.cheese_large.get([
            xf * 0.0085,
            yf * 0.0105,
            zf * 0.0085,
        ]);
        let huge = 0.5 + 0.5 * self.cheese_huge.get([
            xf * 0.0048 + 19.0,
            yf * 0.0058 - 41.0,
            zf * 0.0048 + 7.0,
        ]);

        let tunnel_a = self.tunnel_a.get([
            xf * 0.017,
            yf * 0.026,
            zf * 0.017,
        ]).abs();
        let tunnel_b = self.tunnel_b.get([
            xf * 0.023 + 31.0,
            yf * 0.018 - 23.0,
            zf * 0.016 + 13.0,
        ]).abs();

        let worm = self.worm.get([
            xf * 0.0078,
            yf * 0.012,
            zf * 0.0078,
        ]);

        let depth = (CAVE_START_Y - y).max(0) as f64 / (CAVE_START_Y - CAVE_MIN_Y) as f64;
        let deep_factor = (0.60 + depth * 0.95).clamp(0.60, 1.40);

        // Rare but enormous caverns; large rooms are more common and connect through
        // thin tunnels. The depth factor makes the deepest regions substantially more open.
        let huge_cavern = huge > 0.84 && large > 0.62 && deep_factor > 0.70;
        let large_cavern = large > (0.76 - 0.025 * deep_factor);

        let tunnel_threshold = 0.105 + 0.026 * (0.5 + 0.5 * worm) + 0.018 * depth;
        let tunnel = (tunnel_a * 0.90 + tunnel_b * 0.86) < tunnel_threshold;

        // Preserve a few natural columns inside giant rooms.
        let pillar_noise = 0.5 + 0.5 * self.pillars.get([xf * 0.028, yf * 0.020, zf * 0.028]);
        let pillar_keep = huge_cavern && pillar_noise > 0.82 && y > 24 && y < 150;

        (huge_cavern || large_cavern || tunnel) && ceiling_fade > 0.16 && !pillar_keep
    }

}
