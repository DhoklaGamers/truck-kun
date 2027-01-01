use crate::chunk::BlockType;
use crate::game_mode::GameMode;
use crate::player::Player;
use crate::world::World;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockAction {
    Break,
    Place,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RaycastHit {
    /// Solid block the ray entered.
    pub block: [i32; 3],
    /// Empty block immediately before the hit block along the ray.
    pub place_block: [i32; 3],
    /// Normal of the hit face, pointing out of the solid block.
    pub normal: [i32; 3],
    pub distance: f32,
}

/// Fast voxel DDA raycast. Unlike a fixed-step ray marcher, this visits only
/// the voxel boundaries the ray actually crosses, so the result is exact and
/// cheap enough to run every click.
pub fn raycast(world: &World, origin: glam::Vec3, direction: glam::Vec3, max_distance: f32) -> Option<RaycastHit> {
    let dir = direction.normalize_or_zero();
    if dir.length_squared() < 1e-8 || max_distance <= 0.0 {
        return None;
    }

    let mut voxel = [origin.x.floor() as i32, origin.y.floor() as i32, origin.z.floor() as i32];

    if world.get_block(voxel[0], voxel[1], voxel[2]) != BlockType::Air {
        return Some(RaycastHit {
            block: voxel,
            place_block: voxel,
            normal: [0, 1, 0],
            distance: 0.0,
        });
    }

    let step = [sign_step(dir.x), sign_step(dir.y), sign_step(dir.z)];
    let t_delta = [safe_inv_abs(dir.x), safe_inv_abs(dir.y), safe_inv_abs(dir.z)];
    let mut t_max = [
        next_boundary_t(origin.x, voxel[0], step[0], dir.x),
        next_boundary_t(origin.y, voxel[1], step[1], dir.y),
        next_boundary_t(origin.z, voxel[2], step[2], dir.z),
    ];

    let mut distance = 0.0f32;
    while distance <= max_distance {
        let axis = if t_max[0] <= t_max[1] && t_max[0] <= t_max[2] {
            0
        } else if t_max[1] <= t_max[2] {
            1
        } else {
            2
        };

        distance = t_max[axis];
        if distance > max_distance {
            break;
        }

        voxel[axis] += step[axis];
        let mut hit_normal = [0, 0, 0];
        hit_normal[axis] = -step[axis];
        t_max[axis] += t_delta[axis];

        if world.get_block(voxel[0], voxel[1], voxel[2]) != BlockType::Air {
            let place_block = [
                voxel[0] + hit_normal[0],
                voxel[1] + hit_normal[1],
                voxel[2] + hit_normal[2],
            ];
            return Some(RaycastHit {
                block: voxel,
                place_block,
                normal: hit_normal,
                distance,
            });
        }
    }

    None
}

pub fn apply_action(
    world: &mut World,
    player: &Player,
    mode: GameMode,
    action: BlockAction,
    selected_block: BlockType,
) -> Option<[i32; 3]> {
    // Spectators can fly through and observe the world, but never edit it.
    if mode.is_spectator() {
        return None;
    }
    let hit = raycast(world, player.eye_position(), player.front_vector(), 6.0)?;

    match action {
        BlockAction::Break => {
            let target = hit.block;
            let block = world.get_block(target[0], target[1], target[2]);
            if block == BlockType::Air || (!mode.is_creative() && block == BlockType::Bedrock) {
                return None;
            }
            if world.set_block(target[0], target[1], target[2], BlockType::Air).is_some() { Some(target) } else { None }
        }
        BlockAction::Place => {
            if selected_block == BlockType::Air {
                return None;
            }

            let target = hit.place_block;
            if world.get_block(target[0], target[1], target[2]) != BlockType::Air {
                return None;
            }

            if !mode.is_creative() && player.would_collide_with_block(target) {
                return None;
            }

            if world.set_block(target[0], target[1], target[2], selected_block).is_some() { Some(target) } else { None }
        }
    }
}

#[inline]
fn sign_step(v: f32) -> i32 {
    if v > 0.0 { 1 } else if v < 0.0 { -1 } else { 0 }
}

#[inline]
fn safe_inv_abs(v: f32) -> f32 {
    if v.abs() < 1e-8 { f32::INFINITY } else { 1.0 / v.abs() }
}

#[inline]
fn next_boundary_t(origin: f32, voxel: i32, step: i32, dir: f32) -> f32 {
    if step == 0 {
        return f32::INFINITY;
    }

    let boundary = if step > 0 { voxel as f32 + 1.0 } else { voxel as f32 };
    let t = (boundary - origin) / dir;
    if t.is_sign_negative() { 0.0 } else { t }
}
