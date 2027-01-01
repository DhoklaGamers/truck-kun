use std::collections::HashSet;
use winit::keyboard::KeyCode;
use crate::keybinds::KeyBinds;
use crate::world::World;
use crate::game_mode::GameMode;
use crate::chunk::BlockType;

pub struct Player {
    pub position: glam::Vec3,
    /// Resolved surface spawn point, used for void recovery/respawn.
    pub spawn: glam::Vec3,
    pub velocity_y: f32,
    pub yaw: f32,
    pub pitch: f32,
    pub is_grounded: bool,
    pub game_mode: GameMode,
    pub is_flying: bool,
    pub is_sneaking: bool,
    pub is_sprinting: bool,
}

impl Player {
    pub fn new(x: f32, y: f32, z: f32) -> Self {
        Self {
            position: glam::Vec3::new(x, y, z),
            spawn: glam::Vec3::new(x, y, z),
            velocity_y: 0.0,
            yaw: -90.0,
            pitch: 0.0,
            is_grounded: false,
            game_mode: GameMode::Creative,
            is_flying: false,
            is_sneaking: false,
            is_sprinting: false,
        }
    }

    /// Apply a mode change. Returning to Creative from Spectator enables flight
    /// and nudges the player out of terrain if they were no-clipping inside it.
    pub fn enter_mode(&mut self, mode: GameMode, world: &World) {
        if self.game_mode == mode {
            return;
        }
        self.game_mode = mode;
        self.velocity_y = 0.0;
        self.is_grounded = false;
        if mode.is_spectator() {
            self.is_flying = false;
            self.is_sneaking = false;
            self.is_sprinting = false;
        } else if mode.is_creative() {
            self.is_flying = true;
            if self.collides_at(world, self.position) {
                let start_y = self.position.y.floor() as i32 + 1;
                let max_y = crate::chunk::CHUNK_HEIGHT as i32;
                for y in start_y..max_y {
                    let candidate = glam::Vec3::new(self.position.x, y as f32, self.position.z);
                    if !self.collides_at(world, candidate) {
                        self.position.y = y as f32;
                        break;
                    }
                }
            }
        }
    }

    pub fn update(&mut self, dt: f32, pressed_keys: &HashSet<KeyCode>, world: &World, mode: GameMode, binds: &KeyBinds) {
        self.game_mode = mode;

        let yaw_rad = self.yaw.to_radians();
        let front_xz = glam::Vec3::new(yaw_rad.cos(), 0.0, yaw_rad.sin()).normalize();
        let right_xz = front_xz.cross(glam::Vec3::Y).normalize();

        if mode.is_spectator() {
            self.is_sneaking = pressed_keys.contains(&binds.sneak);
            self.is_sprinting = pressed_keys.contains(&binds.sprint);

            // Spectators fly freely with no collision or gravity, and move much
            // faster than Creative flight. Sprint gives an extra boost.
            let base_speed = if self.is_sprinting { 30.0 } else { 14.0 };
            let mut move_dir = glam::Vec3::ZERO;
            if pressed_keys.contains(&binds.forward) { move_dir += front_xz; }
            if pressed_keys.contains(&binds.back) { move_dir -= front_xz; }
            if pressed_keys.contains(&binds.left) { move_dir -= right_xz; }
            if pressed_keys.contains(&binds.right) { move_dir += right_xz; }
            if pressed_keys.contains(&binds.jump) { move_dir += glam::Vec3::Y; }
            if pressed_keys.contains(&binds.sneak) { move_dir -= glam::Vec3::Y; }
            if move_dir.length_squared() > 0.0 { move_dir = move_dir.normalize(); }

            self.position += move_dir * base_speed * dt;
            self.velocity_y = 0.0;
            self.is_grounded = false;
            return;
        }

        if mode.is_creative() {
            self.is_sneaking = pressed_keys.contains(&binds.sneak);
            self.is_sprinting = pressed_keys.contains(&binds.sprint);

            // Creative flight follows the horizontal camera heading, like Minecraft: 
            // looking up does not make W fly upward.
            if self.is_flying {
                let base_speed = if self.is_sprinting { 15.0 } else { 6.0 };
                let mut move_dir = glam::Vec3::ZERO;
                if pressed_keys.contains(&binds.forward) { move_dir += front_xz; }
                if pressed_keys.contains(&binds.back) { move_dir -= front_xz; }
                if pressed_keys.contains(&binds.left) { move_dir -= right_xz; }
                if pressed_keys.contains(&binds.right) { move_dir += right_xz; }
                if pressed_keys.contains(&binds.jump) { move_dir += glam::Vec3::Y; }
                if pressed_keys.contains(&binds.sneak) { move_dir -= glam::Vec3::Y; }
                if move_dir.length_squared() > 0.0 { move_dir = move_dir.normalize(); }

                // Creative flight still collides with solid blocks. Gravity is disabled,
                // but the player's AABB is resolved separately on each axis so you cannot
                // phase through terrain while flying.
                let delta = move_dir * base_speed * dt;
                let mut next = self.position;

                next.x += delta.x;
                if !self.check_collision(world, next) { self.position.x = next.x; }

                next = self.position;
                next.z += delta.z;
                if !self.check_collision(world, next) { self.position.z = next.z; }

                next = self.position;
                next.y += delta.y;
                if !self.check_collision(world, next) { self.position.y = next.y; }

                self.velocity_y = 0.0;
                self.is_grounded = false;
                return;
            }

            // Creative on-foot movement keeps normal collision/gravity.
            let speed = if self.is_sprinting { 6.5 } else if self.is_sneaking { 2.1 } else { 4.3 };
            let mut move_dir = glam::Vec3::ZERO;
            if pressed_keys.contains(&binds.forward) { move_dir += front_xz; }
            if pressed_keys.contains(&binds.back) { move_dir -= front_xz; }
            if pressed_keys.contains(&binds.left) { move_dir -= right_xz; }
            if pressed_keys.contains(&binds.right) { move_dir += right_xz; }
            if move_dir.length_squared() > 0.0 { move_dir = move_dir.normalize(); }

            let mut next_x = self.position;
            next_x.x += move_dir.x * speed * dt;
            if !self.check_collision(world, next_x) { self.position.x = next_x.x; }
            let mut next_z = self.position;
            next_z.z += move_dir.z * speed * dt;
            if !self.check_collision(world, next_z) { self.position.z = next_z.z; }

            if self.is_grounded && pressed_keys.contains(&binds.jump) {
                self.velocity_y = 9.0;
                self.is_grounded = false;
            }
            self.velocity_y -= 25.0 * dt;
            let mut next_y = self.position;
            next_y.y += self.velocity_y * dt;
            if self.check_collision(world, next_y) {
                if self.velocity_y < 0.0 { self.is_grounded = true; self.position.y = self.position.y.floor(); }
                self.velocity_y = 0.0;
            } else {
                self.position.y = next_y.y;
                self.is_grounded = false;
            }
            return;
        }

        let speed = if pressed_keys.contains(&binds.sprint) { 7.0 } else if pressed_keys.contains(&binds.sneak) { 2.2 } else { 4.3 };
        self.is_sprinting = pressed_keys.contains(&binds.sprint);
        self.is_sneaking = pressed_keys.contains(&binds.sneak);
        let mut move_dir = glam::Vec3::ZERO;
        if pressed_keys.contains(&binds.forward) { move_dir += front_xz; }
        if pressed_keys.contains(&binds.back) { move_dir -= front_xz; }
        if pressed_keys.contains(&binds.left) { move_dir -= right_xz; }
        if pressed_keys.contains(&binds.right) { move_dir += right_xz; }
        if move_dir.length_squared() > 0.0 { move_dir = move_dir.normalize(); }

        let mut next_x = self.position;
        next_x.x += move_dir.x * speed * dt;
        if !self.check_collision(world, next_x) { self.position.x = next_x.x; }
        let mut next_z = self.position;
        next_z.z += move_dir.z * speed * dt;
        if !self.check_collision(world, next_z) { self.position.z = next_z.z; }

        if self.is_grounded && pressed_keys.contains(&binds.jump) {
            self.velocity_y = 9.0;
            self.is_grounded = false;
        }
        self.velocity_y -= 25.0 * dt;
        let mut next_y = self.position;
        next_y.y += self.velocity_y * dt;
        if self.check_collision(world, next_y) {
            if self.velocity_y < 0.0 { self.is_grounded = true; self.position.y = self.position.y.floor(); }
            self.velocity_y = 0.0;
        } else {
            self.position.y = next_y.y;
            self.is_grounded = false;
        }
        if self.position.y < -10.0 {
            self.position = self.spawn;
            self.velocity_y = 0.0;
            self.is_grounded = false;
        }
    }

    pub fn eye_position(&self) -> glam::Vec3 {
        self.position + glam::Vec3::new(0.0, 1.62, 0.0)
    }

    pub fn front_vector(&self) -> glam::Vec3 {
        let yaw_rad = self.yaw.to_radians();
        let pitch_rad = self.pitch.to_radians();
        glam::Vec3::new(
            yaw_rad.cos() * pitch_rad.cos(),
            pitch_rad.sin(),
            yaw_rad.sin() * pitch_rad.cos(),
        )
        .normalize()
    }

    pub fn would_collide_with_block(&self, block: [i32; 3]) -> bool {
        let bx = block[0] as f32;
        let by = block[1] as f32;
        let bz = block[2] as f32;
        let half_w = 0.28f32;
        let height = 1.75f32;

        let player_min = self.position - glam::Vec3::new(half_w, 0.0, half_w);
        let player_max = self.position + glam::Vec3::new(half_w, height, half_w);
        let block_min = glam::Vec3::new(bx, by, bz);
        let block_max = block_min + glam::Vec3::ONE;

        player_min.x < block_max.x
            && player_max.x > block_min.x
            && player_min.y < block_max.y
            && player_max.y > block_min.y
            && player_min.z < block_max.z
            && player_max.z > block_min.z
    }

    pub fn collides_at(&self, world: &World, pos: glam::Vec3) -> bool {
        self.check_collision(world, pos)
    }

    fn check_collision(&self, world: &World, pos: glam::Vec3) -> bool {
        let half_w = 0.28;
        let height = 1.75;
        let min_x = (pos.x - half_w).floor() as i32;
        let max_x = (pos.x + half_w).floor() as i32;
        let min_y = pos.y.floor() as i32;
        let max_y = (pos.y + height).floor() as i32;
        let min_z = (pos.z - half_w).floor() as i32;
        let max_z = (pos.z + half_w).floor() as i32;

        for x in min_x..=max_x {
            for y in min_y..=max_y {
                for z in min_z..=max_z {
                    if world.get_block(x, y, z) != BlockType::Air {
                        return true;
                    }
                }
            }
        }
        false
    }
}
