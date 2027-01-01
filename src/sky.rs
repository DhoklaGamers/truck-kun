use crate::chunk::MyVertex;

pub struct Sky {
    pub time_of_day: f32,
    pub cycle_speed: f32,
    pub time_flow: bool,
}

impl Sky {
    /// 30 in-game minutes, matching one menu adjustment step.
    pub const TIME_STEP: f32 = std::f32::consts::TAU / 48.0;

    pub fn new() -> Self {
        Self {
            // Start around late morning so the sun is already visible.
            time_of_day: std::f32::consts::PI / 3.0,
            // One full cycle ~= 20 real-time minutes.
            cycle_speed: std::f32::consts::TAU / (20.0 * 60.0),
            time_flow: true,
        }
    }

    pub fn update(&mut self, dt: f32) -> [f32; 3] {
        if self.time_flow {
            self.time_of_day = (self.time_of_day + self.cycle_speed * dt).rem_euclid(std::f32::consts::TAU);
        }
        // 0 = sunrise in the east, PI/2 = noon, PI = sunset in the west.
        [self.time_of_day.cos(), self.time_of_day.sin(), 0.0]
    }

    pub fn adjust_time(&mut self, delta: f32) {
        self.time_of_day = (self.time_of_day + delta).rem_euclid(std::f32::consts::TAU);
    }

    pub fn toggle_time_flow(&mut self) {
        self.time_flow = !self.time_flow;
    }

    /// Jump to the next major time-of-day preset: noon, sunset, midnight,
    /// sunrise. Used by Enter/click on the Options time row so day/night
    /// changes do not require many 30-minute steps.
    pub fn cycle_time_preset(&mut self) {
        const PRESETS_HOURS: [f32; 4] = [12.0, 18.0, 0.0, 6.0];
        let hour = (self.time_of_day / std::f32::consts::TAU * 24.0 + 6.0).rem_euclid(24.0);
        let mut best_delta = f32::INFINITY;
        let mut best_index = 0usize;
        for (i, &target) in PRESETS_HOURS.iter().enumerate() {
            let mut delta = (target - hour).rem_euclid(24.0);
            // If we are already sitting on a preset, advance to the next one.
            if delta < 0.02 { delta = 24.0; }
            if delta < best_delta {
                best_delta = delta;
                best_index = i;
            }
        }
        let target_hours = PRESETS_HOURS[best_index];
        self.time_of_day = ((target_hours - 6.0).rem_euclid(24.0) / 24.0) * std::f32::consts::TAU;
    }

    /// 24-hour clock where time_of_day = 0 is 06:00 (sunrise).
    pub fn clock_text(&self) -> String {
        let total_minutes = ((self.time_of_day / std::f32::consts::TAU * 24.0 * 60.0).round() as i32 + 6 * 60).rem_euclid(24 * 60);
        format!("{:02}:{:02}", total_minutes / 60, total_minutes % 60)
    }
}

pub mod vs {
    vulkano_shaders::shader! {
        ty: "vertex",
        src: r#"
            #version 450
            layout(location = 0) in vec3 position;
            layout(location = 1) in vec2 uv;
            layout(location = 2) in vec3 tint;
            layout(location = 3) in vec4 tile_rect;

            layout(location = 0) out vec2 v_uv;

            layout(push_constant) uniform PushConstants {
                vec4 sun_data;        // xyz = sun direction in VIEW space.
                vec4 camera_data;     // x = aspect, y = tan(fov/2), z = world-space sun Y.
                vec4 cam_right;       // camera basis in world space.
                vec4 cam_up;
                vec4 cam_forward;
            } pc;

            void main() {
                gl_Position = vec4(position.xy, 1.0, 1.0);
                v_uv = uv;
            }
        "#,
    }
}

pub mod fs {
    vulkano_shaders::shader! {
        ty: "fragment",
        src: r#"
            #version 450
            layout(location = 0) in vec2 v_uv;
            layout(location = 0) out vec4 f_color;

            layout(push_constant) uniform PushConstants {
                vec4 sun_data;
                vec4 camera_data;
                vec4 cam_right;
                vec4 cam_up;
                vec4 cam_forward;
            } pc;

            float hash21(vec2 p) {
                p = fract(p * vec2(123.34, 345.45));
                p += dot(p, p + 34.345);
                return fract(p.x * p.y);
            }

            float hash31(vec3 p) {
                p = fract(p * 0.1031);
                p += dot(p, p.yzx + 33.33);
                return fract((p.x + p.y) * p.z);
            }

            void main() {
                vec2 ndc = vec2(v_uv.x * 2.0 - 1.0, v_uv.y * 2.0 - 1.0);
                float aspect = pc.camera_data.x;
                float tan_half_fov = pc.camera_data.y;

                // Camera/view-space ray. Vulkan camera looks down -Z.
                vec3 view_dir = normalize(vec3(
                    ndc.x * aspect * tan_half_fov,
                    ndc.y * tan_half_fov,
                    -1.0
                ));

                vec3 sun_dir = normalize(pc.sun_data.xyz);
                vec3 moon_dir = -sun_dir;

                // Convert the view ray back into world space so the star field is fixed
                // to the sky rather than moving with the screen/cursor.
                vec3 world_dir = normalize(
                    view_dir.x * pc.cam_right.xyz +
                    view_dir.y * pc.cam_up.xyz +
                    (-view_dir.z) * pc.cam_forward.xyz
                );

                float sun_height = pc.camera_data.z;

                // Broad, smooth day/night transition.
                float daylight = smoothstep(-0.20, 0.22, sun_height);
                float twilight_band = 1.0 - smoothstep(0.02, 0.24, abs(sun_height));

                vec3 day_horizon = vec3(0.60, 0.80, 0.96);
                vec3 day_zenith = vec3(0.10, 0.32, 0.78);
                float sky_t = smoothstep(-0.10, 0.92, view_dir.y);
                vec3 day_sky = mix(day_horizon, day_zenith, sky_t);

                vec3 night_horizon = vec3(0.035, 0.045, 0.11);
                vec3 night_zenith = vec3(0.003, 0.006, 0.022);
                vec3 night_sky = mix(night_horizon, night_zenith, sky_t);

                vec3 twilight_horizon = vec3(0.34, 0.12, 0.07);
                vec3 twilight_zenith = vec3(0.10, 0.07, 0.16);
                vec3 twilight_sky = mix(twilight_horizon, twilight_zenith, sky_t);

                vec3 base_sky = mix(night_sky, day_sky, daylight);
                base_sky = mix(base_sky, twilight_sky, twilight_band * 0.75);

                // Stars: deterministic spherical-ish grid in world direction. They fade in
                // smoothly as the sky darkens and are much brighter near full night.
                float lon = atan(world_dir.z, world_dir.x) / (2.0 * 3.14159265) + 0.5;
                float lat = asin(clamp(world_dir.y, -1.0, 1.0)) / 3.14159265 + 0.5;
                vec2 star_uv = vec2(lon * 220.0, lat * 110.0);
                vec2 cell = floor(star_uv);
                vec2 local = fract(star_uv) - 0.5;
                float star_seed = hash21(cell);
                float star_size = mix(0.018, 0.030, hash21(cell + 7.13));
                float star_shape = 1.0 - smoothstep(0.0, star_size, length(local));
                float star_mask = step(0.9925, star_seed);
                float star_brightness = 0.55 + 0.45 * hash21(cell + 17.71);
                float star_visibility = (1.0 - daylight) * (1.0 - twilight_band * 0.92);
                float stars = star_shape * star_mask * star_brightness * star_visibility;
                // A second, sparser layer adds a few brighter stars.
                vec2 sparse_cell = floor(star_uv * 0.42);
                float sparse_seed = hash21(sparse_cell + 91.7);
                float sparse_shape = 1.0 - smoothstep(0.0, 0.045, length(fract(star_uv * 0.42) - 0.5));
                float sparse = sparse_shape * step(0.9965, sparse_seed) * 1.5 * star_visibility;
                vec3 star_color = vec3(0.78, 0.86, 1.0);

                float sun_angle = dot(view_dir, sun_dir);
                float sun_disk = smoothstep(0.9958, 0.99915, sun_angle)
                    * smoothstep(-0.10, 0.08, sun_dir.y);
                float sun_glow = pow(max(sun_angle, 0.0), 72.0) * 0.35 * daylight;

                float moon_angle = dot(view_dir, moon_dir);
                float moon_disk = smoothstep(0.9958, 0.99915, moon_angle) * (1.0 - daylight);
                float moon_glow = pow(max(moon_angle, 0.0), 24.0) * 0.10 * (1.0 - daylight);

                vec3 final_color = base_sky;
                final_color += star_color * (stars + sparse);
                final_color += vec3(1.0, 0.88, 0.58) * sun_disk;
                final_color += vec3(1.0, 0.78, 0.45) * sun_glow;
                final_color += vec3(0.90, 0.94, 1.0) * moon_disk;
                final_color += vec3(0.55, 0.65, 1.0) * moon_glow;

                f_color = vec4(final_color, 1.0);
            }
        "#,
    }
}

pub fn build_sky_quad() -> (Vec<MyVertex>, Vec<u32>) {
    (
        vec![
            MyVertex {
                position: [-1.0, -1.0, 0.0],
                uv: [0.0, 1.0],
                tint: [1.0, 1.0, 1.0],
                tile_rect: [0.0, 0.0, 1.0, 1.0],
            },
            MyVertex {
                position: [1.0, -1.0, 0.0],
                uv: [1.0, 1.0],
                tint: [1.0, 1.0, 1.0],
                tile_rect: [0.0, 0.0, 1.0, 1.0],
            },
            MyVertex {
                position: [1.0, 1.0, 0.0],
                uv: [1.0, 0.0],
                tint: [1.0, 1.0, 1.0],
                tile_rect: [0.0, 0.0, 1.0, 1.0],
            },
            MyVertex {
                position: [-1.0, 1.0, 0.0],
                uv: [0.0, 0.0],
                tint: [1.0, 1.0, 1.0],
                tile_rect: [0.0, 0.0, 1.0, 1.0],
            },
        ],
        vec![0, 1, 2, 0, 2, 3],
    )
}
