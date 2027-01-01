use std::sync::Arc;
use vulkano::pipeline::graphics::vertex_input::Vertex;
use vulkano::{
    buffer::{Buffer, BufferCreateInfo, BufferUsage},
    command_buffer::{
        allocator::StandardCommandBufferAllocator,
        AutoCommandBufferBuilder, CommandBufferUsage, CopyBufferToImageInfo,
        PrimaryCommandBufferAbstract,
    },
    descriptor_set::{
        allocator::StandardDescriptorSetAllocator, PersistentDescriptorSet, WriteDescriptorSet,
    },
    device::{Device, Queue},
    format::Format,
    image::{
        sampler::{Filter, Sampler, SamplerCreateInfo},
        view::ImageView,
        Image, ImageCreateInfo, ImageType, ImageUsage,
    },
    memory::allocator::{AllocationCreateInfo, MemoryTypeFilter, StandardMemoryAllocator},
    pipeline::{
        graphics::{
            color_blend::{AttachmentBlend, ColorBlendAttachmentState, ColorBlendState},
            depth_stencil::{CompareOp, DepthState, DepthStencilState},
            input_assembly::InputAssemblyState,
            multisample::MultisampleState,
            rasterization::{CullMode, FrontFace, RasterizationState},
            vertex_input::VertexDefinition,
            viewport::{Viewport, ViewportState},
            GraphicsPipelineCreateInfo,
        },
        layout::PipelineDescriptorSetLayoutCreateInfo,
        DynamicState, GraphicsPipeline, Pipeline, PipelineLayout, PipelineShaderStageCreateInfo,
    },
    render_pass::{Framebuffer, FramebufferCreateInfo, RenderPass, Subpass},
    sync::GpuFuture,
};
use crate::chunk::{MyVertex, PackedVertex};
use crate::textures::{generate_atlas, ATLAS_HEIGHT, ATLAS_WIDTH};

pub mod vs {
    vulkano_shaders::shader! {
        ty: "vertex",
        src: r"
            #version 450
            layout(location = 0) in vec3 position;
            layout(location = 1) in vec2 uv;
            layout(location = 2) in vec3 tint;
            layout(location = 3) in vec4 tile_rect;

            layout(location = 0) out vec2 v_uv;
            layout(location = 1) out vec3 v_tint;
            layout(location = 2) out vec3 v_world_pos;
            layout(location = 3) out vec4 v_tile_rect;
            layout(location = 4) out vec3 v_light;
            layout(location = 5) out vec3 v_fog_color;
            layout(location = 6) out float v_fog_factor;

            layout(push_constant) uniform PushConstants {
                mat4 mvp;
                vec4 chunk_data; // x = y-offset, y = ui_flag, w = visibility
                vec4 sun_data;   // xyz = sun direction
                vec4 cam_pos;    // xyz = camera position
            } pc;

            void main() {
                vec3 animated_pos = position;
                animated_pos.y += pc.chunk_data.x;

                gl_Position = pc.mvp * vec4(animated_pos, 1.0);
                v_uv = uv;
                v_tint = tint;
                v_world_pos = animated_pos;
                v_tile_rect = tile_rect;

                // UI reuses the same vertex format/pipeline. Skip world-lighting work there.
                if (pc.chunk_data.y > 0.5) {
                    v_light = vec3(1.0);
                    v_fog_color = vec3(0.0);
                    v_fog_factor = 0.0;
                    return;
                }

                // The CPU supplies a normalized sun direction. All terms below are constant
                // across a face, so they belong in the vertex stage rather than being recomputed
                // for every covered pixel on the weak integrated GPU.
                vec3 sun_dir = pc.sun_data.xyz;
                float sun_height = clamp(sun_dir.y, -1.0, 1.0);
                float sun_visible = smoothstep(-0.10, 0.10, sun_height);
                float ndotl = max(dot(tint, sun_dir), 0.0);
                float direct = ndotl * sun_visible;

                float hemisphere = clamp(tint.y * 0.5 + 0.5, 0.0, 1.0);
                float daylight = smoothstep(-0.18, 0.24, sun_height);
                float twilight = 1.0 - smoothstep(0.02, 0.28, abs(sun_height));

                vec3 day_sky = vec3(0.22, 0.31, 0.42);
                vec3 day_ground = vec3(0.055, 0.050, 0.042);
                vec3 night_sky = vec3(0.018, 0.024, 0.055);
                vec3 night_ground = vec3(0.008, 0.010, 0.018);

                vec3 sky_ambient = mix(night_sky, day_sky, daylight);
                vec3 ground_ambient = mix(night_ground, day_ground, daylight);
                vec3 ambient = mix(ground_ambient, sky_ambient, hemisphere);

                float warm = 1.0 - smoothstep(0.03, 0.34, max(sun_height, 0.0));
                vec3 sun_color = mix(vec3(1.0, 0.63, 0.32), vec3(1.0, 0.96, 0.88), 1.0 - warm);
                float sun_energy = mix(0.95, 1.35, daylight);
                vec3 twilight_fill = vec3(0.08, 0.035, 0.07) * (twilight * 0.35);
                v_light = ambient + twilight_fill + sun_color * (direct * sun_energy);

                float dist = distance(pc.cam_pos.xyz, animated_pos);
                // sun_data.w / cam_pos.w carry fog start/end scaled to render distance.
                float fog_start = pc.sun_data.w;
                float fog_end = max(pc.cam_pos.w, fog_start + 1.0);
                v_fog_factor = clamp((dist - fog_start) / (fog_end - fog_start), 0.0, 1.0);
                vec3 fog_day = vec3(0.48, 0.66, 0.82);
                vec3 fog_twilight = vec3(0.18, 0.08, 0.10);
                vec3 fog_night = vec3(0.018, 0.024, 0.055);
                vec3 fog_color = mix(fog_night, fog_day, daylight);
                fog_color = mix(fog_color, fog_twilight, twilight * 0.55);
                v_fog_color = pow(fog_color, vec3(2.2));
            }
        ",
    }
}

pub mod fs {
    vulkano_shaders::shader! {
        ty: "fragment",
        src: r"
            #version 450
            layout(location = 0) in vec2 v_uv;
            layout(location = 1) in vec3 v_tint;
            layout(location = 2) in vec3 v_world_pos;
            layout(location = 3) in vec4 v_tile_rect;
            layout(location = 4) in vec3 v_light;
            layout(location = 5) in vec3 v_fog_color;
            layout(location = 6) in float v_fog_factor;

            layout(location = 0) out vec4 f_color;

            layout(set = 0, binding = 0) uniform sampler2D atlas;

            layout(push_constant) uniform PushConstants {
                mat4 mvp;
                vec4 chunk_data; // x = y-offset, y = ui_flag, w = visibility
                vec4 sun_data;   // xyz = normalized world-space sun direction
                vec4 cam_pos;    // xyz = camera position
            } pc;

            void main() {
                vec4 tex_color;
                if (pc.chunk_data.y <= 0.5) {
                    // World voxels use exact texel addressing. This avoids atlas filtering/LOD
                    // artifacts at the discontinuities created by fract() on greedy quads.
                    // Each atlas tile is 16x16 and the generated atlas is 128x80.
                    const vec2 ATLAS_SIZE = vec2(128.0, 80.0);
                    const float TILE_SIZE = 16.0;
                    vec2 tile_origin_uv = v_tile_rect.xy;
                    ivec2 tile_origin = ivec2(round(tile_origin_uv * ATLAS_SIZE));
                    vec2 local = fract(v_uv);
                    ivec2 local_texel = ivec2(clamp(floor(local * TILE_SIZE), vec2(0.0), vec2(TILE_SIZE - 1.0)));
                    tex_color = texelFetch(atlas, tile_origin + local_texel, 0);
                } else {
                    tex_color = texture(atlas, v_uv);
                }
                if (tex_color.a < 0.1) discard;

                // UI elements use the same vertex format, so tint remains a color there.
                if (pc.chunk_data.y > 0.5) {
                    f_color = vec4(tex_color.rgb * v_tint, tex_color.a);
                    return;
                }

                float visibility = clamp(pc.chunk_data.w, 0.0, 1.0);
                if (visibility < 0.999) {
                    vec3 cell = floor(v_world_pos * 3.0);
                    float noise = fract(sin(dot(cell, vec3(12.9898, 78.233, 37.719))) * 43758.5453);
                    if (noise > visibility) discard;
                }

                // Lighting and fog-frame constants are interpolated from the vertex stage.
                // Only the texture decode, transient streaming dissolve, and final fog blend
                // remain in the fragment stage.
                vec3 albedo_linear = pow(max(tex_color.rgb, vec3(0.0)), vec3(2.2));
                vec3 lit_linear = albedo_linear * v_light;
                lit_linear = mix(lit_linear, v_fog_color, v_fog_factor);
                vec3 final_color = pow(max(lit_linear, vec3(0.0)), vec3(1.0 / 2.2));
                f_color = vec4(final_color, 1.0);
            }
        ",
    }
}

pub mod world_vs {
    vulkano_shaders::shader! {
        ty: "vertex",
        src: r"
            #version 450
            layout(location = 0) in uint data;

            layout(location = 0) out vec2 v_uv;
            layout(location = 1) out vec3 v_world_pos;
            layout(location = 2) flat out uint v_tile;
            layout(location = 3) out vec3 v_light;

            layout(push_constant) uniform PushConstants {
                mat4 mvp;
                vec4 origin; // xyz chunk origin, w visibility
                vec4 sun;    // xyz sun direction, w fog start
                vec4 cam;    // xyz camera position, w fog end
            } pc;

            void main() {
                uint x = data & 31u;
                uint z = (data >> 5u) & 31u;
                uint y = (data >> 10u) & 1023u;
                uint dir = (data >> 20u) & 7u;
                uint ao = (data >> 23u) & 3u;
                uint tile = (data >> 25u) & 63u;

                vec3 local = vec3(float(x), float(y), float(z));
                vec3 world_pos = pc.origin.xyz + local;
                gl_Position = pc.mvp * vec4(world_pos, 1.0);

                vec2 uv;
                vec3 normal;
                if (dir == 0u) { uv = vec2(local.z, 16.0 - local.y); normal = vec3(1.0, 0.0, 0.0); }
                else if (dir == 1u) { uv = vec2(16.0 - local.z, 16.0 - local.y); normal = vec3(-1.0, 0.0, 0.0); }
                else if (dir == 2u) { uv = vec2(local.x, 16.0 - local.z); normal = vec3(0.0, 1.0, 0.0); }
                else if (dir == 3u) { uv = vec2(local.x, local.z); normal = vec3(0.0, -1.0, 0.0); }
                else if (dir == 4u) { uv = vec2(local.x, 16.0 - local.y); normal = vec3(0.0, 0.0, 1.0); }
                else { uv = vec2(local.x, 16.0 - local.y); normal = vec3(0.0, 0.0, -1.0); }

                v_uv = uv;
                v_world_pos = world_pos;
                v_tile = tile;

                vec3 sun_dir = pc.sun.xyz;
                float sun_height = clamp(sun_dir.y, -1.0, 1.0);
                float sun_visible = smoothstep(-0.10, 0.10, sun_height);
                float ndotl = max(dot(normal, sun_dir), 0.0);
                float direct = ndotl * sun_visible;

                float hemisphere = clamp(normal.y * 0.5 + 0.5, 0.0, 1.0);
                float daylight = smoothstep(-0.18, 0.24, sun_height);
                float twilight = 1.0 - smoothstep(0.02, 0.28, abs(sun_height));

                vec3 day_sky = vec3(0.22, 0.31, 0.42);
                vec3 day_ground = vec3(0.055, 0.050, 0.042);
                vec3 night_sky = vec3(0.018, 0.024, 0.055);
                vec3 night_ground = vec3(0.008, 0.010, 0.018);

                vec3 sky_ambient = mix(night_sky, day_sky, daylight);
                vec3 ground_ambient = mix(night_ground, day_ground, daylight);
                vec3 ambient = mix(ground_ambient, sky_ambient, hemisphere);

                float warm = 1.0 - smoothstep(0.03, 0.34, max(sun_height, 0.0));
                vec3 sun_color = mix(vec3(1.0, 0.63, 0.32), vec3(1.0, 0.96, 0.88), 1.0 - warm);
                float sun_energy = mix(0.95, 1.35, daylight);
                vec3 twilight_fill = vec3(0.08, 0.035, 0.07) * (twilight * 0.35);

                float ao_factor = mix(0.45, 1.0, float(ao) / 3.0);
                v_light = (ambient + twilight_fill + sun_color * (direct * sun_energy)) * ao_factor;
            }
        ",
    }
}

pub mod world_fs {
    vulkano_shaders::shader! {
        ty: "fragment",
        src: r"
            #version 450
            layout(location = 0) in vec2 v_uv;
            layout(location = 1) in vec3 v_world_pos;
            layout(location = 2) flat in uint v_tile;
            layout(location = 3) in vec3 v_light;
            layout(location = 0) out vec4 f_color;

            layout(set = 0, binding = 0) uniform sampler2D atlas;

            layout(push_constant) uniform PushConstants {
                mat4 mvp;
                vec4 origin;
                vec4 sun;
                vec4 cam;
            } pc;

            void main() {
                const int ATLAS_TILES_X = 8;
                const int TILE_SIZE = 16;
                ivec2 tile_origin = ivec2(int(v_tile) % ATLAS_TILES_X, int(v_tile) / ATLAS_TILES_X) * TILE_SIZE;
                vec2 local = fract(v_uv);
                ivec2 local_texel = ivec2(clamp(floor(local * float(TILE_SIZE)), vec2(0.0), vec2(float(TILE_SIZE - 1))));
                vec4 tex_color = texelFetch(atlas, tile_origin + local_texel, 0);

                float visibility = clamp(pc.origin.w, 0.0, 1.0);
                if (visibility < 0.999) {
                    vec3 cell = floor(v_world_pos * 3.0);
                    float noise = fract(sin(dot(cell, vec3(12.9898, 78.233, 37.719))) * 43758.5453);
                    if (noise > visibility) discard;
                }

                vec3 albedo_linear = pow(max(tex_color.rgb, vec3(0.0)), vec3(2.2));
                vec3 lit_linear = albedo_linear * v_light;

                // Spherical (radial distance) smooth fog over the last 25% of
                // the render distance, fully opaque at fog_end.
                float dist = length(v_world_pos - pc.cam.xyz);
                float fog_factor = smoothstep(pc.sun.w, max(pc.cam.w, pc.sun.w + 1.0), dist);
                float sun_height = clamp(pc.sun.y, -1.0, 1.0);
                float daylight = smoothstep(-0.20, 0.22, sun_height);
                float twilight_band = 1.0 - smoothstep(0.02, 0.24, abs(sun_height));
                vec3 day_horizon = vec3(0.60, 0.80, 0.96);
                vec3 night_horizon = vec3(0.035, 0.045, 0.11);
                vec3 twilight_horizon = vec3(0.34, 0.12, 0.07);
                vec3 horizon = mix(night_horizon, day_horizon, daylight);
                horizon = mix(horizon, twilight_horizon, twilight_band * 0.75);
                lit_linear = mix(lit_linear, pow(horizon, vec3(2.2)), fog_factor);

                f_color = vec4(pow(max(lit_linear, vec3(0.0)), vec3(1.0 / 2.2)), 1.0);
            }
        ",
    }
}

pub mod world_cutout_fs {
    vulkano_shaders::shader! {
        ty: "fragment",
        src: r"
            #version 450
            layout(location = 0) in vec2 v_uv;
            layout(location = 1) in vec3 v_world_pos;
            layout(location = 2) flat in uint v_tile;
            layout(location = 3) in vec3 v_light;
            layout(location = 0) out vec4 f_color;

            layout(set = 0, binding = 0) uniform sampler2D atlas;

            layout(push_constant) uniform PushConstants {
                mat4 mvp;
                vec4 origin;
                vec4 sun;
                vec4 cam;
            } pc;

            void main() {
                const int ATLAS_TILES_X = 8;
                const int TILE_SIZE = 16;
                ivec2 tile_origin = ivec2(int(v_tile) % ATLAS_TILES_X, int(v_tile) / ATLAS_TILES_X) * TILE_SIZE;
                vec2 local = fract(v_uv);
                ivec2 local_texel = ivec2(clamp(floor(local * float(TILE_SIZE)), vec2(0.0), vec2(float(TILE_SIZE - 1))));
                vec4 tex_color = texelFetch(atlas, tile_origin + local_texel, 0);
                if (tex_color.a < 0.1) discard;

                float visibility = clamp(pc.origin.w, 0.0, 1.0);
                if (visibility < 0.999) {
                    vec3 cell = floor(v_world_pos * 3.0);
                    float noise = fract(sin(dot(cell, vec3(12.9898, 78.233, 37.719))) * 43758.5453);
                    if (noise > visibility) discard;
                }

                vec3 albedo_linear = pow(max(tex_color.rgb, vec3(0.0)), vec3(2.2));
                vec3 lit_linear = albedo_linear * v_light;

                // Spherical (radial distance) smooth fog over the last 25% of
                // the render distance, fully opaque at fog_end.
                float dist = length(v_world_pos - pc.cam.xyz);
                float fog_factor = smoothstep(pc.sun.w, max(pc.cam.w, pc.sun.w + 1.0), dist);
                float sun_height = clamp(pc.sun.y, -1.0, 1.0);
                float daylight = smoothstep(-0.20, 0.22, sun_height);
                float twilight_band = 1.0 - smoothstep(0.02, 0.24, abs(sun_height));
                vec3 day_horizon = vec3(0.60, 0.80, 0.96);
                vec3 night_horizon = vec3(0.035, 0.045, 0.11);
                vec3 twilight_horizon = vec3(0.34, 0.12, 0.07);
                vec3 horizon = mix(night_horizon, day_horizon, daylight);
                horizon = mix(horizon, twilight_horizon, twilight_band * 0.75);
                lit_linear = mix(lit_linear, pow(horizon, vec3(2.2)), fog_factor);

                f_color = vec4(pow(max(lit_linear, vec3(0.0)), vec3(1.0 / 2.2)), 1.0);
            }
        ",
    }
}

pub fn create_world_pipeline(
    device: Arc<Device>,
    vs: Arc<vulkano::shader::ShaderModule>,
    fs: Arc<vulkano::shader::ShaderModule>,
    subpass: Subpass,
    viewport: Viewport,
) -> Arc<GraphicsPipeline> {
    let vs_entry = vs.entry_point("main").unwrap();
    let fs_entry = fs.entry_point("main").unwrap();

    let vertex_input_state = PackedVertex::per_vertex()
        .definition(&vs_entry.info().input_interface)
        .unwrap();

    let stages = [
        PipelineShaderStageCreateInfo::new(vs_entry),
        PipelineShaderStageCreateInfo::new(fs_entry),
    ];

    let layout = PipelineLayout::new(
        device.clone(),
        PipelineDescriptorSetLayoutCreateInfo::from_stages(&stages)
            .into_pipeline_layout_create_info(device.clone())
            .unwrap(),
    )
    .unwrap();

    GraphicsPipeline::new(
        device,
        None,
        GraphicsPipelineCreateInfo {
            stages: stages.into_iter().collect(),
            vertex_input_state: Some(vertex_input_state),
            input_assembly_state: Some(InputAssemblyState::default()),
            viewport_state: Some(ViewportState {
                viewports: [viewport].into_iter().collect(),
                ..Default::default()
            }),
            rasterization_state: Some(RasterizationState {
                cull_mode: CullMode::Back,
                front_face: FrontFace::CounterClockwise,
                ..Default::default()
            }),
            multisample_state: Some(MultisampleState::default()),
            color_blend_state: Some(ColorBlendState::with_attachment_states(
                subpass.num_color_attachments(),
                ColorBlendAttachmentState::default(),
            )),
            depth_stencil_state: Some(DepthStencilState {
                depth: Some(DepthState::simple()),
                ..Default::default()
            }),
            dynamic_state: [DynamicState::Viewport].into_iter().collect(),
            subpass: Some(subpass.into()),
            ..GraphicsPipelineCreateInfo::layout(layout)
        },
    )
    .unwrap()
}

/// Alpha-blended pass reserved for water/fluid geometry. It shares the world
/// packed vertex format and shaders, disables depth writes so translucent faces
/// can be drawn back-to-front after opaque/cutout terrain in the same pass.
pub fn create_world_blended_pipeline(
    device: Arc<Device>,
    vs: Arc<vulkano::shader::ShaderModule>,
    fs: Arc<vulkano::shader::ShaderModule>,
    subpass: Subpass,
    viewport: Viewport,
) -> Arc<GraphicsPipeline> {
    let vs_entry = vs.entry_point("main").unwrap();
    let fs_entry = fs.entry_point("main").unwrap();

    let vertex_input_state = PackedVertex::per_vertex()
        .definition(&vs_entry.info().input_interface)
        .unwrap();

    let stages = [
        PipelineShaderStageCreateInfo::new(vs_entry),
        PipelineShaderStageCreateInfo::new(fs_entry),
    ];

    let layout = PipelineLayout::new(
        device.clone(),
        PipelineDescriptorSetLayoutCreateInfo::from_stages(&stages)
            .into_pipeline_layout_create_info(device.clone())
            .unwrap(),
    )
    .unwrap();

    GraphicsPipeline::new(
        device,
        None,
        GraphicsPipelineCreateInfo {
            stages: stages.into_iter().collect(),
            vertex_input_state: Some(vertex_input_state),
            input_assembly_state: Some(InputAssemblyState::default()),
            viewport_state: Some(ViewportState {
                viewports: [viewport].into_iter().collect(),
                ..Default::default()
            }),
            rasterization_state: Some(RasterizationState {
                cull_mode: CullMode::Back,
                front_face: FrontFace::CounterClockwise,
                ..Default::default()
            }),
            multisample_state: Some(MultisampleState::default()),
            color_blend_state: Some(ColorBlendState::with_attachment_states(
                subpass.num_color_attachments(),
                ColorBlendAttachmentState {
                    blend: Some(AttachmentBlend::alpha()),
                    ..Default::default()
                },
            )),
            depth_stencil_state: Some(DepthStencilState {
                depth: Some(DepthState {
                    write_enable: false,
                    compare_op: CompareOp::Less,
                }),
                ..Default::default()
            }),
            dynamic_state: [DynamicState::Viewport].into_iter().collect(),
            subpass: Some(subpass.into()),
            ..GraphicsPipelineCreateInfo::layout(layout)
        },
    )
    .unwrap()
}

pub fn create_ui_pipeline(
    device: Arc<Device>,
    vs: Arc<vulkano::shader::ShaderModule>,
    fs: Arc<vulkano::shader::ShaderModule>,
    subpass: Subpass,
    viewport: Viewport,
) -> Arc<GraphicsPipeline> {
    let vs_entry = vs.entry_point("main").unwrap();
    let fs_entry = fs.entry_point("main").unwrap();

    let vertex_input_state = MyVertex::per_vertex()
        .definition(&vs_entry.info().input_interface)
        .unwrap();

    let stages = [
        PipelineShaderStageCreateInfo::new(vs_entry),
        PipelineShaderStageCreateInfo::new(fs_entry),
    ];

    let layout = PipelineLayout::new(
        device.clone(),
        PipelineDescriptorSetLayoutCreateInfo::from_stages(&stages)
            .into_pipeline_layout_create_info(device.clone())
            .unwrap(),
    )
    .unwrap();

    GraphicsPipeline::new(
        device,
        None,
        GraphicsPipelineCreateInfo {
            stages: stages.into_iter().collect(),
            vertex_input_state: Some(vertex_input_state),
            input_assembly_state: Some(InputAssemblyState::default()),
            viewport_state: Some(ViewportState {
                viewports: [viewport].into_iter().collect(),
                ..Default::default()
            }),
            rasterization_state: Some(RasterizationState {
                cull_mode: CullMode::None,
                front_face: FrontFace::CounterClockwise,
                ..Default::default()
            }),
            multisample_state: Some(MultisampleState::default()),
            color_blend_state: Some(ColorBlendState::with_attachment_states(
                subpass.num_color_attachments(),
                ColorBlendAttachmentState::default(),
            )),
            depth_stencil_state: Some(DepthStencilState::default()), 
            dynamic_state: [DynamicState::Viewport].into_iter().collect(),
            subpass: Some(subpass.into()),
            ..GraphicsPipelineCreateInfo::layout(layout)
        },
    )
    .unwrap()
}

pub fn create_framebuffers(
    memory_allocator: Arc<StandardMemoryAllocator>,
    images: &[Arc<Image>],
    render_pass: Arc<RenderPass>,
) -> Vec<Arc<Framebuffer>> {
    let extent = images[0].extent();

    images
        .iter()
        .map(|image| {
            // Each swapchain image needs its own depth attachment: two frames
            // may be in flight at once, and sharing one depth image across
            // framebuffers makes Vulkan reject the second concurrent render pass.
            let depth_image = Image::new(
                memory_allocator.clone(),
                ImageCreateInfo {
                    image_type: ImageType::Dim2d,
                    format: Format::D16_UNORM,
                    extent,
                    usage: ImageUsage::DEPTH_STENCIL_ATTACHMENT | ImageUsage::TRANSIENT_ATTACHMENT,
                    ..Default::default()
                },
                AllocationCreateInfo::default(),
            )
            .unwrap();
            let depth_view = ImageView::new_default(depth_image).unwrap();
            let view = ImageView::new_default(image.clone()).unwrap();
            Framebuffer::new(
                render_pass.clone(),
                FramebufferCreateInfo {
                    attachments: vec![view, depth_view],
                    ..Default::default()
                },
            )
            .unwrap()
        })
        .collect()
}

pub fn load_atlas_texture(
    device: Arc<Device>,
    queue: Arc<Queue>,
    memory_allocator: Arc<StandardMemoryAllocator>,
    command_buffer_allocator: &StandardCommandBufferAllocator,
    pipeline: &GraphicsPipeline,
) -> Arc<PersistentDescriptorSet> {
    let atlas_image = generate_atlas();
    let rgba_bytes = atlas_image.into_raw();

    let staging_buffer = Buffer::from_iter(
        memory_allocator.clone(),
        BufferCreateInfo {
            usage: BufferUsage::TRANSFER_SRC,
            ..Default::default()
        },
        AllocationCreateInfo {
            memory_type_filter: MemoryTypeFilter::PREFER_HOST
                | MemoryTypeFilter::HOST_SEQUENTIAL_WRITE,
            ..Default::default()
        },
        rgba_bytes,
    )
    .expect("failed to create texture staging buffer");

    let gpu_image = Image::new(
        memory_allocator,
        ImageCreateInfo {
            image_type: ImageType::Dim2d,
            format: Format::R8G8B8A8_SRGB,
            extent: [ATLAS_WIDTH, ATLAS_HEIGHT, 1],
            usage: ImageUsage::TRANSFER_DST | ImageUsage::SAMPLED,
            ..Default::default()
        },
        AllocationCreateInfo::default(),
    )
    .expect("failed to create GPU texture image");

    let mut upload_builder = AutoCommandBufferBuilder::primary(
        command_buffer_allocator,
        queue.queue_family_index(),
        CommandBufferUsage::OneTimeSubmit,
    )
    .unwrap();

    upload_builder
        .copy_buffer_to_image(CopyBufferToImageInfo::buffer_image(
            staging_buffer,
            gpu_image.clone(),
        ))
        .unwrap();

    let upload_future = upload_builder
        .build()
        .unwrap()
        .execute(queue)
        .unwrap();

    upload_future
        .then_signal_fence_and_flush()
        .unwrap()
        .wait(None)
        .unwrap();

    let image_view = ImageView::new_default(gpu_image).unwrap();

    let sampler = Sampler::new(
        device.clone(),
        SamplerCreateInfo {
            mag_filter: Filter::Nearest,
            min_filter: Filter::Nearest,
            ..Default::default()
        },
    )
    .unwrap();

    let descriptor_set_allocator =
        StandardDescriptorSetAllocator::new(device, Default::default());

    let layout = pipeline.layout().set_layouts()[0].clone();

    PersistentDescriptorSet::new(
        &descriptor_set_allocator,
        layout,
        [WriteDescriptorSet::image_view_sampler(0, image_view, sampler)],
        [],
    )
    .expect("failed to create atlas descriptor set")
}

pub fn create_sky_pipeline(
    device: Arc<Device>,
    vs: Arc<vulkano::shader::ShaderModule>,
    fs: Arc<vulkano::shader::ShaderModule>,
    subpass: Subpass,
    viewport: Viewport,
) -> Arc<GraphicsPipeline> {
    let vs_entry = vs.entry_point("main").unwrap();
    let fs_entry = fs.entry_point("main").unwrap();

    let vertex_input_state = MyVertex::per_vertex()
        .definition(&vs_entry.info().input_interface)
        .unwrap();

    let stages = [
        PipelineShaderStageCreateInfo::new(vs_entry),
        PipelineShaderStageCreateInfo::new(fs_entry),
    ];

    let layout = PipelineLayout::new(
        device.clone(),
        PipelineDescriptorSetLayoutCreateInfo::from_stages(&stages)
            .into_pipeline_layout_create_info(device.clone())
            .unwrap(),
    )
    .unwrap();

    GraphicsPipeline::new(
        device,
        None,
        GraphicsPipelineCreateInfo {
            stages: stages.into_iter().collect(),
            vertex_input_state: Some(vertex_input_state),
            input_assembly_state: Some(InputAssemblyState::default()),
            viewport_state: Some(ViewportState {
                viewports: [viewport].into_iter().collect(),
                ..Default::default()
            }),
            rasterization_state: Some(RasterizationState {
                cull_mode: CullMode::None, 
                front_face: FrontFace::CounterClockwise,
                ..Default::default()
            }),
            multisample_state: Some(MultisampleState::default()),
            color_blend_state: Some(ColorBlendState::with_attachment_states(
                subpass.num_color_attachments(),
                ColorBlendAttachmentState::default(),
            )),
            depth_stencil_state: Some(DepthStencilState {
                // The fullscreen sky lives at depth 1.0. With terrain rendered first,
                // LessOrEqual rejects sky fragments anywhere opaque terrain already wrote
                // a closer depth value. Depth writes stay disabled so the sky never replaces
                // the terrain depth buffer.
                depth: Some(DepthState {
                    write_enable: false,
                    compare_op: CompareOp::LessOrEqual,
                }),
                ..Default::default()
            }),
            dynamic_state: [DynamicState::Viewport].into_iter().collect(),
            subpass: Some(subpass.into()),
            ..GraphicsPipelineCreateInfo::layout(layout)
        },
    )
    .unwrap()
}
