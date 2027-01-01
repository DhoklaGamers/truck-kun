mod chunk;
mod mesher;
mod culling;
mod biomes;
mod caves;
mod terrain;
mod blocks;
mod gui;
mod gameplay;
mod game_mode;
mod creative;
mod hotbar;
mod keybinds;
mod player;
mod renderer;
mod sky;
mod textures;
mod world;
mod worldgen;

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::mpsc;
use std::sync::Arc;
use std::time::{Duration, Instant};

use rayon::prelude::*;

use chunk::{
    BlockType, Chunk, IndexRange, MyVertex, NeighborChunks, PackedVertex, SectionMesh,
    ALL_FACE_BITS, CHUNK_SIZE, SECTION_COUNT, SECTION_SIZE,
};
use player::Player;
use renderer::{create_framebuffers, create_ui_pipeline, create_sky_pipeline, create_world_blended_pipeline, create_world_pipeline, fs, vs};
use gui::{build_menu_mesh, MenuAction, PauseMenu, Settings};
use gameplay::BlockAction;
use game_mode::GameMode;
use creative::CreativeInventory;
use hotbar::Hotbar;
use keybinds::KeyBinds;
use world::World;

use vulkano::{
    buffer::{Buffer, BufferCreateInfo, BufferUsage, Subbuffer},
    command_buffer::{
        allocator::{StandardCommandBufferAllocator, StandardCommandBufferAllocatorCreateInfo},
        AutoCommandBufferBuilder, CommandBufferInheritanceInfo, CommandBufferUsage,
        RenderPassBeginInfo, SecondaryAutoCommandBuffer, SubpassBeginInfo, SubpassContents,
        SubpassEndInfo,
    },
    descriptor_set::PersistentDescriptorSet,
    device::{
        physical::PhysicalDeviceType, Device, DeviceCreateInfo, DeviceExtensions, QueueCreateInfo, QueueFlags,
    },
    format::Format,
    image::ImageUsage,
    instance::{Instance, InstanceCreateFlags, InstanceCreateInfo},
    memory::allocator::{AllocationCreateInfo, MemoryTypeFilter, StandardMemoryAllocator},
    pipeline::{graphics::viewport::Viewport, GraphicsPipeline, Pipeline, PipelineBindPoint},
    render_pass::Subpass,
    swapchain::{PresentMode, Surface, Swapchain, SwapchainCreateInfo, SwapchainPresentInfo},
    sync::GpuFuture,
    Validated, VulkanError, VulkanLibrary,
};
use winit::{
    event::{DeviceEvent, ElementState, Event, MouseButton, WindowEvent},
    event_loop::{ControlFlow, EventLoop},
    keyboard::{KeyCode, PhysicalKey},
    window::{CursorGrabMode, WindowBuilder},
};

struct ChunkRenderData {
    vbuf: Subbuffer<[PackedVertex]>,
    ibuf: Subbuffer<[u32]>,
    /// Whole-chunk index range per render pass (opaque / cutout / blended).
    ranges: [IndexRange; 3],
    /// Per-section metadata for full-detail chunks. Empty for LOD meshes.
    sections: Vec<SectionMesh>,
    max_height: f32,
    lod_stride: usize,
    /// 0 = hidden, 1 = fully visible. Used for an opaque dissolve so chunk
    /// streaming never needs alpha blending or a moving-world transform.
    visibility: f32,
    is_removing: bool,
}

const CHUNK_LOAD_TIME: f32 = 0.28;
const CHUNK_UNLOAD_TIME: f32 = 0.22;

fn set_mouse_grab(window: &winit::window::Window, grabbed: bool) {
    if grabbed {
        let _ = window
            .set_cursor_grab(CursorGrabMode::Locked)
            .or_else(|_| window.set_cursor_grab(CursorGrabMode::Confined));
        window.set_cursor_visible(false);
    } else {
        let _ = window.set_cursor_grab(CursorGrabMode::None);
        window.set_cursor_visible(true);
    }
}

fn create_buffers(
    allocator: Arc<StandardMemoryAllocator>,
    vertices: Vec<PackedVertex>,
    indices: Vec<u32>,
) -> (Subbuffer<[PackedVertex]>, Subbuffer<[u32]>) {
    let vbuf = Buffer::from_iter(
        allocator.clone(),
        BufferCreateInfo { usage: BufferUsage::VERTEX_BUFFER, ..Default::default() },
        AllocationCreateInfo { memory_type_filter: MemoryTypeFilter::PREFER_DEVICE | MemoryTypeFilter::HOST_SEQUENTIAL_WRITE, ..Default::default() },
        vertices,
    ).unwrap();

    let ibuf = Buffer::from_iter(
        allocator,
        BufferCreateInfo { usage: BufferUsage::INDEX_BUFFER, ..Default::default() },
        AllocationCreateInfo { memory_type_filter: MemoryTypeFilter::PREFER_DEVICE | MemoryTypeFilter::HOST_SEQUENTIAL_WRITE, ..Default::default() },
        indices,
    ).unwrap();

    (vbuf, ibuf)
}

fn create_ui_geometry_buffers(
    allocator: Arc<StandardMemoryAllocator>,
    vertices: Vec<MyVertex>,
    indices: Vec<u32>,
) -> (Subbuffer<[MyVertex]>, Subbuffer<[u32]>) {
    let vbuf = Buffer::from_iter(
        allocator.clone(),
        BufferCreateInfo { usage: BufferUsage::VERTEX_BUFFER, ..Default::default() },
        AllocationCreateInfo { memory_type_filter: MemoryTypeFilter::PREFER_DEVICE | MemoryTypeFilter::HOST_SEQUENTIAL_WRITE, ..Default::default() },
        vertices,
    ).unwrap();
    let ibuf = Buffer::from_iter(
        allocator,
        BufferCreateInfo { usage: BufferUsage::INDEX_BUFFER, ..Default::default() },
        AllocationCreateInfo { memory_type_filter: MemoryTypeFilter::PREFER_DEVICE | MemoryTypeFilter::HOST_SEQUENTIAL_WRITE, ..Default::default() },
        indices,
    ).unwrap();
    (vbuf, ibuf)
}

/// LOD distance thresholds (full-detail radius, stride-2 radius) in chunks.
/// Nothing inside `lod_start` ever uses a reduced LOD, and when the render
/// distance itself is not larger than `lod_start` the whole view stays full
/// detail.
#[inline]
fn lod_thresholds(render_distance: i32, lod_start: i32) -> (f32, f32) {
    let rd = render_distance.max(1) as f32;
    let start = lod_start.clamp(0, 16) as f32;
    if rd <= start {
        (rd + 2.0, rd + 3.0)
    } else {
        (start, start + (rd - start) * 0.5)
    }
}

#[inline]
fn desired_lod_stride(pos: (i32, i32), player_chunk: (i32, i32), render_distance: i32, lod_start: i32) -> usize {
    let dx = (pos.0 - player_chunk.0) as f32;
    let dz = (pos.1 - player_chunk.1) as f32;
    let dist_sq = dx * dx + dz * dz;
    let (full_limit, lod2_limit) = lod_thresholds(render_distance, lod_start);
    if dist_sq <= full_limit * full_limit {
        1
    } else if dist_sq <= lod2_limit * lod2_limit {
        2
    } else {
        4
    }
}

/// Same LOD thresholds as `desired_lod_stride`, but with a small hysteresis
/// band around each threshold. Upgrades to a finer LOD require being clearly
/// inside the new ring; downgrades require being clearly outside the old one.
/// That stops chunk-boundary jitter from thrashing rebuilds.
#[inline]
fn desired_lod_stride_hysteretic(
    pos: (i32, i32),
    player_chunk: (i32, i32),
    render_distance: i32,
    lod_start: i32,
    current: usize,
) -> usize {
    let dx = (pos.0 - player_chunk.0) as f32;
    let dz = (pos.1 - player_chunk.1) as f32;
    let dist_sq = dx * dx + dz * dz;
    let (full, lod2) = lod_thresholds(render_distance, lod_start);
    let full_lo = full * 0.92;
    let lod2_lo = lod2 * 0.92;
    let full_hi = full * 1.08;
    let lod2_hi = lod2 * 1.08;
    match current {
        1 => {
            if dist_sq <= full_hi * full_hi {
                1
            } else if dist_sq <= lod2_hi * lod2_hi {
                2
            } else {
                4
            }
        }
        2 => {
            if dist_sq <= full_lo * full_lo {
                1
            } else if dist_sq <= lod2_hi * lod2_hi {
                2
            } else {
                4
            }
        }
        _ => {
            if dist_sq <= full_lo * full_lo {
                1
            } else if dist_sq <= lod2_lo * lod2_lo {
                2
            } else {
                4
            }
        }
    }
}

/// Camera/state key for caching ray-cast chunk visibility. Position is
/// quantized to 4 blocks and view direction to ~3.6 degrees; one-chunk
/// dilation in the culling result safely covers the small shift.
#[derive(Clone, Copy, PartialEq, Eq)]
struct RayCacheKey {
    eye: [i32; 3],
    dir: [i32; 3],
    chunk: (i32, i32),
    render_distance: i32,
    fov: i32,
    aspect: i32,
    world_revision: u64,
}

struct ChunkJobResult {
    pos: (i32, i32),
    /// Present only for fresh loads; remesh jobs never send chunk data back, so
    /// they cannot overwrite a newer player edit made while meshing.
    chunk: Option<Arc<Chunk>>,
    vertices: Vec<PackedVertex>,
    indices: Vec<u32>,
    ranges: [IndexRange; 3],
    sections: Vec<SectionMesh>,
    mesh_ms: f32,
    lod_stride: usize,
    revision: u32,
    /// Which of the eight neighbours were available when the mesh was built.
    neighbor_mask: u16,
    /// Revisions of those neighbours at snapshot time so meshes built against a
    /// stale border can be rejected without cloning chunk data on the main thread.
    neighbor_revisions: [u32; 9],
    /// True for the first mesh of a newly loaded chunk. Only a fresh chunk can
    /// change a neighbour's border geometry; remesh results must never dirty
    /// their neighbours again or the upload queue feeds itself forever.
    from_load: bool,
}

#[inline]
fn neighbor_revisions(neighbors: &NeighborChunks) -> [u32; 9] {
    std::array::from_fn(|i| neighbors.around[i].as_ref().map_or(0, |c| c.revision))
}

#[inline]
fn neighbor_snapshot_matches(now: &NeighborChunks, mask: u16, revisions: [u32; 9]) -> bool {
    for i in 0..9 {
        let present = mask & (1 << i) != 0;
        let ok = match &now.around[i] {
            Some(chunk) => present && chunk.revision == revisions[i],
            None => !present,
        };
        if !ok { return false; }
    }
    true
}

/// Missing metadata (LOD chunks or chunks still uploading) is treated as fully
/// open by the cave snapshot, so only effective connectivity changes need to
/// invalidate the cached cave flood fill.
#[inline]
fn section_connectivity_at(sections: &[SectionMesh], sy: usize) -> u64 {
    if sections.len() == SECTION_COUNT {
        sections[sy].connectivity
    } else {
        ALL_FACE_BITS
    }
}

#[inline]
fn cave_connectivity_changed(old: &[SectionMesh], new: &[SectionMesh]) -> bool {
    if old.len() != SECTION_COUNT && new.len() != SECTION_COUNT {
        return false;
    }
    (0..SECTION_COUNT).any(|sy| section_connectivity_at(old, sy) != section_connectivity_at(new, sy))
}

fn spawn_load_job(
    pool: &rayon::ThreadPool,
    tx: &mpsc::Sender<ChunkJobResult>,
    pos: (i32, i32),
    lod_stride: usize,
    neighbors: NeighborChunks,
) {
    let tx = tx.clone();
    let neighbor_mask = neighbors.mask();
    let neighbor_revs = neighbor_revisions(&neighbors);
    pool.spawn(move || {
        let chunk = Arc::new(Chunk::generate_terrain(pos.0, pos.1));
        let mesh_start = Instant::now();
        let mesh = {
            let refs = neighbors.refs();
            chunk.generate_mesh_lod(lod_stride, &refs)
        };
        let mesh_ms = mesh_start.elapsed().as_secs_f32() * 1000.0;
        let revision = chunk.revision;
        let _ = tx.send(ChunkJobResult {
            pos,
            chunk: Some(chunk),
            vertices: mesh.vertices,
            indices: mesh.indices,
            ranges: mesh.ranges,
            sections: mesh.sections,
            mesh_ms,
            lod_stride,
            revision,
            neighbor_mask,
            neighbor_revisions: neighbor_revs,
            from_load: true,
        });
    });
}

fn spawn_remesh_job(
    pool: &rayon::ThreadPool,
    tx: &mpsc::Sender<ChunkJobResult>,
    pos: (i32, i32),
    chunk: Arc<Chunk>,
    lod_stride: usize,
    neighbors: NeighborChunks,
) {
    let tx = tx.clone();
    let neighbor_mask = neighbors.mask();
    let neighbor_revs = neighbor_revisions(&neighbors);
    pool.spawn(move || {
        let mesh_start = Instant::now();
        let mesh = {
            let refs = neighbors.refs();
            chunk.generate_mesh_lod(lod_stride, &refs)
        };
        let mesh_ms = mesh_start.elapsed().as_secs_f32() * 1000.0;
        let _ = tx.send(ChunkJobResult {
            pos,
            chunk: None,
            vertices: mesh.vertices,
            indices: mesh.indices,
            ranges: mesh.ranges,
            sections: mesh.sections,
            mesh_ms,
            lod_stride,
            revision: chunk.revision,
            neighbor_mask,
            neighbor_revisions: neighbor_revs,
            from_load: false,
        });
    });
}

#[inline]
fn rebuild_chunk_mesh(
    world: &World,
    pos: (i32, i32),
    memory_allocator: Arc<StandardMemoryAllocator>,
    chunk_buffers: &mut HashMap<(i32, i32), ChunkRenderData>,
) {
    let Some(chunk) = world.chunks.get(&pos).cloned() else {
        return;
    };

    let lod_stride = chunk_buffers.get(&pos).map(|data| data.lod_stride).unwrap_or(1);
    let neighbors = world.neighbor_chunks(pos);
    let mesh = {
        let refs = neighbors.refs();
        chunk.generate_mesh_lod(lod_stride, &refs)
    };
    if mesh.vertices.is_empty() {
        chunk_buffers.remove(&pos);
        return;
    }

    let max_height = chunk.height_map.iter().copied().max().unwrap_or(0) as f32;
    let (vbuf, ibuf) = create_buffers(memory_allocator, mesh.vertices, mesh.indices);
    if let Some(existing) = chunk_buffers.get_mut(&pos) {
        existing.vbuf = vbuf;
        existing.ibuf = ibuf;
        existing.ranges = mesh.ranges;
        existing.sections = mesh.sections;
        existing.max_height = max_height;
        existing.lod_stride = lod_stride;
        existing.visibility = existing.visibility.max(0.05);
        existing.is_removing = false;
    } else {
        chunk_buffers.insert(
            pos,
            ChunkRenderData {
                vbuf,
                ibuf,
                ranges: mesh.ranges,
                sections: mesh.sections,
                max_height,
                lod_stride,
                visibility: 1.0,
                is_removing: false,
            },
        );
    }
}

/// One visible chunk. Chunk buffers are referenced once; section/face masks
/// decide which compact index ranges are submitted during pass recording.
struct VisibleChunk {
    key: (i32, i32),
    vbuf: Subbuffer<[PackedVertex]>,
    ibuf: Subbuffer<[u32]>,
    origin: [f32; 3],
    distance_sq: f32,
    visibility: f32,
    ranges: [IndexRange; 3],
    section_cull: bool,
    face_buckets: bool,
    section_masks: [u32; 3],
    face_masks: [u8; SECTION_COUNT],
    vertices: usize,
    lod_slot: usize,
}

#[derive(Default)]
struct PassDraws {
    opaque: Vec<usize>,
    cutout: Vec<usize>,
    blended: Vec<usize>,
    vertices: usize,
    lod: [usize; 3],
}

/// Emits compact index ranges for one visible chunk pass, merging adjacent
/// surviving section/face ranges into as few indexed draws as possible.
fn visit_visible_ranges<F: FnMut(IndexRange)>(
    item: &VisibleChunk,
    data: &ChunkRenderData,
    pass: usize,
    emit: &mut F,
) {
    if !item.section_cull || data.sections.len() != SECTION_COUNT {
        let range = item.ranges[pass];
        if range.count != 0 {
            emit(range);
        }
        return;
    }

    let mut section_bits = item.section_masks[pass];
    if item.face_buckets {
        // Face buckets are laid out in pass -> section -> direction order, so
        // consecutive surviving buckets (including across section boundaries)
        // can be coalesced into one indexed draw.
        let mut run: Option<IndexRange> = None;
        while section_bits != 0 {
            let sy = section_bits.trailing_zeros() as usize;
            section_bits &= section_bits - 1;
            let face_mask = item.face_masks[sy];
            for (dir, range) in data.sections[sy].ranges[pass].into_iter().enumerate() {
                if face_mask & (1 << dir) != 0 && range.count != 0 {
                    if let Some(current) = run.as_mut() {
                        if current.first + current.count == range.first {
                            current.count += range.count;
                            continue;
                        }
                        let previous = run.replace(range).unwrap();
                        emit(previous);
                    } else {
                        run = Some(range);
                    }
                }
            }
        }
        if let Some(current) = run {
            emit(current);
        }
    } else {
        let mut run: Option<IndexRange> = None;
        while section_bits != 0 {
            let sy = section_bits.trailing_zeros() as usize;
            section_bits &= section_bits - 1;
            let range = data.sections[sy].full_ranges[pass];
            if range.count == 0 {
                continue;
            }
            if let Some(current) = run.as_mut() {
                if current.first + current.count == range.first {
                    current.count += range.count;
                    continue;
                }
                let previous = run.replace(range).unwrap();
                emit(previous);
            } else {
                run = Some(range);
            }
        }
        if let Some(current) = run {
            emit(current);
        }
    }
}

/// Records one world pass as a bounded set of secondary command buffers spread
/// across the render worker pool. Batches preserve the sorted draw order.
#[allow(clippy::too_many_arguments)]
fn record_world_pass_parallel(
    pool: &rayon::ThreadPool,
    items: &[usize],
    visible_chunks: &[VisibleChunk],
    chunk_buffers: &HashMap<(i32, i32), ChunkRenderData>,
    pass: usize,
    pipeline: &Arc<GraphicsPipeline>,
    atlas_set: &Arc<PersistentDescriptorSet>,
    command_allocator: &Arc<StandardCommandBufferAllocator>,
    queue_family: u32,
    inheritance: CommandBufferInheritanceInfo,
    viewport: &Viewport,
    mvp: [[f32; 4]; 4],
    sun_dir: [f32; 3],
    eye: glam::Vec3,
    fog_start: f32,
    fog_end: f32,
    batch_count: usize,
) -> Vec<Arc<SecondaryAutoCommandBuffer>> {
    if items.is_empty() {
        return Vec::new();
    }
    let batch_size = ((items.len() + batch_count - 1) / batch_count).max(1);
    let pipeline = pipeline.clone();
    let atlas = atlas_set.clone();
    let allocator = command_allocator.clone();
    let inheritance = inheritance.clone();
    let viewport = viewport.clone();
    pool.install(move || {
        items
            .par_chunks(batch_size)
            .map(|batch| {
                let mut secondary = AutoCommandBufferBuilder::secondary(
                    &*allocator,
                    queue_family,
                    CommandBufferUsage::OneTimeSubmit,
                    inheritance.clone(),
                )
                .unwrap();

                secondary
                    .set_viewport(0, [viewport.clone()].into_iter().collect())
                    .unwrap()
                    .bind_pipeline_graphics(pipeline.clone())
                    .unwrap()
                    .bind_descriptor_sets(
                        PipelineBindPoint::Graphics,
                        pipeline.layout().clone(),
                        0,
                        atlas.clone(),
                    )
                    .unwrap();

                for &item_index in batch {
                    let item = &visible_chunks[item_index];
                    secondary
                        .push_constants(
                            pipeline.layout().clone(),
                            0,
                            renderer::world_vs::PushConstants {
                                mvp,
                                origin: [
                                    item.origin[0],
                                    item.origin[1],
                                    item.origin[2],
                                    item.visibility,
                                ],
                                sun: [sun_dir[0], sun_dir[1], sun_dir[2], fog_start],
                                cam: [eye.x, eye.y, eye.z, fog_end],
                            },
                        )
                        .unwrap()
                        .bind_vertex_buffers(0, item.vbuf.clone())
                        .unwrap()
                        .bind_index_buffer(item.ibuf.clone())
                        .unwrap();
                    let data = &chunk_buffers[&item.key];
                    visit_visible_ranges(item, data, pass, &mut |range| {
                        secondary
                            .draw_indexed(range.count, 1, range.first, 0, 0)
                            .unwrap();
                    });
                }

                secondary.build().unwrap()
            })
            .collect()
    })
}

struct Frustum {
    planes: [glam::Vec4; 6],
}

impl Frustum {
    #[inline]
    fn from_view_proj(mvp: glam::Mat4) -> Self {
        let rows = [mvp.row(0), mvp.row(1), mvp.row(2), mvp.row(3)];
        Self {
            planes: [
                rows[3] + rows[0], // left
                rows[3] - rows[0], // right
                rows[3] + rows[1], // bottom
                rows[3] - rows[1], // top
                rows[2],           // near
                rows[3] - rows[2], // far
            ],
        }
    }

    /// Conservative frustum-vs-AABB test in clip space. Building the planes once
    /// per frame avoids re-extracting them for every candidate chunk/section.
    #[inline]
    fn intersects_aabb(&self, min: glam::Vec3, max: glam::Vec3) -> bool {
        let center = (min + max) * 0.5;
        let extents = (max - min) * 0.5;
        for plane in &self.planes {
            let distance = plane.x * center.x + plane.y * center.y + plane.z * center.z + plane.w;
            let radius = plane.x.abs() * extents.x
                + plane.y.abs() * extents.y
                + plane.z.abs() * extents.z;
            if distance + radius < 0.0 {
                return false;
            }
        }
        true
    }
    }

fn ui_projection_matrix(screen_w: f32, screen_h: f32) -> glam::Mat4 {
    glam::Mat4::from_cols(
        glam::Vec4::new(2.0 / screen_w, 0.0, 0.0, 0.0),
        glam::Vec4::new(0.0, 2.0 / screen_h, 0.0, 0.0),
        glam::Vec4::new(0.0, 0.0, 1.0, 0.0),
        glam::Vec4::new(-1.0, -1.0, 0.0, 1.0),
    )
}


/// Put the player on top of the highest block in their spawn footprint so
/// spawning never happens inside a mountain/cave or a tree canopy.
fn resolve_surface_spawn(world: &World, player: &mut Player, chunk_pos: (i32, i32)) -> bool {
    let Some(chunk) = world.chunks.get(&chunk_pos) else {
        return false;
    };
    let min_x = (player.position.x - 0.28).floor() as i32;
    let max_x = (player.position.x + 0.28).floor() as i32;
    let min_z = (player.position.z - 0.28).floor() as i32;
    let max_z = (player.position.z + 0.28).floor() as i32;
    let mut highest: Option<i32> = None;
    for bx in min_x..=max_x {
        for bz in min_z..=max_z {
            let lx = bx.rem_euclid(chunk::CHUNK_SIZE as i32);
            let lz = bz.rem_euclid(chunk::CHUNK_SIZE as i32);
            for y in (0..chunk::CHUNK_HEIGHT as i32).rev() {
                if chunk.get_block(lx, y, lz) != BlockType::Air {
                    highest = Some(highest.map_or(y, |h| h.max(y)));
                    break;
                }
            }
        }
    }
    let Some(top) = highest else {
        return false;
    };
    player.position.y = (top + 1) as f32;
    player.spawn = player.position;
    player.velocity_y = 0.0;
    player.is_grounded = true;
    true
}

fn click_menu(
    menu: &mut PauseMenu,
    settings: &mut Settings,
    binds: &mut KeyBinds,
    sky: &mut sky::Sky,
    game_mode: &mut GameMode,
    mouse: [f32; 2],
    screen_w: f32,
    screen_h: f32,
) -> (MenuAction, bool) {
    let layout = gui::menu_layout(menu.page, screen_w, screen_h);
    if mouse[0] < layout.panel_x || mouse[0] > layout.panel_x + layout.panel_w
        || mouse[1] < layout.panel_y || mouse[1] > layout.panel_y + layout.panel_h {
        return (MenuAction::None, false);
    }
    let idx = ((mouse[1] - layout.row_y0) / layout.row_stride).floor() as isize;
    if menu.page == gui::MenuPage::KeyBinds {
        if (0..layout.visible_rows as isize).contains(&idx) {
            let real = menu.keybind_offset() + idx as usize;
            if real < crate::keybinds::BindAction::ALL.len() {
                menu.selected_index = real;
                return (MenuAction::None, true);
            }
        }
    } else if (0..layout.row_count as isize).contains(&idx) {
        menu.selected_index = idx as usize;
        return (menu.handle_key(settings, binds, sky, game_mode, KeyCode::Enter), true);
    }
    (MenuAction::None, true)
}

fn main() {
    let event_loop = EventLoop::new().unwrap();
    let library = VulkanLibrary::new().unwrap();
    let instance = Instance::new(
        library,
        InstanceCreateInfo {
            flags: InstanceCreateFlags::ENUMERATE_PORTABILITY,
            enabled_extensions: Surface::required_extensions(&event_loop),
            ..Default::default()
        },
    )
    .unwrap();

    let window = Arc::new(
        WindowBuilder::new()
            .with_title("Voxel Engine - Infinite Terrain")
            .with_inner_size(winit::dpi::LogicalSize::new(1280, 720))
            .build(&event_loop)
            .unwrap(),
    );
    let surface = Surface::from_window(instance.clone(), window.clone()).unwrap();

    let device_extensions = DeviceExtensions { khr_swapchain: true, ..DeviceExtensions::empty() };

    let (physical_device, queue_family_index) = instance
        .enumerate_physical_devices()
        .unwrap()
        .filter(|p| p.supported_extensions().contains(&device_extensions))
        .filter_map(|p| {
            p.queue_family_properties()
                .iter()
                .enumerate()
                .position(|(i, q)| q.queue_flags.intersects(QueueFlags::GRAPHICS) && p.surface_support(i as u32, &surface).unwrap_or(false))
                .map(|i| (p, i as u32))
        })
        .min_by_key(|(p, _)| match p.properties().device_type {
            PhysicalDeviceType::DiscreteGpu => 0,
            PhysicalDeviceType::IntegratedGpu => 1,
            _ => 2,
        })
        .unwrap();

    let (device, mut queues) = Device::new(
        physical_device.clone(),
        DeviceCreateInfo {
            enabled_extensions: device_extensions,
            queue_create_infos: vec![QueueCreateInfo { queue_family_index, ..Default::default() }],
            ..Default::default()
        },
    )
    .unwrap();
    let queue = queues.next().unwrap();

    let (mut swapchain, images) = {
        let caps = physical_device.surface_capabilities(&surface, Default::default()).unwrap();
        let image_format = physical_device.surface_formats(&surface, Default::default()).unwrap()[0].0;
        Swapchain::new(
            device.clone(),
            surface.clone(),
            SwapchainCreateInfo {
                min_image_count: caps.min_image_count.max(2),
                image_format,
                image_extent: window.inner_size().into(),
                image_usage: ImageUsage::COLOR_ATTACHMENT,
                composite_alpha: caps.supported_composite_alpha.into_iter().next().unwrap(),
                present_mode: PresentMode::Immediate,
                ..Default::default()
            },
        )
        .unwrap()
    };

    let swapchain_image_count = images.len();

    // Subpass split keeps the ordered opaque/cutout -> sky -> blended -> UI
    // sequence while allowing the three world passes to be recorded in
    // secondary command buffers and keeping sky/UI inline in the primary.
    let render_pass = vulkano::ordered_passes_renderpass!(
        device.clone(),
        attachments: {
            color: { format: swapchain.image_format(), samples: 1, load_op: Clear, store_op: Store },
            depth_stencil: { format: Format::D16_UNORM, samples: 1, load_op: Clear, store_op: DontCare },
        },
        passes: [
            { color: [color], depth_stencil: {depth_stencil}, input: [] },
            { color: [color], depth_stencil: {depth_stencil}, input: [] },
            { color: [color], depth_stencil: {depth_stencil}, input: [] },
            { color: [color], depth_stencil: {depth_stencil}, input: [] },
        ],
    )
    .unwrap();
    let world_subpass = Subpass::from(render_pass.clone(), 0).unwrap();
    let sky_subpass = Subpass::from(render_pass.clone(), 1).unwrap();
    let blended_subpass = Subpass::from(render_pass.clone(), 2).unwrap();
    let ui_subpass = Subpass::from(render_pass.clone(), 3).unwrap();

    let memory_allocator = Arc::new(StandardMemoryAllocator::new_default(device.clone()));

    // UI (menu + hotbar + inventory) geometry changes every frame but rarely
    // exceeds a few hundred quads. Re-running Buffer::from_iter every frame
    // for it means allocating a brand-new GPU buffer 60-200+ times a second
    // even when the game world itself is trivial to render (e.g. facing
    // empty sky) - a fixed per-frame cost that shows up as a hard FPS
    // ceiling independent of scene complexity. Instead, allocate one buffer
    // PER SWAPCHAIN IMAGE up front and overwrite in place each frame, always
    // writing into the slot matching the currently-acquired image_index.
    // This matters for correctness, not just tidiness: the CPU records this
    // frame's commands while the GPU may still be reading a previous frame's
    // buffer contents, so writing into a single shared buffer every frame
    // would race the GPU. We therefore use image-indexed slots as the fast path,
    // but detect Vulkano's DeviceRead conflict and rotate in a fresh pair when
    // a slot is still in use.
    const UI_VERTEX_CAPACITY: u64 = 16_384;
    const UI_INDEX_CAPACITY: u64 = 32_768;

    let make_ui_buffers = |allocator: Arc<StandardMemoryAllocator>| -> (Subbuffer<[MyVertex]>, Subbuffer<[u32]>) {
        let vbuf = Buffer::new_slice(
            allocator.clone(),
            BufferCreateInfo { usage: BufferUsage::VERTEX_BUFFER, ..Default::default() },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_DEVICE | MemoryTypeFilter::HOST_SEQUENTIAL_WRITE,
                ..Default::default()
            },
            UI_VERTEX_CAPACITY,
        )
        .expect("failed to allocate persistent UI vertex buffer");

        let ibuf = Buffer::new_slice(
            allocator,
            BufferCreateInfo { usage: BufferUsage::INDEX_BUFFER, ..Default::default() },
            AllocationCreateInfo {
                memory_type_filter: MemoryTypeFilter::PREFER_DEVICE | MemoryTypeFilter::HOST_SEQUENTIAL_WRITE,
                ..Default::default()
            },
            UI_INDEX_CAPACITY,
        )
        .expect("failed to allocate persistent UI index buffer");

        (vbuf, ibuf)
    };

    let mut ui_buffers: Vec<(Subbuffer<[MyVertex]>, Subbuffer<[u32]>)> = (0..swapchain_image_count)
        .map(|_| make_ui_buffers(memory_allocator.clone()))
        .collect();
    let mut framebuffers = create_framebuffers(memory_allocator.clone(), &images, render_pass.clone());

    let mut viewport = vulkano::pipeline::graphics::viewport::Viewport {
        offset: [0.0, 0.0],
        extent: window.inner_size().into(),
        depth_range: 0.0..=1.0,
    };

    let mut settings = Settings::default();
    let mut menu = PauseMenu::new();

    let mut world = World::new(settings.render_distance);
    // Placeholder height; the first loaded own chunk snaps the player onto its
    // actual surface before physics is allowed to run.
    let mut player = Player::new(8.5, chunk::CHUNK_HEIGHT as f32 + 2.0, 8.5);
    let mut spawn_resolved = false;

    let mut sky = sky::Sky::new();
    let (sky_verts, sky_indices) = sky::build_sky_quad();
    let (sky_vbuf, sky_ibuf) = create_ui_geometry_buffers(memory_allocator.clone(), sky_verts, sky_indices);
    let sky_vs = sky::vs::load(device.clone()).unwrap();
    let sky_fs = sky::fs::load(device.clone()).unwrap();
    let mut sky_pipeline = create_sky_pipeline(device.clone(), sky_vs.clone(), sky_fs.clone(), sky_subpass.clone(), viewport.clone());

    let mut chunk_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(settings.chunk_build_threads)
        .build()
        .expect("failed to build chunk-generation thread pool");

    // Render-thread pool is used by parallel ray-visibility occlusion tests.
    let mut render_threads = settings.render_threads;
    let mut render_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(render_threads)
        .build()
        .expect("failed to build render worker pool");

    let mut chunk_buffers: HashMap<(i32, i32), ChunkRenderData> = HashMap::new();
    let (tx, rx) = mpsc::channel::<ChunkJobResult>();
    let mut loading_chunks = HashSet::new();
    // Chunks whose border/neighbour visibility changed and need a background
    // remesh before the next frame. Deduplicated so a burst of edits or loads
    // only queues one remesh per chunk.
    let mut pending_remesh: HashSet<(i32, i32)> = HashSet::new();
    let mut last_lod_visible_counts = (0usize, 0usize, 0usize);

    let vs = vs::load(device.clone()).unwrap();
    let fs = fs::load(device.clone()).unwrap();
    let world_vs = renderer::world_vs::load(device.clone()).unwrap();
    let world_fs = renderer::world_fs::load(device.clone()).unwrap();
    let world_cutout_fs = renderer::world_cutout_fs::load(device.clone()).unwrap();
    let mut opaque_pipeline = create_world_pipeline(device.clone(), world_vs.clone(), world_fs.clone(), world_subpass.clone(), viewport.clone());
    let mut cutout_pipeline = create_world_pipeline(device.clone(), world_vs.clone(), world_cutout_fs.clone(), world_subpass.clone(), viewport.clone());
    let mut blended_pipeline = create_world_blended_pipeline(device.clone(), world_vs.clone(), world_fs.clone(), blended_subpass.clone(), viewport.clone());
    let mut ui_pipeline = create_ui_pipeline(device.clone(), vs.clone(), fs.clone(), ui_subpass.clone(), viewport.clone());

    let command_buffer_allocator = Arc::new(StandardCommandBufferAllocator::new(
        device.clone(),
        StandardCommandBufferAllocatorCreateInfo {
            primary_buffer_count: 8,
            secondary_buffer_count: 64,
            ..Default::default()
        },
    ));
    let atlas_descriptor_set = renderer::load_atlas_texture(
        device.clone(), queue.clone(), memory_allocator.clone(), &*command_buffer_allocator, &opaque_pipeline,
    );

    let mut recreate_swapchain = false;
    // Two independent frame slots: CPU recording may overlap the GPU work of
    // the other slot, and a full pipeline wait is only needed on swapchain
    // recreation. We wait for a slot only before reusing that slot.
    const MAX_FRAMES_IN_FLIGHT: usize = 2;
    type FrameDoneFuture = vulkano::sync::future::FenceSignalFuture<
        vulkano::swapchain::PresentFuture<
            vulkano::command_buffer::CommandBufferExecFuture<
                vulkano::swapchain::SwapchainAcquireFuture>>>;
    let mut frame_slots: [Option<FrameDoneFuture>; MAX_FRAMES_IN_FLIGHT] = [None, None];
    let mut frame_slot = 0usize;
    let mut next_frame_deadline: Option<Instant> = None;
    let mut window_focused = true;
    let mut pressed_keys = HashSet::new();
    let mut last_space_press: Option<Instant> = None;
    let mut game_mode = GameMode::Creative;
    let mut hotbar = Hotbar::default();
    let mut keybinds = KeyBinds::default();
    let mut creative_inventory = CreativeInventory::default();
    let mut pending_block_action: Option<BlockAction> = None;
    let mut simulation_frozen = false;

    let mut cursor_captured = true;
    let mut last_frame = Instant::now();
    let mut last_vsync = settings.vsync;
    let mut mouse_cursor_pos = [0.0f32, 0.0f32];
    let mut frame_times: VecDeque<f32> = VecDeque::with_capacity(120);
    let mut title_update_timer = Instant::now();
    let mut last_visible_chunks = 0usize;
    let mut last_visible_vertices = 0usize;
    let mut last_render_cpu_ms = 0.0f32;
    let mut last_chunk_build_ms = 0.0f32;

    // Completed CPU meshes wait here until the per-frame upload budget allows
    // them to be copied into GPU buffers (closest chunks first).
    let mut pending_uploads: Vec<ChunkJobResult> = Vec::new();
    // Ray visibility is cached across frames while the camera/world barely
    // changes. This removes its per-frame CPU cost during normal movement and
    // turns it into a strict win over frustum-only culling.
    let mut ray_cache_key: Option<RayCacheKey> = None;
    let mut ray_cache_visible: Option<HashSet<(i32, i32)>> = None;
    let mut world_ray_revision: u64 = 0;

    // Cave/section visibility is rebuilt on a render worker from a compact
    // connectivity snapshot, never in the frame's hot path. A result is only
    // applied while its camera section and connectivity revision are current;
    // otherwise section cave culling is conservatively skipped.
    struct CaveBuildResult {
        revision: u64,
        camera_section: culling::SectionKey,
        render_distance: i32,
        visibility: Option<culling::SectionVisibility>,
    }
    struct CachedCaveVisibility {
        revision: u64,
        camera_section: culling::SectionKey,
        render_distance: i32,
        visibility: Option<culling::SectionVisibility>,
    }
    impl CachedCaveVisibility {
        #[inline]
        fn matches(&self, revision: u64, camera_section: culling::SectionKey, render_distance: i32) -> bool {
            self.revision == revision
                && self.camera_section == camera_section
                && self.render_distance == render_distance
        }
    }
    let (cave_tx, cave_rx) = mpsc::channel::<CaveBuildResult>();
    let mut cave_revision: u64 = 0;
    let mut cave_job_in_flight = false;
    let mut cave_result: Option<CachedCaveVisibility> = None;
    let mut cull_keys: Vec<(i32, i32)> = Vec::new();
    let mut visible_chunks: Vec<VisibleChunk> = Vec::new();

    set_mouse_grab(&window, cursor_captured);

    event_loop
        .run(move |event, elwt| match event {
            Event::WindowEvent { event: WindowEvent::CloseRequested, .. } => elwt.exit(),
            Event::WindowEvent { event: WindowEvent::Resized(_), .. } => recreate_swapchain = true,
            Event::WindowEvent { event: WindowEvent::Focused(focused), .. } => { window_focused = focused; }
            Event::WindowEvent { event: WindowEvent::MouseInput { state: ElementState::Pressed, button, .. }, .. } => {
                if menu.open {
                    if button == MouseButton::Left {
                        let (action, inside) = click_menu(&mut menu, &mut settings, &mut keybinds, &mut sky, &mut game_mode, mouse_cursor_pos, viewport.extent[0] as f32, viewport.extent[1] as f32);
                        if inside {
                            match action {
                                MenuAction::Resume => { menu.open = false; menu.page = gui::MenuPage::Pause; menu.selected_index = 0; cursor_captured = true; set_mouse_grab(&window, true); pressed_keys.clear(); }
                                MenuAction::Quit => elwt.exit(),
                                _ => {}
                            }
                        }
                    }
                } else if creative_inventory.open {
                    if button == MouseButton::Left {
                        let _ = creative::click_inventory(&mut creative_inventory, &mut hotbar, mouse_cursor_pos, viewport.extent[0] as f32, viewport.extent[1] as f32);
                    }
                } else if !cursor_captured {
                    cursor_captured = true;
                    set_mouse_grab(&window, true);
                } else if !game_mode.is_spectator() {
                    if button == MouseButton::Middle {
                        if let Some(hit) = gameplay::raycast(&world, player.eye_position(), player.front_vector(), 8.0) {
                            let _ = creative::pick_block(world.get_block(hit.block[0], hit.block[1], hit.block[2]), &mut hotbar);
                        }
                    } else {
                        pending_block_action = match button {
                            MouseButton::Left => Some(BlockAction::Break),
                            MouseButton::Right => Some(BlockAction::Place),
                            _ => pending_block_action,
                        };
                    }
                }
            }
            Event::WindowEvent { event: WindowEvent::KeyboardInput { event: key_event, .. }, .. } => {
                if let PhysicalKey::Code(key) = key_event.physical_key {
                    let just_pressed = key_event.state == ElementState::Pressed;

                    if just_pressed && key == KeyCode::F3 {
                        simulation_frozen = !simulation_frozen;
                        pressed_keys.clear();
                        pending_block_action = None;
                        cursor_captured = !simulation_frozen && !menu.open && !creative_inventory.open;
                        set_mouse_grab(&window, cursor_captured);
                        last_frame = Instant::now();
                    } else if just_pressed && key == KeyCode::Escape {
                        if creative_inventory.open {
                            creative_inventory.close();
                            cursor_captured = true;
                            set_mouse_grab(&window, true);
                        } else {
                            let action = if menu.open { menu.back() } else { menu.open_pause(); MenuAction::None };
                            if action == MenuAction::Quit { elwt.exit(); }
                            cursor_captured = !menu.open;
                            set_mouse_grab(&window, cursor_captured);
                        }
                        pressed_keys.clear();
                        last_frame = Instant::now();
                    } else if menu.open {
                        if just_pressed {
                            let action = menu.handle_key(&mut settings, &mut keybinds, &mut sky, &mut game_mode, key);
                            match action {
                                MenuAction::Resume => { menu.open = false; cursor_captured = true; set_mouse_grab(&window, true); pressed_keys.clear(); }
                                MenuAction::Quit => elwt.exit(),
                                _ => {}
                            }
                        }
                    } else if just_pressed {
                        if key == keybinds.toggle_spectator {
                            game_mode = game_mode.toggled();
                            creative_inventory.close();
                            pressed_keys.clear();
                            pending_block_action = None;
                        } else if key == keybinds.time_back {
                            sky.adjust_time(-sky::Sky::TIME_STEP);
                        } else if key == keybinds.time_forward {
                            sky.adjust_time(sky::Sky::TIME_STEP);
                        } else if key == keybinds.toggle_time_flow {
                            sky.toggle_time_flow();
                        } else if key == keybinds.jump && game_mode.is_creative() && !creative_inventory.open {
                            let now = Instant::now();
                            let double_tap = last_space_press
                                .map(|last| now.duration_since(last).as_secs_f32() <= 0.30)
                                .unwrap_or(false);
                            last_space_press = Some(now);
                            if double_tap {
                                player.is_flying = !player.is_flying;
                                player.velocity_y = 0.0;
                                player.is_grounded = false;
                                if player.is_flying {
                                    pressed_keys.insert(keybinds.jump);
                                } else {
                                    pressed_keys.remove(&keybinds.jump);
                                }
                            } else {
                                pressed_keys.insert(key);
                            }
                        } else if key == keybinds.inventory {
                            if !game_mode.is_spectator() {
                                creative_inventory.toggle();
                                cursor_captured = !creative_inventory.open;
                                set_mouse_grab(&window, cursor_captured);
                                pressed_keys.clear();
                            }
                        } else {
                            for i in 0..9 {
                                if key == keybinds.slots[i] {
                                    hotbar.select(i);
                                    break;
                                }
                            }
                            pressed_keys.insert(key);
                        }
                    } else {
                        pressed_keys.remove(&key);
                    }
                }
            }
            Event::WindowEvent { event: WindowEvent::CursorMoved { position, .. }, .. } => {
                mouse_cursor_pos = [position.x as f32, position.y as f32];
            }
            Event::DeviceEvent { event: DeviceEvent::MouseMotion { delta }, .. } => {
                if cursor_captured {
                    let sensitivity = settings.mouse_sensitivity;
                    player.yaw += delta.0 as f32 * sensitivity;
                    player.pitch -= delta.1 as f32 * sensitivity;
                    player.pitch = player.pitch.clamp(-89.0, 89.0);
                }
            }
            Event::WindowEvent { event: WindowEvent::RedrawRequested, .. } => {
                let now = Instant::now();
                let raw_dt = (now - last_frame).as_secs_f32().min(0.05);
                last_frame = now;
                let dt = if simulation_frozen { 0.0 } else { raw_dt };

                // Mode can be changed from the keybind or from the Options menu.
                // Apply the transition once here so flight/collision state is safe.
                if player.game_mode != game_mode {
                    player.enter_mode(game_mode, &world);
                    if game_mode.is_spectator() {
                        creative_inventory.close();
                    }
                    pressed_keys.clear();
                    pending_block_action = None;
                    if !menu.open && !simulation_frozen {
                        cursor_captured = true;
                        set_mouse_grab(&window, true);
                    }
                }

                if !simulation_frozen {
                    if frame_times.len() >= 120 { frame_times.pop_front(); }
                    frame_times.push_back(raw_dt);
                }

                if title_update_timer.elapsed().as_secs_f32() >= 0.3 && frame_times.len() > 20 {
                    title_update_timer = Instant::now();
                    let mut sorted_times: Vec<f32> = frame_times.iter().cloned().collect();
                    sorted_times.sort_by(|a, b| a.partial_cmp(b).unwrap());

                    let avg_dt: f32 = sorted_times.iter().sum::<f32>() / sorted_times.len() as f32;
                    let avg_fps = 1.0 / avg_dt;
                    let fps_1_percent = 1.0 / sorted_times[(sorted_times.len() as f32 * 0.99).floor() as usize];

                    window.set_title(&format!(
                        "Voxel Engine V6.6 | Mode {} | Time {} | {:.1} FPS | 1% {:.1} | Chunks {}/{} | Verts {} | LOD F/L2/L4 {}/{}/{} | Cull {} | Limit {} | UploadQ {} | CPU Render {:.2}ms | Mesh {:.2}ms | Build {}T | Render {}T | Dist {} | LODStart {} | FOV {:.0}",
                        game_mode.label(), sky.clock_text(),
                        avg_fps, fps_1_percent, last_visible_chunks, chunk_buffers.len(),
                        last_visible_vertices, last_lod_visible_counts.0, last_lod_visible_counts.1, last_lod_visible_counts.2,
                        settings.culling.label(), settings.fps_limit_text(), pending_uploads.len(),
                        last_render_cpu_ms, last_chunk_build_ms,
                        settings.chunk_build_threads, settings.render_threads, settings.render_distance, settings.lod_start, settings.fov
                    ));
                }

                if settings.vsync != last_vsync {
                    last_vsync = settings.vsync;
                    recreate_swapchain = true;
                }
                if settings.chunk_build_threads != chunk_pool.current_num_threads() {
                    chunk_pool = rayon::ThreadPoolBuilder::new()
                        .num_threads(settings.chunk_build_threads)
                        .build()
                        .expect("failed to rebuild chunk thread pool");
                }
                if settings.render_threads != render_threads {
                    render_threads = settings.render_threads;
                    render_pool = rayon::ThreadPoolBuilder::new()
                        .num_threads(render_threads)
                        .build()
                        .expect("failed to rebuild render thread pool");
                }
                world.render_distance = settings.render_distance;

                let sim_player_chunk = (
                    (player.position.x / chunk::CHUNK_SIZE as f32).floor() as i32,
                    (player.position.z / chunk::CHUNK_SIZE as f32).floor() as i32,
                );
                let sim_chunk_loaded = world.chunks.contains_key(&sim_player_chunk);
                if !spawn_resolved && sim_chunk_loaded {
                    spawn_resolved = resolve_surface_spawn(&world, &mut player, sim_player_chunk);
                }
                let sun_dir = if !menu.open && !simulation_frozen {
                    // Physics/collision reads unloaded space as air, so keep the
                    // player suspended until their own chunk has streamed in and
                    // the surface spawn has been resolved.
                    if sim_chunk_loaded && spawn_resolved {
                        player.update(dt, &pressed_keys, &world, game_mode, &keybinds);
                    }
                    sky.update(dt)
                } else {
                    sky.update(0.0)
                };

                if !menu.open && !simulation_frozen {
                    if let Some(action) = pending_block_action.take() {
                        if let Some(changed_block) = gameplay::apply_action(
                            &mut world,
                            &player,
                            game_mode,
                            action,
                            hotbar.selected_block(),
                        ) {
                            let affected = world.affected_chunk_positions(changed_block[0], changed_block[2]);
                            for pos in affected {
                                rebuild_chunk_mesh(
                                    &world,
                                    pos,
                                    memory_allocator.clone(),
                                    &mut chunk_buffers,
                                );
                            }
                            // In-flight remesh jobs carry the pre-edit revision and
                            // will be rejected; any queued neighbour remesh picks up
                            // the new block data when it runs.
                            world_ray_revision = world_ray_revision.wrapping_add(1);
                            cave_revision = cave_revision.wrapping_add(1);
                        }
                    }
                }

                let current_player_chunk = (
                    (player.position.x / chunk::CHUNK_SIZE as f32).floor() as i32,
                    (player.position.z / chunk::CHUNK_SIZE as f32).floor() as i32,
                );

                // 1. Drain completed background chunk jobs. Fresh loads insert
                // chunk data immediately; GPU mesh creation is queued and metered
                // below so a streaming wave cannot cause frame-time spikes.
                const MAX_CHUNK_RESULTS_PER_FRAME: usize = 16;
                let mut processed_results = 0usize;
                while processed_results < MAX_CHUNK_RESULTS_PER_FRAME {
                    let Ok(mut result) = rx.try_recv() else { break; };
                    processed_results += 1;
                    let pos = result.pos;
                    last_chunk_build_ms = result.mesh_ms;

                    if let Some(chunk) = result.chunk.take() {
                        if world.chunks.contains_key(&pos) {
                            loading_chunks.remove(&pos);
                            continue;
                        }
                        let now_neighbors = world.neighbor_chunks(pos);
                        let snapshot_ok = neighbor_snapshot_matches(
                            &now_neighbors,
                            result.neighbor_mask,
                            result.neighbor_revisions,
                        );
                        world.chunks.insert(pos, chunk);
                        world_ray_revision = world_ray_revision.wrapping_add(1);
                        if !snapshot_ok {
                            pending_remesh.insert(pos);
                        }
                        pending_uploads.push(result);
                    } else {
                        let Some(world_chunk) = world.chunks.get(&pos) else {
                            loading_chunks.remove(&pos);
                            continue;
                        };
                        if world_chunk.revision != result.revision
                            || chunk_buffers.get(&pos).map(|rd| rd.is_removing).unwrap_or(false)
                        {
                            loading_chunks.remove(&pos);
                            continue;
                        }
                        pending_uploads.push(result);
                    }
                }

                // Meter GPU uploads to two nearest chunks per frame. Local edits
                // still rebuild synchronously so block placement stays immediate.
                const MAX_CHUNK_UPLOADS_PER_FRAME: usize = 2;
                if !pending_uploads.is_empty() {
                    pending_uploads.sort_by_key(|r| {
                        let dx = r.pos.0 - current_player_chunk.0;
                        let dz = r.pos.1 - current_player_chunk.1;
                        dx * dx + dz * dz
                    });
                    let mut uploaded = 0usize;
                    let mut remaining = Vec::with_capacity(pending_uploads.len());
                    for result in pending_uploads.drain(..) {
                        let pos = result.pos;
                        let Some(world_chunk) = world.chunks.get(&pos).cloned() else {
                            loading_chunks.remove(&pos);
                            continue;
                        };
                        if world_chunk.revision != result.revision
                            || chunk_buffers.get(&pos).map(|rd| rd.is_removing).unwrap_or(false)
                        {
                            loading_chunks.remove(&pos);
                            continue;
                        }
                        if uploaded >= MAX_CHUNK_UPLOADS_PER_FRAME {
                            remaining.push(result);
                            continue;
                        }
                        uploaded += 1;
                        loading_chunks.remove(&pos);

                        let expected = desired_lod_stride_hysteretic(
                            pos,
                            current_player_chunk,
                            settings.render_distance,
                            settings.lod_start,
                            result.lod_stride,
                        );
                        let mesh_ok = result.lod_stride <= expected;
                        let now_neighbors = world.neighbor_chunks(pos);
                        let snapshot_ok = neighbor_snapshot_matches(
                            &now_neighbors,
                            result.neighbor_mask,
                            result.neighbor_revisions,
                        );

                        let cave_changed = {
                            let old_sections = chunk_buffers
                                .get(&pos)
                                .map_or(&[] as &[SectionMesh], |data| data.sections.as_slice());
                            let new_sections = if result.vertices.is_empty() {
                                &[] as &[SectionMesh]
                            } else {
                                result.sections.as_slice()
                            };
                            cave_connectivity_changed(old_sections, new_sections)
                        };
                        if result.vertices.is_empty() {
                            chunk_buffers.remove(&pos);
                        } else {
                            let (vbuf, ibuf) = create_buffers(
                                memory_allocator.clone(),
                                result.vertices,
                                result.indices,
                            );
                            let sections = result.sections;
                            let chunk_max_height = world_chunk.height_map.iter().copied().max().unwrap_or(0) as f32;
                            if let Some(existing) = chunk_buffers.get_mut(&pos) {
                                existing.vbuf = vbuf;
                                existing.ibuf = ibuf;
                                existing.ranges = result.ranges;
                                existing.sections = sections;
                                existing.max_height = chunk_max_height;
                                existing.lod_stride = result.lod_stride;
                                existing.is_removing = false;
                                existing.visibility = existing.visibility.max(0.05);
                            } else {
                                chunk_buffers.insert(pos, ChunkRenderData {
                                    vbuf,
                                    ibuf,
                                    ranges: result.ranges,
                                    sections,
                                    max_height: chunk_max_height,
                                    lod_stride: result.lod_stride,
                                    visibility: 0.0,
                                    is_removing: false,
                                });
                            }
                        }
                        if cave_changed {
                            cave_revision = cave_revision.wrapping_add(1);
                        }
                        // A newly loaded chunk changes the border/AO halo of its
                        // neighbours, so rebuild them once. Remeshes already
                        // incorporate the current neighbours and must not re-dirty
                        // the whole neighbourhood (which caused an endless
                        // remesh -> upload feedback loop).
                        if result.from_load {
                            for dz in -1..=1 {
                                for dx in -1..=1 {
                                    if dx == 0 && dz == 0 { continue; }
                                    let npos = (pos.0 + dx, pos.1 + dz);
                                    if world.chunks.contains_key(&npos) {
                                        pending_remesh.insert(npos);
                                    }
                                }
                            }
                        }
                        if !mesh_ok || !snapshot_ok || (now_neighbors.mask() & !result.neighbor_mask) != 0 {
                            pending_remesh.insert(pos);
                        }
                    }
                    pending_uploads = remaining;
                }

                // 2. Queue border/neighbour/LOD remeshes, nearest first with a small
                // per-frame budget so a streaming wave cannot stall the main thread.
                const MAX_REMESH_PER_FRAME: usize = 4;
                if !pending_remesh.is_empty() {
                    let mut requested: Vec<((i32, i32), i32)> = pending_remesh
                        .drain()
                        .map(|pos| {
                            let dx = pos.0 - current_player_chunk.0;
                            let dz = pos.1 - current_player_chunk.1;
                            (pos, dx * dx + dz * dz)
                        })
                        .collect();
                    requested.sort_by_key(|&(_, dist)| dist);
                    let mut spawned = 0usize;
                    for (pos, _) in requested {
                        if spawned >= MAX_REMESH_PER_FRAME || loading_chunks.contains(&pos) {
                            pending_remesh.insert(pos);
                            continue;
                        }
                        let Some(chunk) = world.chunks.get(&pos).cloned() else {
                            continue;
                        };
                        let Some(render_data) = chunk_buffers.get(&pos) else {
                            // Its first mesh is still waiting in the upload queue.
                            pending_remesh.insert(pos);
                            continue;
                        };
                        if render_data.is_removing {
                            continue;
                        }
                        let lod_stride = desired_lod_stride_hysteretic(
                            pos,
                            current_player_chunk,
                            settings.render_distance,
                            settings.lod_start,
                            render_data.lod_stride,
                        );
                        let neighbors = world.neighbor_chunks(pos);
                        loading_chunks.insert(pos);
                        spawn_remesh_job(&chunk_pool, &tx, pos, chunk, lod_stride, neighbors);
                        spawned += 1;
                    }
                }

                if !simulation_frozen {
                    let (to_load, removed, in_range) = world.update(player.position.x, player.position.z, &loading_chunks);

                    // A chunk whose unload dissolve had started but is back inside the
                    // render radius fades back in instead of finishing its unload and
                    // being regenerated from scratch.
                    for pos in in_range {
                        if let Some(render_data) = chunk_buffers.get_mut(&pos) {
                            if render_data.is_removing {
                                render_data.is_removing = false;
                                // Its border/LOD state may have changed while fading.
                                pending_remesh.insert(pos);
                            }
                        }
                    }
                    // Mark out-of-range chunks for a smooth dissolve. They remain in the world
                    // during the short animation, so player collision and neighbor queries remain stable.
                    for pos in removed {
                        if let Some(render_data) = chunk_buffers.get_mut(&pos) {
                            render_data.is_removing = true;
                        }
                    }

                    let player_chunk_x = (player.position.x / chunk::CHUNK_SIZE as f32).floor() as i32;
                    let player_chunk_z = (player.position.z / chunk::CHUNK_SIZE as f32).floor() as i32;

                    for pos in to_load {
                        // If an existing chunk is already fading out, simply reverse its animation.
                        if let Some(render_data) = chunk_buffers.get_mut(&pos) {
                            render_data.is_removing = false;
                            continue;
                        }

                        let lod_stride = desired_lod_stride(
                            pos,
                            (player_chunk_x, player_chunk_z),
                            settings.render_distance,
                            settings.lod_start,
                        );

                        loading_chunks.insert(pos);
                        let neighbors = world.neighbor_chunks(pos);
                        spawn_load_job(&chunk_pool, &tx, pos, lod_stride, neighbors);
                    }

                    // LOD follows the player, with hysteresis around the thresholds and
                    // a per-frame budget. Rebuilds borrow Arc chunk snapshots instead of
                    // cloning 128 KB block arrays on the main thread.
                    const MAX_LOD_REBUILDS_PER_FRAME: usize = 4;
                    let mut lod_rebuilds = Vec::new();
                    for (&pos, render_data) in chunk_buffers.iter() {
                        if render_data.is_removing || loading_chunks.contains(&pos) {
                            continue;
                        }
                        if !world.chunks.contains_key(&pos) {
                            continue;
                        }
                        let desired = desired_lod_stride_hysteretic(
                            pos,
                            (player_chunk_x, player_chunk_z),
                            settings.render_distance,
                            settings.lod_start,
                            render_data.lod_stride,
                        );
                        if desired != render_data.lod_stride {
                            let dx = pos.0 - player_chunk_x;
                            let dz = pos.1 - player_chunk_z;
                            lod_rebuilds.push((dx * dx + dz * dz, pos, desired));
                        }
                    }
                    lod_rebuilds.sort_by_key(|&(dist, _, _)| dist);
                    let mut rebuilt = 0usize;
                    for (_, pos, desired) in lod_rebuilds {
                        if rebuilt >= MAX_LOD_REBUILDS_PER_FRAME {
                            break;
                        }
                        if loading_chunks.contains(&pos) {
                            continue;
                        }
                        let Some(chunk) = world.chunks.get(&pos).cloned() else {
                            continue;
                        };
                        let neighbors = world.neighbor_chunks(pos);
                        loading_chunks.insert(pos);
                        spawn_remesh_job(&chunk_pool, &tx, pos, chunk, desired, neighbors);
                        rebuilt += 1;
                    }

                    // Animate streaming with an opaque dissolve instead of moving the geometry.
                    // This avoids the old "chunk plane through camera" artifact.
                    let mut finished_unloads = Vec::new();
                    for (&pos, render_data) in chunk_buffers.iter_mut() {
                        if render_data.is_removing {
                            render_data.visibility = (render_data.visibility - dt / CHUNK_UNLOAD_TIME).max(0.0);
                            if render_data.visibility <= 0.001 {
                                finished_unloads.push(pos);
                            }
                        } else {
                            render_data.visibility = (render_data.visibility + dt / CHUNK_LOAD_TIME).min(1.0);
                        }
                    }

                    for pos in finished_unloads {
                        let cave_changed = chunk_buffers
                            .get(&pos)
                            .map_or(false, |data| cave_connectivity_changed(&data.sections, &[]));
                        chunk_buffers.remove(&pos);
                        world.chunks.remove(&pos);
                        pending_uploads.retain(|r| r.pos != pos);
                        world_ray_revision = world_ray_revision.wrapping_add(1);
                        if cave_changed {
                            cave_revision = cave_revision.wrapping_add(1);
                        }
                        // Border culling in adjacent chunks depended on this chunk.
                        for dz in -1..=1 {
                            for dx in -1..=1 {
                                if dx == 0 && dz == 0 { continue; }
                                let npos = (pos.0 + dx, pos.1 + dz);
                                if world.chunks.contains_key(&npos) {
                                    pending_remesh.insert(npos);
                                }
                            }
                        }
                    }
                }

                let image_extent: [u32; 2] = window.inner_size().into();
                if image_extent.contains(&0) { return; }

                // Two frames in flight: block only until this slot's previous
                // submission retired, so the CPU never runs more than two frames
                // ahead of the GPU. The other slot is released opportunistically.
                if let Some(done) = frame_slots[frame_slot].take() {
                    let _ = done.wait(None);
                }
                if let Some(done) = frame_slots[frame_slot ^ 1].as_mut() {
                    done.cleanup_finished();
                }

                if recreate_swapchain {
                    // Swapchain recreation is the one place a full pipeline wait
                    // is required: old framebuffers/images must retire first.
                    for slot in frame_slots.iter_mut() {
                        if let Some(done) = slot.take() {
                            let _ = done.wait(None);
                        }
                    }
                    let (new_swapchain, new_images) = swapchain.recreate(SwapchainCreateInfo {
                        image_extent,
                        present_mode: if settings.vsync { PresentMode::Fifo } else { PresentMode::Immediate },
                        ..swapchain.create_info()
                    }).unwrap();
                    swapchain = new_swapchain;
                    framebuffers = create_framebuffers(memory_allocator.clone(), &new_images, render_pass.clone());
                    if new_images.len() != ui_buffers.len() {
                        // Rare (present_mode/surface changes can alter the negotiated image
                        // count), but the image_index-indexed UI buffer ring must always
                        // match the swapchain's actual image count or indexing panics.
                        ui_buffers = (0..new_images.len())
                            .map(|_| make_ui_buffers(memory_allocator.clone()))
                            .collect();
                    }
                    viewport.extent = image_extent.map(|x| x as f32);
                    opaque_pipeline = create_world_pipeline(device.clone(), world_vs.clone(), world_fs.clone(), world_subpass.clone(), viewport.clone());
                    cutout_pipeline = create_world_pipeline(device.clone(), world_vs.clone(), world_cutout_fs.clone(), world_subpass.clone(), viewport.clone());
                    blended_pipeline = create_world_blended_pipeline(device.clone(), world_vs.clone(), world_fs.clone(), blended_subpass.clone(), viewport.clone());
                    ui_pipeline = create_ui_pipeline(device.clone(), vs.clone(), fs.clone(), ui_subpass.clone(), viewport.clone());
                    sky_pipeline = create_sky_pipeline(device.clone(), sky_vs.clone(), sky_fs.clone(), sky_subpass.clone(), viewport.clone());
                    recreate_swapchain = false;
                }

                let (image_index, suboptimal, acquire_future) = match vulkano::swapchain::acquire_next_image(swapchain.clone(), None).map_err(Validated::unwrap) {
                    Ok(r) => r,
                    Err(VulkanError::OutOfDate) => { recreate_swapchain = true; return; }
                    Err(e) => panic!("{e}"),
                };

                if suboptimal { recreate_swapchain = true; }

                let aspect_ratio = viewport.extent[0] / viewport.extent[1];
                let eye = player.eye_position();
                let front = player.front_vector();
                let view = glam::Mat4::look_at_rh(eye, eye + front, glam::Vec3::Y);
                // Fog and the far plane scale with render distance instead of
                // being fixed: far LOD chunks stay visible at RD 16, and small
                // render distances still fade cleanly instead of popping at the edge.
                let view_distance = settings.render_distance.max(1) as f32 * chunk::CHUNK_SIZE as f32;
                let fog_end = view_distance;
                let fog_start = fog_end * 0.75;
                let far_plane = (view_distance * 1.5 + 64.0).max(96.0);
                let mut proj = glam::Mat4::perspective_rh(settings.fov.to_radians(), aspect_ratio, 0.1, far_plane);
                proj.y_axis.y *= -1.0;
                
                // standard MVP for chunks
                let view_proj = proj * view;
                let mvp_array = view_proj.to_cols_array_2d();
                let frustum = Frustum::from_view_proj(view_proj);

                // The sky is rendered as a fullscreen pass. Convert the sun direction
                // into camera/view space so the shader can place the sun and moon correctly.
                let sun_view = view
                    .transform_vector3(glam::Vec3::from_array(sun_dir))
                    .normalize_or_zero();
                let tan_half_fov = (settings.fov.to_radians() * 0.5).tan();
                let cam_forward = front.normalize_or_zero();
                let cam_right = cam_forward
                    .cross(glam::Vec3::Y)
                    .normalize_or_zero();
                let cam_up = cam_right
                    .cross(cam_forward)
                    .normalize_or_zero();

                // ---- CHUNK / SECTION CULLING ----
                // Whole-chunk AABB frustum/fog/ray rejection first, then optional
                // section cave visibility, section frustum/fog, and face-bucket
                // masks for full-detail chunks. Per-chunk work is distributed over
                // the render worker pool; hardware backface culling remains final.
                let render_cpu_start = Instant::now();
                let culling_mode = settings.culling;
                let use_section_culling = culling_mode.uses_section_culling();
                let use_face_buckets = culling_mode.uses_face_buckets();
                let use_section_frustum = culling_mode.uses_section_frustum();
                let use_fog = culling_mode.uses_fog_aabb();

                // ---- RAY-CAST CHUNK OCCLUSION (cached) ----
                let ray_visible: Option<&HashSet<(i32, i32)>> = if culling_mode.uses_occlusion() {
                    let key = RayCacheKey {
                        eye: [
                            (eye.x * 0.25).floor() as i32,
                            (eye.y * 0.25).floor() as i32,
                            (eye.z * 0.25).floor() as i32,
                        ],
                        dir: [
                            (front.x * 16.0).round() as i32,
                            (front.y * 16.0).round() as i32,
                            (front.z * 16.0).round() as i32,
                        ],
                        chunk: current_player_chunk,
                        render_distance: settings.render_distance,
                        fov: (settings.fov * 10.0).round() as i32,
                        aspect: (aspect_ratio * 100.0).round() as i32,
                        world_revision: world_ray_revision,
                    };
                    if ray_cache_key != Some(key) {
                        let inv_view_proj = view_proj.inverse();
                        ray_cache_visible = culling::build_ray_visible_chunks(
                            &world,
                            eye,
                            inv_view_proj,
                            current_player_chunk,
                            settings.render_distance,
                            aspect_ratio,
                            far_plane,
                            &render_pool,
                        );
                        ray_cache_key = Some(key);
                    }
                    ray_cache_visible.as_ref()
                } else {
                    None
                };

                // ---- CAVE / ENCLOSED-SPACE SECTION VISIBILITY (cached) ----
                let eye_cell = [
                    eye.x.floor() as i32,
                    eye.y.floor() as i32,
                    eye.z.floor() as i32,
                ];
                let camera_in_opaque = blocks::is_opaque(world.get_block(
                    eye_cell[0],
                    eye_cell[1],
                    eye_cell[2],
                ));
                let camera_section: culling::SectionKey = (
                    eye_cell[0] >> 4,
                    eye_cell[2] >> 4,
                    (eye_cell[1].clamp(0, chunk::CHUNK_HEIGHT as i32 - 1) >> 4) as u8,
                );
                let cave_render_distance = settings.render_distance.max(1);
                while let Ok(result) = cave_rx.try_recv() {
                    cave_job_in_flight = false;
                    if result.revision == cave_revision
                        && result.camera_section == camera_section
                        && result.render_distance == cave_render_distance
                    {
                        cave_result = Some(CachedCaveVisibility {
                            revision: result.revision,
                            camera_section: result.camera_section,
                            render_distance: result.render_distance,
                            visibility: result.visibility,
                        });
                    }
                }
                let cave_result_current = cave_result.as_ref().map_or(false, |cached| {
                    cached.matches(cave_revision, camera_section, cave_render_distance)
                });
                if culling_mode.uses_cave() && !cave_result_current && !cave_job_in_flight {
                    let flood_margin = cave_render_distance + 2;
                    let flood_bounds = (
                        camera_section.0 - flood_margin,
                        camera_section.0 + flood_margin,
                        camera_section.1 - flood_margin,
                        camera_section.1 + flood_margin,
                    );
                    let mut snapshot = culling::CaveSnapshot::new(
                        camera_section,
                        camera_in_opaque,
                        flood_bounds,
                    );
                    for (&(cx, cz), data) in chunk_buffers.iter() {
                        if data.sections.len() == SECTION_COUNT {
                            snapshot.set_chunk(cx, cz, &data.sections);
                        }
                    }
                    let revision = cave_revision;
                    let render_distance = cave_render_distance;
                    let tx = cave_tx.clone();
                    cave_job_in_flight = true;
                    render_pool.spawn(move || {
                        let visibility = snapshot.build();
                        let _ = tx.send(CaveBuildResult {
                            revision,
                            camera_section,
                            render_distance,
                            visibility,
                        });
                    });
                }
                let cave_visible: Option<&culling::SectionVisibility> = if culling_mode.uses_cave() {
                    cave_result.as_ref().and_then(|cached| {
                        if cached.matches(cave_revision, camera_section, cave_render_distance) {
                            cached.visibility.as_ref()
                        } else {
                            None
                        }
                    })
                } else {
                    None
                };

                let fog_end_sq = fog_end * fog_end;
                cull_keys.clear();
                cull_keys.extend(chunk_buffers.keys().copied());
                let cull_one = |&(cx, cz): &(i32, i32)| -> Option<VisibleChunk> {
                    let render_data = chunk_buffers.get(&(cx, cz))?;
                    if render_data.is_removing {
                        return None;
                    }
                    if let Some(ray_vis) = ray_visible {
                        if !ray_vis.contains(&(cx, cz)) {
                            return None;
                        }
                    }

                    let chunk_min = glam::Vec3::new(
                        cx as f32 * CHUNK_SIZE as f32,
                        0.0,
                        cz as f32 * CHUNK_SIZE as f32,
                    );
                    let chunk_max = glam::Vec3::new(
                        chunk_min.x + CHUNK_SIZE as f32,
                        (render_data.max_height + 1.0).max(1.0),
                        chunk_min.z + CHUNK_SIZE as f32,
                    );
                    if culling_mode.uses_frustum()
                        && !frustum.intersects_aabb(chunk_min, chunk_max)
                    {
                        return None;
                    }
                    let chunk_distance_sq =
                        culling::nearest_aabb_distance_sq(eye, chunk_min, chunk_max);
                    if use_fog && chunk_distance_sq > fog_end_sq {
                        return None;
                    }

                    let lod_slot = match render_data.lod_stride {
                        1 => 0usize,
                        2 => 1usize,
                        _ => 2usize,
                    };
                    let section_cull = use_section_culling
                        && render_data.lod_stride == 1
                        && render_data.sections.len() == SECTION_COUNT;
                    let mut section_masks = [0u32; 3];
                    let mut face_masks = [0b0011_1111u8; SECTION_COUNT];
                    let mut visible_indices = 0usize;

                    if section_cull {
                        for sy in 0..SECTION_COUNT {
                            let section = &render_data.sections[sy];
                            if !section.has_geometry {
                                continue;
                            }
                            if let Some(cave) = cave_visible {
                                if !cave.contains((cx, cz, sy as u8)) {
                                    continue;
                                }
                            }
                            let section_min = glam::Vec3::new(
                                chunk_min.x,
                                (sy * SECTION_SIZE) as f32,
                                chunk_min.z,
                            );
                            let section_max = glam::Vec3::new(
                                chunk_min.x + CHUNK_SIZE as f32,
                                section_min.y + SECTION_SIZE as f32,
                                chunk_min.z + CHUNK_SIZE as f32,
                            );
                            if use_section_frustum
                                && !frustum.intersects_aabb(section_min, section_max)
                            {
                                continue;
                            }
                            if use_fog
                                && culling::nearest_aabb_distance_sq(eye, section_min, section_max)
                                    > fog_end_sq
                            {
                                continue;
                            }
                            let face_mask = if use_face_buckets {
                                culling::face_bucket_mask(eye, section_min, section_max)
                            } else {
                                0b0011_1111
                            };
                            let mut section_indices = 0usize;
                            let mut any_pass = false;
                            for pass in 0..3 {
                                let count = if use_face_buckets {
                                    let mut count = 0usize;
                                    for dir in 0..6 {
                                        if face_mask & (1 << dir) != 0 {
                                            count += section.ranges[pass][dir].count as usize;
                                        }
                                    }
                                    count
                                } else {
                                    section.full_ranges[pass].count as usize
                                };
                                if count != 0 {
                                    section_masks[pass] |= 1u32 << sy;
                                    section_indices += count;
                                    any_pass = true;
                                }
                            }
                            if any_pass {
                                face_masks[sy] = face_mask;
                                visible_indices += section_indices;
                            }
                        }
                        if visible_indices == 0 {
                            return None;
                        }
                    } else {
                        for range in render_data.ranges.iter() {
                            visible_indices += range.count as usize;
                        }
                        if visible_indices == 0 {
                            return None;
                        }
                    }

                    Some(VisibleChunk {
                        key: (cx, cz),
                        vbuf: render_data.vbuf.clone(),
                        ibuf: render_data.ibuf.clone(),
                        origin: [chunk_min.x, 0.0, chunk_min.z],
                        distance_sq: chunk_distance_sq,
                        visibility: render_data.visibility,
                        ranges: render_data.ranges,
                        section_cull,
                        face_buckets: use_face_buckets && section_cull,
                        section_masks,
                        face_masks,
                        vertices: visible_indices * 2 / 3,
                        lod_slot,
                    })
                };

                let outcomes: Vec<Option<VisibleChunk>> = if render_threads > 1
                    && cull_keys.len() >= 48
                {
                    render_pool.install(|| {
                        cull_keys
                            .par_iter()
                            .map(|key| cull_one(key))
                            .collect()
                    })
                } else {
                    cull_keys.iter().map(|key| cull_one(key)).collect()
                };

                let mut passes = PassDraws::default();
                visible_chunks.clear();
                for item in outcomes.into_iter().flatten() {
                    let index = visible_chunks.len();
                    if item.section_cull {
                        for pass in 0..3 {
                            if item.section_masks[pass] != 0 {
                                match pass {
                                    0 => passes.opaque.push(index),
                                    1 => passes.cutout.push(index),
                                    _ => passes.blended.push(index),
                                }
                            }
                        }
                    } else {
                        if item.ranges[0].count != 0 {
                            passes.opaque.push(index);
                        }
                        if item.ranges[1].count != 0 {
                            passes.cutout.push(index);
                        }
                        if item.ranges[2].count != 0 {
                            passes.blended.push(index);
                        }
                    }
                    passes.vertices += item.vertices;
                    passes.lod[item.lod_slot] += 1;
                    visible_chunks.push(item);
                }

                last_visible_chunks = visible_chunks.len();
                last_visible_vertices = passes.vertices;
                last_lod_visible_counts = (passes.lod[0], passes.lod[1], passes.lod[2]);

                // Opaque front-to-back maximises early-Z rejection on the weak
                // integrated GPU; cutout follows opaque; blended (fluids) render
                // last and back-to-front so they sort correctly over each other.
                let mut opaque_items = passes.opaque;
                let mut cutout_items = passes.cutout;
                let mut blended_items = passes.blended;
                opaque_items.sort_unstable_by(|&a, &b| {
                    visible_chunks[a]
                        .distance_sq
                        .total_cmp(&visible_chunks[b].distance_sq)
                });
                cutout_items.sort_unstable_by(|&a, &b| {
                    visible_chunks[a]
                        .distance_sq
                        .total_cmp(&visible_chunks[b].distance_sq)
                });
                blended_items.sort_unstable_by(|&a, &b| {
                    visible_chunks[b]
                        .distance_sq
                        .total_cmp(&visible_chunks[a].distance_sq)
                });

                // Build/upload the UI mesh before recording so both the inline
                // and parallel-secondary paths share the same bound buffers.
                let (mut ui_verts, mut ui_indices) = build_menu_mesh(
                    &menu,
                    &settings,
                    &keybinds,
                    &sky,
                    game_mode,
                    viewport.extent[0],
                    viewport.extent[1],
                );
                if !menu.open && !creative_inventory.open && !game_mode.is_spectator() {
                    hotbar::append_hotbar_mesh(
                        &mut ui_verts,
                        &mut ui_indices,
                        &hotbar,
                        viewport.extent[0],
                        viewport.extent[1],
                    );
                }
                if creative_inventory.open && !menu.open {
                    let (inv_verts, inv_indices) = creative::build_inventory_mesh(
                        &creative_inventory,
                        &hotbar,
                        viewport.extent[0],
                        viewport.extent[1],
                    );
                    let base = ui_verts.len() as u32;
                    ui_verts.extend(inv_verts);
                    ui_indices.extend(inv_indices.into_iter().map(|i| i + base));
                }
                let ui_draw: Option<(Subbuffer<[MyVertex]>, Subbuffer<[u32]>)> =
                    if !ui_verts.is_empty() {
                        let vert_count = ui_verts.len();
                        let index_count = ui_indices.len();

                        if vert_count as u64 > UI_VERTEX_CAPACITY
                            || index_count as u64 > UI_INDEX_CAPACITY
                        {
                            eprintln!(
                                "warning: UI mesh ({vert_count} verts, {index_count} indices) exceeds persistent buffer capacity, truncating"
                            );
                        }
                        let vert_count = vert_count.min(UI_VERTEX_CAPACITY as usize);
                        let index_count = index_count.min(UI_INDEX_CAPACITY as usize);

                        // A swapchain image can become available before every GPU read of a
                        // buffer associated with that image has retired (especially with
                        // PresentMode::Immediate). Never unwrap a host write here: Vulkano
                        // correctly reports AccessConflict(DeviceRead) while the GPU is
                        // still consuming the old contents. In that case, rotate in a fresh
                        // UI buffer pair. The old pair stays alive through the command
                        // buffer/future that references it, so this is safe without a
                        // device-wide wait.
                        let slot = image_index as usize;
                        let (mut ui_vertex_buffer, mut ui_index_buffer) =
                            ui_buffers[slot].clone();

                        let mut reused = false;
                        if let (Ok(mut vmap), Ok(mut imap)) =
                            (ui_vertex_buffer.write(), ui_index_buffer.write())
                        {
                            vmap[..vert_count]
                                .copy_from_slice(&ui_verts[..vert_count]);
                            imap[..index_count]
                                .copy_from_slice(&ui_indices[..index_count]);
                            reused = true;
                        }

                        if !reused {
                            let fresh = make_ui_buffers(memory_allocator.clone());
                            ui_vertex_buffer = fresh.0.clone();
                            ui_index_buffer = fresh.1.clone();
                            ui_buffers[slot] = fresh;

                            ui_vertex_buffer
                                .write()
                                .expect("fresh UI vertex buffer is writable")[..vert_count]
                                .copy_from_slice(&ui_verts[..vert_count]);
                            ui_index_buffer
                                .write()
                                .expect("fresh UI index buffer is writable")[..index_count]
                                .copy_from_slice(&ui_indices[..index_count]);
                        }

                        Some((
                            ui_vertex_buffer.slice(0..vert_count as u64),
                            ui_index_buffer.slice(0..index_count as u64),
                        ))
                    } else {
                        None
                    };

                // Parallel command recording needs secondary command buffers for
                // the whole subpass. Above a threshold, record world-pass batches
                // across render workers; otherwise record inline in the primary.
                const PARALLEL_RECORD_THRESHOLD: usize = 32;
                let parallel_record =
                    render_threads > 1 && visible_chunks.len() >= PARALLEL_RECORD_THRESHOLD;
                let mut builder = AutoCommandBufferBuilder::primary(
                    &*command_buffer_allocator,
                    queue.queue_family_index(),
                    CommandBufferUsage::OneTimeSubmit,
                )
                .unwrap();

                if parallel_record {
                    let world_inheritance = CommandBufferInheritanceInfo {
                        render_pass: Some(world_subpass.clone().into()),
                        ..Default::default()
                    };
                    let blended_inheritance = CommandBufferInheritanceInfo {
                        render_pass: Some(blended_subpass.clone().into()),
                        ..Default::default()
                    };
                    let family = queue.queue_family_index();
                    let batch_count = render_threads.max(1);
                    let opaque_secondaries = record_world_pass_parallel(
                        &render_pool,
                        &opaque_items,
                        &visible_chunks,
                        &chunk_buffers,
                        0,
                        &opaque_pipeline,
                        &atlas_descriptor_set,
                        &command_buffer_allocator,
                        family,
                        world_inheritance.clone(),
                        &viewport,
                        mvp_array,
                        sun_dir,
                        eye,
                        fog_start,
                        fog_end,
                        batch_count,
                    );
                    let cutout_secondaries = record_world_pass_parallel(
                        &render_pool,
                        &cutout_items,
                        &visible_chunks,
                        &chunk_buffers,
                        1,
                        &cutout_pipeline,
                        &atlas_descriptor_set,
                        &command_buffer_allocator,
                        family,
                        world_inheritance,
                        &viewport,
                        mvp_array,
                        sun_dir,
                        eye,
                        fog_start,
                        fog_end,
                        batch_count,
                    );
                    let blended_secondaries = record_world_pass_parallel(
                        &render_pool,
                        &blended_items,
                        &visible_chunks,
                        &chunk_buffers,
                        2,
                        &blended_pipeline,
                        &atlas_descriptor_set,
                        &command_buffer_allocator,
                        family,
                        blended_inheritance,
                        &viewport,
                        mvp_array,
                        sun_dir,
                        eye,
                        fog_start,
                        fog_end,
                        batch_count,
                    );

                    builder
                        .begin_render_pass(
                            RenderPassBeginInfo {
                                clear_values: vec![
                                    Some([0.1, 0.12, 0.18, 1.0].into()),
                                    Some(1.0.into()),
                                ],
                                ..RenderPassBeginInfo::framebuffer(
                                    framebuffers[image_index as usize].clone(),
                                )
                            },
                            SubpassBeginInfo {
                                contents: SubpassContents::SecondaryCommandBuffers,
                                ..Default::default()
                            },
                        )
                        .unwrap();

                    // Subpass 0: opaque + cutout world geometry, recorded in
                    // secondary buffers across render workers.
                    for secondary in opaque_secondaries {
                        builder.execute_commands(secondary).unwrap();
                    }
                    for secondary in cutout_secondaries {
                        builder.execute_commands(secondary).unwrap();
                    }

                    // Subpass 1: sky stays inline in the primary command buffer.
                    builder
                        .next_subpass(
                            SubpassEndInfo::default(),
                            SubpassBeginInfo {
                                contents: SubpassContents::Inline,
                                ..Default::default()
                            },
                        )
                        .unwrap()
                        .set_viewport(0, [viewport.clone()].into_iter().collect())
                        .unwrap()
                        .bind_pipeline_graphics(sky_pipeline.clone())
                        .unwrap()
                        .push_constants(
                            sky_pipeline.layout().clone(),
                            0,
                            sky::vs::PushConstants {
                                sun_data: [sun_view.x, sun_view.y, sun_view.z, 0.0],
                                camera_data: [aspect_ratio, tan_half_fov, sun_dir[1], 0.0],
                                cam_right: [cam_right.x, cam_right.y, cam_right.z, 0.0],
                                cam_up: [cam_up.x, cam_up.y, cam_up.z, 0.0],
                                cam_forward: [
                                    cam_forward.x,
                                    cam_forward.y,
                                    cam_forward.z,
                                    0.0,
                                ],
                            },
                        )
                        .unwrap()
                        .bind_vertex_buffers(0, sky_vbuf.clone())
                        .unwrap()
                        .bind_index_buffer(sky_ibuf.clone())
                        .unwrap()
                        .draw_indexed(sky_ibuf.len() as u32, 1, 0, 0, 0)
                        .unwrap();

                    // Subpass 2: blended world geometry via secondary buffers.
                    builder
                        .next_subpass(
                            SubpassEndInfo::default(),
                            SubpassBeginInfo {
                                contents: SubpassContents::SecondaryCommandBuffers,
                                ..Default::default()
                            },
                        )
                        .unwrap();
                    for secondary in blended_secondaries {
                        builder.execute_commands(secondary).unwrap();
                    }

                    // Subpass 3: UI stays inline in the primary command buffer.
                    builder
                        .next_subpass(
                            SubpassEndInfo::default(),
                            SubpassBeginInfo {
                                contents: SubpassContents::Inline,
                                ..Default::default()
                            },
                        )
                        .unwrap()
                        .set_viewport(0, [viewport.clone()].into_iter().collect())
                        .unwrap();
                    if let Some((ui_vbuf, ui_ibuf)) = ui_draw.as_ref() {
                        builder
                            .bind_pipeline_graphics(ui_pipeline.clone())
                            .unwrap()
                            .bind_descriptor_sets(
                                PipelineBindPoint::Graphics,
                                ui_pipeline.layout().clone(),
                                0,
                                atlas_descriptor_set.clone(),
                            )
                            .unwrap()
                            .push_constants(
                                ui_pipeline.layout().clone(),
                                0,
                                vs::PushConstants {
                                    mvp: ui_projection_matrix(
                                        viewport.extent[0],
                                        viewport.extent[1],
                                    )
                                    .to_cols_array_2d(),
                                    chunk_data: [0.0, 1.0, 0.0, 1.0],
                                    sun_data: [0.0, 1.0, 0.0, 0.0],
                                    cam_pos: [0.0, 0.0, 0.0, 0.0],
                                },
                            )
                            .unwrap()
                            .bind_vertex_buffers(0, ui_vbuf.clone())
                            .unwrap()
                            .bind_index_buffer(ui_ibuf.clone())
                            .unwrap()
                            .draw_indexed(ui_ibuf.len() as u32, 1, 0, 0, 0)
                            .unwrap();
                    }
                } else {
                    builder
                        .begin_render_pass(
                            RenderPassBeginInfo {
                                clear_values: vec![
                                    Some([0.1, 0.12, 0.18, 1.0].into()),
                                    Some(1.0.into()),
                                ],
                                ..RenderPassBeginInfo::framebuffer(
                                    framebuffers[image_index as usize].clone(),
                                )
                            },
                            SubpassBeginInfo {
                                contents: SubpassContents::Inline,
                                ..Default::default()
                            },
                        )
                        .unwrap()
                        .set_viewport(0, [viewport.clone()].into_iter().collect())
                        .unwrap();

                    macro_rules! record_world_pass {
                        ($items:expr, $pipeline:expr, $pass:expr) => {{
                            if !$items.is_empty() {
                                builder
                                    .bind_pipeline_graphics($pipeline.clone())
                                    .unwrap()
                                    .bind_descriptor_sets(
                                        PipelineBindPoint::Graphics,
                                        $pipeline.layout().clone(),
                                        0,
                                        atlas_descriptor_set.clone(),
                                    )
                                    .unwrap();
                                for item_index in $items {
                                    let item = &visible_chunks[item_index];
                                    builder
                                        .push_constants(
                                            $pipeline.layout().clone(),
                                            0,
                                            renderer::world_vs::PushConstants {
                                                mvp: mvp_array,
                                                origin: [
                                                    item.origin[0],
                                                    item.origin[1],
                                                    item.origin[2],
                                                    item.visibility,
                                                ],
                                                sun: [
                                                    sun_dir[0],
                                                    sun_dir[1],
                                                    sun_dir[2],
                                                    fog_start,
                                                ],
                                                cam: [eye.x, eye.y, eye.z, fog_end],
                                            },
                                        )
                                        .unwrap()
                                        .bind_vertex_buffers(0, item.vbuf.clone())
                                        .unwrap()
                                        .bind_index_buffer(item.ibuf.clone())
                                        .unwrap();
                                    let data = &chunk_buffers[&item.key];
                                    visit_visible_ranges(item, data, $pass, &mut |range| {
                                        builder
                                            .draw_indexed(
                                                range.count,
                                                1,
                                                range.first,
                                                0,
                                                0,
                                            )
                                            .unwrap();
                                    });
                                }
                            }
                        }};
                    }

                    // Opaque world first: the sky uses a depth-tested far-plane quad, so its
                    // fragment shader only runs for pixels left uncovered by terrain.
                    // Cutout foliage follows, then the sky fills the remaining depth,
                    // and any blended fluid geometry composites on top of it.
                    record_world_pass!(opaque_items, opaque_pipeline, 0);
                    record_world_pass!(cutout_items, cutout_pipeline, 1);

                    builder
                        .next_subpass(
                            SubpassEndInfo::default(),
                            SubpassBeginInfo {
                                contents: SubpassContents::Inline,
                                ..Default::default()
                            },
                        )
                        .unwrap()
                        .set_viewport(0, [viewport.clone()].into_iter().collect())
                        .unwrap()
                        .bind_pipeline_graphics(sky_pipeline.clone())
                        .unwrap()
                        .push_constants(
                            sky_pipeline.layout().clone(),
                            0,
                            sky::vs::PushConstants {
                                sun_data: [sun_view.x, sun_view.y, sun_view.z, 0.0],
                                camera_data: [aspect_ratio, tan_half_fov, sun_dir[1], 0.0],
                                cam_right: [cam_right.x, cam_right.y, cam_right.z, 0.0],
                                cam_up: [cam_up.x, cam_up.y, cam_up.z, 0.0],
                                cam_forward: [
                                    cam_forward.x,
                                    cam_forward.y,
                                    cam_forward.z,
                                    0.0,
                                ],
                            },
                        )
                        .unwrap()
                        .bind_vertex_buffers(0, sky_vbuf.clone())
                        .unwrap()
                        .bind_index_buffer(sky_ibuf.clone())
                        .unwrap()
                        .draw_indexed(sky_ibuf.len() as u32, 1, 0, 0, 0)
                        .unwrap();

                    builder
                        .next_subpass(
                            SubpassEndInfo::default(),
                            SubpassBeginInfo {
                                contents: SubpassContents::Inline,
                                ..Default::default()
                            },
                        )
                        .unwrap()
                        .set_viewport(0, [viewport.clone()].into_iter().collect())
                        .unwrap();
                    record_world_pass!(blended_items, blended_pipeline, 2);

                    builder
                        .next_subpass(
                            SubpassEndInfo::default(),
                            SubpassBeginInfo {
                                contents: SubpassContents::Inline,
                                ..Default::default()
                            },
                        )
                        .unwrap()
                        .set_viewport(0, [viewport.clone()].into_iter().collect())
                        .unwrap();
                    if let Some((ui_vbuf, ui_ibuf)) = ui_draw.as_ref() {
                        builder
                            .bind_pipeline_graphics(ui_pipeline.clone())
                            .unwrap()
                            .bind_descriptor_sets(
                                PipelineBindPoint::Graphics,
                                ui_pipeline.layout().clone(),
                                0,
                                atlas_descriptor_set.clone(),
                            )
                            .unwrap()
                            .push_constants(
                                ui_pipeline.layout().clone(),
                                0,
                                vs::PushConstants {
                                    mvp: ui_projection_matrix(
                                        viewport.extent[0],
                                        viewport.extent[1],
                                    )
                                    .to_cols_array_2d(),
                                    chunk_data: [0.0, 1.0, 0.0, 1.0],
                                    sun_data: [0.0, 1.0, 0.0, 0.0],
                                    cam_pos: [0.0, 0.0, 0.0, 0.0],
                                },
                            )
                            .unwrap()
                            .bind_vertex_buffers(0, ui_vbuf.clone())
                            .unwrap()
                            .bind_index_buffer(ui_ibuf.clone())
                            .unwrap()
                            .draw_indexed(ui_ibuf.len() as u32, 1, 0, 0, 0)
                            .unwrap();
                    }
                }

                builder.end_render_pass(Default::default()).unwrap();
                let command_buffer = builder.build().unwrap();
                last_render_cpu_ms = render_cpu_start.elapsed().as_secs_f32() * 1000.0;
                let done = acquire_future
                    .then_execute(queue.clone(), command_buffer).unwrap()
                    .then_swapchain_present(queue.clone(), SwapchainPresentInfo::swapchain_image_index(swapchain.clone(), image_index))
                    .then_signal_fence_and_flush();

                match done.map_err(Validated::unwrap) {
                    Ok(f) => frame_slots[frame_slot] = Some(f),
                    Err(_) => {
                        recreate_swapchain = true;
                    }
                }
                frame_slot = (frame_slot + 1) % MAX_FRAMES_IN_FLIGHT;

                // Frame pacing: the Video Settings FPS limit, or an automatic
                // 30 FPS cap while the window is unfocused. Target the start of
                // this frame plus the interval so the frame's CPU/GPU work is
                // included in the period instead of being added on top of it.
                let limit = if window_focused { settings.fps_limit } else { 30 };
                next_frame_deadline = if limit == 0 {
                    None
                } else {
                    Some(now + Duration::from_secs_f32(1.0 / limit as f32))
                };
            }
            Event::AboutToWait => {
                // Unlimited (default) keeps polling; a limit parks the loop until
                // the next frame is due so rate limiting costs no CPU.
                let limit = if window_focused { settings.fps_limit } else { 30 };
                if limit == 0 {
                    elwt.set_control_flow(ControlFlow::Poll);
                    window.request_redraw();
                } else {
                    let deadline = *next_frame_deadline.get_or_insert(Instant::now());
                    if Instant::now() >= deadline {
                        elwt.set_control_flow(ControlFlow::Poll);
                        window.request_redraw();
                    } else {
                        elwt.set_control_flow(ControlFlow::WaitUntil(deadline));
                    }
                }
            }
            _ => {}
        })
        .unwrap();
}
