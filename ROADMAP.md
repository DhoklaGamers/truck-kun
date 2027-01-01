# Truck Optimization Roadmap

Last updated: 2027-01-01

## Current Goal

Completed the requested Rust/Vulkan voxel-engine optimization pass in
`/media/dhokla/Linux/truck`:

1. Verify the old ROADMAP cave/ray work and clean up obsolete temporary builds.
2. Greedy meshing (full-detail + stride-2/4 LOD), packed `u32` vertices, and
   per-corner ambient occlusion with diagonal flipping.
3. 16x16x16 section culling, six face-direction buckets, u64 connectivity flood
   fill, spherical smooth fog, and fog-bound AABB rejection.
4. Front-to-back opaque sorting, back-to-front blended sorting, and internal
   foliage/fluid face skipping.
5. Two frames in flight, metered nearest-first GPU uploads, selectable FPS limit,
   and an automatic 30 FPS unfocused cap.

## Implemented

### Meshing, vertices, and AO
Files: `src/mesher.rs`, `src/chunk.rs`, `src/renderer.rs`
- `PackedVertex` is a single `u32`: section-local `x:5, y:5, z:5`, face `dir:3`
  (`0..5`), per-corner `ao:2`, atlas `tile:6` (bits `0..4 / 5..9 / 10..14 /
  15..17 / 18..19 / 20..25`). The world vertex shader unpacks the same layout.
- Full-detail chunks use greedy meshing per 16x16x16 section and face direction;
  LOD stride-2/4 chunks also greedily merge top and wall quads.
- Per-corner AO is sampled from the chunk + neighbor halo and the quad diagonal
  is flipped when `ao[0] + ao[2] > ao[1] + ao[3]` to avoid anisotropy.
- Cutout-only sections (e.g. leaf canopies above logs) are no longer skipped by
  the full-detail mesher (`any_non_air` check).
- Fixed LOD wall face orientation (`dir ^ 1` for outward direction) which
  removed the large triangular/striped wall artifacts visible at RD12.
- Atlas sampling uses exact `texelFetch` tiles with `fract(v_uv)` and per-block
  UV spans on greedy quads, so tiled greedy quads do not bleed across tiles.
- `face_visible` hides identical non-opaque neighbor faces, covering leaf-leaf
  and (future) water-water internal faces. Identical solids are hidden as well.

### 16x16x16 section culling + fog
Files: `src/culling.rs`, `src/main.rs`, `src/mesher.rs`, `src/renderer.rs`
- Every chunk mesh stores 32 vertical 16³ sections. Each section stores
  `has_geometry`, index ranges for 3 render passes × 6 face directions, and a
  u64 6×6 face-connectivity mask.
- Per-frame culling runs per section:
  - frustum AABB rejection
  - fog-bound AABB rejection (`nearest_aabb_distance_sq > fog_end²`)
  - conservative back-facing bucket mask from camera vs section AABB
  - ray-cast chunk occlusion (cached)
  - Sodium-style 6-face connectivity flood fill from the camera section
- Flood fill uses dense bitsets and a bounded box (`render_distance + 2` margin)
  so unloaded chunks cannot expand it unbounded. Section connectivity treats
  leaves/fluids as air-like, and the flood marks both reachable air sections
  and the neighboring wall sections that can contain visible cave geometry.
- `CullingMode` (Video Settings -> Culling) cycles
  `RAY+CAVE`, `RAY`, `FRUSTUM+CAVE`, `FRUSTUM`.
- Fog is spherical (radial distance) and uses `smoothstep` from
  `fog_start = 0.75 * fog_end` to `fog_end = render_distance * 16`. Whole chunk
  and section AABBs beyond `fog_end` are rejected.
- Surface/cave split (`surface_index_count`, `terrain_map`) is obsolete: the
  old >2-chunk cave gating and terrain snapshot maps were replaced by
  per-section visibility. Cliffside cave openings and overhangs connected to
  surface air are therefore not distance-gated; cave walls adjacent to
  reachable air sections are included conservatively.

### Draw order, frames in flight, upload metering, pacing
Files: `src/main.rs`, `src/renderer.rs`, `src/gui.rs`
- Opaque and cutout section draws are sorted front-to-back; blended/fluid draws
  are sorted back-to-front. The blended pipeline is wired in and reserved for
  fluids (the engine currently has no water block definition, so there is no
  water geometry to render yet; the shared face culling rule is already present).
- `MAX_FRAMES_IN_FLIGHT = 2`; each swapchain framebuffer has its own depth image
  (fixes Vulkan validation failure when two frames are concurrently in flight).
- Completed chunk meshes are sorted nearest-first and at most
  `MAX_CHUNK_UPLOADS_PER_FRAME = 2` are uploaded per frame. Local block edits
  still remesh synchronously.
- Remesh results no longer dirty all eight neighbors (`from_load` flag), fixing
  the remesh -> upload feedback loop that kept `UploadQ` high and FPS low.
- Video Settings -> FPS Limit cycles `UNLIMITED / 60 / 75 / 90 / 120` (default
  `UNLIMITED` with VSync off). Frame pacing targets the frame start + interval,
  so CPU/GPU work is not added on top of the sleep interval. Unfocused windows
  are automatically capped at 30 FPS.
- Added the missing `+` menu glyph (`RAY+CAVE` used to render a placeholder box).

### Ray visibility cache and invalidation
Files: `src/main.rs`
- `RayCacheKey` covers quantized eye position, quantized view direction, player
  chunk, render distance, FOV, aspect ratio, and `world_ray_revision`.
- `world_ray_revision` increments on block edits (via affected chunk remesh),
  fresh chunk loads, completed chunk unloads, and therefore invalidates ray
  visibility after world changes. Camera/FOV/aspect/render-distance changes are
  keyed directly. Time changes do not affect geometric visibility, and the sky
  clock updates do not require a ray-cache invalidation.
- Cave visibility cache keys on `(camera_section, render_distance,
  cull_revision)`; `cull_revision` bumps after meshes/connectivity change, on
  edits, loads, and unloads.

### LOD and menus
- `Settings.lod_start` default `8`, values `[4, 8, 12, 16]`; full detail within
  `lod_start`, stride 2 until the midpoint, stride 4 beyond; hysteresis and
  per-frame rebuild budget retained.
- Categorized menus: Pause, Options, Video Settings (Render Distance, LOD Start,
  FOV, VSync, FPS Limit, Chunk Threads, Render Threads, Culling, Done),
  Controls, World & Time, Key Binds. `+` glyph and all other menu labels render
  correctly.
- `/tmp/opencode/oldbuild` was absent during cleanup; no partial old build or
  stale temp directories remain.

## Verification (2027-01-01)

Build:
- `cargo check` clean (no warnings).
- Final `CARGO_INCREMENTAL=0 cargo build` succeeds with zero Rust warnings and
  no shader compile errors (`Finished dev profile ... in 1m 27s`).
- Final binary smoke test on 1280x720: default scene settles to `UploadQ 0`,
  `31/113` visible/total chunks, 81 sections, 55,180 visible verts,
  **85.8 FPS** and **43.5 median 1% frame time** on the final build.

Automated runtime checks (X11/XTest, 1280x720 native window):
- Fresh spawn settles (`UploadQ 0`, 113 chunk buffers at RD6) and title stats
  update; no panics or Vulkan validation errors in logs.
- Hotkeys: `V` toggles Creative/Spectator and back; `]` / `[` advance/reverse
  time; `T` freezes/resumes time flow.
- Key rebinding: Video -> Controls -> Key Binds rebinds Toggle Spectator from
  `V` to `G`; afterwards `V` does nothing and `G` toggles Spectator, proving the
  bind and menu persistence work.
- Block edit in Creative: left click breaks the targeted block (geometry and
  visible vertices changed, hole visible in screenshot); right click places a
  grass block back (view/geometry changed again). This also exercises ray/cave
  cache invalidation on edits.
- Video Settings FPS limits (measured medians): `60 -> 59.4`, `75 -> 73.2`,
  `90 -> 86.5`, `120 -> 104.6` (GPU ceiling ~105-107 FPS at 720p),
  `UNLIMITED -> 106.5`.
- Unfocused window cap: focusing another X window drops the game to `29.9 FPS`
  median (cap 30); refocusing restores unlimited speed.
- Menus render correctly (Pause, Options, Video, Controls, Key Binds);
  `RAY+CAVE` now shows the plus glyph.
- LOD transitions verified visually and in title stats:
  - RD6 / LODStart 8: `LOD F/L2/L4 83/0/0` (all full detail)
  - RD6 / LODStart 4: `LOD F/L2/L4 45/26/10` (then restores to `79/0/0`)
  - RD8 / LODStart 4: `LOD F/L2/L4 51/39/27`, 49/197 chunks, 117 sections,
    46,368 visible verts, 93.2 FPS median / 40.8 1% median
  - RD12 / LODStart 8: `LOD F/L2/L4 122/33/88`, 86/441 chunks, 243 sections,
    91,088 visible verts, 66.8 FPS median / 32.4 1% median
  - No triangular spikes or severe stitching artifacts in RD8/LOD4 or
    RD12/LOD8 gameplay screenshots; distant terrain fades smoothly into fog.
- Culling comparison at the default RD6 camera:
  - `RAY+CAVE`: 31/113 visible chunks, 77 sections, 50,356 visible verts
  - `RAY`: 31/113, 77 sections, 50,356 verts (same on open surface)
  - `FRUSTUM+CAVE`: 35/113, 85 sections, 53,976 verts
  - `FRUSTUM`: 35/113, 85 sections, 53,976 verts
  - Cave culling removes nothing on connected surface air (conservative for
    cliffside cave openings/overhangs); the flood-fill wall-neighbor rule keeps
    caves reachable beyond 2 chunks visible.

## Benchmark Results

Native 1280x720 debug build (`opt-level = 1`), `vsync = false`,
`FPS Limit = Unlimited`, focused window, 4-core Haswell / Intel HD 4400
(Haswell Vulkan). FPS is averaged over the rolling 120-frame title window;
1% low is the title's worst-1% frame sample. System load varies on the desktop,
so median values from clean runs are reported with observed ranges.

### Default spawn: RD6, LODStart 8, RAY+CAVE
- **89.1 FPS median** (min 88.0, max 90.0), **1% low median 34.0**
  (min 30.9; includes streaming/remesh transients); later focused repeat
  reached ~104-107 FPS under lighter system load.
- Visible chunks: **32 / 113** (`Chunks visible/total`)
- Visible sections: **83**
- Visible vertices: **55,704**
- LOD: `83 / 0 / 0` (all full detail at RD6 because `LODStart = 8`)
- CPU render: **~1.2-2.5 ms**, upload queue `0`.

### RD8 / LODStart 4 (mixed LOD)
- **93.2 FPS median**, **1% low median 40.8**
- Chunks 49 / 197, sections 117, visible verts 46,368
- LOD `51 / 39 / 27`

### RD12 / LODStart 8 (far view with stride-2/4 LOD)
- **66.8 FPS median**, **1% low median 32.4**
- Chunks 86 / 441, sections 243, visible verts 91,088
- LOD `122 / 33 / 88`

### Vertices before / after (RD6 default view)
- Before greedy meshing/section culling (older ROADMAP baseline):
  **226,128 visible verts**, 32 chunks, ~105 FPS.
- After cave/surface index split (previous milestone):
  **114,592 visible verts**, 32 chunks, ~104.5 FPS, CPU render ~0.4-0.6 ms.
- Current greedy meshing + packed u32 vertices + section culling + fog:
  **55,704 visible verts** (about **75% below** the 226k baseline and about
  **51% below** the 114k cave-split build), 83 sections, CPU render ~1.2-2.5 ms.

### Notes on benchmark environment
- Earlier measurements swung from ~77 FPS under high desktop load to ~105-135
  FPS when idle; the title FPS is a rolling average, and the 1% low is sensitive
  to streaming bursts and FPS-limit tests.
- At RD6 the default `LODStart = 8` keeps every chunk full detail, unlike the
  old 0.45*render_distance LOD start used by the 135 FPS reference run, so
  current geometry is different.
- FPS limit and unfocused cap verification numbers above were measured with the
  same native 1280x720 window.

## Remaining / Notes
- No water block exists in the current block registry; `RenderLayer::Blended`,
  the blended pipeline, back-to-front sorting, and identical fluid face culling
  are implemented and ready for one. Water-water face hiding is covered by
  `face_visible` once a water block is added.
- The cave flood fill is conservative on open surfaces; it is intended to cull
  fully enclosed air pockets/sections while never dropping reachable cliffside
  cave geometry.
- Temporary test scripts, logs, screenshots, and `/tmp/opencode/oldbuild` were
  cleaned up after verification.

## Build / Test Notes
- Use `CARGO_INCREMENTAL=0 cargo build` for final verification (slow, several
  minutes on this 4-core machine; incremental builds are ~1-2 minutes).
- `cargo check` is faster for compile validation.
- Do not run two `truck` instances simultaneously in automated tests.
- Ignore harmless `xkbcommon` Compose-file warnings and
  `MESA-INTEL: warning: Haswell Vulkan support is incomplete` on this system.
