# Truck Optimization Roadmap

Last updated: 2026-12-31

## Current Goal

Continue the Rust/Vulkan Minecraft-like voxel engine optimization in `/media/dhokla/Linux/truck`:

1. Keep LOD away from the player (LOD start setting, default 8 chunks).
2. Keep the Options UI organized like Minecraft's categorized menus.
3. Keep the stronger chunk culling (ray-cast occlusion) for holes / sky views.
4. Fix the reported overall FPS regression after the culling/menu/LOD changes.

## Implemented So Far

### LOD start distance setting
- `Settings.lod_start` default `8`; selectable values: `[4, 8, 12, 16]`.
- `lod_thresholds(render_distance, lod_start)`:
  - If `render_distance <= lod_start`: every chunk uses full detail (stride 1).
  - Otherwise: stride 1 within `lod_start`, stride 2 until midpoint of `[lod_start, render_distance]`, stride 4 beyond.
- Per-chunk hysteresis and per-frame LOD rebuild budget retained.
- Shown in the window title as `LODStart <n>`.

### Minecraft-style categorized menus
Pages:
- **Game Menu (Pause)**: Back to Game, Options, Quit to Desktop
- **Options**: Video Settings, Controls, World & Time, Done
- **Video Settings**: Render Distance, LOD Start Distance, FOV, VSync, Chunk Threads, Render Threads, Ray Culling, Done
- **Controls**: Mouse Sensitivity, Key Binds, Done
- **World & Time**: Time of Day, Time Flow, Game Mode, Done
- **Key Binds**: scrollable bind list

Other menu work:
- Shared `MenuLayout`/`menu_layout` geometry for rendering and mouse clicks.
- Fixed Back navigation (`KeyBinds -> Controls -> Options -> Pause`).
- Added missing glyphs (`. | / & _`) and fixed footer overflow.
- Added labels/title fields for mode, time, culling mode, and LOD start.

### Ray-cast chunk occlusion culling
File: `src/culling.rs`
- Casts a coarse screen-grid of 3D voxel rays through the current view frustum.
- Marks a chunk only when a ray actually hits an opaque block.
- Expands visible hits by a conservative one-chunk border.
- Transparent blocks (leaves/water) do not stop rays.
- Skips culling (`None` fallback to frustum) when camera eye is inside an opaque block or `render_distance <= 1`.
- Ray grid scales with render distance: `rays_y = (render_distance * 2).clamp(16, 26)`.
- Parallelized through the render thread pool.
- Toggleable via **Video Settings -> Ray Culling**; title shows `Cull RAY` / `Cull FRUSTUM`.
- Added `Chunk.max_height` and a fast skip in ray traversal when a ray is above the chunk's highest terrain.

### Ray visibility cache + cave/surface mesh split (recent FPS work)
File: `src/main.rs`, `src/chunk.rs`
- Added `RayCacheKey` caching of ray visibility results:
  - Quantizes eye position to 4-block buckets and view direction to ~3.6 degrees.
  - Includes player chunk, render distance, FOV, aspect ratio, and `world_ray_revision`.
  - `world_ray_revision` increments on block edits, fresh chunk loads, and finished chunk unloads.
- Added `Chunk.terrain_map` (base terrain surface saved before tree decoration).
- Added `ChunkMesh` with `surface_index_count`:
  - Surface indices come first, underground/cave indices follow with adjusted vertex offsets.
  - Cave faces are workspaces that are at least 10 blocks below the terrain surface.
- Cave meshes are only submitted when:
  - The player is underground (`eye.y < player_surface - 1.0`), or
  - The chunk is within Chebyshev distance 2 of the player (nearby cave mouths/holes).
- Enclosed local-air occlusion meshes render the full mesh when active.
- `src/renderer.rs` shader changes were tested and reverted to preserve the original look.

## Benchmark Results / Measurements

### Cave geometry breakdown (synthetic stats)
- Average full-detail chunk vertices with caves: **7202**
- Average full-detail chunk vertices without cave faces: **2526**
- Cave faces were **~64.9%** of full-detail mesh vertices.

### Ray culling vs frustum culling
Earlier RD12 test:
- Ray culling ON: **89 visible chunks, ~395k vertices**
- Frustum only: **150 visible chunks, ~600k vertices**

At RD6 / LODStart 8 before ray cache:
- `RAY L8 RD6`: 32 visible chunks, 226,128 verts, ~105 FPS, CPU Render ~0.7 ms
- `FRUST L4 RD6`: 36 visible chunks, 146,208 verts, ~120 FPS, CPU Render ~0.3 ms
- `RAY L4 RD6`: 32 visible chunks, 144,252 verts, ~115 FPS, CPU Render ~1.2 ms
- Observation: ray culling saved chunks/verts but its per-frame CPU cost was a net small loss in a static surface view.

### After ray cache + cave split (current build)
At default spawn (1280x720, RD6, LODStart 8, ray culling ON):
- **~104.5 FPS** (samples: 102-107), 32 visible chunks
- Drawn vertices reported: **114,592** (down from 226,128)
- CPU Render: **~0.40-0.61 ms** (down from ~0.7-1.2 ms), confirming ray caching removed most per-frame ray cost.
- 640x360: **~171 FPS**, suggesting substantial fill-rate/compositor/GPU pixel cost at 1280x720.

### System/load noise and old reference
- FPS varied significantly with system load (observed ~77 FPS under load average ~3.9, ~105 FPS under lighter load).
- An older backup screenshot (pre-current LOD/culling changes, old LOD thresholds) showed **135 FPS**, 36 chunks, **66,828 verts**, CPU Render 0.47 ms.
- Reason for old higher FPS: old LOD started at `0.45 * render_distance` (2.7 chunks at RD6), while new default `LODStart=8` means RD6 renders all chunks at full detail.
- Cave split halved vertex count but did **not** measurably increase 720p FPS in current runs -> current 720p ceiling is not vertex-bound. Likely GPU fragment/fill/compositor cost or system load; needs deeper profiling.
- Attempted old-binary comparison build was interrupted; `/tmp/opencode/oldbuild` may contain partial build artifacts.

### Functional verification already done
- Menu navigation, LOD start cycling, ray culling toggle, World time presets/±30m, time flow toggle, game-mode toggle tested previously (`/tmp/opencode/test_new.py` passed).
- Gameplay hotkeys `V`, `[`, `]`, `T` tested (`/tmp/opencode/test_hotkeys.py` passed after timing adjustments).
- LOD runtime examples:
  - RD6 / LODStart 8: `LOD F/L2/L4 32/0/0` (all full)
  - RD12 / LODStart 8: `LOD F/L2/L4 47/9/30`
  - RD12 / LODStart 12: `LOD F/L2/L4 86/0/0`
- Source has no remaining `TRUCK_DEBUG`/`DBGPOS` diagnostics.
- Build after current cave split/ray cache succeeded with `CARGO_INCREMENTAL=0 cargo build`; only two pre-existing dead-code warnings remain.

## Important Current State

- Latest binary: `target/debug/truck` built after cave-split + ray-cache changes.
- Modified files from original backup:
  - `src/gui.rs` (menus/settings)
  - `src/main.rs` (LOD start, ray culling integration, cave split draw logic, ray cache)
  - `src/chunk.rs` (terrain_map, ChunkMesh cave split, mesher changes)
  - `src/culling.rs` (new)
  - plus earlier changes: `src/sky.rs`, `src/keybinds.rs`, `src/player.rs`, `src/game_mode.rs`, `src/world.rs`, `src/terrain.rs`, `src/caves.rs`, `src/worldgen.rs`, `src/renderer.rs` (fog range only).
- Settings defaults: render_distance 6, lod_start 8, chunk_build_threads 4, render_threads auto (4 on this 4-core machine), fov 85, vsync false, mouse_sensitivity 0.15, ray_culling true.
- Title format includes:
  `... | FPS ... | Chunks X/Y | Verts ... | LOD F/L2/L4 a/b/c | AirVis ON/OFF | Cull RAY/FRUSTUM | CPU Render ... | Mesh ... | Build 4T | Render 4T | Dist N | LODStart N | FOV ...`
- Cave draw rule: cave ranges only drawn for near chunks (Chebyshev <= 2) or when player is underground.

## Roadmap / Next Steps

### P0: Verify current cave split + ray cache build
- [ ] Re-run `/tmp/opencode/test_new.py` (menus, LOD cycling, ray toggle, World settings).
- [ ] Re-run `/tmp/opencode/test_hotkeys.py` (`V`, `[`, `]`, `T`).
- [ ] Verify caves remain visible when:
  - walking/falling into a cave,
  - looking down a nearby cave mouth/hole from the surface,
  - using Spectator mode to fly underground.
- [ ] Verify ray cache invalidates correctly on:
  - block edits,
  - chunk streaming/loading/unloading,
  - render distance/FOV/resize changes,
  - toggling Ray Culling.
- [ ] Check for visual popping while turning/moving (ray cache quantization 4 blocks / ~3.6°).

### P1: Finish FPS regression investigation
- [ ] Measure with system idle / controlled load; run multiple repeats and report median + 1% low.
- [ ] Optional: finish building old backup under `/tmp/opencode/oldbuild` (package `truck_old`, shared target dir) and compare same session/conditions.
- [ ] Profile 720p GPU/fill/compositor bottleneck:
  - test opaque vs alpha-test pipeline split to avoid `discard` affecting all terrain,
  - check whether Cinnamon/compositor or swapchain presentation is capping FPS,
  - consider reducing fragment texture fetch cost / overdraw,
  - check Intel GPU utilization/frequency if tools available.
- [ ] Re-evaluate ray culling:
  - keep cache; measure cache hit rate while walking/turning,
  - ensure it is net-positive vs frustum in common views and clearly positive in holes/up views,
  - consider tuning ray grid / quantization only if visual correctness verified.

### P2: Further geometry / LOD tuning
- [ ] Keep requested default behavior: LOD starts at 8/12 chunks; at RD6 all chunks stay full detail.
- [ ] If more FPS is needed, optimize full-detail rendering rather than relaxing LOD distance.
- [ ] Consider whether cave-near radius (currently 2 chunks) should be tuned for visual safety vs savings.
- [ ] Consider optimizing transparent foliage greedy meshing (currently emitted per block).
- [ ] Consider reducing full-detail surface mesh cost further if profiling shows vertex/draw cost matters.

### P3: Cleanup and final verification
- [ ] Remove/ignore temporary `/tmp/opencode` test scripts and partial old build if not needed.
- [ ] Ensure no stray `truck` processes are running before tests (`pkill -x truck`, never `pkill -f target/debug/truck`).
- [ ] Run final `CARGO_INCREMENTAL=0 cargo build` and final sequential smoke test.
- [ ] Report final changes and measured results.

## Test / Build Notes
- Use `CARGO_INCREMENTAL=0 cargo build` for reliable final builds (slow, ~2-5 min on this machine).
- `cargo check` is faster for compile validation.
- Do not run two `truck` instances simultaneously in automated tests; they interfere with title/FPS checks.
- Useful test scripts:
  - `/tmp/opencode/test_new.py`
  - `/tmp/opencode/test_hotkeys.py`
  - `/tmp/opencode/test_lod.py`
  - `/tmp/opencode/bench4.py`
  - `/tmp/opencode/bench5.py`
  - `/tmp/opencode/shot_now.py`
- Original untouched source backup: `/tmp/opencode/src-backup-1798724135/`
- Current cave-split/ray-cache pre-edit backups: `/tmp/opencode/chunk_before_cavesplit.rs`, `/tmp/opencode/main_before_cavesplit.rs`
