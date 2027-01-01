use crate::chunk::{BlockType, MyVertex};
use crate::hotbar::Hotbar;
use crate::textures::{tile_uv_bounds, TILE_UI_WHITE};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InventoryAction {
    None,
    Select(usize),
}

pub struct CreativeInventory {
    pub open: bool,
    pub selected: usize,
}

impl Default for CreativeInventory {
    fn default() -> Self {
        Self { open: false, selected: 0 }
    }
}

impl CreativeInventory {
    pub fn toggle(&mut self) {
        self.open = !self.open;
    }

    pub fn close(&mut self) {
        self.open = false;
    }
}

pub fn select_palette(index: usize, inventory: &mut CreativeInventory, hotbar: &mut Hotbar) -> InventoryAction {
    if index >= crate::blocks::all().iter().filter(|d| d.solid).count() {
        return InventoryAction::None;
    }
    inventory.selected = index;
    hotbar.slots[hotbar.selected] = crate::blocks::all().iter().filter(|d| d.solid).nth(index).map(|d| d.id).unwrap_or(BlockType::Air);
    InventoryAction::Select(index)
}

pub fn pick_block(block: BlockType, hotbar: &mut Hotbar) -> bool {
    if !crate::blocks::all().iter().any(|d| d.solid && d.id == block) {
        return false;
    }
    hotbar.slots[hotbar.selected] = block;
    true
}

pub fn build_inventory_mesh(
    inventory: &CreativeInventory,
    hotbar: &Hotbar,
    screen_w: f32,
    screen_h: f32,
) -> (Vec<MyVertex>, Vec<u32>) {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    if !inventory.open {
        return (vertices, indices);
    }

    let (white_min, white_max) = tile_uv_bounds(TILE_UI_WHITE);
    push_rect(&mut vertices, &mut indices, 0.0, 0.0, screen_w, screen_h, [0.035, 0.035, 0.045], white_min, white_max);

    let panel_w = 700.0;
    let panel_h = 500.0;
    let panel_x = (screen_w - panel_w) * 0.5;
    let panel_y = (screen_h - panel_h) * 0.5;

    push_rect(&mut vertices, &mut indices, panel_x - 5.0, panel_y - 5.0, panel_w + 10.0, panel_h + 10.0, [0.015, 0.015, 0.02], white_min, white_max);
    push_rect(&mut vertices, &mut indices, panel_x, panel_y, panel_w, panel_h, [0.15, 0.15, 0.17], white_min, white_max);

    // Creative palette grid: seven columns keep the full wood palette readable.
    let cell = 82.0;
    let gap = 10.0;
    let columns = 7usize;
    let total_w = cell * columns as f32 + gap * (columns - 1) as f32;
    let start_x = panel_x + (panel_w - total_w) * 0.5;
    let start_y = panel_y + 58.0;

    for (i, block) in crate::blocks::all().iter().filter(|d| d.solid).enumerate() {
        let col = i % columns;
        let row = i / columns;
        let x = start_x + col as f32 * (cell + gap);
        let y = start_y + row as f32 * (cell + gap);
        let selected = i == inventory.selected;
        if selected {
            push_rect(&mut vertices, &mut indices, x - 3.0, y - 3.0, cell + 6.0, cell + 6.0, [0.95, 0.78, 0.15], white_min, white_max);
        }
        push_rect(&mut vertices, &mut indices, x, y, cell, cell, [0.07, 0.07, 0.085], white_min, white_max);
        let (tile_min, tile_max) = tile_uv_for(block.id);
        let pad = 10.0;
        push_rect(&mut vertices, &mut indices, x + pad, y + pad, cell - pad * 2.0, cell - pad * 2.0, [1.0, 1.0, 1.0], tile_min, tile_max);
    }

    // Hotbar preview/slots at the bottom of the inventory.
    let slot = 64.0;
    let hot_gap = 10.0;
    let hot_w = slot * hotbar.slots.len() as f32 + hot_gap * (hotbar.slots.len() as f32 - 1.0);
    let hot_x = panel_x + (panel_w - hot_w) * 0.5;
    let hot_y = panel_y + panel_h - 108.0;

    for (i, block) in hotbar.slots.iter().enumerate() {
        let x = hot_x + i as f32 * (slot + hot_gap);
        let selected = i == hotbar.selected;
        if selected {
            push_rect(&mut vertices, &mut indices, x - 4.0, hot_y - 4.0, slot + 8.0, slot + 8.0, [0.95, 0.78, 0.15], white_min, white_max);
        }
        push_rect(&mut vertices, &mut indices, x, hot_y, slot, slot, [0.06, 0.06, 0.075], white_min, white_max);
        let (tile_min, tile_max) = tile_uv_for(*block);
        push_rect(&mut vertices, &mut indices, x + 10.0, hot_y + 10.0, slot - 20.0, slot - 20.0, [1.0, 1.0, 1.0], tile_min, tile_max);
    }

    (vertices, indices)
}

pub fn click_inventory(
    inventory: &mut CreativeInventory,
    hotbar: &mut Hotbar,
    mouse: [f32; 2],
    screen_w: f32,
    screen_h: f32,
) -> InventoryAction {
    if !inventory.open {
        return InventoryAction::None;
    }

    let panel_w = 700.0;
    let panel_h = 500.0;
    let panel_x = (screen_w - panel_w) * 0.5;
    let panel_y = (screen_h - panel_h) * 0.5;
    let cell = 82.0;
    let gap = 10.0;
    let columns = 7usize;
    let palette_count = crate::blocks::all().iter().filter(|d| d.solid).count();
    let total_w = cell * columns as f32 + gap * (columns - 1) as f32;
    let start_x = panel_x + (panel_w - total_w) * 0.5;
    let start_y = panel_y + 58.0;

    for i in 0..palette_count {
        let col = i % columns;
        let row = i / columns;
        let x = start_x + col as f32 * (cell + gap);
        let y = start_y + row as f32 * (cell + gap);
        if mouse[0] >= x && mouse[0] <= x + cell && mouse[1] >= y && mouse[1] <= y + cell {
            return select_palette(i, inventory, hotbar);
        }
    }

    InventoryAction::None
}

fn tile_uv_for(block: BlockType) -> ([f32; 2], [f32; 2]) {
    let def = crate::blocks::definition(block);
    tile_uv_bounds(def.top_tile)
}

fn push_rect(
    vertices: &mut Vec<MyVertex>,
    indices: &mut Vec<u32>,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    color: [f32; 3],
    uv_min: [f32; 2],
    uv_max: [f32; 2],
) {
    let base = vertices.len() as u32;
    let corners = [
        ([x, y], [uv_min[0], uv_min[1]]),
        ([x + w, y], [uv_max[0], uv_min[1]]),
        ([x + w, y + h], [uv_max[0], uv_max[1]]),
        ([x, y + h], [uv_min[0], uv_max[1]]),
    ];

    for (pos, uv) in corners {
        vertices.push(MyVertex {
            position: [pos[0], pos[1], 0.5],
            uv,
            tint: color,
            tile_rect: [0.0, 0.0, 1.0, 1.0],
        });
    }

    indices.extend_from_slice(&[
        base, base + 3, base + 2,
        base, base + 2, base + 1,
        base, base + 1, base + 2,
        base, base + 2, base + 3,
    ]);
}
