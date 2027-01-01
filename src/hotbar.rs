use crate::chunk::{BlockType, MyVertex};
use crate::textures::{tile_uv_bounds, TILE_UI_WHITE};

pub struct Hotbar {
    pub slots: [BlockType; 9],
    pub selected: usize,
}

impl Default for Hotbar {
    fn default() -> Self {
        Self {
            slots: [
                BlockType::Grass, BlockType::Dirt, BlockType::Stone,
                BlockType::OakLog, BlockType::OakPlanks,
                BlockType::SprucePlanks, BlockType::BirchPlanks,
                BlockType::JunglePlanks, BlockType::Bedrock,
            ],
            selected: 0,
        }
    }
}

impl Hotbar {
    pub fn select(&mut self, index: usize) {
        if index < self.slots.len() {
            self.selected = index;
        }
    }

    pub fn selected_block(&self) -> BlockType {
        self.slots[self.selected]
    }
}

pub fn append_hotbar_mesh(
    vertices: &mut Vec<MyVertex>,
    indices: &mut Vec<u32>,
    hotbar: &Hotbar,
    screen_w: f32,
    screen_h: f32,
) {
    let slot = 48.0;
    let gap = 4.0;
    let total_w = slot * hotbar.slots.len() as f32 + gap * (hotbar.slots.len() as f32 - 1.0);
    let start_x = (screen_w - total_w) * 0.5;
    let y = screen_h - slot - 24.0;
    let (white_min, white_max) = tile_uv_bounds(TILE_UI_WHITE);

    push_rect(vertices, indices, start_x - 8.0, y - 8.0, total_w + 16.0, slot + 16.0, [0.03, 0.03, 0.03], white_min, white_max);

    for (i, block) in hotbar.slots.iter().enumerate() {
        let x = start_x + i as f32 * (slot + gap);
        let selected = i == hotbar.selected;
        let border = if selected { [0.95, 0.95, 0.2] } else { [0.2, 0.2, 0.22] };
        let inset = if selected { 3.0 } else { 4.0 };
        push_rect(vertices, indices, x - inset, y - inset, slot + inset * 2.0, slot + inset * 2.0, border, white_min, white_max);
        push_rect(vertices, indices, x, y, slot, slot, [0.08, 0.08, 0.1], white_min, white_max);

        let (tile_min, tile_max) = tile_uv_bounds(tile_for(*block));
        let pad = 10.0;
        push_rect(vertices, indices, x + pad, y + pad, slot - pad * 2.0, slot - pad * 2.0, [1.0, 1.0, 1.0], tile_min, tile_max);
    }

    // Simple center crosshair for block interaction.
    let cx = screen_w * 0.5;
    let cy = screen_h * 0.5;
    push_rect(vertices, indices, cx - 1.0, cy - 7.0, 2.0, 14.0, [1.0, 1.0, 1.0], white_min, white_max);
    push_rect(vertices, indices, cx - 7.0, cy - 1.0, 14.0, 2.0, [1.0, 1.0, 1.0], white_min, white_max);
}

fn tile_for(block: BlockType) -> u32 {
    crate::blocks::definition(block).top_tile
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
