use crate::chunk::MyVertex;
use crate::textures::{tile_uv_bounds, TILE_UI_WHITE};
use winit::keyboard::KeyCode;
use crate::keybinds::{BindAction, KeyBinds, key_name};
use crate::game_mode::GameMode;
use crate::sky::Sky;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CullingMode {
    All,
    Both,
    Frustum,
    Occlusion,
    Cave,
    None,
}

impl CullingMode {
    pub const ALL: [CullingMode; 6] = [
        Self::All,
        Self::Both,
        Self::Frustum,
        Self::Occlusion,
        Self::Cave,
        Self::None,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::All => "ALL",
            Self::Both => "BOTH",
            Self::Frustum => "FRUSTUM",
            Self::Occlusion => "OCCLUSION",
            Self::Cave => "CAVE",
            Self::None => "NONE",
        }
    }

    #[inline]
    pub fn uses_frustum(self) -> bool {
        matches!(self, Self::All | Self::Both | Self::Frustum)
    }

    #[inline]
    pub fn uses_occlusion(self) -> bool {
        matches!(self, Self::All | Self::Both | Self::Occlusion)
    }

    #[inline]
    pub fn uses_cave(self) -> bool {
        matches!(self, Self::All | Self::Cave)
    }

    #[inline]
    pub fn uses_section_culling(self) -> bool {
        matches!(self, Self::All | Self::Cave)
    }

    #[inline]
    pub fn uses_face_buckets(self) -> bool {
        matches!(self, Self::All)
    }

    #[inline]
    pub fn uses_section_frustum(self) -> bool {
        matches!(self, Self::All)
    }

    #[inline]
    pub fn uses_fog_aabb(self) -> bool {
        !matches!(self, Self::None)
    }

    fn cycle(self, dir: isize) -> Self {
        let idx = Self::ALL.iter().position(|&m| m == self).unwrap_or(0);
        Self::ALL[(idx as isize + dir).rem_euclid(Self::ALL.len() as isize) as usize]
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    pub render_distance: i32,
    pub lod_start: i32,
    pub chunk_build_threads: usize,
    pub render_threads: usize,
    pub fov: f32,
    pub vsync: bool,
    pub mouse_sensitivity: f32,
    pub culling: CullingMode,
    /// 0 means unlimited. Applied on top of (or independently from) VSync.
    pub fps_limit: u32,
}

impl Settings {
    pub fn default_render_threads() -> usize {
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).clamp(1, 16)
    }

    pub const LOD_START_VALUES: [i32; 4] = [4, 8, 12, 16];
    pub const FPS_LIMIT_VALUES: [u32; 5] = [0, 60, 75, 90, 120];

    pub fn fps_limit_text(&self) -> String {
        if self.fps_limit == 0 { "UNLIMITED".into() } else { format!("{}", self.fps_limit) }
    }
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            render_distance: 6,
            lod_start: 8,
            chunk_build_threads: 4,
            render_threads: Self::default_render_threads(),
            fov: 85.0,
            vsync: false,
            mouse_sensitivity: 0.15,
            culling: CullingMode::All,
            fps_limit: 0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MenuPage {
    Pause,
    Options,
    Video,
    Controls,
    World,
    KeyBinds,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MenuAction {
    None,
    Resume,
    OpenOptions,
    OpenVideo,
    OpenControls,
    OpenWorld,
    OpenKeyBinds,
    BackToOptions,
    BackToPause,
    Quit,
}

pub struct PauseMenu {
    pub open: bool,
    pub page: MenuPage,
    pub selected_index: usize,
    pub waiting_for_bind: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct MenuLayout {
    pub panel_w: f32,
    pub panel_h: f32,
    pub panel_x: f32,
    pub panel_y: f32,
    pub row_y0: f32,
    pub row_stride: f32,
    pub row_h: f32,
    pub row_count: usize,
    pub visible_rows: usize,
}

pub const KEYBIND_VISIBLE_ROWS: usize = 9;

pub fn menu_layout(page: MenuPage, screen_w: f32, screen_h: f32) -> MenuLayout {
    let panel_w = match page {
        MenuPage::Pause => 520.0,
        MenuPage::Options => 560.0,
        MenuPage::Video => 680.0,
        MenuPage::Controls => 620.0,
        MenuPage::World => 600.0,
        MenuPage::KeyBinds => 820.0,
    };
    let row_count = page_item_count(page);
    let visible_rows = if page == MenuPage::KeyBinds {
        row_count.min(KEYBIND_VISIBLE_ROWS)
    } else {
        row_count
    };
    let row_stride = 54.0;
    let row_h = 44.0;
    let panel_h = (142.0 + visible_rows as f32 * row_stride).max(340.0);
    let panel_x = (screen_w - panel_w) * 0.5;
    let panel_y = (screen_h - panel_h) * 0.5;
    MenuLayout {
        panel_w,
        panel_h,
        panel_x,
        panel_y,
        row_y0: panel_y + 92.0,
        row_stride,
        row_h,
        row_count,
        visible_rows,
    }
}

fn page_item_count(page: MenuPage) -> usize {
    match page {
        MenuPage::Pause => 3,
        MenuPage::Options => 4,
        MenuPage::Video => 9,
        MenuPage::Controls => 3,
        MenuPage::World => 4,
        MenuPage::KeyBinds => BindAction::ALL.len(),
    }
}

fn keybind_offset(menu: &PauseMenu) -> usize {
    let max_offset = BindAction::ALL.len().saturating_sub(KEYBIND_VISIBLE_ROWS);
    menu.selected_index.saturating_sub(KEYBIND_VISIBLE_ROWS / 2).min(max_offset)
}

impl PauseMenu {
    pub fn new() -> Self {
        Self { open: false, page: MenuPage::Pause, selected_index: 0, waiting_for_bind: false }
    }

    pub fn open_pause(&mut self) {
        self.open = true;
        self.page = MenuPage::Pause;
        self.selected_index = 0;
        self.waiting_for_bind = false;
    }

    pub fn keybind_offset(&self) -> usize {
        keybind_offset(self)
    }

    pub fn handle_key(&mut self, settings: &mut Settings, binds: &mut KeyBinds, sky: &mut Sky, game_mode: &mut GameMode, key: KeyCode) -> MenuAction {
        if self.page == MenuPage::KeyBinds {
            if self.waiting_for_bind {
                if key != KeyCode::Escape {
                    let action = BindAction::ALL[self.selected_index.min(BindAction::ALL.len() - 1)];
                    action.set(binds, key);
                    self.waiting_for_bind = false;
                }
                return MenuAction::None;
            }
            match key {
                KeyCode::ArrowUp | KeyCode::KeyW => self.move_selection(-1),
                KeyCode::ArrowDown | KeyCode::KeyS => self.move_selection(1),
                KeyCode::Enter | KeyCode::Space => self.waiting_for_bind = true,
                _ => {}
            }
            return MenuAction::None;
        }
        match key {
            KeyCode::ArrowUp | KeyCode::KeyW => { self.move_selection(-1); MenuAction::None }
            KeyCode::ArrowDown | KeyCode::KeyS => { self.move_selection(1); MenuAction::None }
            KeyCode::ArrowLeft | KeyCode::KeyA => { self.adjust_selected(settings, sky, game_mode, -1); MenuAction::None }
            KeyCode::ArrowRight | KeyCode::KeyD => { self.adjust_selected(settings, sky, game_mode, 1); MenuAction::None }
            KeyCode::Enter | KeyCode::Space => self.activate_selected(settings, sky, game_mode),
            _ => MenuAction::None,
        }
    }

    fn move_selection(&mut self, dir: isize) {
        let count = page_item_count(self.page);
        let next = self.selected_index as isize + dir;
        self.selected_index = next.clamp(0, count.saturating_sub(1) as isize) as usize;
    }

    fn cycle_lod_start(settings: &mut Settings, dir: isize) {
        let values = Settings::LOD_START_VALUES;
        let idx = values.iter().position(|&v| v == settings.lod_start).unwrap_or(1);
        let next = (idx as isize + dir).rem_euclid(values.len() as isize) as usize;
        settings.lod_start = values[next];
    }

    fn adjust_selected(&mut self, settings: &mut Settings, sky: &mut Sky, game_mode: &mut GameMode, dir: isize) {
        matter(self.page, self.selected_index, settings, sky, game_mode, dir, false);
    }

    fn activate_selected(&mut self, settings: &mut Settings, sky: &mut Sky, game_mode: &mut GameMode) -> MenuAction {
        match self.page {
            MenuPage::Pause => match self.selected_index {
                0 => MenuAction::Resume,
                1 => { self.page = MenuPage::Options; self.selected_index = 0; MenuAction::OpenOptions }
                2 => MenuAction::Quit,
                _ => MenuAction::None,
            },
            MenuPage::Options => match self.selected_index {
                0 => { self.page = MenuPage::Video; self.selected_index = 0; MenuAction::OpenVideo }
                1 => { self.page = MenuPage::Controls; self.selected_index = 0; MenuAction::OpenControls }
                2 => { self.page = MenuPage::World; self.selected_index = 0; MenuAction::OpenWorld }
                3 => { self.page = MenuPage::Pause; self.selected_index = 1; MenuAction::BackToPause }
                _ => MenuAction::None,
            },
            MenuPage::Video => match self.selected_index {
                3 => { settings.vsync = !settings.vsync; MenuAction::None }
                4 => { cycle_fps_limit(settings, 1); MenuAction::None }
                7 => { settings.culling = settings.culling.cycle(1); MenuAction::None }
                8 => { self.page = MenuPage::Options; self.selected_index = 0; MenuAction::BackToOptions }
                _ => MenuAction::None,
            },
            MenuPage::Controls => match self.selected_index {
                0 => MenuAction::None,
                1 => { self.page = MenuPage::KeyBinds; self.selected_index = 0; MenuAction::OpenKeyBinds }
                2 => { self.page = MenuPage::Options; self.selected_index = 1; MenuAction::BackToOptions }
                _ => MenuAction::None,
            },
            MenuPage::World => match self.selected_index {
                0 => { sky.cycle_time_preset(); MenuAction::None }
                1 => { sky.toggle_time_flow(); MenuAction::None }
                2 => { *game_mode = game_mode.toggled(); MenuAction::None }
                3 => { self.page = MenuPage::Options; self.selected_index = 2; MenuAction::BackToOptions }
                _ => MenuAction::None,
            },
            MenuPage::KeyBinds => MenuAction::None,
        }
    }

    pub fn back(&mut self) -> MenuAction {
        match self.page {
            MenuPage::Pause => { self.open = false; MenuAction::Resume }
            MenuPage::Options => { self.page = MenuPage::Pause; self.selected_index = 1; MenuAction::BackToPause }
            MenuPage::Video => { self.page = MenuPage::Options; self.selected_index = 0; MenuAction::BackToOptions }
            MenuPage::Controls => { self.page = MenuPage::Options; self.selected_index = 1; MenuAction::BackToOptions }
            MenuPage::KeyBinds => {
                self.page = MenuPage::Controls;
                self.selected_index = 1;
                self.waiting_for_bind = false;
                MenuAction::BackToOptions
            }
            MenuPage::World => { self.page = MenuPage::Options; self.selected_index = 2; MenuAction::BackToOptions }
        }
    }
}

fn cycle_fps_limit(settings: &mut Settings, dir: isize) {
    let values = Settings::FPS_LIMIT_VALUES;
    let idx = values.iter().position(|&v| v == settings.fps_limit).unwrap_or(0);
    settings.fps_limit = values[(idx as isize + dir).rem_euclid(values.len() as isize) as usize];
}

fn matter(page: MenuPage, index: usize, settings: &mut Settings, sky: &mut Sky, game_mode: &mut GameMode, dir: isize, activate: bool) {
    let step = if activate { 1 } else { dir };
    match page {
        MenuPage::Video => match index {
            0 => settings.render_distance = (settings.render_distance + dir as i32).clamp(2, 16),
            1 => PauseMenu::cycle_lod_start(settings, dir),
            2 => settings.fov = (settings.fov + dir as f32 * 2.0).clamp(60.0, 110.0),
            3 => if step != 0 { settings.vsync = !settings.vsync; },
            4 => cycle_fps_limit(settings, dir),
            5 => settings.chunk_build_threads = (settings.chunk_build_threads as isize + dir).clamp(1, 16) as usize,
            6 => settings.render_threads = (settings.render_threads as isize + dir).clamp(1, 16) as usize,
            7 => if step != 0 { settings.culling = settings.culling.cycle(if dir == 0 { 1 } else { dir }); },
            _ => {}
        },
        MenuPage::Controls => match index {
            0 => settings.mouse_sensitivity = (settings.mouse_sensitivity + dir as f32 * 0.01).clamp(0.05, 0.35),
            _ => {}
        },
        MenuPage::World => match index {
            0 => if dir != 0 { sky.adjust_time(dir as f32 * Sky::TIME_STEP); },
            1 => if step != 0 { sky.toggle_time_flow(); },
            2 => if step != 0 { *game_mode = game_mode.toggled(); },
            _ => {}
        },
        _ => {}
    }
}

fn row_label(page: MenuPage, index: usize) -> String {
    match page {
        MenuPage::Pause => match index {
            0 => "BACK TO GAME".into(),
            1 => "OPTIONS...".into(),
            2 => "QUIT TO DESKTOP".into(),
            _ => String::new(),
        },
        MenuPage::Options => match index {
            0 => "VIDEO SETTINGS...".into(),
            1 => "CONTROLS...".into(),
            2 => "WORLD & TIME...".into(),
            3 => "DONE".into(),
            _ => String::new(),
        },
        MenuPage::Video => match index {
            0 => "RENDER DISTANCE".into(),
            1 => "LOD START DISTANCE".into(),
            2 => "FIELD OF VIEW".into(),
            3 => "VSYNC".into(),
            4 => "FPS LIMIT".into(),
            5 => "CHUNK THREADS".into(),
            6 => "RENDER THREADS".into(),
            7 => "CULLING".into(),
            8 => "DONE".into(),
            _ => String::new(),
        },
        MenuPage::Controls => match index {
            0 => "MOUSE SENSITIVITY".into(),
            1 => "KEY BINDS...".into(),
            2 => "DONE".into(),
            _ => String::new(),
        },
        MenuPage::World => match index {
            0 => "TIME OF DAY".into(),
            1 => "TIME FLOW".into(),
            2 => "GAME MODE".into(),
            3 => "DONE".into(),
            _ => String::new(),
        },
        MenuPage::KeyBinds => {
            if index < BindAction::ALL.len() {
                BindAction::ALL[index].label().to_string()
            } else {
                String::new()
            }
        }
    }
}

fn row_value(
    page: MenuPage,
    index: usize,
    settings: &Settings,
    binds: &KeyBinds,
    sky: &Sky,
    game_mode: GameMode,
    waiting_for_bind: bool,
) -> Option<String> {
    match page {
        MenuPage::Video => Some(match index {
            0 => format!("{}", settings.render_distance),
            1 => format!("{} CHUNKS", settings.lod_start),
            2 => format!("{:.0}", settings.fov),
            3 => if settings.vsync { "ON".into() } else { "OFF".into() },
            4 => settings.fps_limit_text(),
            5 => format!("{}", settings.chunk_build_threads),
            6 => format!("{}", settings.render_threads),
            7 => settings.culling.label().into(),
            _ => return None,
        }),
        MenuPage::Controls => Some(match index {
            0 => format!("{:.2}", settings.mouse_sensitivity),
            _ => return None,
        }),
        MenuPage::World => Some(match index {
            0 => sky.clock_text(),
            1 => if sky.time_flow { "ON".into() } else { "OFF".into() },
            2 => game_mode.label().to_string(),
            _ => return None,
        }),
        MenuPage::KeyBinds => {
            if index < BindAction::ALL.len() {
                let action = BindAction::ALL[index];
                Some(if waiting_for_bind { "PRESS KEY...".into() } else { key_name(action.get(binds)).to_string() })
            } else {
                None
            }
        }
        _ => None,
    }
}

fn row_is_button(page: MenuPage, index: usize) -> bool {
    match page {
        MenuPage::Pause | MenuPage::Options => true,
        MenuPage::Video => index == 8,
        MenuPage::Controls => index == 1 || index == 2,
        MenuPage::World => index == 3,
        MenuPage::KeyBinds => false,
    }
}

fn text_width(text: &str, scale: f32) -> f32 {
    text.chars().count() as f32 * 6.0 * scale
}

#[inline]
fn push_rect(
    vertices: &mut Vec<MyVertex>,
    indices: &mut Vec<u32>,
    x: f32, y: f32, w: f32, h: f32,
    color: [f32; 3],
    uv_min: [f32; 2], uv_max: [f32; 2],
) {
    let base_idx = vertices.len() as u32;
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
    indices.extend_from_slice(&[base_idx, base_idx + 3, base_idx + 2, base_idx, base_idx + 2, base_idx + 1]);
}

fn glyph<'a>(pattern: &'a [&'a str]) -> [&'a str; 7] {
    [pattern[0], pattern[1], pattern[2], pattern[3], pattern[4], pattern[5], pattern[6]]
}

fn glyph_pattern(ch: char) -> [&'static str; 7] {
    match ch {
        'A' => glyph(&["01110","10001","10001","11111","10001","10001","10001"]),
        'B' => glyph(&["11110","10001","10001","11110","10001","10001","11110"]),
        'C' => glyph(&["01111","10000","10000","10000","10000","10000","01111"]),
        'D' => glyph(&["11110","10001","10001","10001","10001","10001","11110"]),
        'E' => glyph(&["11111","10000","10000","11110","10000","10000","11111"]),
        'F' => glyph(&["11111","10000","10000","11110","10000","10000","10000"]),
        'G' => glyph(&["01111","10000","10000","10111","10001","10001","01111"]),
        'H' => glyph(&["10001","10001","10001","11111","10001","10001","10001"]),
        'I' => glyph(&["11111","00100","00100","00100","00100","00100","11111"]),
        'J' => glyph(&["00111","00010","00010","00010","10010","10010","01100"]),
        'K' => glyph(&["10001","10010","10100","11000","10100","10010","10001"]),
        'L' => glyph(&["10000","10000","10000","10000","10000","10000","11111"]),
        'M' => glyph(&["10001","11011","10101","10101","10001","10001","10001"]),
        'N' => glyph(&["10001","11001","10101","10011","10001","10001","10001"]),
        'O' => glyph(&["01110","10001","10001","10001","10001","10001","01110"]),
        'P' => glyph(&["11110","10001","10001","11110","10000","10000","10000"]),
        'Q' => glyph(&["01110","10001","10001","10001","10101","10010","01101"]),
        'R' => glyph(&["11110","10001","10001","11110","10100","10010","10001"]),
        'S' => glyph(&["01111","10000","10000","01110","00001","00001","11110"]),
        'T' => glyph(&["11111","00100","00100","00100","00100","00100","00100"]),
        'U' => glyph(&["10001","10001","10001","10001","10001","10001","01110"]),
        'V' => glyph(&["10001","10001","10001","10001","10001","01010","00100"]),
        'W' => glyph(&["10001","10001","10001","10101","10101","11011","10001"]),
        'X' => glyph(&["10001","10001","01010","00100","01010","10001","10001"]),
        'Y' => glyph(&["10001","10001","01010","00100","00100","00100","00100"]),
        'Z' => glyph(&["11111","00001","00010","00100","01000","10000","11111"]),
        '0' => glyph(&["01110","10001","10011","10101","11001","10001","01110"]),
        '1' => glyph(&["00100","01100","00100","00100","00100","00100","01110"]),
        '2' => glyph(&["01110","10001","00001","00010","00100","01000","11111"]),
        '3' => glyph(&["11110","00001","00001","01110","00001","00001","11110"]),
        '4' => glyph(&["00010","00110","01010","10010","11111","00010","00010"]),
        '5' => glyph(&["11111","10000","10000","11110","00001","00001","11110"]),
        '6' => glyph(&["01110","10000","10000","11110","10001","10001","01110"]),
        '7' => glyph(&["11111","00001","00010","00100","01000","01000","01000"]),
        '8' => glyph(&["01110","10001","10001","01110","10001","10001","01110"]),
        '9' => glyph(&["01110","10001","10001","01111","00001","00001","01110"]),
        ':' => glyph(&["00000","00100","00100","00000","00100","00100","00000"]),
        '.' => glyph(&["00000","00000","00000","00000","00000","00110","00110"]),
        '|' => glyph(&["00100","00100","00100","00100","00100","00100","00100"]),
        '/' => glyph(&["00001","00010","00010","00100","01000","01000","10000"]),
        '&' => glyph(&["01100","10010","10100","01000","10101","10010","01101"]),
        '_' => glyph(&["00000","00000","00000","00000","00000","00000","11111"]),
        '-' => glyph(&["00000","00000","00000","11111","00000","00000","00000"]),
        '+' => glyph(&["00000","00100","00100","11111","00100","00100","00000"]),
        ' ' => glyph(&["00000","00000","00000","00000","00000","00000","00000"]),
        _ => glyph(&["11111","10001","10101","10001","10101","10001","11111"]),
    }
}

fn push_text(vertices: &mut Vec<MyVertex>, indices: &mut Vec<u32>, text: &str, x: f32, y: f32, scale: f32, color: [f32; 3], uv_min: [f32; 2], uv_max: [f32; 2]) {
    let cell_w = 5.0 * scale;
    let cell_h = 7.0 * scale;
    let advance = 6.0 * scale;
    let mut cursor_x = x;
    for ch in text.chars() {
        if ch == '\n' {
            cursor_x = x;
            continue;
        }
        let pattern = glyph_pattern(ch.to_ascii_uppercase());
        for (row, line) in pattern.iter().enumerate() {
            for (col, bit) in line.bytes().enumerate() {
                if bit == b'1' {
                    push_rect(vertices, indices, cursor_x + col as f32 * scale, y + row as f32 * scale, scale, scale, color, uv_min, uv_max);
                }
            }
        }
        cursor_x += advance;
        let _ = cell_w + cell_h;
    }
}

pub fn build_menu_mesh(menu: &PauseMenu, settings: &Settings, binds: &KeyBinds, sky: &Sky, game_mode: GameMode, screen_w: f32, screen_h: f32) -> (Vec<MyVertex>, Vec<u32>) {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    if !menu.open { return (vertices, indices); }

    let (uv_min, uv_max) = tile_uv_bounds(TILE_UI_WHITE);
    let layout = menu_layout(menu.page, screen_w, screen_h);
    let panel_x = layout.panel_x;
    let panel_y = layout.panel_y;
    let panel_w = layout.panel_w;
    let panel_h = layout.panel_h;

    // Dimmed backdrop + stone-like frame, matching Minecraft's menu feel.
    push_rect(&mut vertices, &mut indices, 0.0, 0.0, screen_w, screen_h, [0.035, 0.04, 0.055], uv_min, uv_max);
    push_rect(&mut vertices, &mut indices, panel_x - 5.0, panel_y - 5.0, panel_w + 10.0, panel_h + 10.0, [0.03, 0.03, 0.035], uv_min, uv_max);
    push_rect(&mut vertices, &mut indices, panel_x - 2.0, panel_y - 2.0, panel_w + 4.0, panel_h + 4.0, [0.42, 0.42, 0.45], uv_min, uv_max);
    push_rect(&mut vertices, &mut indices, panel_x, panel_y, panel_w, panel_h, [0.11, 0.11, 0.125], uv_min, uv_max);

    let title = match menu.page {
        MenuPage::Pause => "GAME MENU",
        MenuPage::Options => "OPTIONS",
        MenuPage::Video => "VIDEO SETTINGS",
        MenuPage::Controls => "CONTROLS",
        MenuPage::World => "WORLD & TIME",
        MenuPage::KeyBinds => "KEY BINDS",
    };
    let title_scale = 4.5;
    push_text(
        &mut vertices, &mut indices, title,
        panel_x + (panel_w - text_width(title, title_scale)) * 0.5,
        panel_y + 26.0, title_scale, [1.0, 1.0, 1.0], uv_min, uv_max,
    );

    let offset = if menu.page == MenuPage::KeyBinds { menu.keybind_offset() } else { 0 };
    for visual_row in 0..layout.visible_rows {
        let index = offset + visual_row;
        if index >= layout.row_count { break; }
        let selected = index == menu.selected_index;
        let row_y = layout.row_y0 + visual_row as f32 * layout.row_stride;
        let row_x = panel_x + 24.0;
        let row_w = panel_w - 48.0;

        if selected {
            push_rect(&mut vertices, &mut indices, row_x - 3.0, row_y - 3.0, row_w + 6.0, layout.row_h + 6.0, [0.92, 0.92, 0.92], uv_min, uv_max);
        }
        let base = if selected { [0.33, 0.34, 0.38] } else { [0.22, 0.22, 0.26] };
        push_rect(&mut vertices, &mut indices, row_x, row_y, row_w, layout.row_h, base, uv_min, uv_max);
        // subtle top highlight strip for the classic raised-button look
        push_rect(&mut vertices, &mut indices, row_x, row_y, row_w, 3.0, [base[0] + 0.06, base[1] + 0.06, base[2] + 0.06], uv_min, uv_max);

        let label = row_label(menu.page, index);
        let value = row_value(menu.page, index, settings, binds, sky, game_mode, selected && menu.waiting_for_bind);
        let text_scale = if menu.page == MenuPage::KeyBinds { 3.0 } else { 3.0 };
        let text_y = row_y + (layout.row_h - 7.0 * text_scale) * 0.5;
        if row_is_button(menu.page, index) {
            let color = if selected { [1.0, 0.97, 0.72] } else { [0.92, 0.92, 0.92] };
            push_text(
                &mut vertices, &mut indices, &label,
                row_x + (row_w - text_width(&label, text_scale)) * 0.5,
                text_y, text_scale, color, uv_min, uv_max,
            );
        } else if let Some(value) = value {
            push_text(&mut vertices, &mut indices, &label, row_x + 14.0, text_y, text_scale, [0.95, 0.95, 0.95], uv_min, uv_max);
            let value_color = if selected { [1.0, 0.92, 0.45] } else { [0.86, 0.86, 0.86] };
            push_text(
                &mut vertices, &mut indices, &value,
                row_x + row_w - 14.0 - text_width(&value, text_scale),
                text_y, text_scale, value_color, uv_min, uv_max,
            );
        } else {
            push_text(&mut vertices, &mut indices, &label, row_x + 14.0, text_y, text_scale, [0.95, 0.95, 0.95], uv_min, uv_max);
        }
    }

    let footer = match menu.page {
        MenuPage::KeyBinds => "ENTER REBIND  |  ESC BACK",
        MenuPage::Pause => "ENTER / CLICK ACTIVATE  |  ESC BACK",
        _ => "LEFT RIGHT ADJUST  |  ENTER / CLICK ACTIVATE  |  ESC BACK",
    };
    let footer_scale = 1.8;
    push_text(
        &mut vertices, &mut indices, footer,
        panel_x + (panel_w - text_width(footer, footer_scale)) * 0.5,
        panel_y + panel_h - 30.0, footer_scale, [0.72, 0.72, 0.76], uv_min, uv_max,
    );

    (vertices, indices)
}
