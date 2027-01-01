use winit::keyboard::KeyCode;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BindAction {
    Forward,
    Back,
    Left,
    Right,
    Jump,
    Sneak,
    Sprint,
    Inventory,
    Slot1,
    Slot2,
    Slot3,
    Slot4,
    Slot5,
    Slot6,
    Slot7,
    Slot8,
    Slot9,
    ToggleSpectator,
    TimeBack,
    TimeForward,
    ToggleTimeFlow,
}

impl BindAction {
    pub const ALL: [BindAction; 21] = [
        Self::Forward, Self::Back, Self::Left, Self::Right, Self::Jump,
        Self::Sneak, Self::Sprint, Self::Inventory,
        Self::Slot1, Self::Slot2, Self::Slot3, Self::Slot4, Self::Slot5,
        Self::Slot6, Self::Slot7, Self::Slot8, Self::Slot9,
        Self::ToggleSpectator, Self::TimeBack, Self::TimeForward, Self::ToggleTimeFlow,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Forward => "MOVE FORWARD",
            Self::Back => "MOVE BACK",
            Self::Left => "MOVE LEFT",
            Self::Right => "MOVE RIGHT",
            Self::Jump => "JUMP / FLY UP",
            Self::Sneak => "SNEAK / FLY DOWN",
            Self::Sprint => "SPRINT",
            Self::Inventory => "INVENTORY",
            Self::Slot1 => "HOTBAR SLOT 1",
            Self::Slot2 => "HOTBAR SLOT 2",
            Self::Slot3 => "HOTBAR SLOT 3",
            Self::Slot4 => "HOTBAR SLOT 4",
            Self::Slot5 => "HOTBAR SLOT 5",
            Self::Slot6 => "HOTBAR SLOT 6",
            Self::Slot7 => "HOTBAR SLOT 7",
            Self::Slot8 => "HOTBAR SLOT 8",
            Self::Slot9 => "HOTBAR SLOT 9",
            Self::ToggleSpectator => "TOGGLE SPECTATOR",
            Self::TimeBack => "TIME BACK 30 MIN",
            Self::TimeForward => "TIME FORWARD 30 MIN",
            Self::ToggleTimeFlow => "FREEZE / RESUME TIME",
        }
    }

    pub fn get(self, b: &KeyBinds) -> KeyCode {
        match self {
            Self::Forward => b.forward, Self::Back => b.back,
            Self::Left => b.left, Self::Right => b.right,
            Self::Jump => b.jump, Self::Sneak => b.sneak,
            Self::Sprint => b.sprint, Self::Inventory => b.inventory,
            Self::Slot1 => b.slots[0], Self::Slot2 => b.slots[1], Self::Slot3 => b.slots[2],
            Self::Slot4 => b.slots[3], Self::Slot5 => b.slots[4], Self::Slot6 => b.slots[5],
            Self::Slot7 => b.slots[6], Self::Slot8 => b.slots[7], Self::Slot9 => b.slots[8],
            Self::ToggleSpectator => b.toggle_spectator,
            Self::TimeBack => b.time_back,
            Self::TimeForward => b.time_forward,
            Self::ToggleTimeFlow => b.toggle_time_flow,
        }
    }

    pub fn set(self, b: &mut KeyBinds, key: KeyCode) {
        match self {
            Self::Forward => b.forward = key, Self::Back => b.back = key,
            Self::Left => b.left = key, Self::Right => b.right = key,
            Self::Jump => b.jump = key, Self::Sneak => b.sneak = key,
            Self::Sprint => b.sprint = key, Self::Inventory => b.inventory = key,
            Self::Slot1 => b.slots[0] = key, Self::Slot2 => b.slots[1] = key,
            Self::Slot3 => b.slots[2] = key, Self::Slot4 => b.slots[3] = key,
            Self::Slot5 => b.slots[4] = key, Self::Slot6 => b.slots[5] = key,
            Self::Slot7 => b.slots[6] = key, Self::Slot8 => b.slots[7] = key,
            Self::Slot9 => b.slots[8] = key,
            Self::ToggleSpectator => b.toggle_spectator = key,
            Self::TimeBack => b.time_back = key,
            Self::TimeForward => b.time_forward = key,
            Self::ToggleTimeFlow => b.toggle_time_flow = key,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KeyBinds {
    pub forward: KeyCode,
    pub back: KeyCode,
    pub left: KeyCode,
    pub right: KeyCode,
    pub jump: KeyCode,
    pub sneak: KeyCode,
    pub sprint: KeyCode,
    pub inventory: KeyCode,
    pub slots: [KeyCode; 9],
    pub toggle_spectator: KeyCode,
    pub time_back: KeyCode,
    pub time_forward: KeyCode,
    pub toggle_time_flow: KeyCode,
}

impl Default for KeyBinds {
    fn default() -> Self {
        Self {
            forward: KeyCode::KeyW,
            back: KeyCode::KeyS,
            left: KeyCode::KeyA,
            right: KeyCode::KeyD,
            jump: KeyCode::Space,
            sneak: KeyCode::ShiftLeft,
            sprint: KeyCode::ControlLeft,
            inventory: KeyCode::KeyE,
            slots: [
                KeyCode::Digit1, KeyCode::Digit2, KeyCode::Digit3,
                KeyCode::Digit4, KeyCode::Digit5, KeyCode::Digit6,
                KeyCode::Digit7, KeyCode::Digit8, KeyCode::Digit9,
            ],
            toggle_spectator: KeyCode::KeyV,
            time_back: KeyCode::BracketLeft,
            time_forward: KeyCode::BracketRight,
            toggle_time_flow: KeyCode::KeyT,
        }
    }
}

pub fn key_name(key: KeyCode) -> String {
    format!("{:?}", key)
        .replace("BracketLeft", "[")
        .replace("BracketRight", "]")
        .replace("Key", "")
        .replace("Digit", "")
        .replace("Left", "")
        .replace("Right", "")
}
