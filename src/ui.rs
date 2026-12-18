//! egui panels: top toolbar, outliner (left), inspector (right), status
//! bar (bottom) and the central 3D viewport. All widgets mutate the scene
//! exclusively through the actions on [`EditorApp`] (see `app.rs`).

use eframe::egui::{
    self, CentralPanel, Color32, Context, DragValue, Panel, RichText, ScrollArea, Slider, TextEdit,
    Ui,
};
use std::time::Duration;

use crate::app::EditorApp;
use crate::render::ViewportCallback;
use crate::scene::{MAX_SCALE, MIN_SCALE, MeshKind, ObjectId, TransformMode};

const AXIS_LABEL_COLORS: [Color32; 3] = [
    Color32::from_rgb(230, 90, 80),   // X
    Color32::from_rgb(110, 210, 120), // Y
    Color32::from_rgb(100, 140, 240), // Z
];

fn kind_abbrev(kind: MeshKind) -> &'static str {
    match kind {
        MeshKind::Cube => "CU",
        MeshKind::Sphere => "SP",
        MeshKind::Cylinder => "CY",
        MeshKind::Cone => "CO",
        MeshKind::Plane => "PL",
        MeshKind::Torus => "TO",
    }
}

impl EditorApp {
    pub(crate) fn show_ui(&mut self, ui: &mut Ui, frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.current_time = ctx.input(|i| i.time);
        self.pixels_per_point = ctx.input(|i| i.pixels_per_point);
        let pointer_down = ctx.input(|i| i.pointer.any_down());
        self.flush_pending_if_idle(pointer_down);

        self.handle_keyboard(&ctx);

        Panel::top("top_bar").show(ui, |ui| self.top_bar(ui));
        Panel::left("outliner")
            .default_size(230.0)
            .show(ui, |ui| self.outliner(ui));
        Panel::right("inspector")
            .default_size(270.0)
            .show(ui, |ui| self.inspector(ui));
        Panel::bottom("status_bar").show(ui, |ui| self.status_bar(ui));
        CentralPanel::default().show(ui, |ui| self.viewport(ui, frame));

        if self.show_help {
            self.help_window(&ctx);
        }

        // Keep the selection pulse / drags animating smoothly.
        ctx.request_repaint_after(Duration::from_millis(16));
    }

    // -- top toolbar ---------------------------------------------------------

    fn top_bar(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            ui.label(RichText::new("Renderer").strong().size(16.0));
            ui.separator();
            ui.label("Tool:");
            for mode in TransformMode::ALL {
                let text = format!("{} ({})", mode.label(), mode.shortcut());
                if ui.selectable_label(self.mode == mode, text).clicked() {
                    self.set_mode(mode);
                }
            }
            ui.separator();
            ui.label("Add:");
            for kind in MeshKind::ALL {
                if ui.button(kind.base_name()).clicked() {
                    self.add_kind(kind);
                }
            }
            ui.separator();
            if ui
                .add_enabled(self.history.can_undo(), egui::Button::new("Undo"))
                .on_hover_text("Ctrl+Z")
                .clicked()
            {
                self.undo_action();
            }
            if ui
                .add_enabled(self.history.can_redo(), egui::Button::new("Redo"))
                .on_hover_text("Ctrl+Shift+Z / Ctrl+Y")
                .clicked()
            {
                self.redo_action();
            }
            if ui.button("Frame (F)").clicked() {
                self.frame_selected_or_all();
            }
        });
        ui.horizontal(|ui| {
            ui.label("File:");
            ui.add(
                TextEdit::singleline(&mut self.file_path)
                    .desired_width(260.0)
                    .hint_text("scene.json"),
            );
            if ui.button("💾 Save").on_hover_text("Ctrl+S").clicked() {
                self.save_action();
            }
            if ui.button("📂 Load").on_hover_text("Ctrl+O").clicked() {
                self.load_action();
            }
            if ui
                .button("New scene")
                .on_hover_text("Ctrl+N (undoable)")
                .clicked()
            {
                self.new_scene_action();
            }
            ui.separator();
            let help_label = if self.show_help { "Hide help" } else { "Help" };
            if ui.button(help_label).clicked() {
                self.show_help = !self.show_help;
            }
        });
    }

    // -- outliner ------------------------------------------------------------

    fn outliner(&mut self, ui: &mut Ui) {
        ui.heading("Outliner");
        ui.label(format!(
            "{} object{}",
            self.scene.len(),
            if self.scene.len() == 1 { "" } else { "s" }
        ));
        ui.separator();

        // Snapshot the rows first so widgets can mutate the scene freely.
        let rows: Vec<(ObjectId, String, MeshKind, bool)> = self
            .scene
            .objects
            .iter()
            .map(|o| {
                (
                    o.id,
                    o.name.clone(),
                    o.kind,
                    Some(o.id) == self.scene.selected_id,
                )
            })
            .collect();

        if rows.is_empty() {
            ui.label("Empty scene — use Add in the top bar.");
        }
        let mut clicked_select: Option<ObjectId> = None;
        let mut clicked_duplicate: Option<ObjectId> = None;
        let mut clicked_delete: Option<ObjectId> = None;
        ScrollArea::vertical()
            .id_salt("outliner_scroll")
            .auto_shrink(false)
            .show(ui, |ui| {
                for (id, name, kind, selected) in &rows {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(kind_abbrev(*kind)).monospace().small());
                        if ui.selectable_label(*selected, name.clone()).clicked() {
                            clicked_select = Some(*id);
                        }
                        if ui.small_button("⧉").on_hover_text("Duplicate").clicked() {
                            clicked_duplicate = Some(*id);
                        }
                        if ui.small_button("✕").on_hover_text("Delete").clicked() {
                            clicked_delete = Some(*id);
                        }
                    });
                }
            });

        if let Some(id) = clicked_select {
            self.select_object(id);
        }
        if let Some(id) = clicked_duplicate {
            self.duplicate_id(id);
        }
        if let Some(id) = clicked_delete {
            self.delete_id(id);
        }

        ui.separator();
        let has_selection = self.scene.selected_id.is_some();
        ui.horizontal(|ui| {
            if ui
                .add_enabled(has_selection, egui::Button::new("Duplicate"))
                .on_hover_text("Ctrl+D / Shift+D")
                .clicked()
            {
                self.duplicate_selected_action();
            }
            if ui
                .add_enabled(has_selection, egui::Button::new("Delete"))
                .on_hover_text("Del")
                .clicked()
            {
                self.delete_selected_action();
            }
        });
    }

    // -- inspector -------------------------------------------------------------

    fn inspector(&mut self, ui: &mut Ui) {
        ui.heading("Inspector");
        ui.separator();

        let Some(selected) = self.scene.selected().cloned() else {
            ui.label("No selection.");
            ui.label(
                "Click an object in the viewport or outliner, or add a new one from the top bar.",
            );
            return;
        };
        let id = selected.id;

        ui.label(format!(
            "{} · id {}",
            match selected.kind {
                MeshKind::Cube => "Cube",
                MeshKind::Sphere => "Sphere",
                MeshKind::Cylinder => "Cylinder",
                MeshKind::Cone => "Cone",
                MeshKind::Plane => "Plane",
                MeshKind::Torus => "Torus",
            },
            id
        ));

        // Name (synced whenever the selection changes).
        if self.name_edit_for != Some(id) {
            self.sync_name_edit();
        }
        ui.horizontal(|ui| {
            ui.label("Name:");
            let response = ui.add(TextEdit::singleline(&mut self.name_edit).desired_width(150.0));
            if response.changed() {
                self.begin_record();
                self.scene.rename(id, &self.name_edit.clone());
                self.touch_activity();
            }
        });

        ui.separator();
        ui.label(RichText::new("Transform").strong());
        let mode_hint = match self.mode {
            TransformMode::Move => "Location applies live; drag the gizmo too.",
            TransformMode::Rotate => "Rotation in degrees (XYZ Euler).",
            TransformMode::Scale => "Scale is unitless (1 = original size).",
        };
        ui.label(RichText::new(mode_hint).small().color(Color32::GRAY));

        // Work on plain copies, push through the scene setters on change.
        let mut location = selected.transform.location;
        let mut rotation = selected.transform.rotation_degrees;
        let mut scale = selected.transform.scale;

        ui.label("Location");
        for axis in 0..3 {
            if axis_row(ui, axis, &mut location[axis], 0.1, -1000.0..=1000.0, "") {
                self.begin_record();
                self.scene.set_location(id, location);
                self.touch_activity();
            }
        }
        ui.label("Rotation (deg)");
        for axis in 0..3 {
            if axis_row(ui, axis, &mut rotation[axis], 1.0, -3600.0..=3600.0, "°") {
                self.begin_record();
                self.scene.set_rotation_degrees(id, rotation);
                self.touch_activity();
            }
        }
        ui.label("Scale");
        for axis in 0..3 {
            if axis_row(ui, axis, &mut scale[axis], 0.01, MIN_SCALE..=MAX_SCALE, "") {
                self.begin_record();
                self.scene.set_scale(id, scale);
                self.touch_activity();
            }
        }

        ui.separator();
        ui.label(RichText::new("Material").strong());
        let mat = &selected.material;
        let mut color = Color32::from_rgba_unmultiplied(
            (mat.color[0] * 255.0).round() as u8,
            (mat.color[1] * 255.0).round() as u8,
            (mat.color[2] * 255.0).round() as u8,
            (mat.color[3] * 255.0).round() as u8,
        );
        ui.horizontal(|ui| {
            ui.label("Color:");
            if egui::color_picker::color_edit_button_srgba(
                ui,
                &mut color,
                egui::color_picker::Alpha::Opaque,
            )
            .changed()
            {
                self.begin_record();
                self.scene.set_material_color(
                    id,
                    [
                        color.r() as f32 / 255.0,
                        color.g() as f32 / 255.0,
                        color.b() as f32 / 255.0,
                        color.a() as f32 / 255.0,
                    ],
                );
                self.touch_activity();
            }
        });
        let mut roughness = selected.material.roughness;
        if ui
            .add(Slider::new(&mut roughness, 0.0..=1.0).text("Roughness"))
            .changed()
        {
            self.begin_record();
            self.scene.set_roughness(id, roughness);
            self.touch_activity();
        }
        let mut metalness = selected.material.metalness;
        if ui
            .add(Slider::new(&mut metalness, 0.0..=1.0).text("Metalness"))
            .changed()
        {
            self.begin_record();
            self.scene.set_metalness(id, metalness);
            self.touch_activity();
        }
    }

    // -- status bar ------------------------------------------------------------

    fn status_bar(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            ui.label(&self.status);
        });
        let selected_name = self
            .scene
            .selected()
            .map(|o| o.name.clone())
            .unwrap_or_else(|| "none".to_string());
        ui.label(
            RichText::new(format!(
                "{} object{} · tool {} ({}) · selected: {} · MMB orbit · Shift+MMB/RMB pan · wheel zoom · LMB select / drag gizmo · W/E/R tools · arrows+PgUp/PgDn transform (Shift = big step) · F frame · Del delete · Ctrl+D duplicate · Ctrl+Z/Y undo/redo",
                self.scene.len(),
                if self.scene.len() == 1 { "" } else { "s" },
                self.mode.label(),
                self.mode.shortcut(),
                selected_name,
            ))
            .small()
            .color(Color32::GRAY),
        );
    }

    // -- viewport --------------------------------------------------------------

    fn viewport(&mut self, ui: &mut Ui, frame: &mut eframe::Frame) {
        let available = ui.available_size();
        let (rect, _response) = ui.allocate_exact_size(available, egui::Sense::click_and_drag());
        self.viewport_rect = Some(rect);
        if !self.did_initial_frame {
            // Frame once with the real viewport aspect (startup used a guess).
            self.did_initial_frame = true;
            self.frame_all();
            self.status =
                "Welcome to Renderer. Middle-drag orbits; drag the gizmo to transform.".to_string();
        }

        let ctx = ui.ctx().clone();
        self.handle_viewport_pointer(&ctx, rect);

        let width_px = rect.width() * self.pixels_per_point;
        let height_px = rect.height() * self.pixels_per_point;
        if width_px < 4.0 || height_px < 4.0 {
            return;
        }

        if frame.wgpu_render_state().is_some() {
            let callback = ViewportCallback {
                scene: self.scene.clone(),
                camera: self.camera.clone(),
                viewport_size_px: [width_px, height_px],
                gizmo: self.gizmo_draw(),
                time_seconds: self.current_time as f32,
            };
            ui.painter()
                .add(eframe::egui_wgpu::Callback::new_paint_callback(
                    rect, callback,
                ));
        } else {
            // Fallback if wgpu is unavailable: at least paint a panel.
            let painter = ui.painter();
            painter.rect_filled(rect, 0.0, Color32::from_rgb(35, 40, 52));
            painter.text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                "wgpu renderer unavailable",
                egui::FontId::proportional(18.0),
                Color32::WHITE,
            );
        }
    }

    // -- help window -----------------------------------------------------------

    fn help_window(&mut self, ctx: &Context) {
        let mut open = self.show_help;
        egui::Window::new("Controls & shortcuts")
            .open(&mut open)
            .show(ctx, |ui| {
                let lines = [
                    "Viewport",
                    "  Middle-drag / Alt+drag ........ orbit camera",
                    "  Shift+middle-drag / right-drag . pan camera",
                    "  Mouse wheel .................... zoom",
                    "  Left-click .................... select object (empty space deselects)",
                    "  Drag red/green/blue gizmo ..... move/rotate/scale along that axis",
                    "  F or Home ..................... frame selection / whole scene",
                    "",
                    "Tools & keyboard transform (needs a selection)",
                    "  W (or G) ...................... Move tool",
                    "  E ............................. Rotate tool",
                    "  R ............................. Scale tool",
                    "  Tab ........................... cycle tool",
                    "  ←/→ ........................... X −/+",
                    "  ↑/↓ ........................... Y +/−",
                    "  PageUp/PageDown ............... Z +/−",
                    "  Shift + arrows ................ bigger steps",
                    "",
                    "Editing",
                    "  Del / Backspace ............... delete selection",
                    "  Ctrl+D or Shift+D ............. duplicate selection",
                    "  Ctrl+Z / Ctrl+Shift+Z / Ctrl+Y  undo / redo",
                    "  Ctrl+S / Ctrl+O / Ctrl+N ...... save / load / new scene",
                    "  Esc ........................... cancel drag, else deselect",
                    "",
                    "Numeric editing in the Inspector is exact; every change",
                    "is undoable. Scene files are plain JSON.",
                ];
                for line in lines {
                    if line.is_empty() {
                        ui.label("");
                    } else if !line.starts_with(' ') {
                        ui.label(RichText::new(line).strong());
                    } else {
                        ui.monospace(line);
                    }
                }
            });
        self.show_help = open;
    }
}

/// One X/Y/Z numeric row. Returns true when the value changed.
fn axis_row(
    ui: &mut Ui,
    axis: usize,
    value: &mut f32,
    speed: f64,
    range: std::ops::RangeInclusive<f32>,
    suffix: &str,
) -> bool {
    let letter = ["X", "Y", "Z"][axis];
    let response = ui.horizontal(|ui| {
        ui.label(
            RichText::new(letter)
                .strong()
                .color(AXIS_LABEL_COLORS[axis]),
        );
        ui.add_sized(
            [86.0, 20.0],
            DragValue::new(value)
                .speed(speed)
                .range(range)
                .suffix(suffix)
                .max_decimals(3),
        )
    });
    response.inner.changed() || response.response.changed()
}
