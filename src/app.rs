//! Application state and actions: owns the scene, camera, history and all
//! editing operations (create/select/transform/delete/duplicate/save/...).
//! The egui widgets in `ui.rs` and the wgpu callback in `render.rs` are
//! thin shells over the actions defined here.

use eframe::egui::{Context, Event, Key, MouseWheelUnit, PointerButton, Pos2, Rect};
use glam::{Vec2 as GlamVec2, Vec3 as GlamVec3, Vec4};

use crate::camera::OrbitCamera;
use crate::history::History;
use crate::mesh;
use crate::picking;
use crate::render::{self, GizmoDraw};
use crate::scene::{MeshKind, ObjectId, Scene, TransformData, TransformMode};

#[derive(Clone, Debug, PartialEq)]
enum DragState {
    None,
    Orbit {
        last: Pos2,
    },
    Pan {
        last: Pos2,
    },
    Gizmo {
        id: ObjectId,
        axis: usize,
        center: GlamVec3,
        start_transform: TransformData,
        start_param: f32,
        last_pos: Pos2,
    },
}

pub struct EditorApp {
    pub(crate) scene: Scene,
    pub(crate) history: History,
    pub(crate) camera: OrbitCamera,
    pub(crate) mode: TransformMode,
    pub(crate) file_path: String,
    pub(crate) status: String,
    pub(crate) show_help: bool,
    pub(crate) name_edit: String,
    pub(crate) name_edit_for: Option<ObjectId>,
    pub(crate) viewport_rect: Option<Rect>,
    pub(crate) did_initial_frame: bool,
    pub(crate) current_time: f64,
    pub(crate) pixels_per_point: f32,
    drag: DragState,
    /// Scene snapshot taken at the start of a continuous change (gizmo
    /// drag, slider drag, keyboard nudges). Pushed to history once the
    /// change settles, so one drag = one undo step.
    pending_before: Option<Scene>,
    pending_activity: f64,
}

impl EditorApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        if let Some(render_state) = &cc.wgpu_render_state {
            render::install(render_state);
        }
        let scene = Scene::with_demo_objects();
        let camera = OrbitCamera::default();
        let mut app = Self {
            scene,
            history: History::default(),
            camera,
            mode: TransformMode::Move,
            file_path: "scene.json".to_string(),
            status: "Welcome to Renderer. Use Add in the top bar to create objects.".to_string(),
            show_help: false,
            name_edit: String::new(),
            name_edit_for: None,
            viewport_rect: None,
            did_initial_frame: false,
            current_time: 0.0,
            pixels_per_point: 1.0,
            drag: DragState::None,
            pending_before: None,
            pending_activity: 0.0,
        };
        app.sync_name_edit();
        app.frame_all();
        app.status = "Welcome to Renderer. Use Add in the top bar to create objects.".to_string();
        app
    }

    // -- history bookkeeping ------------------------------------------------

    pub(crate) fn begin_record(&mut self) {
        if self.pending_before.is_none() {
            self.pending_before = Some(self.scene.clone());
        }
        self.pending_activity = self.current_time;
    }

    pub(crate) fn touch_activity(&mut self) {
        self.pending_activity = self.current_time;
    }

    pub(crate) fn commit_record(&mut self) {
        if let Some(before) = self.pending_before.take()
            && before != self.scene
        {
            self.history.push(before);
        }
    }

    /// Flush a pending continuous change once the user has stopped dragging
    /// / pressing keys for a moment.
    pub(crate) fn flush_pending_if_idle(&mut self, pointer_down: bool) {
        if self.pending_before.is_some()
            && !pointer_down
            && self.current_time - self.pending_activity > 0.35
        {
            self.commit_record();
        }
    }

    fn cancel_pending(&mut self) {
        if let Some(before) = self.pending_before.take() {
            self.scene = before;
            self.drag = DragState::None;
            self.sync_name_edit();
            self.status = "Cancelled.".to_string();
        }
    }

    // -- selection / naming --------------------------------------------------

    pub(crate) fn sync_name_edit(&mut self) {
        self.name_edit_for = self.scene.selected_id;
        self.name_edit = self
            .scene
            .selected()
            .map(|o| o.name.clone())
            .unwrap_or_default();
    }

    pub(crate) fn select_object(&mut self, id: ObjectId) {
        if self.scene.select(id) {
            self.sync_name_edit();
            if let Some(obj) = self.scene.get(id) {
                self.status = format!("Selected {}", obj.name);
            }
        }
    }

    pub(crate) fn deselect(&mut self) {
        self.scene.deselect();
        self.sync_name_edit();
    }

    // -- one-shot actions (each is a single undo step) -----------------------

    pub(crate) fn add_kind(&mut self, kind: MeshKind) {
        self.begin_record();
        let id = self.scene.add_object(kind);
        self.commit_record();
        let name = self
            .scene
            .get(id)
            .map(|o| o.name.clone())
            .unwrap_or_default();
        self.sync_name_edit();
        self.status = format!("Created {name}. Drag spec: W/E/R tools, arrows nudge.");
    }

    pub(crate) fn delete_selected_action(&mut self) {
        let Some(id) = self.scene.selected_id else {
            self.status = "Nothing selected to delete.".to_string();
            return;
        };
        let name = self
            .scene
            .get(id)
            .map(|o| o.name.clone())
            .unwrap_or_default();
        self.begin_record();
        self.scene.delete(id);
        self.commit_record();
        self.sync_name_edit();
        self.status = format!("Deleted {name} (Ctrl+Z to undo).");
    }

    pub(crate) fn delete_id(&mut self, id: ObjectId) {
        let name = self
            .scene
            .get(id)
            .map(|o| o.name.clone())
            .unwrap_or_default();
        self.begin_record();
        if self.scene.delete(id) {
            self.commit_record();
            self.sync_name_edit();
            self.status = format!("Deleted {name}.");
        } else {
            self.pending_before = None;
        }
    }

    pub(crate) fn duplicate_selected_action(&mut self) {
        let Some(id) = self.scene.selected_id else {
            self.status = "Nothing selected to duplicate.".to_string();
            return;
        };
        self.duplicate_id(id);
    }

    pub(crate) fn duplicate_id(&mut self, id: ObjectId) {
        self.begin_record();
        match self.scene.duplicate(id) {
            Some(new_id) => {
                self.commit_record();
                let name = self
                    .scene
                    .get(new_id)
                    .map(|o| o.name.clone())
                    .unwrap_or_default();
                self.sync_name_edit();
                self.status = format!("Duplicated {name}.");
            }
            None => {
                self.pending_before = None;
                self.status = "Could not duplicate.".to_string();
            }
        }
    }

    pub(crate) fn undo_action(&mut self) {
        self.commit_record();
        match self.history.undo(&self.scene) {
            Some(previous) => {
                self.scene = previous;
                self.sync_name_edit();
                self.status = "Undo.".to_string();
            }
            None => self.status = "Nothing to undo.".to_string(),
        }
    }

    pub(crate) fn redo_action(&mut self) {
        self.commit_record();
        match self.history.redo(&self.scene) {
            Some(next) => {
                self.scene = next;
                self.sync_name_edit();
                self.status = "Redo.".to_string();
            }
            None => self.status = "Nothing to redo.".to_string(),
        }
    }

    pub(crate) fn new_scene_action(&mut self) {
        self.begin_record();
        self.scene = Scene::empty();
        self.commit_record();
        self.sync_name_edit();
        self.status = "New empty scene (Ctrl+Z to bring the old one back).".to_string();
    }

    pub(crate) fn save_action(&mut self) {
        match self.scene.save_to_path(&self.file_path) {
            Ok(()) => {
                self.status = format!("Saved scene to {}.", self.file_path.trim());
            }
            Err(e) => {
                self.status = format!("Save failed: {e}");
            }
        }
    }

    pub(crate) fn load_action(&mut self) {
        match Scene::load_from_path(&self.file_path) {
            Ok(loaded) => {
                self.begin_record();
                self.scene = loaded;
                self.commit_record();
                self.sync_name_edit();
                self.status = format!("Loaded {}.", self.file_path.trim());
            }
            Err(e) => {
                self.status = format!("Load failed: {e}");
            }
        }
    }

    pub(crate) fn set_mode(&mut self, mode: TransformMode) {
        self.mode = mode;
        self.status = format!(
            "{} tool ({}). Arrows/Page keys transform, gizmo handles drag along axes.",
            mode.label(),
            mode.shortcut()
        );
    }

    // -- camera framing -------------------------------------------------------

    fn bounds_of(&self, selected_only: bool) -> Option<(GlamVec3, f32)> {
        let mut corners: Vec<GlamVec3> = Vec::new();
        for object in &self.scene.objects {
            if selected_only && Some(object.id) != self.scene.selected_id {
                continue;
            }
            let data = mesh::generate(object.kind);
            let (min, max) = data.bounds();
            corners.extend(picking::world_bbox_corners(&object.transform, min, max));
        }
        if corners.is_empty() {
            return None;
        }
        let mut center = GlamVec3::ZERO;
        for c in &corners {
            center += *c;
        }
        center /= corners.len() as f32;
        let radius = corners
            .iter()
            .map(|c| (*c - center).length())
            .fold(0.0f32, f32::max);
        Some((center, radius.max(0.5)))
    }

    fn viewport_aspect(&self) -> f32 {
        match self.viewport_rect {
            Some(rect) if rect.height() > 0.0 => rect.width() / rect.height(),
            _ => 1.4,
        }
    }

    pub(crate) fn frame_all(&mut self) {
        let aspect = self.viewport_aspect();
        if let Some((center, radius)) = self.bounds_of(false) {
            self.camera.frame_point(center, radius, aspect);
            self.status = "Framed whole scene.".to_string();
        } else {
            self.camera.frame_point(GlamVec3::ZERO, 4.0, aspect);
            self.status = "Scene is empty; framed the origin.".to_string();
        }
    }

    pub(crate) fn frame_selected_or_all(&mut self) {
        if self.scene.selected_id.is_some()
            && let Some((center, radius)) = self.bounds_of(true)
        {
            let aspect = self.viewport_aspect();
            self.camera.frame_point(center, radius, aspect);
            self.status = "Framed selection.".to_string();
        } else {
            self.frame_all();
        }
    }

    // -- gizmo ---------------------------------------------------------------

    pub(crate) fn gizmo_axis_length(&self) -> f32 {
        (self.camera.distance * 0.18).clamp(0.8, 5.0)
    }

    pub(crate) fn gizmo_draw(&self) -> Option<GizmoDraw> {
        let selected = self.scene.selected()?;
        let active_axis = match &self.drag {
            DragState::Gizmo { axis, .. } => Some(*axis),
            _ => None,
        };
        Some(GizmoDraw {
            center: GlamVec3::from(selected.transform.location),
            axis_length: self.gizmo_axis_length(),
            active_axis,
            mode: self.mode,
        })
    }

    fn world_to_viewport_pixel(&self, world: GlamVec3, rect: Rect) -> Option<Pos2> {
        if rect.width() <= 0.0 || rect.height() <= 0.0 {
            return None;
        }
        let aspect = rect.width() / rect.height();
        let clip = self
            .camera
            .view_proj_matrix(aspect)
            .mul_vec4(Vec4::from((world, 1.0)));
        if clip.w <= 0.0 {
            return None;
        }
        let ndc = clip.truncate() / clip.w;
        Some(Pos2::new(
            rect.min.x + (ndc.x * 0.5 + 0.5) * rect.width(),
            rect.min.y + (1.0 - (ndc.y * 0.5 + 0.5)) * rect.height(),
        ))
    }

    /// Signed world-space distance along `axis_dir` whose screen projection
    /// best matches `pos`, expressed in axis units (0..=axis_length).
    fn screen_axis_param(
        &self,
        pos: Pos2,
        center: GlamVec3,
        axis_dir: GlamVec3,
        rect: Rect,
        axis_length: f32,
    ) -> Option<f32> {
        let start_px = self.world_to_viewport_pixel(center, rect)?;
        let end_px = self.world_to_viewport_pixel(center + axis_dir * axis_length, rect)?;
        let axis_px = end_px - start_px;
        let len_sq = axis_px.length_sq();
        if len_sq < 36.0 {
            return None; // axis points at the camera; projection is unstable
        }
        let frac = (pos - start_px).dot(axis_px) / len_sq;
        Some(frac * axis_length)
    }

    // -- pointer interaction in the viewport ---------------------------------

    pub(crate) fn handle_viewport_pointer(&mut self, ctx: &Context, rect: Rect) {
        let events: Vec<Event> = ctx.input(|i| i.events.clone());
        let ppp = self.pixels_per_point;
        for event in &events {
            match event {
                Event::PointerButton {
                    pos,
                    button,
                    pressed,
                    modifiers,
                } => {
                    if !rect.contains(*pos) {
                        continue;
                    }
                    if *pressed {
                        self.on_pointer_down(*pos, *button, *modifiers, rect, ppp);
                    } else {
                        self.on_pointer_up();
                    }
                }
                Event::PointerMoved(pos) => {
                    if rect.contains(*pos) {
                        self.on_pointer_moved(*pos, rect);
                    }
                }
                Event::MouseWheel { unit, delta, .. } => {
                    let over_viewport = ctx
                        .input(|i| i.pointer.latest_pos())
                        .is_some_and(|p| rect.contains(p));
                    if over_viewport && delta.y != 0.0 {
                        let dy_points = match unit {
                            MouseWheelUnit::Point => delta.y,
                            MouseWheelUnit::Line | MouseWheelUnit::Page => delta.y * 40.0,
                        };
                        let factor = (dy_points * 0.0012).exp().clamp(0.2, 5.0);
                        self.camera.zoom_by(factor);
                    }
                }
                _ => {}
            }
        }
    }

    fn viewport_ray(&self, pos: Pos2, rect: Rect, ppp: f32) -> crate::camera::Ray {
        let pixel = GlamVec2::new((pos.x - rect.min.x) * ppp, (pos.y - rect.min.y) * ppp);
        let size_px = GlamVec2::new(rect.width() * ppp, rect.height() * ppp);
        self.camera.ray_through_pixel(pixel, size_px)
    }

    fn on_pointer_down(
        &mut self,
        pos: Pos2,
        button: PointerButton,
        modifiers: eframe::egui::Modifiers,
        rect: Rect,
        ppp: f32,
    ) {
        match button {
            PointerButton::Primary => {
                if modifiers.alt {
                    self.drag = DragState::Orbit { last: pos };
                    return;
                }
                let ray = self.viewport_ray(pos, rect, ppp);
                // 1) Gizmo handles win over object picking.
                if let Some(selected) = self.scene.selected().cloned() {
                    let center = GlamVec3::from(selected.transform.location);
                    let axis_length = self.gizmo_axis_length();
                    let pick_radius = (self.camera.distance * 0.035).max(0.12);
                    if let Some(axis) =
                        picking::gizmo_axis_hit(&ray, center, axis_length, pick_radius)
                    {
                        let dir = TransformData::axis(axis);
                        let start_param = self
                            .screen_axis_param(pos, center, dir, rect, axis_length)
                            .unwrap_or(axis_length * 0.5);
                        self.begin_record();
                        self.drag = DragState::Gizmo {
                            id: selected.id,
                            axis,
                            center,
                            start_transform: selected.transform.clone(),
                            start_param,
                            last_pos: pos,
                        };
                        self.status = format!(
                            "Dragging {} {} axis…",
                            self.mode.label(),
                            ["X", "Y", "Z"][axis]
                        );
                        return;
                    }
                }
                // 2) Object picking / deselection.
                match picking::pick_object(&self.scene, &ray) {
                    Some((id, _)) => self.select_object(id),
                    None => {
                        self.deselect();
                        self.status = "Deselected. Click an object to select it.".to_string();
                    }
                }
                self.drag = DragState::None;
            }
            PointerButton::Middle => {
                self.drag = if modifiers.shift {
                    DragState::Pan { last: pos }
                } else {
                    DragState::Orbit { last: pos }
                };
            }
            PointerButton::Secondary => {
                self.drag = DragState::Pan { last: pos };
            }
            _ => {}
        }
    }

    fn on_pointer_moved(&mut self, pos: Pos2, rect: Rect) {
        let drag_snapshot = self.drag.clone();
        match drag_snapshot {
            DragState::None => {}
            DragState::Orbit { last } => {
                let delta = pos - last;
                self.camera.orbit(-delta.x * 0.005, -delta.y * 0.005);
                self.drag = DragState::Orbit { last: pos };
            }
            DragState::Pan { last } => {
                let delta = pos - last;
                let height_px = (rect.height() * self.pixels_per_point).max(1.0);
                self.camera.pan(GlamVec2::new(delta.x, delta.y), height_px);
                self.drag = DragState::Pan { last: pos };
            }
            DragState::Gizmo {
                id,
                axis,
                center,
                start_transform,
                start_param,
                last_pos,
            } => {
                let dir = TransformData::axis(axis);
                let axis_length = self.gizmo_axis_length();
                match self.mode {
                    TransformMode::Move | TransformMode::Scale => {
                        if let Some(param) =
                            self.screen_axis_param(pos, center, dir, rect, axis_length)
                        {
                            let delta = param - start_param;
                            match self.mode {
                                TransformMode::Move => {
                                    let start = GlamVec3::from(start_transform.location);
                                    let loc = start + dir * delta;
                                    self.scene.set_location(id, loc.to_array());
                                }
                                TransformMode::Scale => {
                                    let factor = if start_param > 0.2 {
                                        ((start_param + delta) / start_param).max(0.02)
                                    } else {
                                        (1.0 + delta / axis_length.max(0.1)).max(0.02)
                                    };
                                    let mut scale = start_transform.scale;
                                    scale[axis] = (scale[axis] * factor).clamp(0.01, 1000.0);
                                    self.scene.set_scale(id, scale);
                                }
                                TransformMode::Rotate => unreachable!(),
                            }
                        }
                    }
                    TransformMode::Rotate => {
                        // Tangential screen motion around the projected axis.
                        if let (Some(start_px), Some(end_px)) = (
                            self.world_to_viewport_pixel(center, rect),
                            self.world_to_viewport_pixel(center + dir * axis_length, rect),
                        ) {
                            let axis_px = end_px - start_px;
                            if axis_px.length() > 6.0 {
                                let perp =
                                    eframe::egui::Vec2::new(-axis_px.y, axis_px.x).normalized();
                                let along = (pos - last_pos).dot(perp);
                                let height_px = (rect.height() * self.pixels_per_point).max(1.0);
                                let world_per_pixel = 2.0
                                    * self.camera.distance
                                    * (self.camera.fov_y_degrees.to_radians() * 0.5).tan()
                                    / height_px;
                                let degrees =
                                    along * world_per_pixel / axis_length.max(0.1) * 57.2958;
                                self.scene.rotate_by(id, axis, degrees);
                            }
                        }
                    }
                }
                self.touch_activity();
                self.drag = DragState::Gizmo {
                    id,
                    axis,
                    center,
                    start_transform,
                    start_param,
                    last_pos: pos,
                };
            }
        }
    }

    fn on_pointer_up(&mut self) {
        if matches!(self.drag, DragState::Gizmo { .. }) {
            self.commit_record();
            self.status = format!("{} applied.", self.mode.label());
        }
        self.drag = DragState::None;
    }

    // -- keyboard --------------------------------------------------------------

    pub(crate) fn handle_keyboard(&mut self, ctx: &Context) {
        if ctx.egui_wants_keyboard_input() {
            return;
        }
        let events: Vec<Event> = ctx.input(|i| i.events.clone());
        for event in events {
            let Event::Key {
                key,
                pressed,
                repeat,
                modifiers,
                ..
            } = event
            else {
                continue;
            };
            if !pressed {
                continue;
            }
            // Arrow/Page nudges also fire on key-repeat (hold to keep moving).
            if let Some((axis, sign)) = arrow_axis(key) {
                self.keyboard_transform(axis, sign, modifiers.shift);
                continue;
            }
            if repeat {
                continue;
            }
            let ctrl = modifiers.ctrl || modifiers.command;
            match key {
                Key::Escape => {
                    if self.pending_before.is_some() && matches!(self.drag, DragState::Gizmo { .. })
                    {
                        self.cancel_pending();
                    } else if self.drag != DragState::None {
                        self.drag = DragState::None;
                    } else if self.show_help {
                        self.show_help = false;
                    } else {
                        self.deselect();
                        self.status = "Selection cleared.".to_string();
                    }
                }
                Key::Delete | Key::Backspace => self.delete_selected_action(),
                Key::W | Key::G if !ctrl => self.set_mode(TransformMode::Move),
                Key::E if !ctrl => self.set_mode(TransformMode::Rotate),
                Key::R if !ctrl => self.set_mode(TransformMode::Scale),
                Key::Tab => self.set_mode(self.mode.next()),
                Key::F => self.frame_selected_or_all(),
                Key::Home => self.frame_all(),
                Key::Z if ctrl && modifiers.shift => self.redo_action(),
                Key::Z if ctrl => self.undo_action(),
                Key::Y if ctrl => self.redo_action(),
                Key::S if ctrl => self.save_action(),
                Key::O if ctrl => self.load_action(),
                Key::N if ctrl => self.new_scene_action(),
                Key::D if ctrl || modifiers.shift => self.duplicate_selected_action(),
                _ => {}
            }
        }
    }

    fn keyboard_transform(&mut self, axis: usize, sign: f32, big_step: bool) {
        let Some(id) = self.scene.selected_id else {
            return;
        };
        self.begin_record();
        match self.mode {
            TransformMode::Move => {
                let step = if big_step { 1.0 } else { 0.2 };
                let mut delta = [0.0f32; 3];
                delta[axis] = sign * step;
                self.scene.translate_by(id, delta);
            }
            TransformMode::Rotate => {
                let degrees = if big_step { 45.0 } else { 15.0 };
                self.scene.rotate_by(id, axis, sign * degrees);
            }
            TransformMode::Scale => {
                let factor = if big_step { 1.25 } else { 1.1 };
                let f = if sign > 0.0 { factor } else { 1.0 / factor };
                self.scene.scale_by(id, axis, f);
            }
        }
        self.touch_activity();
    }
}

fn arrow_axis(key: Key) -> Option<(usize, f32)> {
    Some(match key {
        Key::ArrowLeft => (0, -1.0),
        Key::ArrowRight => (0, 1.0),
        Key::ArrowUp => (1, 1.0),
        Key::ArrowDown => (1, -1.0),
        Key::PageUp => (2, 1.0),
        Key::PageDown => (2, -1.0),
        _ => return None,
    })
}

/// Run the editor (called from `main`).
pub fn run() {
    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_title("Renderer - 3D Editor")
            .with_inner_size([1280.0, 800.0]),
        multisampling: render::SAMPLE_COUNT as u16,
        depth_buffer: 32,
        renderer: eframe::Renderer::Wgpu,
        ..Default::default()
    };
    let result = eframe::run_native(
        "renderer",
        options,
        Box::new(|cc| Ok(Box::new(EditorApp::new(cc)))),
    );
    if let Err(err) = result {
        eprintln!("failed to run renderer: {err}");
        std::process::exit(1);
    }
}

impl eframe::App for EditorApp {
    fn ui(&mut self, ui: &mut eframe::egui::Ui, frame: &mut eframe::Frame) {
        self.show_ui(ui, frame);
    }
}
