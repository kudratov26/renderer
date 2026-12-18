//! The document model: a scene full of objects with transforms and materials.
//!
//! This module is deliberately free of any rendering or UI code. Everything
//! here is plain data plus small mutating operations, which makes it easy to
//! unit-test headless and to (de)serialise to JSON.

use glam::{EulerRot, Mat4, Vec3};
use serde::{Deserialize, Serialize};

pub type ObjectId = u64;

pub const MIN_SCALE: f32 = 0.01;
pub const MAX_SCALE: f32 = 1000.0;

/// The kind of primitive mesh an object is made of.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MeshKind {
    Cube,
    Sphere,
    Cylinder,
    Cone,
    Plane,
    Torus,
}

impl MeshKind {
    pub const ALL: [MeshKind; 6] = [
        MeshKind::Cube,
        MeshKind::Sphere,
        MeshKind::Cylinder,
        MeshKind::Cone,
        MeshKind::Plane,
        MeshKind::Torus,
    ];

    pub fn base_name(self) -> &'static str {
        match self {
            MeshKind::Cube => "Cube",
            MeshKind::Sphere => "Sphere",
            MeshKind::Cylinder => "Cylinder",
            MeshKind::Cone => "Cone",
            MeshKind::Plane => "Plane",
            MeshKind::Torus => "Torus",
        }
    }

    /// A pleasant, distinct default albedo (linear-ish sRGB values in 0..=1).
    pub fn default_color(self) -> [f32; 4] {
        match self {
            MeshKind::Cube => [0.85, 0.35, 0.25, 1.0],
            MeshKind::Sphere => [0.30, 0.55, 0.95, 1.0],
            MeshKind::Cylinder => [0.95, 0.70, 0.25, 1.0],
            MeshKind::Cone => [0.45, 0.85, 0.45, 1.0],
            MeshKind::Plane => [0.55, 0.58, 0.62, 1.0],
            MeshKind::Torus => [0.75, 0.40, 0.85, 1.0],
        }
    }

    /// Y coordinate of the object's centre when it rests on the ground (y = 0).
    /// All primitives are centred on their local origin, so this is roughly
    /// half their height (0 for the flat plane, the tube radius for the torus).
    pub fn resting_y(self) -> f32 {
        match self {
            MeshKind::Plane => 0.02,
            MeshKind::Torus => 0.35,
            MeshKind::Cube | MeshKind::Sphere | MeshKind::Cylinder | MeshKind::Cone => 1.0,
        }
    }
}

/// Surface material of an object.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Material {
    /// RGBA albedo, each channel clamped to 0..=1. Alpha is kept for future
    /// transparency support; the v1 shader treats objects as opaque.
    pub color: [f32; 4],
    /// 0 = glossy/sharp highlight, 1 = fully rough. Clamped to 0..=1.
    pub roughness: f32,
    /// 0 = dielectric, 1 = metal. Clamped to 0..=1.
    pub metalness: f32,
}

impl Default for Material {
    fn default() -> Self {
        Self {
            color: [0.8, 0.8, 0.8, 1.0],
            roughness: 0.65,
            metalness: 0.0,
        }
    }
}

impl Material {
    pub fn new(color: [f32; 4]) -> Self {
        Self {
            color,
            roughness: 0.65,
            metalness: 0.0,
        }
    }

    fn sanitize(&mut self) {
        for c in &mut self.color {
            *c = finite_or(*c, 0.0).clamp(0.0, 1.0);
        }
        self.roughness = finite_or(self.roughness, 0.65).clamp(0.0, 1.0);
        self.metalness = finite_or(self.metalness, 0.0).clamp(0.0, 1.0);
    }
}

fn default_scale() -> [f32; 3] {
    [1.0, 1.0, 1.0]
}

/// Location / rotation / scale of an object.
///
/// Rotation is stored as Euler angles in **degrees** (XYZ intrinsic order)
/// so JSON files and the inspector stay human-readable.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TransformData {
    #[serde(default)]
    pub location: [f32; 3],
    #[serde(default)]
    pub rotation_degrees: [f32; 3],
    #[serde(default = "default_scale")]
    pub scale: [f32; 3],
}

impl Default for TransformData {
    fn default() -> Self {
        Self {
            location: [0.0, 0.0, 0.0],
            rotation_degrees: [0.0, 0.0, 0.0],
            scale: [1.0, 1.0, 1.0],
        }
    }
}

impl TransformData {
    /// World-space axis directions (unit vectors along +X/+Y/+Z).
    pub fn axis(axis: usize) -> Vec3 {
        match axis {
            0 => Vec3::X,
            1 => Vec3::Y,
            _ => Vec3::Z,
        }
    }

    /// Model matrix: `T * R * S`.
    pub fn matrix(&self) -> Mat4 {
        let rotation = Mat4::from_euler(
            EulerRot::XYZ,
            self.rotation_degrees[0].to_radians(),
            self.rotation_degrees[1].to_radians(),
            self.rotation_degrees[2].to_radians(),
        );
        Mat4::from_translation(Vec3::from(self.location))
            * rotation
            * Mat4::from_scale(Vec3::from(self.scale))
    }

    fn sanitize(&mut self) {
        for v in &mut self.location {
            *v = finite_or(*v, 0.0);
        }
        for v in &mut self.rotation_degrees {
            *v = finite_or(*v, 0.0);
        }
        for v in &mut self.scale {
            *v = finite_or(*v, 1.0).clamp(MIN_SCALE, MAX_SCALE);
        }
    }
}

fn finite_or(v: f32, fallback: f32) -> f32 {
    if v.is_finite() { v } else { fallback }
}

fn all_finite(v: [f32; 3]) -> bool {
    v.iter().all(|c| c.is_finite())
}

/// One object in the scene.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SceneObject {
    pub id: ObjectId,
    pub name: String,
    pub kind: MeshKind,
    #[serde(default)]
    pub transform: TransformData,
    #[serde(default)]
    pub material: Material,
}

impl SceneObject {
    pub fn new(id: ObjectId, name: String, kind: MeshKind, transform: TransformData) -> Self {
        Self {
            id,
            name,
            kind,
            transform,
            material: Material::new(kind.default_color()),
        }
    }

    pub fn matrix(&self) -> Mat4 {
        self.transform.matrix()
    }
}

/// Which transform tool is active in the viewport (move / rotate / scale).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransformMode {
    Move,
    Rotate,
    Scale,
}

impl TransformMode {
    pub const ALL: [TransformMode; 3] = [
        TransformMode::Move,
        TransformMode::Rotate,
        TransformMode::Scale,
    ];

    pub fn label(self) -> &'static str {
        match self {
            TransformMode::Move => "Move",
            TransformMode::Rotate => "Rotate",
            TransformMode::Scale => "Scale",
        }
    }

    /// Keyboard shortcut that selects this mode (Unity-style W/E/R).
    pub fn shortcut(self) -> &'static str {
        match self {
            TransformMode::Move => "W",
            TransformMode::Rotate => "E",
            TransformMode::Scale => "R",
        }
    }

    pub fn next(self) -> TransformMode {
        match self {
            TransformMode::Move => TransformMode::Rotate,
            TransformMode::Rotate => TransformMode::Scale,
            TransformMode::Scale => TransformMode::Move,
        }
    }
}

/// A whole scene: objects, the current selection, and the id allocator.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Scene {
    #[serde(default)]
    pub objects: Vec<SceneObject>,
    #[serde(default)]
    pub selected_id: Option<ObjectId>,
    #[serde(default = "default_next_id")]
    pub next_id: ObjectId,
}

fn default_next_id() -> ObjectId {
    1
}

impl Default for Scene {
    fn default() -> Self {
        Self::empty()
    }
}

impl Scene {
    pub fn empty() -> Self {
        Self {
            objects: Vec::new(),
            selected_id: None,
            next_id: 1,
        }
    }

    /// A small showcase scene used on first launch so the viewport is never
    /// empty: one of each primitive in a row, the cube selected.
    pub fn with_demo_objects() -> Self {
        let mut scene = Self::empty();
        let layout: [(MeshKind, [f32; 3]); 6] = [
            (MeshKind::Cube, [-5.5, 1.0, -1.5]),
            (MeshKind::Sphere, [-3.3, 1.0, -1.5]),
            (MeshKind::Cylinder, [-1.1, 1.0, -1.5]),
            (MeshKind::Cone, [1.1, 1.0, -1.5]),
            (MeshKind::Torus, [3.3, 0.35, -1.5]),
            (MeshKind::Plane, [0.0, 0.02, 2.6]),
        ];
        for (kind, location) in layout {
            let id = scene.alloc_id();
            let name = scene.unique_name(kind.base_name());
            scene.objects.push(SceneObject::new(
                id,
                name,
                kind,
                TransformData {
                    location,
                    ..Default::default()
                },
            ));
        }
        scene.selected_id = scene.objects.first().map(|o| o.id);
        scene
    }

    pub fn len(&self) -> usize {
        self.objects.len()
    }

    pub fn is_empty(&self) -> bool {
        self.objects.is_empty()
    }

    pub fn get(&self, id: ObjectId) -> Option<&SceneObject> {
        self.objects.iter().find(|o| o.id == id)
    }

    pub fn get_mut(&mut self, id: ObjectId) -> Option<&mut SceneObject> {
        self.objects.iter_mut().find(|o| o.id == id)
    }

    pub fn selected(&self) -> Option<&SceneObject> {
        self.selected_id.and_then(|id| self.get(id))
    }

    pub fn selected_mut(&mut self) -> Option<&mut SceneObject> {
        let id = self.selected_id?;
        self.get_mut(id)
    }

    pub fn select(&mut self, id: ObjectId) -> bool {
        if self.get(id).is_some() {
            self.selected_id = Some(id);
            true
        } else {
            false
        }
    }

    pub fn deselect(&mut self) {
        self.selected_id = None;
    }

    fn alloc_id(&mut self) -> ObjectId {
        let id = self.next_id.max(1);
        self.next_id = id.saturating_add(1);
        id
    }

    /// `Blender`-style unique name: `Cube`, `Cube.001`, `Cube.002`, ...
    pub fn unique_name(&self, base: &str) -> String {
        let base = if base.trim().is_empty() {
            "Object"
        } else {
            base.trim()
        };
        if !self.objects.iter().any(|o| o.name == base) {
            return base.to_string();
        }
        for i in 1..10_000u32 {
            let candidate = format!("{base}.{i:03}");
            if !self.objects.iter().any(|o| o.name == candidate) {
                return candidate;
            }
        }
        format!("{base}.9999")
    }

    /// Deterministic spawn slot for the n-th object (0-based): a small grid
    /// centred on the origin so new objects are visible and do not exactly
    /// overlap each other. The first object spawns at the origin.
    fn spawn_position(index: usize, kind: MeshKind) -> [f32; 3] {
        // Centre-out spiral of grid slots (in units of 3.2): the first
        // object lands exactly on the origin, later ones ring around it.
        const SLOTS: [(f32, f32); 9] = [
            (0.0, 0.0),
            (1.0, 0.0),
            (-1.0, 0.0),
            (0.0, 1.0),
            (0.0, -1.0),
            (1.0, 1.0),
            (-1.0, 1.0),
            (1.0, -1.0),
            (-1.0, -1.0),
        ];
        let (col, row) = if index < SLOTS.len() {
            SLOTS[index]
        } else {
            let n = index - SLOTS.len();
            (((n % 5) as f32) - 2.0, 2.0 + ((n / 5) as f32))
        };
        [col * 3.2, kind.resting_y(), row * 3.2]
    }

    /// Create an object, select it, and return its id.
    pub fn add_object(&mut self, kind: MeshKind) -> ObjectId {
        let location = Self::spawn_position(self.objects.len(), kind);
        let id = self.alloc_id();
        let name = self.unique_name(kind.base_name());
        self.objects.push(SceneObject::new(
            id,
            name,
            kind,
            TransformData {
                location,
                ..Default::default()
            },
        ));
        self.selected_id = Some(id);
        id
    }

    pub fn delete(&mut self, id: ObjectId) -> bool {
        let Some(pos) = self.objects.iter().position(|o| o.id == id) else {
            return false;
        };
        self.objects.remove(pos);
        if self.selected_id == Some(id) {
            self.selected_id = None;
        }
        true
    }

    pub fn delete_selected(&mut self) -> bool {
        match self.selected_id {
            Some(id) => self.delete(id),
            None => false,
        }
    }

    /// Duplicate an object: same kind/material/rotation/scale, offset so it
    /// is not hidden inside the original, and select the copy.
    pub fn duplicate(&mut self, id: ObjectId) -> Option<ObjectId> {
        let source = self.get(id)?.clone();
        let new_id = self.alloc_id();
        let base = duplicate_base_name(&source.name);
        let name = self.unique_name(&base);
        let mut transform = source.transform.clone();
        transform.location = [
            transform.location[0] + 1.8,
            transform.location[1],
            transform.location[2] + 1.8,
        ];
        self.objects.push(SceneObject {
            id: new_id,
            name,
            kind: source.kind,
            transform,
            material: source.material,
        });
        self.selected_id = Some(new_id);
        Some(new_id)
    }

    pub fn duplicate_selected(&mut self) -> Option<ObjectId> {
        self.duplicate(self.selected_id?)
    }

    pub fn set_location(&mut self, id: ObjectId, location: [f32; 3]) -> bool {
        if !all_finite(location) {
            return false;
        }
        match self.get_mut(id) {
            Some(obj) => {
                obj.transform.location = location;
                true
            }
            None => false,
        }
    }

    pub fn set_rotation_degrees(&mut self, id: ObjectId, rotation_degrees: [f32; 3]) -> bool {
        if !all_finite(rotation_degrees) {
            return false;
        }
        match self.get_mut(id) {
            Some(obj) => {
                obj.transform.rotation_degrees = rotation_degrees;
                true
            }
            None => false,
        }
    }

    pub fn set_scale(&mut self, id: ObjectId, scale: [f32; 3]) -> bool {
        if !all_finite(scale) {
            return false;
        }
        match self.get_mut(id) {
            Some(obj) => {
                obj.transform.scale = [
                    scale[0].clamp(MIN_SCALE, MAX_SCALE),
                    scale[1].clamp(MIN_SCALE, MAX_SCALE),
                    scale[2].clamp(MIN_SCALE, MAX_SCALE),
                ];
                true
            }
            None => false,
        }
    }

    /// Move an object by a world-space delta. Returns false if the object is
    /// missing or the delta is not finite.
    pub fn translate_by(&mut self, id: ObjectId, delta: [f32; 3]) -> bool {
        if !all_finite(delta) {
            return false;
        }
        let Some(obj) = self.get_mut(id) else {
            return false;
        };
        for i in 0..3 {
            obj.transform.location[i] += delta[i];
        }
        true
    }

    /// Rotate an object around one world axis (0 = X, 1 = Y, 2 = Z) by an
    /// amount in degrees.
    pub fn rotate_by(&mut self, id: ObjectId, axis: usize, degrees: f32) -> bool {
        if !degrees.is_finite() || axis > 2 {
            return false;
        }
        let Some(obj) = self.get_mut(id) else {
            return false;
        };
        obj.transform.rotation_degrees[axis] += degrees;
        true
    }

    /// Multiply one scale component by a factor.
    pub fn scale_by(&mut self, id: ObjectId, axis: usize, factor: f32) -> bool {
        if !factor.is_finite() || factor <= 0.0 || axis > 2 {
            return false;
        }
        let Some(obj) = self.get_mut(id) else {
            return false;
        };
        obj.transform.scale[axis] =
            (obj.transform.scale[axis] * factor).clamp(MIN_SCALE, MAX_SCALE);
        true
    }

    pub fn rename(&mut self, id: ObjectId, new_name: &str) -> bool {
        let trimmed = new_name.trim();
        if trimmed.is_empty() || self.get(id).is_none() {
            return false;
        }
        if self.selected().map(|o| o.id) == Some(id)
            && self.get(id).map(|o| o.name.as_str()) == Some(trimmed)
        {
            return true;
        }
        let unique = {
            // Temporarily ignore this object's own name when uniquifying.
            let own_name = self.get(id).map(|o| o.name.clone());
            if let Some(obj) = self.get_mut(id) {
                obj.name = "\u{0}__renaming__".to_string();
            }
            let name = self.unique_name(trimmed);
            if let Some(obj) = self.get_mut(id) {
                obj.name = own_name.unwrap_or_default();
            }
            name
        };
        match self.get_mut(id) {
            Some(obj) => {
                obj.name = unique;
                true
            }
            None => false,
        }
    }

    pub fn set_material_color(&mut self, id: ObjectId, color: [f32; 4]) -> bool {
        if !color.iter().all(|c| c.is_finite()) {
            return false;
        }
        match self.get_mut(id) {
            Some(obj) => {
                obj.material.color = [
                    color[0].clamp(0.0, 1.0),
                    color[1].clamp(0.0, 1.0),
                    color[2].clamp(0.0, 1.0),
                    color[3].clamp(0.0, 1.0),
                ];
                true
            }
            None => false,
        }
    }

    pub fn set_roughness(&mut self, id: ObjectId, roughness: f32) -> bool {
        if !roughness.is_finite() {
            return false;
        }
        match self.get_mut(id) {
            Some(obj) => {
                obj.material.roughness = roughness.clamp(0.0, 1.0);
                true
            }
            None => false,
        }
    }

    pub fn set_metalness(&mut self, id: ObjectId, metalness: f32) -> bool {
        if !metalness.is_finite() {
            return false;
        }
        match self.get_mut(id) {
            Some(obj) => {
                obj.material.metalness = metalness.clamp(0.0, 1.0);
                true
            }
            None => false,
        }
    }

    /// Repair a freshly loaded scene: clamp/replace invalid values, drop a
    /// dangling selection, and make sure ids and `next_id` are consistent.
    pub fn sanitize(&mut self) {
        let mut seen: Vec<ObjectId> = Vec::new();
        let mut max_id: ObjectId = 0;
        for obj in &mut self.objects {
            if obj.id == 0 || seen.contains(&obj.id) {
                obj.id = max_id + 1;
            }
            seen.push(obj.id);
            max_id = max_id.max(obj.id);
            if obj.name.trim().is_empty() {
                obj.name = obj.kind.base_name().to_string();
            }
            obj.transform.sanitize();
            obj.material.sanitize();
        }
        // Re-uniquify names after any repairs above.
        let mut names: Vec<String> = Vec::new();
        for obj in &mut self.objects {
            if names.contains(&obj.name) {
                let base = obj.name.clone();
                let mut i = 1u32;
                loop {
                    let candidate = format!("{base}.{i:03}");
                    if !names.contains(&candidate) {
                        obj.name = candidate;
                        break;
                    }
                    i += 1;
                }
            }
            names.push(obj.name.clone());
        }
        self.next_id = self.next_id.max(max_id + 1).max(1);
        if let Some(id) = self.selected_id
            && self.get(id).is_none()
        {
            self.selected_id = None;
        }
    }

    pub fn to_json_string(&self) -> Result<String, String> {
        serde_json::to_string_pretty(self).map_err(|e| e.to_string())
    }

    pub fn from_json_str(text: &str) -> Result<Self, String> {
        let mut scene: Scene = serde_json::from_str(text).map_err(|e| e.to_string())?;
        scene.sanitize();
        Ok(scene)
    }

    pub fn save_to_path(&self, path: &str) -> Result<(), String> {
        let path = path.trim();
        if path.is_empty() {
            return Err("empty file path".to_string());
        }
        let mut text = self.to_json_string()?;
        text.push('\n');
        std::fs::write(path, text).map_err(|e| format!("could not write {path}: {e}"))
    }

    pub fn load_from_path(path: &str) -> Result<Self, String> {
        let path = path.trim();
        if path.is_empty() {
            return Err("empty file path".to_string());
        }
        let text =
            std::fs::read_to_string(path).map_err(|e| format!("could not read {path}: {e}"))?;
        Self::from_json_str(&text).map_err(|e| format!("invalid scene in {path}: {e}"))
    }
}

/// `Cube.001` duplicates as another `Cube.002`-style name, not `Cube.001.001`.
fn duplicate_base_name(name: &str) -> String {
    if let Some((stem, suffix)) = name.rsplit_once('.')
        && !stem.is_empty()
        && suffix.len() == 3
        && suffix.chars().all(|c| c.is_ascii_digit())
    {
        return stem.to_string();
    }
    name.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn add_object_spawns_at_origin_selects_and_names_uniquely() {
        let mut scene = Scene::empty();
        let first = scene.add_object(MeshKind::Cube);
        let obj = scene.get(first).unwrap();
        assert_eq!(obj.kind, MeshKind::Cube);
        assert_eq!(obj.name, "Cube");
        assert_eq!(obj.transform.location, [0.0, 1.0, 0.0]);
        assert_eq!(scene.selected_id, Some(first));

        let second = scene.add_object(MeshKind::Cube);
        assert_ne!(first, second);
        assert_eq!(scene.get(second).unwrap().name, "Cube.001");
        assert_eq!(scene.selected_id, Some(second));
        // Second object must not sit exactly inside the first.
        assert_ne!(
            scene.get(second).unwrap().transform.location,
            scene.get(first).unwrap().transform.location
        );
    }

    #[test]
    fn every_kind_can_be_created() {
        let mut scene = Scene::empty();
        for kind in MeshKind::ALL {
            let id = scene.add_object(kind);
            assert_eq!(scene.get(id).unwrap().kind, kind);
            assert_eq!(scene.selected_id, Some(id));
        }
        assert_eq!(scene.len(), MeshKind::ALL.len());
    }

    #[test]
    fn select_unknown_id_fails_and_keeps_selection() {
        let mut scene = Scene::empty();
        let id = scene.add_object(MeshKind::Sphere);
        assert!(!scene.select(9999));
        assert_eq!(scene.selected_id, Some(id));
        scene.deselect();
        assert_eq!(scene.selected(), None);
    }

    #[test]
    fn delete_removes_object_and_clears_selection() {
        let mut scene = Scene::empty();
        let a = scene.add_object(MeshKind::Cube);
        let b = scene.add_object(MeshKind::Cone);
        assert!(scene.delete(a));
        assert_eq!(scene.selected_id, Some(b));
        assert!(scene.delete_selected());
        assert!(scene.is_empty());
        assert_eq!(scene.selected(), None);
        assert!(!scene.delete_selected());
        assert!(!scene.delete(12345));
    }

    #[test]
    fn duplicate_copies_and_offsets_and_selects() {
        let mut scene = Scene::empty();
        let id = scene.add_object(MeshKind::Cylinder);
        assert!(scene.set_location(id, [1.0, 2.0, 3.0]));
        assert!(scene.set_material_color(id, [0.1, 0.2, 0.3, 1.0]));
        let copy_id = scene.duplicate(id).unwrap();
        assert_ne!(copy_id, id);
        let copy = scene.get(copy_id).unwrap();
        assert_eq!(copy.kind, MeshKind::Cylinder);
        assert_eq!(copy.name, "Cylinder.001");
        assert_eq!(copy.transform.location, [2.8, 2.0, 4.8]);
        assert_eq!(copy.material.color, [0.1, 0.2, 0.3, 1.0]);
        assert_eq!(scene.selected_id, Some(copy_id));

        // Duplicating the duplicate continues the numbering sensibly.
        let third = scene.duplicate(copy_id).unwrap();
        assert_eq!(scene.get(third).unwrap().name, "Cylinder.002");
    }

    #[test]
    fn transforms_reject_non_finite_and_clamp_scale() {
        let mut scene = Scene::empty();
        let id = scene.add_object(MeshKind::Cube);
        assert!(!scene.set_location(id, [f32::NAN, 0.0, 0.0]));
        assert!(!scene.set_location(id, [f32::INFINITY, 0.0, 0.0]));
        assert!(!scene.set_location(999, [0.0, 0.0, 0.0]));

        assert!(scene.set_scale(id, [0.0, -5.0, 1e9]));
        let obj = scene.get(id).unwrap();
        assert_eq!(obj.transform.scale[0], MIN_SCALE);
        assert_eq!(obj.transform.scale[1], MIN_SCALE);
        assert_eq!(obj.transform.scale[2], MAX_SCALE);

        assert!(scene.translate_by(id, [0.5, 0.0, -0.25]));
        assert!(scene.rotate_by(id, 1, 45.0));
        assert!(scene.scale_by(id, 1, 2.0));
        assert!(!scene.scale_by(id, 1, 0.0));
        assert!(!scene.rotate_by(id, 7, 10.0));
        let obj = scene.get(id).unwrap();
        assert_eq!(obj.transform.rotation_degrees[1], 45.0);
    }

    #[test]
    fn transform_matrix_moves_points() {
        let mut t = TransformData {
            location: [10.0, 0.0, 0.0],
            ..Default::default()
        };
        let m = t.matrix();
        let p = m.transform_point3(Vec3::new(1.0, 2.0, 3.0));
        assert!((p - Vec3::new(11.0, 2.0, 3.0)).length() < 1e-5);

        // Rotating +90 degrees around Z maps +X to +Y.
        t = TransformData {
            rotation_degrees: [0.0, 0.0, 90.0],
            ..Default::default()
        };
        let p = t.matrix().transform_point3(Vec3::X);
        assert!((p - Vec3::Y).length() < 1e-5, "got {p}");
    }

    #[test]
    fn rename_uniquifies_and_rejects_empty() {
        let mut scene = Scene::empty();
        let a = scene.add_object(MeshKind::Cube);
        let b = scene.add_object(MeshKind::Sphere);
        assert!(scene.rename(b, "Cube"));
        assert_eq!(scene.get(b).unwrap().name, "Cube.001");
        assert!(!scene.rename(a, "   "));
        assert_eq!(scene.get(a).unwrap().name, "Cube");
        assert!(scene.rename(b, "  Hero  "));
        assert_eq!(scene.get(b).unwrap().name, "Hero");
    }

    #[test]
    fn material_setters_clamp() {
        let mut scene = Scene::empty();
        let id = scene.add_object(MeshKind::Torus);
        assert!(scene.set_material_color(id, [2.0, -1.0, 0.5, 1.0]));
        assert!(scene.set_roughness(id, 7.0));
        assert!(scene.set_metalness(id, -3.0));
        let mat = &scene.get(id).unwrap().material;
        assert_eq!(mat.color, [1.0, 0.0, 0.5, 1.0]);
        assert_eq!(mat.roughness, 1.0);
        assert_eq!(mat.metalness, 0.0);
        assert!(!scene.set_roughness(id, f32::NAN));
    }

    #[test]
    fn json_roundtrip_preserves_scene() {
        let mut scene = Scene::empty();
        let id = scene.add_object(MeshKind::Cone);
        assert!(scene.set_location(id, [1.5, 2.5, -3.5]));
        assert!(scene.set_rotation_degrees(id, [10.0, 20.0, 30.0]));
        assert!(scene.set_scale(id, [1.0, 2.0, 0.5]));
        assert!(scene.set_material_color(id, [0.25, 0.5, 0.75, 1.0]));
        assert!(scene.set_roughness(id, 0.3));
        assert!(scene.set_metalness(id, 0.8));
        assert!(scene.rename(id, "My Cone"));

        let json = scene.to_json_string().unwrap();
        assert!(json.contains("My Cone"));
        assert!(json.contains("Cone"));
        let loaded = Scene::from_json_str(&json).unwrap();
        assert_eq!(loaded, scene);
        assert_eq!(loaded.selected_id, Some(id));
    }

    #[test]
    fn json_load_repairs_bad_selection_and_scale() {
        let mut scene = Scene::empty();
        let id = scene.add_object(MeshKind::Cube);
        let mut broken = scene.clone();
        broken.selected_id = Some(4242);
        broken.get_mut(id).unwrap().transform.scale = [0.0, f32::NAN, -2.0];
        let json = serde_json::to_string(&broken).unwrap();
        // NaN serialises as null in JSON, which would fail to parse into f32;
        // emulate a hostile-but-parseable file instead.
        let json = json.replace("null", "0");
        let loaded = Scene::from_json_str(&json).unwrap();
        assert_eq!(loaded.selected_id, None);
        let obj = &loaded.objects[0];
        assert_eq!(obj.transform.scale[0], MIN_SCALE);
        assert_eq!(obj.transform.scale[1], MIN_SCALE);
    }

    #[test]
    fn save_and_load_via_path() {
        let mut scene = Scene::with_demo_objects();
        let extra = scene.add_object(MeshKind::Torus);
        assert!(scene.rename(extra, "Saved Torus"));
        let path =
            std::env::temp_dir().join(format!("renderer-scene-test-{}.json", std::process::id()));
        let path_str = path.to_string_lossy().into_owned();
        scene.save_to_path(&path_str).unwrap();
        let loaded = Scene::load_from_path(&path_str).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(loaded, scene);
        assert!(Scene::load_from_path("/nonexistent/definitely-missing.json").is_err());
    }

    #[test]
    fn demo_scene_has_one_of_each_kind_selected() {
        let scene = Scene::with_demo_objects();
        assert_eq!(scene.len(), 6);
        for kind in MeshKind::ALL {
            assert!(scene.objects.iter().any(|o| o.kind == kind), "{kind:?}");
        }
        assert!(scene.selected().is_some());
    }

    #[test]
    fn transform_mode_cycle_and_shortcuts() {
        assert_eq!(TransformMode::Move.shortcut(), "W");
        assert_eq!(TransformMode::Rotate.shortcut(), "E");
        assert_eq!(TransformMode::Scale.shortcut(), "R");
        assert_eq!(TransformMode::Move.next(), TransformMode::Rotate);
        assert_eq!(TransformMode::Scale.next(), TransformMode::Move);
    }
}
