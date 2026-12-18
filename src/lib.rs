//! Core libraries for the `renderer` 3D editor.
//!
//! The scene model in this crate (`scene`, `mesh`, `camera`, `picking`,
//! `history`) has no GPU or windowing dependencies beyond `glam` math, so it
//! can be unit-tested completely headless. The wgpu/egui application in
//! `render` / `app` / `ui` is a thin shell over this model.

pub mod app;
pub mod camera;
pub mod history;
pub mod mesh;
pub mod picking;
pub mod render;
pub mod scene;
pub mod ui;
