# Renderer — a small 3D scene editor

A Blender-like (very small) 3D creating tool written in Rust. It opens with a
demo scene (cube, sphere, cylinder, cone, torus and plane), and lets you add,
select, move, rotate, scale, recolour, duplicate and delete objects in a real
3D viewport, then save/load the scene as JSON.

![The editor with its demo scene: coloured primitives on a grid, RGB transform gizmo on the selected cube, outliner and inspector panels](docs/screenshot.png)

## Quick start

```sh
cargo run --release        # or: cargo run
cargo test                 # 40 headless tests (scene/camera/picking/mesh/history + workflow)
```

Requirements: a Rust toolchain (edition 2024) and, at runtime, a GPU/Vulkan or
GL driver (wgpu). On Linux you need the usual Winit/Wayland or X11 libraries to
*build* eframe apps in some distros (e.g. `libxkbcommon`, `libwayland`, Mesa);
on Arch with `base-devel` and a desktop session this builds as-is. The GUI
needs a display — the tests do not.

## What works (v1)

- **3D viewport** — perspective camera (45° FOV), orbit/pan/zoom, infinite-feel
  ground grid with red/blue world axes, gradient backdrop, directional +
  hemisphere lighting with specular highlights, 4× MSAA, depth testing.
- **Primitives** — Cube, Sphere, Cylinder, Cone, Plane, Torus, added from the
  top bar. New objects spawn near the origin (centre-out slots so they don't
  exactly overlap) and are auto-selected.
- **Selection** — click objects in the viewport, or in the **Outliner** list
  (left). The selected object gets an orange bounding box, a pulsing rim
  highlight and a transform gizmo.
- **Transforms** — Move / Rotate / Scale tools, three ways:
  - numeric X/Y/Z fields in the **Inspector** (right panel),
  - the coloured axis gizmo in the viewport (drag a handle along its axis),
  - the keyboard (`W`/`E`/`R` tool + arrow/Page keys, see below).
- **Material** — per-object colour picker, roughness and metalness sliders
  (PBR-ish shading: metalness tints the specular and kills diffuse).
- **Editing** — rename objects in the Inspector, Duplicate (offset copy),
  Delete, New scene.
- **Persistence** — Save/Load a scene file (path editable in the top bar,
  default `scene.json`). Files are human-readable JSON; see
  [`scenes/demo.json`](scenes/demo.json) for the format (regenerate it with
  `cargo run --example export_demo > scenes/demo.json`).
- **Undo/Redo** — snapshot history (100 steps). Create, delete, duplicate,
  every transform (one drag = one step), material edits, rename, New and Load
  are all undoable. `Escape` mid-drag cancels the drag.

## Controls

| Action | Input |
|---|---|
| Orbit camera | middle-drag, or Alt+left-drag |
| Pan camera | Shift+middle-drag, or right-drag |
| Zoom | mouse wheel over the viewport |
| Select object | left-click it (viewport or Outliner); click empty space to deselect |
| Move tool | `W` (also `G`) |
| Rotate tool | `E` |
| Scale tool | `R` |
| Cycle tool | `Tab` |
| Transform by keyboard | ←/→ = X −/+, ↑/↓ = Y +/−, PageUp/PageDown = Z +/− (applies to the active tool; hold `Shift` for bigger steps) |
| Frame selection / scene | `F` / `Home` |
| Delete selection | `Delete` or `Backspace` |
| Duplicate selection | `Ctrl+D` or `Shift+D` |
| Undo / Redo | `Ctrl+Z` / `Ctrl+Shift+Z` or `Ctrl+Y` |
| Save / Load / New | `Ctrl+S` / `Ctrl+O` / `Ctrl+N` |
| Cancel drag / deselect | `Escape` |

Keyboard shortcuts are ignored while typing in a text field. There is also a
**Help** window (top bar) with the same list.

## How it's organised

```
src/
  lib.rs      crate root
  main.rs     entry point → app::run()
  app.rs      EditorApp state + all editing actions + pointer/keyboard input
  ui.rs       egui panels (toolbar, outliner, inspector, status bar, viewport)
  render.rs   wgpu viewport callback: pipelines, shaders, per-frame uniforms,
              grid, selection box, gizmo drawing
  scene.rs    document model: Scene / SceneObject / TransformData / Material,
              create/select/transform/delete/duplicate/rename ops, JSON I/O
  mesh.rs     procedural primitive meshes (positions, normals, UVs, indices)
  camera.rs   orbit camera math, view/projection matrices, picking rays
  picking.rs  CPU ray picking (Möller–Trumbore) + gizmo axis math
  history.rs  snapshot undo/redo
tests/
  editor_core.rs  end-to-end create→transform→duplicate→undo→save workflow
examples/
  export_demo.rs  prints the demo scene JSON
scenes/
  demo.json       example scene file (load it from the top bar file field)
```

The model (`scene`, `mesh`, `camera`, `picking`, `history`) has no GPU or
window dependencies, which is why `cargo test` runs fully headless. The GUI
is a thin shell: eframe/egui for panels, a custom wgpu `Callback` for the
3D view (the window is configured with a 32-bit depth buffer and 4× MSAA so
the callback can depth-test and anti-alias against egui's own pass).

Coordinate system: Y-up, right-handed. Rotation is stored as XYZ-Euler
**degrees**. Primitives are centred on their origin with Blender-ish sizes:
2×2×2 cube, radius-1 sphere, radius-1 × height-2 cylinder/cone, 2×2 plane,
torus with major radius 1 / tube 0.35 lying flat. Scale is clamped to
0.01..=1000 per axis.

## Build notes

- Verified on Arch Linux (kernel 7.3, rustc 1.100) with an AMD GPU/Vulkan:
  `cargo test` (40 passed), `cargo build --release` succeeds, and the app was
  smoke-run on Wayland with a screenshot (a headless Xvfb run starts the app
  but its screenshot is black with software rendering — use a real display
  or a GPU to see it).
- Stack: `eframe`/`egui` 0.38 + `wgpu` (via `egui-wgpu`), `glam`, `serde`.
- CI (`.github/workflows/ci.yml`) runs `cargo test` + a debug build on
  Ubuntu; the release build is verified locally as noted above.

## Limitations / next steps

- Single viewport, one object selection at a time (no multi-select, no
  parent/child hierarchy beyond the flat outliner list).
- No mesh editing, sculpting, UV/texture editing, lights or shadows as
  scene objects (the sun direction is fixed in the shader), no animation.
- Material alpha is stored but rendering is opaque; the plane is single-sided
  lighting-wise (visible from both sides).
- Gizmo rotation handles use tangential screen-space dragging (good enough
  for v1); there is no free-rotate trackball or view-aligned gizmo mode.
- Save/Load use a typed path (no native file dialog yet); a load replaces
  the current scene (undoable, but keep backups of files you care about).
- Per-frame uniform buffers are allocated per object (fine for hundreds of
  objects; a dynamic-offset uniform pool would be the next optimisation).
- Windows/macOS are untested; Linux/Wayland and X11(Winit) are the target.

Ideas for v2: file dialogs, multi-select + box select, parent objects,
additional primitives (icosphere, UV sphere options), a real light/shadow
setup, snapping, and splitting the workspace into selectable view types.
