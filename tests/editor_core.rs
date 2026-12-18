//! End-to-end workflow test over the public core API: create, select,
//! transform (move/rotate/scale), recolour, duplicate, undo/redo, delete,
//! and JSON persistence — the same operations the UI drives.

use glam::{Vec2, Vec3};
use renderer::camera::{OrbitCamera, Ray};
use renderer::history::History;
use renderer::picking;
use renderer::scene::{MeshKind, Scene};

#[test]
fn full_editing_workflow() {
    let mut history = History::default();
    let mut scene = Scene::empty();

    // Create every primitive kind; each new object becomes the selection.
    let mut ids = Vec::new();
    for kind in MeshKind::ALL {
        history.push(scene.clone());
        let id = scene.add_object(kind);
        ids.push(id);
        assert_eq!(scene.selected_id, Some(id));
    }
    assert_eq!(scene.len(), 6);

    // Re-select the first object and transform it every way.
    let cube = ids[0];
    scene.select(cube);
    history.push(scene.clone());
    assert!(scene.translate_by(cube, [1.0, 0.5, -2.0]));
    assert!(scene.rotate_by(cube, 1, 30.0));
    assert!(scene.scale_by(cube, 0, 1.5));
    assert!(scene.set_material_color(cube, [0.2, 0.4, 0.6, 1.0]));
    assert!(scene.set_roughness(cube, 0.25));
    assert!(scene.set_metalness(cube, 0.9));

    let obj = scene.get(cube).unwrap();
    assert_eq!(obj.transform.rotation_degrees[1], 30.0);
    assert_eq!(obj.transform.scale[0], 1.5);
    assert_eq!(obj.material.roughness, 0.25);
    assert_eq!(obj.material.metalness, 0.9);

    // Duplicate: new id, offset position, becomes selected.
    history.push(scene.clone());
    let copy = scene.duplicate_selected().unwrap();
    assert_ne!(copy, cube);
    assert_eq!(scene.selected_id, Some(copy));
    assert_eq!(scene.len(), 7);

    // Undo the duplication, then redo it.
    scene = history.undo(&scene).unwrap();
    assert_eq!(scene.len(), 6);
    scene = history.redo(&scene).unwrap();
    assert_eq!(scene.len(), 7);

    // Delete the copy; selection must clear, undo must restore it.
    history.push(scene.clone());
    assert!(scene.delete(copy));
    assert_eq!(scene.selected(), None);
    assert_eq!(scene.len(), 6);
    scene = history.undo(&scene).unwrap();
    assert_eq!(scene.len(), 7);

    // Persistence round-trip through JSON text.
    let json = scene.to_json_string().unwrap();
    let loaded = Scene::from_json_str(&json).unwrap();
    assert_eq!(loaded, scene);

    // Camera + picking over the persisted scene: the centre ray of a
    // camera aimed at the (moved/rotated/scaled) cube must pick that cube.
    let cube_loc = Vec3::from(loaded.get(cube).unwrap().transform.location);
    let mut camera = OrbitCamera::default();
    camera.frame_point(cube_loc, 3.0, 800.0 / 600.0);
    let ray: Ray = camera.ray_through_pixel(Vec2::new(400.0, 300.0), Vec2::new(800.0, 600.0));
    let hit = picking::pick_object(&loaded, &ray);
    // The duplicate sits between this camera and the cube, so it is the
    // nearest hit along the centre ray.
    assert_eq!(
        hit.map(|(id, _)| id),
        Some(copy),
        "centre ray should pick the nearer duplicate"
    );

    // Gizmo math: dragging along +X increases the axis parameter.
    let p1 = picking::gizmo_axis_parameter(
        &Ray {
            origin: Vec3::new(1.0, 0.0, 5.0),
            direction: Vec3::NEG_Z,
        },
        Vec3::ZERO,
        Vec3::X,
    );
    let p2 = picking::gizmo_axis_parameter(
        &Ray {
            origin: Vec3::new(2.5, 0.0, 5.0),
            direction: Vec3::NEG_Z,
        },
        Vec3::ZERO,
        Vec3::X,
    );
    assert!(p2 > p1);
}
