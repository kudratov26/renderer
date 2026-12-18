//! CPU ray picking against scene objects, plus the math for dragging the
//! transform gizmo. Everything here is pure math over [`crate::scene`], so
//! viewport selection logic is testable without a GPU.

use crate::camera::Ray;
use crate::mesh;
use crate::scene::{ObjectId, Scene, TransformData};
use glam::{Vec3, Vec4};

const EPS: f32 = 1e-6;

/// Möller–Trumbore ray/triangle intersection. Returns the ray parameter
/// `t` (in units of the ray direction) or `None` on a miss.
pub fn ray_triangle(origin: Vec3, direction: Vec3, v0: Vec3, v1: Vec3, v2: Vec3) -> Option<f32> {
    let edge1 = v1 - v0;
    let edge2 = v2 - v0;
    let p_vec = direction.cross(edge2);
    let determinant = edge1.dot(p_vec);
    if determinant.abs() < EPS {
        return None; // ray parallel to the triangle
    }
    let inv_det = 1.0 / determinant;
    let t_vec = origin - v0;
    let u = t_vec.dot(p_vec) * inv_det;
    if u < 0.0 || u > 1.0 {
        return None;
    }
    let q_vec = t_vec.cross(edge1);
    let v = direction.dot(q_vec) * inv_det;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = edge2.dot(q_vec) * inv_det;
    if t > 1e-4 { Some(t) } else { None }
}

/// Ray parameter of the closest hit against one mesh placed by `transform`,
/// or `None`. The ray is transformed into local space, so `t` is measured
/// along the original world ray (comparable across objects).
pub fn ray_hit_transform(
    ray: &Ray,
    transform: &TransformData,
    positions: &[[f32; 3]],
    indices: &[u32],
) -> Option<f32> {
    let inverse = transform.matrix().inverse();
    let local_origin = inverse.transform_point3(ray.origin);
    let local_direction = inverse.transform_point3(ray.origin + ray.direction) - local_origin;
    if local_direction.length_squared() < EPS {
        return None;
    }
    let mut best: Option<f32> = None;
    for tri in indices.as_chunks::<3>().0 {
        let v0 = Vec3::from(positions[tri[0] as usize]);
        let v1 = Vec3::from(positions[tri[1] as usize]);
        let v2 = Vec3::from(positions[tri[2] as usize]);
        if let Some(t) = ray_triangle(local_origin, local_direction, v0, v1, v2)
            && best.is_none_or(|b| t < b)
        {
            best = Some(t);
        }
    }
    best
}

/// Pick the nearest object hit by `ray`. Returns `(object id, distance)`.
pub fn pick_object(scene: &Scene, ray: &Ray) -> Option<(ObjectId, f32)> {
    let mut best: Option<(ObjectId, f32)> = None;
    for object in &scene.objects {
        let mesh = mesh::generate(object.kind);
        if let Some(t) = ray_hit_transform(ray, &object.transform, &mesh.positions, &mesh.indices) {
            // t is parametrised along a unit world direction, so for our
            // purposes it *is* the distance.
            if best.is_none_or(|(_, d)| t < d) {
                best = Some((object.id, t));
            }
        }
    }
    best
}

/// Closest-point-between-two-lines solver: a ray (`ray_origin`,
/// `ray_direction`) and an infinite axis line (`line_origin`,
/// `line_direction`, assumed normalised).
///
/// Returns `(axis_parameter, ray_distance, separation)` where
/// `axis_parameter` is the signed distance of the closest axis point from
/// `line_origin`, `ray_distance` is the parameter along the ray, and
/// `separation` is the distance between the two closest points.
pub fn closest_on_axis(
    ray_origin: Vec3,
    ray_direction: Vec3,
    line_origin: Vec3,
    line_direction: Vec3,
) -> (f32, f32, f32) {
    let d1 = ray_direction.normalize_or_zero();
    let d2 = line_direction.normalize_or_zero();
    let r = ray_origin - line_origin;
    let a = d1.dot(d1);
    let e = d2.dot(d2);
    let f = d2.dot(r);
    let c = d1.dot(r);
    let b = d1.dot(d2);
    let denom = a * e - b * b;
    let (s_axis, s_ray) = if denom.abs() < EPS {
        // (Nearly) parallel: project the line origin onto the ray.
        (-f / e.max(EPS), 0.0)
    } else {
        ((a * f - c * b) / denom, (b * f - c * e) / denom)
    };
    let axis_point = line_origin + d2 * s_axis;
    let ray_point = ray_origin + d1 * s_ray;
    (s_axis, s_ray, (axis_point - ray_point).length())
}

/// Value of the gizmo drag parameter for a ray: how far along `axis_dir`
/// (through `centre`) the ray passes closest. Used to convert mouse motion
/// into move/rotate/scale deltas.
pub fn gizmo_axis_parameter(ray: &Ray, centre: Vec3, axis_dir: Vec3) -> f32 {
    closest_on_axis(ray.origin, ray.direction, centre, axis_dir).0
}

/// Which gizmo axis (0 = X, 1 = Y, 2 = Z) a ray grabs, if any.
///
/// An axis is grabbable when the ray passes within `pick_radius` of the
/// axis segment `[0, axis_length]` (a small overshoot past the handle is
/// allowed). Among grabbable axes the one the ray passes closest to wins.
pub fn gizmo_axis_hit(
    ray: &Ray,
    centre: Vec3,
    axis_length: f32,
    pick_radius: f32,
) -> Option<usize> {
    let mut best: Option<(usize, f32)> = None;
    for axis in 0..3 {
        let dir = TransformData::axis(axis);
        let (param, ray_t, separation) = closest_on_axis(ray.origin, ray.direction, centre, dir);
        if ray_t <= 0.0 {
            continue;
        }
        if param < -axis_length * 0.15 || param > axis_length * 1.2 {
            continue;
        }
        if separation <= pick_radius && best.is_none_or(|(_, s)| separation < s) {
            best = Some((axis, separation));
        }
    }
    best.map(|(axis, _)| axis)
}

/// World-space corners of an object's local bounds, for drawing its
/// selection box. Untransformed local corners are transformed back out by
/// the caller via the object matrix if needed; here we return world
/// corners directly given the transform and local bounds.
pub fn world_bbox_corners(
    transform: &TransformData,
    bounds_min: [f32; 3],
    bounds_max: [f32; 3],
) -> [Vec3; 8] {
    let matrix = transform.matrix();
    let mut corners = [Vec3::ZERO; 8];
    let mut i = 0;
    for &x in &[bounds_min[0], bounds_max[0]] {
        for &y in &[bounds_min[1], bounds_max[1]] {
            for &z in &[bounds_min[2], bounds_max[2]] {
                corners[i] = matrix.transform_point3(Vec3::new(x, y, z));
                i += 1;
            }
        }
    }
    corners
}

/// The 12 edges of a bounding box, as pairs of corner indices matching
/// [`world_bbox_corners`] ordering (x outer, then y, then z inner).
pub const BBOX_EDGES: [(usize, usize); 12] = [
    (0, 1),
    (2, 3),
    (4, 5),
    (6, 7), // x = min, varying ... (edges along z)
    (0, 2),
    (1, 3),
    (4, 6),
    (5, 7), // edges along y
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7), // edges along x
];

/// Transform a world point by `matrix` (helper used in tests).
pub fn transform_point(matrix: glam::Mat4, p: Vec3) -> Vec3 {
    matrix.mul_vec4(Vec4::from((p, 1.0))).truncate()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::{MeshKind, TransformData};

    fn ray(origin: Vec3, direction: Vec3) -> Ray {
        Ray {
            origin,
            direction: direction.normalize(),
        }
    }

    #[test]
    fn ray_triangle_hits_and_misses() {
        let (v0, v1, v2) = (
            Vec3::new(-1.0, -1.0, 0.0),
            Vec3::new(1.0, -1.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        );
        let hit = ray_triangle(Vec3::new(0.0, 0.0, 5.0), Vec3::NEG_Z, v0, v1, v2);
        assert_eq!(hit, Some(5.0));
        // Beside the triangle.
        assert_eq!(
            ray_triangle(Vec3::new(3.0, 0.0, 5.0), Vec3::NEG_Z, v0, v1, v2),
            None
        );
        // Behind the ray origin.
        assert_eq!(
            ray_triangle(Vec3::new(0.0, 0.0, -5.0), Vec3::NEG_Z, v0, v1, v2),
            None
        );
        // Parallel.
        assert_eq!(
            ray_triangle(Vec3::new(0.0, 0.0, 5.0), Vec3::X, v0, v1, v2),
            None
        );
    }

    #[test]
    fn picks_cube_front_face_at_expected_distance() {
        let mut scene = Scene::empty();
        let id = scene.add_object(MeshKind::Cube); // at (0,1,0), half-extent 1
        let r = ray(Vec3::new(0.0, 1.0, 6.0), Vec3::NEG_Z);
        let (picked, dist) = pick_object(&scene, &r).unwrap();
        assert_eq!(picked, id);
        // Front face at z = 1, ray starts at z = 6.
        assert!((dist - 5.0).abs() < 1e-4, "dist {dist}");

        // A ray aimed away misses everything.
        let miss = ray(Vec3::new(0.0, 5.0, 6.0), Vec3::NEG_Z);
        assert_eq!(pick_object(&scene, &miss), None);
    }

    #[test]
    fn picks_nearest_of_overlapping_objects() {
        let mut scene = Scene::empty();
        let near = scene.add_object(MeshKind::Sphere);
        assert!(scene.set_location(near, [0.0, 1.0, 2.0]));
        let far = scene.add_object(MeshKind::Cube);
        assert!(scene.set_location(far, [0.0, 1.0, -3.0]));
        let r = ray(Vec3::new(0.0, 1.0, 8.0), Vec3::NEG_Z);
        let (picked, _) = pick_object(&scene, &r).unwrap();
        assert_eq!(picked, near);
    }

    #[test]
    fn picking_respects_transforms() {
        let mut scene = Scene::empty();
        let id = scene.add_object(MeshKind::Cube);
        // Move the cube far to the side and scale it up.
        assert!(scene.set_location(id, [10.0, 1.0, 0.0]));
        assert!(scene.set_scale(id, [2.0, 2.0, 2.0]));
        let hit = ray(Vec3::new(10.0, 1.0, 6.0), Vec3::NEG_Z);
        assert_eq!(pick_object(&scene, &hit).map(|(i, _)| i), Some(id));
        let miss = ray(Vec3::new(0.0, 1.0, 6.0), Vec3::NEG_Z);
        assert_eq!(pick_object(&scene, &miss), None);
    }

    #[test]
    fn picking_plane_from_above() {
        let mut scene = Scene::empty();
        let id = scene.add_object(MeshKind::Plane);
        assert!(scene.set_location(id, [0.0, 0.0, 0.0]));
        let r = ray(Vec3::new(0.5, 5.0, 0.5), Vec3::NEG_Y);
        let hit = pick_object(&scene, &r).unwrap();
        assert_eq!(hit.0, id);
        assert!((hit.1 - 5.0).abs() < 1e-4);
    }

    #[test]
    fn gizmo_axis_parameter_tracks_motion_along_axis() {
        let centre = Vec3::ZERO;
        // Ray pointing -Z at x=2 passes the X axis at parameter 2.
        let r = ray(Vec3::new(2.0, 0.0, 5.0), Vec3::NEG_Z);
        assert!((gizmo_axis_parameter(&r, centre, Vec3::X) - 2.0).abs() < 1e-4);
        // Moving the ray to x=3.5 moves the parameter accordingly.
        let r2 = ray(Vec3::new(3.5, 0.0, 5.0), Vec3::NEG_Z);
        assert!((gizmo_axis_parameter(&r2, centre, Vec3::X) - 3.5).abs() < 1e-4);
    }

    #[test]
    fn gizmo_hit_only_within_radius_and_length() {
        let centre = Vec3::new(0.0, 1.0, 0.0);
        // Passes just beside the +X axis, around its middle.
        let hit_ray = ray(Vec3::new(1.0, 1.05, 4.0), Vec3::NEG_Z);
        assert_eq!(gizmo_axis_hit(&hit_ray, centre, 2.0, 0.25), Some(0));
        // Passes well away from every axis.
        let miss_ray = ray(Vec3::new(1.0, 3.0, 4.0), Vec3::NEG_Z);
        assert_eq!(gizmo_axis_hit(&miss_ray, centre, 2.0, 0.25), None);
        // Passes beside the X axis extension but beyond its handle.
        let beyond = ray(Vec3::new(5.0, 1.0, 4.0), Vec3::NEG_Z);
        assert_eq!(gizmo_axis_hit(&beyond, centre, 2.0, 0.25), None);
    }

    #[test]
    fn bbox_corners_transform_to_world() {
        let t = TransformData {
            location: [10.0, 0.0, 0.0],
            ..Default::default()
        };
        let corners = world_bbox_corners(&t, [-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]);
        for c in corners {
            assert!(c.x >= 9.0 && c.x <= 11.0, "{c}");
        }
        assert_eq!(BBOX_EDGES.len(), 12);
    }
}
