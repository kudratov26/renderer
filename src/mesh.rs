//! Procedural primitive meshes.
//!
//! Each generator produces a centred mesh (local origin at the object
//! centre) with positions, normals, UVs and an indexed triangle list.
//! Sizes follow familiar editor defaults: a 2x2x2 cube, radius-1 sphere,
//! radius-1/height-2 cylinder and cone, a 2x2 ground plane and a torus
//! with major radius 1 and tube radius 0.35 lying flat (around +Y).

use crate::scene::MeshKind;
use glam::Vec3;

#[derive(Clone, Debug, Default)]
pub struct MeshData {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
}

impl MeshData {
    pub fn bounds_min(&self) -> [f32; 3] {
        self.bounds().0
    }

    pub fn bounds_max(&self) -> [f32; 3] {
        self.bounds().1
    }

    pub fn bounds(&self) -> ([f32; 3], [f32; 3]) {
        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        for p in &self.positions {
            for i in 0..3 {
                min[i] = min[i].min(p[i]);
                max[i] = max[i].max(p[i]);
            }
        }
        if self.positions.is_empty() {
            min = [0.0; 3];
            max = [0.0; 3];
        }
        (min, max)
    }

    fn vertex(&mut self, pos: Vec3, normal: Vec3, uv: [f32; 2]) -> u32 {
        self.positions.push(pos.to_array());
        self.normals.push(normal.to_array());
        self.uvs.push(uv);
        (self.positions.len() - 1) as u32
    }

    fn tri(&mut self, a: u32, b: u32, c: u32) {
        self.indices.extend([a, b, c]);
    }

    fn quad(&mut self, a: u32, b: u32, c: u32, d: u32) {
        self.tri(a, b, c);
        self.tri(a, c, d);
    }
}

pub fn generate(kind: MeshKind) -> MeshData {
    match kind {
        MeshKind::Cube => cube(),
        MeshKind::Sphere => sphere(),
        MeshKind::Cylinder => cylinder(),
        MeshKind::Cone => cone(),
        MeshKind::Plane => plane(),
        MeshKind::Torus => torus(),
    }
}

fn cube() -> MeshData {
    // (normal, u, v) with u x v = normal, half-extent 1.
    let faces: [(Vec3, Vec3, Vec3); 6] = [
        (Vec3::X, Vec3::new(0.0, 0.0, -1.0), Vec3::Y),
        (Vec3::NEG_X, Vec3::Z, Vec3::Y),
        (Vec3::Y, Vec3::X, Vec3::new(0.0, 0.0, -1.0)),
        (Vec3::NEG_Y, Vec3::X, Vec3::Z),
        (Vec3::Z, Vec3::X, Vec3::Y),
        (Vec3::NEG_Z, Vec3::new(-1.0, 0.0, 0.0), Vec3::Y),
    ];
    let mut mesh = MeshData::default();
    for (normal, u, v) in faces {
        let corners = [
            (-u - v, [0.0, 0.0]),
            (u - v, [1.0, 0.0]),
            (u + v, [1.0, 1.0]),
            (-u + v, [0.0, 1.0]),
        ];
        let mut ids = [0u32; 4];
        for (i, (offset, uv)) in corners.iter().enumerate() {
            ids[i] = mesh.vertex(normal + *offset, normal, *uv);
        }
        mesh.quad(ids[0], ids[1], ids[2], ids[3]);
    }
    mesh
}

fn sphere() -> MeshData {
    let width = 32usize;
    let height = 20usize; // bands between the poles
    let radius = 1.0f32;
    let mut mesh = MeshData::default();

    let top = mesh.vertex(Vec3::Y * radius, Vec3::Y, [0.5, 1.0]);
    let mut rings: Vec<Vec<u32>> = Vec::new();
    for i in 1..height {
        let phi = std::f32::consts::PI * i as f32 / height as f32;
        let mut ring = Vec::new();
        for j in 0..=width {
            let theta = 2.0 * std::f32::consts::PI * j as f32 / width as f32;
            let dir = Vec3::new(phi.sin() * theta.cos(), phi.cos(), phi.sin() * theta.sin());
            ring.push(mesh.vertex(
                dir * radius,
                dir,
                [j as f32 / width as f32, 1.0 - i as f32 / height as f32],
            ));
        }
        rings.push(ring);
    }
    let bottom = mesh.vertex(Vec3::NEG_Y * radius, Vec3::NEG_Y, [0.5, 0.0]);

    // Top fan: (top, ring0[j+1], ring0[j]) faces outward/up.
    for j in 0..width {
        mesh.tri(top, rings[0][j + 1], rings[0][j]);
    }
    // Middle bands.
    for band in 0..rings.len() - 1 {
        for j in 0..width {
            let a = rings[band][j];
            let b = rings[band][j + 1];
            let c = rings[band + 1][j + 1];
            let d = rings[band + 1][j];
            mesh.quad(a, b, c, d);
        }
    }
    // Bottom fan.
    let last = rings.len() - 1;
    for j in 0..width {
        mesh.tri(bottom, rings[last][j], rings[last][j + 1]);
    }
    mesh
}

fn cylinder() -> MeshData {
    let segments = 32usize;
    let radius = 1.0f32;
    let half_height = 1.0f32;
    let mut mesh = MeshData::default();

    let ring_point = |theta: f32, y: f32| Vec3::new(radius * theta.cos(), y, radius * theta.sin());

    // Side (smooth radial normals), duplicated seam at j == segments.
    let mut top_ring = Vec::new();
    let mut bottom_ring = Vec::new();
    for j in 0..=segments {
        let theta = 2.0 * std::f32::consts::PI * j as f32 / segments as f32;
        let n = Vec3::new(theta.cos(), 0.0, theta.sin());
        let uv_u = j as f32 / segments as f32;
        top_ring.push(mesh.vertex(ring_point(theta, half_height), n, [uv_u, 1.0]));
        bottom_ring.push(mesh.vertex(ring_point(theta, -half_height), n, [uv_u, 0.0]));
    }
    for j in 0..segments {
        mesh.quad(
            top_ring[j],
            top_ring[j + 1],
            bottom_ring[j + 1],
            bottom_ring[j],
        );
    }

    // Top cap (+Y): centre fan, reversed winding.
    let top_centre = mesh.vertex(Vec3::new(0.0, half_height, 0.0), Vec3::Y, [0.5, 0.5]);
    let mut cap_top = Vec::new();
    for j in 0..=segments {
        let theta = 2.0 * std::f32::consts::PI * j as f32 / segments as f32;
        let p = ring_point(theta, half_height);
        cap_top.push(mesh.vertex(p, Vec3::Y, [p.x * 0.5 + 0.5, p.z * 0.5 + 0.5]));
    }
    for j in 0..segments {
        mesh.tri(top_centre, cap_top[j + 1], cap_top[j]);
    }

    // Bottom cap (-Y).
    let bottom_centre = mesh.vertex(Vec3::new(0.0, -half_height, 0.0), Vec3::NEG_Y, [0.5, 0.5]);
    let mut cap_bottom = Vec::new();
    for j in 0..=segments {
        let theta = 2.0 * std::f32::consts::PI * j as f32 / segments as f32;
        let p = ring_point(theta, -half_height);
        cap_bottom.push(mesh.vertex(p, Vec3::NEG_Y, [p.x * 0.5 + 0.5, p.z * 0.5 + 0.5]));
    }
    for j in 0..segments {
        mesh.tri(bottom_centre, cap_bottom[j], cap_bottom[j + 1]);
    }
    mesh
}

fn cone() -> MeshData {
    let segments = 32usize;
    let radius = 1.0f32;
    let base_y = -1.0f32;
    let apex_y = 1.0f32;
    let height = apex_y - base_y;
    let mut mesh = MeshData::default();

    let base_point = |theta: f32| Vec3::new(radius * theta.cos(), base_y, radius * theta.sin());
    // Slant normal: tilts up by an amount that grows with the cone's steepness.
    let slant_normal =
        |theta: f32| Vec3::new(height * theta.cos(), radius, height * theta.sin()).normalize();

    // Side fan with a duplicated apex per segment for smooth-ish normals.
    for j in 0..segments {
        let t0 = 2.0 * std::f32::consts::PI * j as f32 / segments as f32;
        let t1 = 2.0 * std::f32::consts::PI * (j + 1) as f32 / segments as f32;
        let b0 = mesh.vertex(
            base_point(t0),
            slant_normal(t0),
            [j as f32 / segments as f32, 0.0],
        );
        let b1 = mesh.vertex(
            base_point(t1),
            slant_normal(t1),
            [(j + 1) as f32 / segments as f32, 0.0],
        );
        let apex = mesh.vertex(
            Vec3::new(0.0, apex_y, 0.0),
            slant_normal(t0),
            [j as f32 / segments as f32, 1.0],
        );
        mesh.tri(b0, apex, b1);
    }

    // Base cap (-Y), like the cylinder bottom.
    let centre = mesh.vertex(Vec3::new(0.0, base_y, 0.0), Vec3::NEG_Y, [0.5, 0.5]);
    let mut cap = Vec::new();
    for j in 0..=segments {
        let theta = 2.0 * std::f32::consts::PI * j as f32 / segments as f32;
        let p = base_point(theta);
        cap.push(mesh.vertex(p, Vec3::NEG_Y, [p.x * 0.5 + 0.5, p.z * 0.5 + 0.5]));
    }
    for j in 0..segments {
        mesh.tri(centre, cap[j], cap[j + 1]);
    }
    mesh
}

fn plane() -> MeshData {
    let mut mesh = MeshData::default();
    // Normal +Y, corners ordered so u=(+X), v=(-Z) gives u x v = +Y.
    let corners: [(Vec3, [f32; 2]); 4] = [
        (Vec3::new(-1.0, 0.0, 1.0), [0.0, 0.0]),
        (Vec3::new(1.0, 0.0, 1.0), [1.0, 0.0]),
        (Vec3::new(1.0, 0.0, -1.0), [1.0, 1.0]),
        (Vec3::new(-1.0, 0.0, -1.0), [0.0, 1.0]),
    ];
    let mut ids = [0u32; 4];
    for (i, (pos, uv)) in corners.iter().enumerate() {
        ids[i] = mesh.vertex(*pos, Vec3::Y, *uv);
    }
    mesh.quad(ids[0], ids[1], ids[2], ids[3]);
    mesh
}

fn torus() -> MeshData {
    let major_segments = 40usize;
    let minor_segments = 20usize;
    let major_radius = 1.0f32;
    let minor_radius = 0.35f32;
    let mut mesh = MeshData::default();

    let mut rows: Vec<Vec<u32>> = Vec::new();
    for i in 0..=major_segments {
        let theta = 2.0 * std::f32::consts::PI * i as f32 / major_segments as f32;
        let radial = Vec3::new(theta.cos(), 0.0, theta.sin());
        let centre = radial * major_radius;
        let mut row = Vec::new();
        for j in 0..=minor_segments {
            let phi = 2.0 * std::f32::consts::PI * j as f32 / minor_segments as f32;
            let offset_dir = radial * phi.cos() + Vec3::Y * phi.sin();
            let pos = centre + offset_dir * minor_radius;
            row.push(mesh.vertex(
                pos,
                offset_dir,
                [
                    i as f32 / major_segments as f32,
                    j as f32 / minor_segments as f32,
                ],
            ));
        }
        rows.push(row);
    }
    for i in 0..major_segments {
        for j in 0..minor_segments {
            let a = rows[i][j];
            let b = rows[i + 1][j]; // theta+
            let c = rows[i + 1][j + 1];
            let d = rows[i][j + 1]; // phi+
            mesh.tri(a, d, c);
            mesh.tri(a, c, b);
        }
    }
    mesh
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_mesh(kind: MeshKind) -> MeshData {
        let mesh = generate(kind);
        assert!(!mesh.positions.is_empty(), "{kind:?} has no vertices");
        assert_eq!(mesh.positions.len(), mesh.normals.len(), "{kind:?}");
        assert_eq!(mesh.positions.len(), mesh.uvs.len(), "{kind:?}");
        assert!(!mesh.indices.is_empty(), "{kind:?} has no indices");
        assert_eq!(mesh.indices.len() % 3, 0, "{kind:?} index count");
        let n = mesh.positions.len() as u32;
        assert!(mesh.indices.iter().all(|&i| i < n), "{kind:?} index range");
        for (i, normal) in mesh.normals.iter().enumerate() {
            let len = Vec3::from(*normal).length();
            assert!((len - 1.0).abs() < 1e-4, "{kind:?} normal {i} len {len}");
        }
        mesh
    }

    #[test]
    fn all_kinds_are_well_formed() {
        for kind in MeshKind::ALL {
            check_mesh(kind);
        }
    }

    #[test]
    fn bounds_match_expected_sizes() {
        let cube = generate(MeshKind::Cube);
        assert_eq!(cube.bounds_min(), [-1.0, -1.0, -1.0]);
        assert_eq!(cube.bounds_max(), [1.0, 1.0, 1.0]);

        let sphere = generate(MeshKind::Sphere);
        let (min, max) = sphere.bounds();
        for i in 0..3 {
            assert!((min[i] + 1.0).abs() < 1e-3, "sphere min[{i}]={}", min[i]);
            assert!((max[i] - 1.0).abs() < 1e-3, "sphere max[{i}]={}", max[i]);
        }

        let cyl = generate(MeshKind::Cylinder);
        assert!((cyl.bounds_min()[1] + 1.0).abs() < 1e-6);
        assert!((cyl.bounds_max()[1] - 1.0).abs() < 1e-6);

        let cone = generate(MeshKind::Cone);
        assert!((cone.bounds_max()[1] - 1.0).abs() < 1e-6, "cone apex");
        assert!((cone.bounds_min()[1] + 1.0).abs() < 1e-6, "cone base");

        let plane = generate(MeshKind::Plane);
        assert_eq!(plane.bounds_min(), [-1.0, 0.0, -1.0]);
        assert_eq!(plane.bounds_max(), [1.0, 0.0, 1.0]);

        let torus = generate(MeshKind::Torus);
        let (min, max) = torus.bounds();
        let expected = 1.0 + 0.35;
        assert!((max[0] - expected).abs() < 1e-3, "torus max x {}", max[0]);
        assert!((min[0] + expected).abs() < 1e-3, "torus min x {}", min[0]);
        assert!((max[1] - 0.35).abs() < 1e-3, "torus max y {}", max[1]);
        assert!((min[1] + 0.35).abs() < 1e-3, "torus min y {}", min[1]);
    }

    #[test]
    fn triangles_face_outward_for_closed_kinds() {
        // For every triangle of a closed, centred mesh, the geometric normal
        // should broadly agree with the vertex normals (dot > 0) — this
        // catches inverted winding orders.
        for kind in [
            MeshKind::Cube,
            MeshKind::Sphere,
            MeshKind::Cylinder,
            MeshKind::Cone,
            MeshKind::Torus,
        ] {
            let mesh = generate(kind);
            let mut checked = 0usize;
            for tri in mesh.indices.as_chunks::<3>().0 {
                let p: [Vec3; 3] =
                    std::array::from_fn(|i| Vec3::from(mesh.positions[tri[i] as usize]));
                let n: [Vec3; 3] =
                    std::array::from_fn(|i| Vec3::from(mesh.normals[tri[i] as usize]));
                let geom = (p[1] - p[0]).cross(p[2] - p[0]);
                if geom.length_squared() < 1e-12 {
                    continue;
                }
                let avg_normal = (n[0] + n[1] + n[2]) / 3.0;
                let dot = geom.normalize().dot(avg_normal);
                assert!(
                    dot > 0.3,
                    "{kind:?} triangle {:?} faces inward (dot {dot})",
                    tri
                );
                checked += 1;
            }
            assert!(checked > 10, "{kind:?} checked {checked} triangles");
        }
    }
}
