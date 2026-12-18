//! Orbit camera math: view/projection matrices, orbiting/panning/zooming,
//! and picking rays through the viewport. Pure `glam` math, no GPU code.

use glam::{Mat4, Vec2, Vec3, Vec4};

pub const MIN_DISTANCE: f32 = 0.5;
pub const MAX_DISTANCE: f32 = 500.0;
const MAX_PITCH: f32 = 1.45; // ~83 degrees, avoids the poles

/// A world-space ray: `origin + t * direction`, direction normalised.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ray {
    pub origin: Vec3,
    pub direction: Vec3,
}

impl Ray {
    pub fn point_at(&self, t: f32) -> Vec3 {
        self.origin + self.direction * t
    }
}

/// Perspective orbit camera (target + spherical offset), Y-up world.
#[derive(Clone, Debug)]
pub struct OrbitCamera {
    pub target: Vec3,
    /// Azimuth around Y, radians.
    pub yaw: f32,
    /// Elevation above the XZ plane, radians, clamped to ±MAX_PITCH.
    pub pitch: f32,
    pub distance: f32,
    /// Vertical field of view in degrees.
    pub fov_y_degrees: f32,
    pub near: f32,
    pub far: f32,
}

impl Default for OrbitCamera {
    fn default() -> Self {
        Self {
            target: Vec3::ZERO,
            yaw: 0.75,
            pitch: 0.55,
            distance: 11.0,
            fov_y_degrees: 45.0,
            near: 0.1,
            far: 1000.0,
        }
    }
}

impl OrbitCamera {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn eye(&self) -> Vec3 {
        let offset = Vec3::new(
            self.pitch.cos() * self.yaw.sin(),
            self.pitch.sin(),
            self.pitch.cos() * self.yaw.cos(),
        ) * self.distance;
        self.target + offset
    }

    pub fn forward(&self) -> Vec3 {
        (self.target - self.eye()).normalize()
    }

    /// Camera-right in world space. Falls back gracefully near the poles.
    pub fn right(&self) -> Vec3 {
        let forward = self.forward();
        let right = forward.cross(Vec3::Y);
        if right.length_squared() < 1e-8 {
            Vec3::X
        } else {
            right.normalize()
        }
    }

    pub fn up(&self) -> Vec3 {
        self.right().cross(self.forward()).normalize()
    }

    pub fn view_matrix(&self) -> Mat4 {
        let eye = self.eye();
        // Right-handed look-at: camera looks down its local -Z.
        let z_axis = (eye - self.target).normalize();
        let x_axis = if z_axis.y.abs() > 0.999 {
            // Looking (almost) straight down +Y: pick a stable reference.
            Vec3::X
        } else {
            Vec3::Y.cross(z_axis).normalize()
        };
        let y_axis = z_axis.cross(x_axis).normalize();
        Mat4::from_cols(
            Vec4::new(x_axis.x, y_axis.x, z_axis.x, 0.0),
            Vec4::new(x_axis.y, y_axis.y, z_axis.y, 0.0),
            Vec4::new(x_axis.z, y_axis.z, z_axis.z, 0.0),
            Vec4::new(-x_axis.dot(eye), -y_axis.dot(eye), -z_axis.dot(eye), 1.0),
        )
    }

    /// wgpu-style perspective projection (NDC z in 0..=1), `aspect = w/h`.
    pub fn projection_matrix(&self, aspect: f32) -> Mat4 {
        let aspect = if aspect > 0.0 && aspect.is_finite() {
            aspect
        } else {
            1.0
        };
        let f = 1.0 / (self.fov_y_degrees.to_radians() * 0.5).tan();
        let (near, far) = (self.near, self.far);
        Mat4::from_cols(
            Vec4::new(f / aspect, 0.0, 0.0, 0.0),
            Vec4::new(0.0, f, 0.0, 0.0),
            Vec4::new(0.0, 0.0, far / (near - far), -1.0),
            Vec4::new(0.0, 0.0, near * far / (near - far), 0.0),
        )
    }

    pub fn view_proj_matrix(&self, aspect: f32) -> Mat4 {
        self.projection_matrix(aspect).mul_mat4(&self.view_matrix())
    }

    pub fn orbit(&mut self, delta_yaw: f32, delta_pitch: f32) {
        self.yaw += delta_yaw;
        self.pitch = (self.pitch + delta_pitch).clamp(-MAX_PITCH, MAX_PITCH);
    }

    /// Pan so the world appears to follow the cursor ("grab" panning).
    /// `delta` is in pixels (y grows downward), `viewport_height_px` is the
    /// viewport height in the same units.
    pub fn pan(&mut self, delta: Vec2, viewport_height_px: f32) {
        if viewport_height_px <= 0.0 || !delta.is_finite() {
            return;
        }
        let half_height_world = self.distance * (self.fov_y_degrees.to_radians() * 0.5).tan();
        let world_per_pixel = 2.0 * half_height_world / viewport_height_px;
        let offset = (-self.right() * delta.x + self.up() * delta.y) * world_per_pixel;
        self.target += offset;
    }

    /// Zoom by a factor: `factor > 1` moves closer, `< 1` moves away.
    pub fn zoom_by(&mut self, factor: f32) {
        if factor > 0.0 && factor.is_finite() {
            self.distance = (self.distance / factor).clamp(MIN_DISTANCE, MAX_DISTANCE);
        }
    }

    /// Aim the camera at `center` from a distance where a sphere of the
    /// given radius fits in view (with a small margin), considering both
    /// the vertical and (aspect-dependent) horizontal field of view.
    pub fn frame_point(&mut self, center: Vec3, radius: f32, aspect: f32) {
        self.target = center;
        let radius = if radius > 0.0 && radius.is_finite() {
            radius
        } else {
            1.0
        };
        let aspect = if aspect > 0.0 && aspect.is_finite() {
            aspect
        } else {
            1.0
        };
        let tan_v_half = (self.fov_y_degrees.to_radians() * 0.5).tan();
        let tan_h_half = tan_v_half * aspect;
        let fit = radius / tan_v_half.min(tan_h_half);
        self.distance = (fit * 1.15 + radius).clamp(MIN_DISTANCE, MAX_DISTANCE);
    }

    /// Ray through an NDC point: x/y in -1..=1, y up, (0,0) is screen centre.
    pub fn ray_through_ndc(&self, ndc: Vec2, aspect: f32) -> Ray {
        let aspect = if aspect > 0.0 && aspect.is_finite() {
            aspect
        } else {
            1.0
        };
        let tan_half = (self.fov_y_degrees.to_radians() * 0.5).tan();
        let view_dir = Vec3::new(ndc.x * tan_half * aspect, ndc.y * tan_half, -1.0).normalize();
        // View-space axes in world space: right = +X, up = +Y, back = +Z.
        let direction =
            self.right() * view_dir.x + self.up() * view_dir.y - self.forward() * view_dir.z;
        Ray {
            origin: self.eye(),
            direction: direction.normalize(),
        }
    }

    /// Ray through a pixel position inside a viewport of the given size.
    pub fn ray_through_pixel(&self, pixel: Vec2, viewport_size_px: Vec2) -> Ray {
        if viewport_size_px.x <= 0.0 || viewport_size_px.y <= 0.0 {
            return Ray {
                origin: self.eye(),
                direction: self.forward(),
            };
        }
        let ndc = Vec2::new(
            (pixel.x / viewport_size_px.x) * 2.0 - 1.0,
            1.0 - (pixel.y / viewport_size_px.y) * 2.0,
        );
        let aspect = viewport_size_px.x / viewport_size_px.y;
        self.ray_through_ndc(ndc, aspect)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eye_is_distance_from_target() {
        let cam = OrbitCamera::default();
        let d = (cam.eye() - cam.target).length();
        assert!((d - cam.distance).abs() < 1e-4);
        assert!(cam.eye().y > 0.0, "default camera should be above ground");
    }

    #[test]
    fn view_matrix_centres_the_target() {
        let cam = OrbitCamera::default();
        let view = cam.view_matrix();
        let target_view = view.transform_point3(cam.target);
        assert!(target_view.x.abs() < 1e-4 && target_view.y.abs() < 1e-4);
        assert!((target_view.z + cam.distance).abs() < 1e-3, "{target_view}");
        let eye_view = view.transform_point3(cam.eye());
        assert!(eye_view.length() < 1e-4, "{eye_view}");
    }

    #[test]
    fn projection_maps_near_to_zero_and_far_to_one() {
        let cam = OrbitCamera::default();
        let proj = cam.projection_matrix(16.0 / 9.0);
        let near_point = proj.mul_vec4(Vec4::new(0.0, 0.0, -cam.near, 1.0));
        assert!((near_point.z / near_point.w).abs() < 1e-5);
        let far_point = proj.mul_vec4(Vec4::new(0.0, 0.0, -cam.far, 1.0));
        assert!(((far_point.z / far_point.w) - 1.0).abs() < 1e-5);
        // Points in front of the camera project inside the NDC cube.
        let projected = cam.view_proj_matrix(1.0).mul_vec4(Vec4::new(
            cam.target.x,
            cam.target.y,
            cam.target.z,
            1.0,
        ));
        let ndc = projected.truncate() / projected.w;
        assert!(ndc.x.abs() < 1e-4 && ndc.y.abs() < 1e-4 && (0.0..=1.0).contains(&ndc.z));
    }

    #[test]
    fn orbit_clamps_pitch_and_preserves_distance() {
        let mut cam = OrbitCamera::default();
        cam.orbit(1.0, 10.0);
        assert!(cam.pitch <= MAX_PITCH);
        cam.orbit(0.0, -20.0);
        assert!(cam.pitch >= -MAX_PITCH);
        assert!((cam.eye() - cam.target).length() - cam.distance < 1e-4);
    }

    #[test]
    fn zoom_clamps_distance() {
        let mut cam = OrbitCamera::default();
        cam.zoom_by(1e9);
        assert_eq!(cam.distance, MIN_DISTANCE);
        cam.zoom_by(1e-9);
        assert_eq!(cam.distance, MAX_DISTANCE);
        cam.zoom_by(-2.0);
        assert_eq!(cam.distance, MAX_DISTANCE);
    }

    #[test]
    fn pan_moves_target_but_keeps_offset() {
        let mut cam = OrbitCamera::default();
        let before = cam.eye() - cam.target;
        cam.pan(Vec2::new(100.0, 50.0), 800.0);
        assert_ne!(cam.target, Vec3::ZERO);
        let after = cam.eye() - cam.target;
        assert!(
            (before - after).length() < 1e-4,
            "pan must translate eye+target together"
        );
    }

    #[test]
    fn frame_point_centres_target_at_usable_distance() {
        let mut cam = OrbitCamera::default();
        cam.frame_point(Vec3::new(3.0, 1.0, -2.0), 2.0, 16.0 / 9.0);
        assert_eq!(cam.target, Vec3::new(3.0, 1.0, -2.0));
        assert!(cam.distance > 2.0);
    }

    #[test]
    fn centre_ray_points_at_target_corners_do_not() {
        let cam = OrbitCamera::default();
        let centre = cam.ray_through_ndc(Vec2::ZERO, 16.0 / 9.0);
        let forward = cam.forward();
        assert!(centre.direction.dot(forward) > 0.999);
        assert_eq!(centre.origin, cam.eye());

        let corner = cam.ray_through_ndc(Vec2::new(1.0, 1.0), 16.0 / 9.0);
        assert!(corner.direction.dot(forward) < 0.95);
        assert!((corner.direction.length() - 1.0).abs() < 1e-5);

        // The centre ray must pass through the target.
        let t = cam.target - centre.origin;
        let closest = centre.point_at(t.dot(centre.direction));
        assert!((closest - cam.target).length() < 1e-3);
    }

    #[test]
    fn pixel_ray_centre_matches_ndc_centre() {
        let cam = OrbitCamera::default();
        let from_pixel = cam.ray_through_pixel(Vec2::new(400.0, 300.0), Vec2::new(800.0, 600.0));
        let from_ndc = cam.ray_through_ndc(Vec2::ZERO, 800.0 / 600.0);
        assert!((from_pixel.direction - from_ndc.direction).length() < 1e-5);
    }
}
