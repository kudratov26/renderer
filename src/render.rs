//! wgpu rendering of the 3D viewport, embedded in egui through an
//! [`egui_wgpu::Callback`].
//!
//! The callback draws into the same render pass eframe/egui is already
//! recording for the window (so the top-level `NativeOptions` are configured
//! with a 32-bit depth buffer and 4x MSAA — see `app.rs`). GPU resources
//! that must outlive a single frame (pipelines, primitive meshes, the grid)
//! are stored once in the egui-wgpu callback resource map; per-frame things
//! (per-object uniforms, the selection box, gizmo handles) are rebuilt in
//! `prepare()` and consumed in `paint()`.

use std::collections::HashMap;
use std::sync::Mutex;

use bytemuck::{Pod, Zeroable};
use eframe::egui_wgpu::{CallbackTrait, wgpu};
use glam::{Mat4, Quat, Vec3};
use wgpu::util::DeviceExt;

use crate::camera::OrbitCamera;
use crate::mesh;
use crate::picking::{BBOX_EDGES, world_bbox_corners};
use crate::scene::{MeshKind, Scene, TransformMode};

pub const SAMPLE_COUNT: u32 = 4;
pub const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

const AXIS_COLORS: [[f32; 4]; 3] = [
    [0.92, 0.28, 0.22, 1.0], // X red
    [0.30, 0.85, 0.35, 1.0], // Y green
    [0.28, 0.52, 0.97, 1.0], // Z blue
];
const SELECTION_COLOR: [f32; 4] = [1.0, 0.72, 0.25, 0.95];

// ---------------------------------------------------------------------------
// GPU vertex / uniform layouts (must match the WGSL below)
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct GpuVertex {
    position: [f32; 3],
    normal: [f32; 3],
    uv: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct GpuColorVertex {
    position: [f32; 3],
    color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct Globals {
    view_proj: [f32; 16],
    light_dir: [f32; 4],
    camera_pos: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct ObjectUniform {
    model: [f32; 16],
    /// rgb = albedo, w = roughness.
    color: [f32; 4],
    /// x = metalness, y = selection highlight (0..~1, pulse), z/w reserved.
    params: [f32; 4],
}

const LIT_SHADER: &str = r#"
struct Globals {
    view_proj: mat4x4<f32>,
    light_dir: vec4<f32>,
    camera_pos: vec4<f32>,
};

struct Obj {
    model: mat4x4<f32>,
    base_color: vec4<f32>,   // rgb albedo, w roughness
    params: vec4<f32>,       // x metalness, y selected highlight
};

@group(0) @binding(0) var<uniform> globals: Globals;
@group(1) @binding(0) var<uniform> obj: Obj;

struct VSIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

struct VSOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
};

@vertex
fn vs_main(input: VSIn) -> VSOut {
    var out: VSOut;
    let world = (obj.model * vec4<f32>(input.position, 1.0)).xyz;
    out.world_pos = world;
    out.normal = normalize((obj.model * vec4<f32>(input.normal, 0.0)).xyz);
    out.clip = globals.view_proj * vec4<f32>(world, 1.0);
    return out;
}

struct FSIn {
    @builtin(position) frag_pos: vec4<f32>,
    @builtin(front_facing) front: bool,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
};

@fragment
fn fs_main(input: FSIn) -> @location(0) vec4<f32> {
    var n = normalize(input.normal);
    if (!input.front) { n = -n; }

    let light_dir = normalize(globals.light_dir.xyz);
    let view_dir = normalize(globals.camera_pos.xyz - input.world_pos);
    let half_vec = normalize(light_dir + view_dir);

    let albedo = obj.base_color.xyz;
    let roughness = obj.base_color.w;
    let metalness = obj.params.x;
    let selected = obj.params.y;

    let ndl = max(dot(n, light_dir), 0.0);
    // Hemisphere ambient: sky above, warm ground below.
    let hemi_mix = n.y * 0.5 + 0.5;
    let ambient = mix(vec3<f32>(0.20, 0.17, 0.14), vec3<f32>(0.38, 0.45, 0.58), hemi_mix) * 0.7;

    let diffuse = albedo * (1.0 - metalness * 0.85) * (ambient + vec3<f32>(1.15, 1.08, 0.98) * ndl);

    let spec_power = mix(220.0, 10.0, roughness);
    let spec_strength = (1.0 - roughness * 0.85) * mix(0.18, 1.0, metalness + 0.25);
    let ndh = max(dot(n, half_vec), 0.0);
    let specular = pow(ndh, spec_power) * spec_strength * ndl;
    let spec_color = mix(vec3<f32>(1.0), albedo, metalness);

    // Selection rim + gentle emissive so the selected object reads clearly.
    let rim = pow(1.0 - max(dot(n, view_dir), 0.0), 3.0);
    let highlight = vec3<f32>(1.0, 0.62, 0.12) * rim * selected * 0.55
        + albedo * selected * 0.10;

    let color = diffuse + specular * spec_color + highlight;
    return vec4<f32>(color, 1.0);
}
"#;

const UNLIT_SHADER: &str = r#"
struct Globals {
    view_proj: mat4x4<f32>,
    light_dir: vec4<f32>,
    camera_pos: vec4<f32>,
};

@group(0) @binding(0) var<uniform> globals: Globals;

struct VSIn {
    @location(0) position: vec3<f32>,
    @location(1) color: vec4<f32>,
};

struct VSOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) color: vec4<f32>,
};

@vertex
fn vs_main(input: VSIn) -> VSOut {
    var out: VSOut;
    out.clip = globals.view_proj * vec4<f32>(input.position, 1.0);
    out.color = input.color;
    return out;
}

@fragment
fn fs_main(input: VSOut) -> @location(0) vec4<f32> {
    return input.color;
}
"#;

const BACKGROUND_SHADER: &str = r#"
struct VSIn {
    @location(0) position: vec3<f32>,
    @location(1) color: vec4<f32>,
};

struct VSOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) color: vec4<f32>,
};

@vertex
fn vs_main(input: VSIn) -> VSOut {
    var out: VSOut;
    out.clip = vec4<f32>(input.position, 1.0);
    out.color = input.color;
    return out;
}

@fragment
fn fs_main(input: VSOut) -> @location(0) vec4<f32> {
    return input.color;
}
"#;

// ---------------------------------------------------------------------------
// Stored GPU resources
// ---------------------------------------------------------------------------

struct GpuMesh {
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    index_count: u32,
}

struct FrameItem {
    /// Kept alive for the whole frame; the bind group references it.
    #[allow(dead_code)]
    uniform_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    kind: MeshKind,
}

#[derive(Default)]
struct FrameItems {
    objects: Vec<FrameItem>,
    gizmo: Vec<FrameItem>,
    bbox_buffer: Option<wgpu::Buffer>,
    bbox_vertex_count: u32,
}

/// Everything the viewport callback needs that must live across frames.
/// Inserted once into the egui-wgpu callback resources at startup.
pub struct ViewportResources {
    mesh_pipeline: wgpu::RenderPipeline,
    mesh_always_pipeline: wgpu::RenderPipeline,
    line_pipeline: wgpu::RenderPipeline,
    background_pipeline: wgpu::RenderPipeline,
    globals_buffer: wgpu::Buffer,
    globals_bind_group: wgpu::BindGroup,
    object_layout: wgpu::BindGroupLayout,
    meshes: HashMap<MeshKind, GpuMesh>,
    bounds: HashMap<MeshKind, ([f32; 3], [f32; 3])>,
    grid_buffer: wgpu::Buffer,
    grid_vertex_count: u32,
    background_buffer: wgpu::Buffer,
    frame: Mutex<FrameItems>,
}

/// Create all viewport GPU resources and register them with the renderer.
/// Returns false (and does nothing) if no wgpu render state is available.
pub fn install(render_state: &eframe::egui_wgpu::RenderState) -> bool {
    let device = &render_state.device;
    let target_format = render_state.target_format;
    let resources = ViewportResources::new(device, target_format);
    render_state
        .renderer
        .write()
        .callback_resources
        .insert(resources);
    true
}

fn multisample() -> wgpu::MultisampleState {
    wgpu::MultisampleState {
        count: SAMPLE_COUNT,
        mask: u64::MAX,
        alpha_to_coverage_enabled: false,
    }
}

fn depth_state(compare: wgpu::CompareFunction, write: bool) -> wgpu::DepthStencilState {
    wgpu::DepthStencilState {
        format: DEPTH_FORMAT,
        depth_write_enabled: Some(write),
        depth_compare: Some(compare),
        stencil: wgpu::StencilState::default(),
        bias: wgpu::DepthBiasState::default(),
    }
}

impl ViewportResources {
    fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        // --- bind group layouts -------------------------------------------
        let uniform_entry = |binding: u32, size: u64| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: std::num::NonZeroU64::new(size),
            },
            count: None,
        };
        let globals_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("viewport-globals-layout"),
            entries: &[uniform_entry(0, size_of::<Globals>() as u64)],
        });
        let object_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("viewport-object-layout"),
            entries: &[uniform_entry(0, size_of::<ObjectUniform>() as u64)],
        });

        let lit_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("viewport-lit-layout"),
            bind_group_layouts: &[Some(&globals_layout), Some(&object_layout)],
            immediate_size: 0,
        });
        let unlit_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("viewport-unlit-layout"),
            bind_group_layouts: &[Some(&globals_layout)],
            immediate_size: 0,
        });
        let background_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("viewport-background-layout"),
            bind_group_layouts: &[],
            immediate_size: 0,
        });

        // --- shaders --------------------------------------------------------
        let lit_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("viewport-lit"),
            source: wgpu::ShaderSource::Wgsl(LIT_SHADER.into()),
        });
        let unlit_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("viewport-unlit"),
            source: wgpu::ShaderSource::Wgsl(UNLIT_SHADER.into()),
        });
        let background_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("viewport-background"),
            source: wgpu::ShaderSource::Wgsl(BACKGROUND_SHADER.into()),
        });

        // --- pipelines ------------------------------------------------------
        let mesh_vertex_buffers = [Some(wgpu::VertexBufferLayout {
            array_stride: size_of::<GpuVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: 12,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: 24,
                    shader_location: 2,
                    format: wgpu::VertexFormat::Float32x2,
                },
            ],
        })];
        let color_vertex_buffers = [Some(wgpu::VertexBufferLayout {
            array_stride: size_of::<GpuColorVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: 12,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x4,
                },
            ],
        })];

        let make_mesh_pipeline =
            |label: &'static str, depth: wgpu::DepthStencilState| -> wgpu::RenderPipeline {
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&lit_layout),
                    vertex: wgpu::VertexState {
                        module: &lit_shader,
                        entry_point: Some("vs_main"),
                        buffers: &mesh_vertex_buffers,
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &lit_shader,
                        entry_point: Some("fs_main"),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: target_format,
                            blend: None,
                            write_mask: wgpu::ColorWrites::ALL,
                        })],
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                    }),
                    primitive: wgpu::PrimitiveState {
                        topology: wgpu::PrimitiveTopology::TriangleList,
                        cull_mode: None,
                        ..Default::default()
                    },
                    depth_stencil: Some(depth),
                    multisample: multisample(),
                    multiview_mask: None,
                    cache: None,
                })
            };

        let mesh_pipeline = make_mesh_pipeline(
            "viewport-mesh",
            depth_state(wgpu::CompareFunction::Less, true),
        );
        let mesh_always_pipeline = make_mesh_pipeline(
            "viewport-mesh-always",
            depth_state(wgpu::CompareFunction::Always, false),
        );

        let line_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("viewport-lines"),
            layout: Some(&unlit_layout),
            vertex: wgpu::VertexState {
                module: &unlit_shader,
                entry_point: Some("vs_main"),
                buffers: &color_vertex_buffers,
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &unlit_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::LineList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(depth_state(wgpu::CompareFunction::LessEqual, false)),
            multisample: multisample(),
            multiview_mask: None,
            cache: None,
        });

        let background_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("viewport-background"),
            layout: Some(&background_layout),
            vertex: wgpu::VertexState {
                module: &background_shader,
                entry_point: Some("vs_main"),
                buffers: &color_vertex_buffers,
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &background_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(depth_state(wgpu::CompareFunction::Always, false)),
            multisample: multisample(),
            multiview_mask: None,
            cache: None,
        });

        // --- globals uniform -----------------------------------------------
        let globals_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("viewport-globals"),
            contents: bytemuck::cast_slice(&[Globals::default()]),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let globals_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("viewport-globals"),
            layout: &globals_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: globals_buffer.as_entire_binding(),
            }],
        });

        // --- primitive meshes ----------------------------------------------
        let mut meshes: HashMap<MeshKind, GpuMesh> = HashMap::new();
        let mut bounds: HashMap<MeshKind, ([f32; 3], [f32; 3])> = HashMap::new();
        for kind in MeshKind::ALL {
            let data = mesh::generate(kind);
            bounds.insert(kind, data.bounds());
            let vertices: Vec<GpuVertex> = data
                .positions
                .iter()
                .zip(&data.normals)
                .zip(&data.uvs)
                .map(|((position, normal), uv)| GpuVertex {
                    position: *position,
                    normal: *normal,
                    uv: *uv,
                })
                .collect();
            let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("viewport-mesh-vertices"),
                contents: bytemuck::cast_slice(&vertices),
                usage: wgpu::BufferUsages::VERTEX,
            });
            let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("viewport-mesh-indices"),
                contents: bytemuck::cast_slice(&data.indices),
                usage: wgpu::BufferUsages::INDEX,
            });
            meshes.insert(
                kind,
                GpuMesh {
                    vertex_buffer,
                    index_buffer,
                    index_count: data.indices.len() as u32,
                },
            );
        }

        // --- grid + background ---------------------------------------------
        let (grid_vertices, grid_count) = build_grid();
        let grid_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("viewport-grid"),
            contents: bytemuck::cast_slice(&grid_vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });

        let background_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("viewport-background-quad"),
            contents: bytemuck::cast_slice(&background_quad()),
            usage: wgpu::BufferUsages::VERTEX,
        });

        Self {
            mesh_pipeline,
            mesh_always_pipeline,
            line_pipeline,
            background_pipeline,
            globals_buffer,
            globals_bind_group,
            object_layout,
            meshes,
            bounds,
            grid_buffer,
            grid_vertex_count: grid_count,
            background_buffer,
            frame: Mutex::new(FrameItems::default()),
        }
    }

    fn make_object_item(
        &self,
        device: &wgpu::Device,
        uniform: ObjectUniform,
        kind: MeshKind,
    ) -> FrameItem {
        let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("viewport-object-uniform"),
            contents: bytemuck::cast_slice(&[uniform]),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("viewport-object"),
            layout: &self.object_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });
        FrameItem {
            uniform_buffer,
            bind_group,
            kind,
        }
    }
}

fn build_grid() -> (Vec<GpuColorVertex>, u32) {
    let half = 20.0f32;
    let minor = [0.45, 0.50, 0.58, 0.35];
    let major = [0.62, 0.68, 0.78, 0.6];
    let axis_x = [0.85, 0.30, 0.25, 0.9];
    let axis_z = [0.30, 0.45, 0.95, 0.9];
    let y = 0.0;
    let mut vertices = Vec::new();
    for i in -20..=20 {
        let pos = i as f32;
        let color = if i % 5 == 0 { major } else { minor };
        // Line along Z at x = pos.
        let c = if i == 0 { axis_x } else { color };
        vertices.push(GpuColorVertex {
            position: [pos, y, -half],
            color: c,
        });
        vertices.push(GpuColorVertex {
            position: [pos, y, half],
            color: c,
        });
        // Line along X at z = pos.
        let c = if i == 0 { axis_z } else { color };
        vertices.push(GpuColorVertex {
            position: [-half, y, pos],
            color: c,
        });
        vertices.push(GpuColorVertex {
            position: [half, y, pos],
            color: c,
        });
    }
    let count = vertices.len() as u32;
    (vertices, count)
}

fn background_quad() -> [GpuColorVertex; 6] {
    let bottom = [0.055, 0.070, 0.095, 1.0];
    let top = [0.150, 0.180, 0.225, 1.0];
    let v = |x: f32, y: f32, color: [f32; 4]| GpuColorVertex {
        position: [x, y, 0.0],
        color,
    };
    [
        v(-1.0, -1.0, bottom),
        v(1.0, -1.0, bottom),
        v(1.0, 1.0, top),
        v(-1.0, -1.0, bottom),
        v(1.0, 1.0, top),
        v(-1.0, 1.0, top),
    ]
}

// ---------------------------------------------------------------------------
// Per-frame callback
// ---------------------------------------------------------------------------

/// Gizmo drawing parameters, computed by the app from the selection.
#[derive(Clone, Copy, Debug)]
pub struct GizmoDraw {
    pub center: Vec3,
    pub axis_length: f32,
    pub active_axis: Option<usize>,
    pub mode: TransformMode,
}

/// Snapshot of everything needed to draw one viewport frame.
pub struct ViewportCallback {
    pub scene: Scene,
    pub camera: OrbitCamera,
    pub viewport_size_px: [f32; 2],
    pub gizmo: Option<GizmoDraw>,
    pub time_seconds: f32,
}

impl ViewportCallback {
    fn aspect(&self) -> f32 {
        let (w, h) = (self.viewport_size_px[0], self.viewport_size_px[1]);
        if w > 0.0 && h > 0.0 { w / h } else { 1.0 }
    }
}

impl CallbackTrait for ViewportCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen_descriptor: &eframe::egui_wgpu::ScreenDescriptor,
        _egui_encoder: &mut wgpu::CommandEncoder,
        resources: &mut eframe::egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let Some(res) = resources.get::<ViewportResources>() else {
            return Vec::new();
        };

        // Globals: view-proj, sun direction (towards the light), camera pos.
        let view_proj = self.camera.view_proj_matrix(self.aspect());
        let globals = Globals {
            view_proj: view_proj.to_cols_array(),
            light_dir: [0.45, 0.85, 0.35, 0.0],
            camera_pos: [
                self.camera.eye().x,
                self.camera.eye().y,
                self.camera.eye().z,
                0.0,
            ],
        };
        queue.write_buffer(&res.globals_buffer, 0, bytemuck::cast_slice(&[globals]));

        let pulse = 0.9 + 0.1 * (self.time_seconds * 5.0).sin();
        let mut objects: Vec<FrameItem> = Vec::with_capacity(self.scene.len());
        for object in &self.scene.objects {
            let selected = self.scene.selected_id == Some(object.id);
            let uniform = ObjectUniform {
                model: object.matrix().to_cols_array(),
                color: [
                    object.material.color[0],
                    object.material.color[1],
                    object.material.color[2],
                    object.material.roughness,
                ],
                params: [
                    object.material.metalness,
                    if selected { pulse } else { 0.0 },
                    0.0,
                    0.0,
                ],
            };
            objects.push(res.make_object_item(device, uniform, object.kind));
        }

        // Selection bounding box (world-space line vertices).
        let (bbox_buffer, bbox_count) = match self.scene.selected() {
            Some(selected) => {
                let (min, max) = res
                    .bounds
                    .get(&selected.kind)
                    .copied()
                    .unwrap_or(([-1.0; 3], [1.0; 3]));
                // Slightly inflate so the box does not z-fight the surface.
                let inflate = 0.03;
                let min = [min[0] - inflate, min[1] - inflate, min[2] - inflate];
                let max = [max[0] + inflate, max[1] + inflate, max[2] + inflate];
                let corners = world_bbox_corners(&selected.transform, min, max);
                let mut verts: Vec<GpuColorVertex> = Vec::with_capacity(BBOX_EDGES.len() * 2);
                for &(a, b) in &BBOX_EDGES {
                    verts.push(GpuColorVertex {
                        position: corners[a].to_array(),
                        color: SELECTION_COLOR,
                    });
                    verts.push(GpuColorVertex {
                        position: corners[b].to_array(),
                        color: SELECTION_COLOR,
                    });
                }
                let count = verts.len() as u32;
                let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("viewport-selection-box"),
                    contents: bytemuck::cast_slice(&verts),
                    usage: wgpu::BufferUsages::VERTEX,
                });
                (Some(buffer), count)
            }
            None => (None, 0),
        };

        // Gizmo: one cylinder + end sphere per world axis.
        let mut gizmo: Vec<FrameItem> = Vec::new();
        if let Some(gizmo_draw) = &self.gizmo {
            let length = gizmo_draw.axis_length;
            let radius = (length * 0.035).max(0.01);
            for (axis, &axis_color) in AXIS_COLORS.iter().enumerate() {
                let dir = crate::scene::TransformData::axis(axis);
                let active = gizmo_draw.active_axis == Some(axis);
                let mut color = axis_color;
                if active {
                    for c in &mut color[..3] {
                        *c = (*c * 1.45).min(1.0);
                    }
                }
                let rotation = Mat4::from_quat(Quat::from_rotation_arc(Vec3::Y, dir));
                let shaft_model = Mat4::from_translation(gizmo_draw.center + dir * (length * 0.5))
                    * rotation
                    * Mat4::from_scale(Vec3::new(radius, length * 0.5, radius));
                gizmo.push(res.make_object_item(
                    device,
                    ObjectUniform {
                        model: shaft_model.to_cols_array(),
                        color: [color[0], color[1], color[2], 0.4],
                        params: [0.0, if active { 1.0 } else { 0.0 }, 0.0, 0.0],
                    },
                    MeshKind::Cylinder,
                ));
                let handle_radius = radius * 2.4;
                let handle_model = Mat4::from_translation(gizmo_draw.center + dir * length)
                    * Mat4::from_scale(Vec3::splat(handle_radius));
                gizmo.push(res.make_object_item(
                    device,
                    ObjectUniform {
                        model: handle_model.to_cols_array(),
                        color: [color[0], color[1], color[2], 0.4],
                        params: [0.0, if active { 1.0 } else { 0.0 }, 0.0, 0.0],
                    },
                    MeshKind::Sphere,
                ));
            }
            // A small centre sphere so the gizmo origin reads clearly.
            let centre_model = Mat4::from_translation(gizmo_draw.center)
                * Mat4::from_scale(Vec3::splat(radius * 1.6));
            gizmo.push(res.make_object_item(
                device,
                ObjectUniform {
                    model: centre_model.to_cols_array(),
                    color: [0.95, 0.95, 0.95, 0.4],
                    params: [0.0, 0.0, 0.0, 0.0],
                },
                MeshKind::Sphere,
            ));
        }

        if let Ok(mut frame) = res.frame.lock() {
            frame.objects = objects;
            frame.gizmo = gizmo;
            frame.bbox_buffer = bbox_buffer;
            frame.bbox_vertex_count = bbox_count;
        }
        Vec::new()
    }

    fn paint(
        &self,
        _info: eframe::egui::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        resources: &eframe::egui_wgpu::CallbackResources,
    ) {
        let Some(res) = resources.get::<ViewportResources>() else {
            return;
        };
        let Ok(frame) = res.frame.lock() else {
            return;
        };

        // Background gradient quad (NDC space, fills the viewport rect).
        render_pass.set_pipeline(&res.background_pipeline);
        render_pass.set_vertex_buffer(0, res.background_buffer.slice(..));
        render_pass.draw(0..6, 0..1);

        // Ground grid + world axes.
        render_pass.set_pipeline(&res.line_pipeline);
        render_pass.set_bind_group(0, &res.globals_bind_group, &[]);
        render_pass.set_vertex_buffer(0, res.grid_buffer.slice(..));
        render_pass.draw(0..res.grid_vertex_count, 0..1);

        // Scene objects.
        render_pass.set_pipeline(&res.mesh_pipeline);
        render_pass.set_bind_group(0, &res.globals_bind_group, &[]);
        for item in &frame.objects {
            let Some(gpu_mesh) = res.meshes.get(&item.kind) else {
                continue;
            };
            render_pass.set_bind_group(1, &item.bind_group, &[]);
            render_pass.set_vertex_buffer(0, gpu_mesh.vertex_buffer.slice(..));
            render_pass
                .set_index_buffer(gpu_mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            render_pass.draw_indexed(0..gpu_mesh.index_count, 0, 0..1);
        }

        // Selection box.
        if let Some(buffer) = &frame.bbox_buffer {
            render_pass.set_pipeline(&res.line_pipeline);
            render_pass.set_bind_group(0, &res.globals_bind_group, &[]);
            render_pass.set_vertex_buffer(0, buffer.slice(..));
            render_pass.draw(0..frame.bbox_vertex_count, 0..1);
        }

        // Gizmo on top (no depth test/write against the scene).
        if !frame.gizmo.is_empty() {
            render_pass.set_pipeline(&res.mesh_always_pipeline);
            render_pass.set_bind_group(0, &res.globals_bind_group, &[]);
            for item in &frame.gizmo {
                let Some(gpu_mesh) = res.meshes.get(&item.kind) else {
                    continue;
                };
                render_pass.set_bind_group(1, &item.bind_group, &[]);
                render_pass.set_vertex_buffer(0, gpu_mesh.vertex_buffer.slice(..));
                render_pass
                    .set_index_buffer(gpu_mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                render_pass.draw_indexed(0..gpu_mesh.index_count, 0, 0..1);
            }
        }
    }
}
