//! Example shaders. All of them were written for this project in assembly.
//!
//! Conventions of the preview: a pixel shader gets uv in `r0`, normal in `r1`, tangent in `r2`
//! (handedness in w), world position in `r3` and clip-space depth in `r4.x`. A vertex shader reads
//! a 14-dword vertex from `vf0`.

use crate::program::Stage;
use serde::Serialize;

/// A constant the preview shows as sliders, one per component with a label.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Uniform {
    pub reg: u8,
    pub name: &'static str,
    pub kind: UniformKind,
    pub value: [f32; 4],
    pub min: f32,
    pub max: f32,
    /// Labels of the components in use.
    pub labels: &'static [&'static str],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum UniformKind {
    Values,
    /// xyz is a colour, w a separate value when it has a label.
    Color,
    /// Filled in by the preview: seconds, sin, cos, 1.
    Time,
    /// Filled in by the preview: camera position.
    Camera,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Preset {
    pub id: &'static str,
    pub name: &'static str,
    pub summary: &'static str,
    pub stage: Stage,
    /// Mesh the preview starts with.
    pub mesh: &'static str,
    pub source: &'static str,
    pub uniforms: &'static [Uniform],
    /// Image the preview binds to each texture slot.
    pub textures: &'static [(u8, &'static str)],
}

const fn values(
    reg: u8,
    name: &'static str,
    value: [f32; 4],
    min: f32,
    max: f32,
    labels: &'static [&'static str],
) -> Uniform {
    Uniform { reg, name, kind: UniformKind::Values, value, min, max, labels }
}

const fn color(
    reg: u8,
    name: &'static str,
    value: [f32; 4],
    max: f32,
    labels: &'static [&'static str],
) -> Uniform {
    Uniform { reg, name, kind: UniformKind::Color, value, min: 0.0, max, labels }
}

const fn auto(reg: u8, name: &'static str, kind: UniformKind) -> Uniform {
    Uniform { reg, name, kind, value: [0.0; 4], min: 0.0, max: 1.0, labels: &[] }
}

const XYZ: &[&str] = &["x", "y", "z"];

pub const PRESETS: [Preset; 6] = [
    Preset {
        id: "surface",
        name: "Normal, specular and rim",
        summary: "Shooter-style surface shader: tangent-space normal map, gloss in alpha, rim light",
        stage: Stage::Pixel,
        mesh: "gun",
        source: include_str!("../presets/surface.xps"),
        uniforms: &[
            values(0, "Light direction", [0.5, 0.7, 0.6, 0.0], -1.0, 1.0, XYZ),
            color(1, "Light", [1.0, 0.93, 0.8, 1.6], 3.0, &["r", "g", "b", "power"]),
            color(2, "Ambient", [0.16, 0.19, 0.25, 0.0], 1.0, &["r", "g", "b"]),
            color(3, "Rim", [0.35, 0.6, 1.0, 3.0], 8.0, &["r", "g", "b", "exponent"]),
            values(4, "Specular", [48.0, 1.2, 0.0, 0.0], 0.0, 128.0, &["exponent", "strength"]),
            values(5, "Detail", [3.0, 1.0, 0.0, 0.0], 0.0, 8.0, &["tiling", "bump"]),
            auto(6, "Camera", UniformKind::Camera),
        ],
        textures: &[(0, "metal"), (1, "panels-normal")],
    },
    Preset {
        id: "skinning",
        name: "4-bone skinned mesh",
        summary: "Vertex shader: blends four bone matrices through a0-indexed constants",
        stage: Stage::Vertex,
        mesh: "torusknot",
        source: include_str!("../presets/skinning.xvs"),
        uniforms: &[
            values(0, "Inflate", [0.0, 0.0, 0.0, 0.0], -0.1, 0.3, &["amount"]),
            values(1, "Texture scale", [4.0, 1.0, 0.0, 0.0], 0.0, 8.0, &["u", "v"]),
        ],
        textures: &[],
    },
    Preset {
        id: "bloom",
        name: "7e3 HDR resolve with bloom",
        summary: "Decodes raw 2:10:10:10 eDRAM texels as 7e3 floats, adds an 8-tap bloom, tone maps",
        stage: Stage::Pixel,
        mesh: "quad",
        source: include_str!("../presets/bloom.xps"),
        uniforms: &[
            values(0, "Exposure", [1.0, 0.8, 0.0, 0.0], 0.0, 4.0, &["exposure", "threshold"]),
            values(1, "Bloom", [0.9, 0.018, 0.0, 0.0], 0.0, 2.0, &["strength", "radius"]),
            color(2, "Tint", [1.0, 0.98, 0.94, 0.0], 2.0, &["r", "g", "b"]),
        ],
        textures: &[(0, "scene-7e3"), (1, "scene-hdr")],
    },
    Preset {
        id: "water",
        name: "Water and wet asphalt",
        summary: "Two scrolling normal maps, puddle mask, cube map reflection with Fresnel",
        stage: Stage::Pixel,
        mesh: "plane",
        source: include_str!("../presets/water.xps"),
        uniforms: &[
            values(0, "Waves", [4.0, 0.06, 0.25, 0.0], 0.0, 8.0, &["tiling", "speed", "height"]),
            values(1, "Wetness", [0.55, 6.0, 0.0, 0.0], 0.0, 12.0, &["level", "sharpness"]),
            color(2, "Water", [0.02, 0.07, 0.09, 0.0], 1.0, &["r", "g", "b"]),
            values(3, "Reflection", [0.06, 1.2, 0.0, 0.0], 0.0, 2.0, &["at normal", "strength"]),
            auto(6, "Camera", UniformKind::Camera),
            auto(7, "Time", UniformKind::Time),
        ],
        textures: &[(0, "asphalt"), (1, "waves-normal"), (2, "sky")],
    },
    Preset {
        id: "hazards",
        name: "Hazard showcase",
        summary: "Breaks a rule of every backend: unguarded rcp, chained fetches, discard with depth",
        stage: Stage::Pixel,
        mesh: "sphere",
        source: include_str!("../presets/hazards.xps"),
        uniforms: &[
            values(0, "Warp", [0.08, 2.0, 0.3, 0.0], 0.0, 4.0, &["amount", "tiling", "cutoff"]),
            color(1, "Tint", [1.0, 0.55, 0.25, 0.0], 2.0, &["r", "g", "b"]),
            auto(6, "Camera", UniformKind::Camera),
            auto(7, "Time", UniformKind::Time),
        ],
        textures: &[(0, "noise"), (1, "waves-normal"), (2, "metal"), (3, "scene-hdr")],
    },
    Preset {
        id: "memexport",
        name: "memexport wave",
        summary: "Vertex shader: displaces the mesh with sine waves and exports the result to memory",
        stage: Stage::Vertex,
        mesh: "plane",
        source: include_str!("../presets/memexport.xvs"),
        uniforms: &[
            values(0, "Wave", [0.12, 5.0, 2.0, 0.0], 0.0, 12.0, &["height", "frequency", "speed"]),
            auto(7, "Time", UniformKind::Time),
        ],
        textures: &[],
    },
];

pub fn find(id: &str) -> Option<&'static Preset> {
    PRESETS.iter().find(|p| p.id == id)
}
