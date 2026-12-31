//! Scenes made in a modelling tool, as they are: a glTF file whose meshes, surfaces, lamps, sun and cameras stand in the
//! level (spec `docs/specs/test-levels.md`, "Scene files"). Its path is the host's to read; opaque here.

use glam::Vec3;
use serde::{Deserialize, Serialize};

/// One scene of a file, placed.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SceneFile {
    pub name: String,
    /// The host's path of the `.glb`.
    pub file: String,
    /// Which of the file's scenes, by its name; `None`: its default one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scene: Option<String>,
    /// Where the file's origin stands.
    #[serde(default)]
    pub at: Vec3,
    /// Degrees about +y.
    #[serde(default)]
    pub yaw: f32,
    /// What the numbers of its lights and glowing surfaces are.
    #[serde(default)]
    pub units: LightUnits,
    /// What its directional light is.
    #[serde(default)]
    pub far_light: FarLight,
    /// How far its lamps shine, metres.
    #[serde(default = "reach")]
    pub reach: f32,
    /// Where the file comes from when it is not in the repository: what to run to get it, said when it is missing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub get: Option<String>,
}

/// What stands behind a file's directional light, which glTF does not say: the host turns its own sky to it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum FarLight {
    #[default]
    Sun,
    Moon,
}

/// The units of a file's lights.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum LightUnits {
    /// Lux, candela and candela per square metre, as glTF says.
    #[default]
    Photometric,
    /// Watts in their place (Blender's "Raw" export).
    Radiometric,
}

impl LightUnits {
    /// Lumens for each watt of radiometric light: the most a watt can be, what Blender's exporter also takes
    /// (`PBR_WATTS_TO_LUMENS`). // tunables: const (physical constant)
    pub const LUMENS_PER_WATT: f32 = 683.0;

    /// Times the file's number: lux, candela or nits.
    pub fn scale(self) -> f32 {
        match self {
            Self::Photometric => 1.0,
            Self::Radiometric => Self::LUMENS_PER_WATT,
        }
    }
}

// tunables: const (format default; the level file sets its own)
fn reach() -> f32 {
    20.0
}

impl SceneFile {
    pub(crate) fn problem(&self) -> Option<String> {
        let why = if self.name.trim().is_empty() || self.file.trim().is_empty() {
            "empty name or file"
        } else if !(self.at.is_finite() && self.yaw.is_finite()) {
            "position or yaw not finite"
        } else if !(self.reach.is_finite() && self.reach > 0.0) {
            "reach must be > 0"
        } else {
            return None;
        };
        Some(format!("scene file {:?}: {why}", self.name))
    }
}
