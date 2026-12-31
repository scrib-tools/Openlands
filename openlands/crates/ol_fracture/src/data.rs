//! The record of a breakable material (`ol.fracture.material`), as a mod writes it. One more material is one more record.

use ol_records::{RecordDb, RecordError};
use serde::{Deserialize, Serialize};

use crate::matter::Matter;
use crate::surface::Grain;

/// Record kind of a [`Material`]; the record's id is the material's.
// content: code (the id of a record format, not of a record)
pub const MATERIAL_RECORD: &str = "ol.fracture.material";

/// Registers the kind.
pub fn register_kinds(db: &mut RecordDb) -> Result<(), RecordError> {
    db.register_serde::<Material>(MATERIAL_RECORD)
}

/// What a thing is made of, and how it looks where it is broken.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Material {
    pub breaks: Matter,
    /// How thick the wall of a hollow thing made of it is, m.
    pub wall_m: f64,
    pub inside: Inside,
}

/// The faces a break opens.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Inside {
    /// sRGB, 0 to 255.
    pub colour: [u8; 3],
    /// Left out: smooth, as glass.
    #[serde(default)]
    pub grain: Option<Grain>,
    /// How deep the grain looks: 1 is as it was cut.
    #[serde(default = "even")]
    pub relief: f64,
    pub roughness: f32,
    #[serde(default)]
    pub metalness: f32,
}

const fn even() -> f64 {
    1.0 // tunables: const (a factor that changes nothing)
}

impl Material {
    /// What is wrong with it, if anything.
    pub fn check(&self) -> Result<(), String> {
        const WALL: (f64, f64) = (0.0005, 1.0); // tunables: const (a bound against nonsense in a file)
        const RELIEF: f64 = 16.0; // tunables: const (a bound against nonsense in a file)
        self.breaks.check().map_err(|e| e.0)?;
        let within = |name: &str, v: f64, lo: f64, hi: f64| {
            if (lo..=hi).contains(&v) { Ok(()) } else { Err(format!("{name} is {v}, not from {lo} to {hi}")) }
        };
        within("wall_m", self.wall_m, WALL.0, WALL.1)?;
        within("relief", self.inside.relief, 0.0, RELIEF)?;
        within("roughness", f64::from(self.inside.roughness), 0.0, 1.0)?;
        within("metalness", f64::from(self.inside.metalness), 0.0, 1.0)
    }
}
