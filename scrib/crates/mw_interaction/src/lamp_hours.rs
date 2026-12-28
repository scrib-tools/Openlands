//! Which placed lights are lamps that rest while nobody needs them (`openlands/docs/specs/lamp-hours.md`), as records
//! (`base/records/lamp_hours.ron`, patchable by any mod): the content files mark a camp fire and a lantern alike, and many a street lamp not at all.

use ol_records::{RecordDb, RecordError, glob};
use serde::{Deserialize, Serialize};

/// Record kind of a [`LampKind`].
// content: code (the id of a record format, not of a record)
pub const KIND: &str = "mw.light.hours";

/// Lights that are one kind of lamp.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LampKind {
    /// Patterns (`*`, `?`) of the lights' record ids.
    pub lights: Vec<String>,
    /// The ones of them that are none.
    #[serde(default)]
    pub not: Vec<String>,
}

impl LampKind {
    #[must_use]
    pub fn takes(&self, id: &str) -> bool {
        let any = |names: &[String]| names.iter().any(|p| glob(p, id));
        any(&self.lights) && !any(&self.not)
    }
}

/// Every kind of lamp of the loaded records.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LampKinds(Vec<LampKind>);

impl LampKinds {
    #[must_use]
    pub fn of(db: &RecordDb) -> Self {
        Self(db.iter::<LampKind>().map(|(_, k)| k.clone()).collect())
    }

    /// Whether the light `id` (any case) keeps hours.
    #[must_use]
    pub fn keeps_hours(&self, id: &str) -> bool {
        self.0.iter().any(|k| k.takes(id))
    }
}

/// Registers [`KIND`] with `db`.
pub fn register_kinds(db: &mut RecordDb) -> Result<(), RecordError> {
    db.register_serde::<LampKind>(KIND)
}
