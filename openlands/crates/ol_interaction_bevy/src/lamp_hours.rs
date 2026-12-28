//! Lamps that burn when somebody needs them (`docs/specs/lamp-hours.md`): the shell of [`LampHours`].
//!
//! The host adds each lamp that keeps hours to [`LampClock`] when it comes into the world (`add` with its saved state) and takes it
//! out when it leaves, names the ones of a lamplighter's round, and writes [`LampSky`] each fixed tick. [`keep`] (`FixedUpdate`,
//! `InteractionSystems::Apply`, behind the registers) turns them: a registered light's state, its [`LIT`](ol_interaction::LIT) tag and AI
//! entry follow, and every lamp that turned is told as a [`LampTurned`], registered or not. That is no [`LightChanged`]: nobody in the
//! world did it, and nothing of it is saved.
//!
//! [`LightChanged`]: crate::LightChanged

use std::collections::BTreeSet;
use std::sync::Arc;

use bevy_ecs::prelude::*;
use bevy_time::{Fixed, Time};
use ol_interaction::LightState;
use ol_interaction::lamp_hours::{LampHours, LampWorld};
use ol_world::PlacementId;

use crate::light::sync;
use crate::{GameplayLights, InteractionSettings, InteractionStateTags, Lights};

/// Every lamp that keeps hours.
#[derive(Resource, Clone, Debug, Default)]
pub struct LampClock(pub LampHours);

/// The hour and the weather the lamps go by. Absent: they burn as people left them.
#[derive(Resource, Clone, Debug, Default, PartialEq)]
pub struct LampSky {
    pub world: LampWorld,
    /// The lamps of the lamplighters' rounds.
    pub tended: Arc<BTreeSet<PlacementId>>,
}

/// A lamp woke or went to rest: show it so.
#[derive(Message, Clone, Copy, Debug, PartialEq, Eq)]
pub struct LampTurned {
    pub placement: PlacementId,
    pub lit: bool,
}

#[allow(clippy::needless_pass_by_value, clippy::too_many_arguments)] // system parameters
pub(crate) fn keep(
    sky: Res<LampSky>,
    settings: Res<InteractionSettings>,
    time: Option<Res<Time<Fixed>>>,
    mut clock: ResMut<LampClock>,
    mut lights: ResMut<Lights>,
    mut tags: ResMut<InteractionStateTags>,
    mut gameplay: ResMut<GameplayLights>,
    mut out: MessageWriter<LampTurned>,
) {
    let now = time.map_or(0.0, |t| t.elapsed_secs_f64());
    clock.0.set_tended(&sky.tended);
    clock.0.read(&sky.world, &settings.0.lamp_hours, now);
    for (placement, lit) in clock.0.step(now) {
        if let Some(light) = lights.0.get_mut(&placement) {
            light.state = LightState { lit };
            sync(placement, light, &mut tags, &mut gameplay);
        }
        out.write(LampTurned { placement, lit });
    }
}
