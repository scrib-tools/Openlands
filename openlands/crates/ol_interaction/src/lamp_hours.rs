//! Lamps that burn when somebody needs them (`docs/specs/lamp-hours.md`): out on a clear day, lit in the evening, at night and
//! in bad weather. Pure; the shell feeds it the world ([`LampWorld`]) and shows what it says.
//!
//! - **A lamp** burns while it is *lit* (as people left it, saved) and does not *rest* (never saved).
//! - **The need** ([`LampNeed`]) turns: each lamp wakes or goes to rest once, after a delay of its own, so that a street does not
//!   switch as one. A jump of the clock, the first reading and a lamp that streams in have no delay.
//! - **By hand** ([`LampHours::touched`]): lit while it rests, it burns until the need turns next. Put out while needed, it stays
//!   out; put out while nobody needs it, it only rests.
//! - **Tended** lamps ([`LampHours::set_tended`]: a lamplighter's round) follow the night some hours later: that long they wait for him.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use ol_world::PlacementId;
use serde::{Deserialize, Serialize};

/// A step of the clock above this between two readings is a jump (a wait, a journey), not time that passes, hours.
// tunables: const (tells a skipped clock from a running one: 300 times real time at 60 readings a second is 0.0014)
const JUMP_H: f32 = 0.05;
/// Hours of a day.
// tunables: const (unit)
const DAY_H: f32 = 24.0;

/// What the lamps go by, as the host reads it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LampWorld {
    /// Hour of the day, 0..24.
    pub hour: f32,
    /// The night starts and ends at these hours; equal: no night.
    pub dusk_h: f32,
    pub dawn_h: f32,
    /// How much the weather asks for lamps, 0..1.
    pub weather: f32,
}

impl LampWorld {
    fn night(&self, later_h: f32) -> bool {
        let h = (self.hour - later_h).rem_euclid(DAY_H);
        if self.dusk_h > self.dawn_h { h >= self.dusk_h || h < self.dawn_h } else { self.dusk_h <= h && h < self.dawn_h }
    }
}

/// The settings (`interact.lamp_hours.*`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LampRules {
    /// Off: every lamp is needed at all times.
    pub enabled: bool,
    /// The slowest lamp follows a turn of the need after this long, s.
    pub spread_s: f32,
    /// The weather asks for lamps from this strength on, until it is below the second.
    pub weather_on: f32,
    pub weather_off: f32,
    /// Tended lamps follow the night this much later, h.
    pub tended_grace_h: f32,
}

/// Who needs lamps now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LampNeed {
    pub night: bool,
    /// The night of the tended lamps.
    pub tended_night: bool,
    pub weather: bool,
}

impl LampNeed {
    /// Lamps burn at all times.
    pub const ALWAYS: Self = Self { night: true, tended_night: true, weather: false };

    const fn wants(self, tended: bool) -> bool {
        self.weather || if tended { self.tended_night } else { self.night }
    }

    /// Nobody needs a lamp: neither night nor bad weather.
    const fn none(self) -> bool {
        !self.night && !self.weather
    }
}

/// Since when a group of lamps is wanted, or not.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Turn {
    wanted: bool,
    at_s: f64,
}

#[allow(clippy::struct_excessive_bools)] // four facts that go their own ways
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Lamp {
    lit: bool,
    rests: bool,
    tended: bool,
    /// The need it last followed.
    followed: bool,
}

impl Lamp {
    const fn burns(self) -> bool {
        self.lit && !self.rests
    }
}

/// Every lamp that keeps hours (module docs).
#[derive(Clone, Debug, PartialEq)]
pub struct LampHours {
    need: LampNeed,
    /// The free lamps' turn and the tended ones'.
    turns: [Turn; 2],
    spread_s: f32,
    last_hour: Option<f32>,
    lamps: BTreeMap<PlacementId, Lamp>,
    tended: Arc<BTreeSet<PlacementId>>,
    /// Some lamp has not followed its turn yet.
    running: bool,
}

impl Default for LampHours {
    fn default() -> Self {
        let turn = Turn { wanted: true, at_s: f64::NEG_INFINITY };
        // tunables: const (nothing read yet; `read` writes interact.lamp_hours.spread_s)
        Self { need: LampNeed::ALWAYS, turns: [turn; 2], spread_s: 0.0, last_hour: None, lamps: BTreeMap::new(), tended: Arc::default(), running: false }
    }
}

/// A lamp's own share of the spread, 0..1, the same each time (`SplitMix64`'s finaliser).
fn share(id: PlacementId) -> f64 {
    #[expect(clippy::cast_possible_truncation, reason = "both halves of the id are mixed in")]
    let mut z = ((id.0 ^ (id.0 >> 64)) as u64).wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    f64::from(u32::try_from((z ^ (z >> 31)) >> 32).unwrap_or(u32::MAX)) / f64::from(u32::MAX)
}

impl LampHours {
    /// Reads the world at `now_s` (seconds that pass while the game runs).
    pub fn read(&mut self, world: &LampWorld, rules: &LampRules, now_s: f64) {
        let jumped = self.last_hour.is_none_or(|h| {
            let d = (world.hour - h).rem_euclid(DAY_H);
            d.min(DAY_H - d) > JUMP_H
        });
        let need = if rules.enabled {
            let from = if self.need.weather { rules.weather_off } else { rules.weather_on };
            LampNeed { night: world.night(0.0), tended_night: world.night(rules.tended_grace_h), weather: world.weather >= from }
        } else {
            LampNeed::ALWAYS
        };
        // The switch turned: at once too.
        let at_once = jumped || self.last_hour.is_none() || !rules.enabled;
        self.last_hour = rules.enabled.then_some(world.hour);
        let worse = need.weather && !self.need.weather;
        self.need = need;
        self.spread_s = rules.spread_s;
        for (i, turn) in self.turns.iter_mut().enumerate() {
            let wanted = need.wants(i == 1);
            if turn.wanted != wanted {
                *turn = Turn { wanted, at_s: now_s };
                self.running = true;
            }
            if worse {
                turn.at_s = now_s;
            }
            if at_once {
                turn.at_s = f64::NEG_INFINITY;
            }
        }
        // Bad weather wakes also what somebody put to rest while its group was still wanted (a lamplighter at dawn).
        if worse {
            self.lamps.values_mut().filter(|l| l.rests).for_each(|l| l.followed = false);
            self.running = true;
        }
    }

    /// The lamps whose time has come by `now_s`: which now burn or no longer do.
    pub fn step(&mut self, now_s: f64) -> Vec<(PlacementId, bool)> {
        let mut turned = Vec::new();
        if !self.running {
            return turned;
        }
        self.running = false;
        for (id, lamp) in &mut self.lamps {
            let turn = self.turns[usize::from(lamp.tended)];
            if lamp.followed == turn.wanted {
                continue;
            }
            if now_s < turn.at_s + share(*id) * f64::from(self.spread_s) {
                self.running = true;
                continue;
            }
            let was = lamp.burns();
            lamp.followed = turn.wanted;
            lamp.rests = !turn.wanted;
            if lamp.burns() != was {
                turned.push((*id, lamp.burns()));
            }
        }
        turned
    }

    /// A lamp came into the world, `lit` as people left it; one that is there keeps its rest. Whether it burns.
    pub fn add(&mut self, id: PlacementId, lit: bool) -> bool {
        let tended = self.tended.contains(&id);
        let wanted = self.turns[usize::from(tended)].wanted;
        let lamp = self.lamps.entry(id).or_insert(Lamp { lit, rests: !wanted, tended, followed: wanted });
        lamp.lit = lit;
        lamp.burns()
    }

    /// It left the world.
    pub fn remove(&mut self, id: PlacementId) {
        self.lamps.remove(&id);
    }

    /// The lamps somebody goes round to light and put out; the same list again costs nothing.
    pub fn set_tended(&mut self, tended: &Arc<BTreeSet<PlacementId>>) {
        if Arc::ptr_eq(&self.tended, tended) {
            return;
        }
        for (id, lamp) in &mut self.lamps {
            lamp.tended = tended.contains(id);
        }
        self.tended = Arc::clone(tended);
        self.running = true;
    }

    /// Somebody or something lit it or put it out (module docs, "By hand").
    pub fn touched(&mut self, id: PlacementId, lit: bool) {
        let idle = self.need.none();
        let Some(lamp) = self.lamps.get_mut(&id) else { return };
        lamp.rests = !lit && idle;
        lamp.lit = lit || idle;
    }

    /// Whether it burns; `None`: it keeps no hours.
    #[must_use]
    pub fn burns(&self, id: PlacementId) -> Option<bool> {
        self.lamps.get(&id).map(|l| l.burns())
    }

    /// Whether people left it lit, which is what is saved; `None`: it keeps no hours.
    #[must_use]
    pub fn left_lit(&self, id: PlacementId) -> Option<bool> {
        self.lamps.get(&id).map(|l| l.lit)
    }

    /// Bad weather asks for lamps.
    #[must_use]
    pub const fn weather(&self) -> bool {
        self.need.weather
    }

    #[must_use]
    pub const fn need(&self) -> LampNeed {
        self.need
    }
}
