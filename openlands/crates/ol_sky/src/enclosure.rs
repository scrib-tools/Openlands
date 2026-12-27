//! Whether the camera stands inside a place under the open sky (`docs/specs/exposure-tonemap.md` "Inside a place under the
//! open sky"): how much of the sky it sees, and how far the eye opens for that. Under the open sky the eye follows
//! only part of what is darker than its place, so a grey day stays darker than a clear one; a room entered on foot belongs to
//! the same place, and there the eye has to open. The host looks ([`SkyShare`]); the exposure asks [`EnclosureSettings`].

use glam::Vec3;
use ol_tunables::{AnyDef, Cost, Def, Effect, FeatureSwitch, Group, Net, Scope, Source, Unit, def};

use crate::exposure::Adaptation;

const fn post(d: Def<f32>) -> Def<f32> {
    d.group(Group::Post).scope(Scope::Player).net(Net::Presentation)
}

/// `exposure.enclosed.enabled`.
// spec: openlands/docs/specs/exposure-tonemap.md
pub const ENABLED: Def<bool> = def!(bool "exposure.enclosed.enabled" = false)
    .help("Eye adaptation: in a house, a cave or a hall entered from the street the eye opens further than in the open (off until the owner passed its look)")
    .source(Source::Guess)
    .group(Group::Post)
    .scope(Scope::Player)
    .net(Net::Presentation);

/// `exposure.enclosed.dark`: [`EnclosureSettings::dark`].
pub const DARK: Def<f32> = post(
    def!(float "exposure.enclosed.dark" = 0.85)
        .range(0.0, 0.95)
        .unit(Unit::Ratio)
        .help("Eye adaptation: share followed of a darker scene where no sky is seen (never less than in the open)")
        .source(Source::Guess),
);

/// `exposure.enclosed.closed_sky`: [`EnclosureSettings::closed_sky`].
pub const CLOSED_SKY: Def<f32> = post(
    def!(float "exposure.enclosed.closed_sky" = 0.1)
        .range(0.0, 1.0)
        .unit(Unit::Ratio)
        .help("Eye adaptation: with this share of the sky in sight, or less, the camera counts as inside")
        .source(Source::Guess),
);

/// `exposure.enclosed.open_sky`: [`EnclosureSettings::open_sky`].
pub const OPEN_SKY: Def<f32> = post(
    def!(float "exposure.enclosed.open_sky" = 0.4)
        .range(0.0, 1.0)
        .unit(Unit::Ratio)
        .help("Eye adaptation: from this share of the sky in sight the camera counts as outside")
        .source(Source::Guess),
);

/// `exposure.enclosed.ease_s`: [`EnclosureSettings::ease_s`].
pub const EASE_S: Def<f32> = post(
    def!(float "exposure.enclosed.ease_s" = 0.4)
        .range(0.0, 5.0)
        .unit(Unit::Seconds)
        .help("Eye adaptation: how slowly the camera goes from outside to inside in a doorway (0: at once); the eye's own speeds come on top")
        .source(Source::Guess),
);

/// This module's tunables.
pub const TUNABLES: &[&dyn AnyDef] = &[&ENABLED, &DARK, &CLOSED_SKY, &OPEN_SKY, &EASE_S];

/// The feature switch on [`ENABLED`].
// spec: openlands/docs/specs/exposure-tonemap.md
pub const SWITCH: FeatureSwitch = FeatureSwitch::new(&ENABLED).label("The eye opens further inside").effect(Effect::Skips).cost(&[Cost::Cpu("camera_enclosure")]).at(file!(), line!());

/// What the eye does inside.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EnclosureSettings {
    pub enabled: bool,
    /// Share followed of a darker scene where no sky is seen.
    pub dark: f32,
    /// Shares of the sky in sight between which outside turns into inside.
    pub closed_sky: f32,
    pub open_sky: f32,
    pub ease_s: f32,
}

impl Default for EnclosureSettings {
    fn default() -> Self {
        Self {
            enabled: ENABLED.default_value(),
            dark: DARK.default_value(),
            closed_sky: CLOSED_SKY.default_value(),
            open_sky: OPEN_SKY.default_value(),
            ease_s: EASE_S.default_value(),
        }
    }
}

impl EnclosureSettings {
    /// How much the camera is inside, 0 to 1, for the share of the sky it sees. Off: never.
    #[must_use]
    pub fn inside(&self, sky: f32) -> f32 {
        if !self.enabled || !sky.is_finite() {
            return 0.0;
        }
        let t = ((self.open_sky - sky) / (self.open_sky - self.closed_sky).max(1e-4)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    }

    /// The eye of the open, opened further by how much the camera is `inside`: never a smaller share than it had.
    #[must_use]
    pub fn eye(&self, open: Adaptation, inside: f32) -> Adaptation {
        let further = |share: f32| share + (self.dark - share).max(0.0) * inside.clamp(0.0, 1.0);
        Adaptation { dark_near: further(open.dark_near), dark_far: further(open.dark_far), ..open }
    }
}

/// How many ways the sky is looked for.
pub const RAYS: usize = 16; // tunables: const (sample layout: steps of 6 %, far under closed_sky to open_sky)
/// How far a roof, wall or hill is looked for, metres.
pub const REACH_M: f32 = 60.0; // tunables: const (reach: over the highest hall)
/// Ways looked at in one frame.
const PER_FRAME: usize = 2; // tunables: const (cadence: a full round in 8 frames, far under the eye's own second)
/// The lowest way's height, as the sine of its angle over the horizon: lower ones only find the next house.
const LOWEST: f32 = 0.2; // tunables: const (sample layout: 12 degrees)

/// The `i`-th way to look: a golden-angle spiral over the sky, every way standing for the same share of it.
#[must_use]
pub fn ray(i: usize) -> Vec3 {
    #[expect(clippy::cast_precision_loss, reason = "16 ways")]
    let (i, n) = ((i % RAYS) as f32, RAYS as f32);
    let up = LOWEST + (1.0 - LOWEST) * (i + 0.5) / n;
    let round = i * std::f32::consts::PI * (3.0 - 5.0_f32.sqrt());
    let flat = (1.0 - up * up).max(0.0).sqrt();
    Vec3::new(flat * round.cos(), up, flat * round.sin())
}

/// The share of the sky a camera sees: every way at the first look, then a few each frame, eased.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SkyShare {
    open: [bool; RAYS],
    next: usize,
    /// `None` before the first look.
    share: Option<f32>,
}

impl SkyShare {
    /// The share after this frame. `blocked`: something stands within [`REACH_M`] that way.
    pub fn look(&mut self, dt: f32, ease_s: f32, mut blocked: impl FnMut(Vec3) -> bool) -> f32 {
        let ways = if self.share.is_none() { RAYS } else { PER_FRAME };
        for _ in 0..ways {
            self.open[self.next] = !blocked(ray(self.next));
            self.next = (self.next + 1) % RAYS;
        }
        #[expect(clippy::cast_precision_loss, reason = "16 ways")]
        let seen = self.open.iter().filter(|o| **o).count() as f32 / RAYS as f32;
        let step = if ease_s > 0.0 { 1.0 - (-dt.max(0.0) / ease_s).exp() } else { 1.0 };
        let share = self.share.map_or(seen, |s| s + (seen - s) * step);
        self.share = Some(share);
        share
    }

    /// Looks everywhere at once the next time: another place, or nothing asked for a while.
    pub fn forget(&mut self) {
        *self = Self::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exposure::{Anchor, ExposureSettings};
    use crate::{ExposureRange, exposure};

    fn on() -> EnclosureSettings {
        EnclosureSettings { enabled: true, ..EnclosureSettings::default() }
    }

    /// The readings of 2026-12-27 (a clear noon street, the house on it) and 2026-12-08 (Overcast), on the base game's values.
    #[test]
    fn the_room_opens_and_a_grey_street_stays() {
        let s = ExposureSettings { adaptation: Adaptation { dark_near: 0.35, ..Adaptation::default() }, ..ExposureSettings::default() };
        let (anchor, range) = (Anchor { reference_ev100: 14.0, expected_ev100: 14.3 }, ExposureRange { min_ev100: 4.5, max_ev100: 16.0 });
        let settled = |e: &EnclosureSettings, sky: f32, metered: f32| {
            let eye = ExposureSettings { adaptation: e.eye(s.adaptation, e.inside(sky)), ..s };
            eye.settled(&anchor, &range, metered)
        };
        let off = EnclosureSettings::default();
        assert!((settled(&off, 0.0, 10.09) - 11.75).abs() < 0.03, "as read in the game: {}", settled(&off, 0.0, 10.09));
        assert!(14.0 - settled(&on(), 0.0, 10.09) > 3.5, "the room: {}", settled(&on(), 0.0, 10.09));
        for metered in [11.91, 14.3, 15.6] {
            assert!((settled(&on(), 0.6, metered) - settled(&off, 0.6, metered)).abs() < f32::EPSILON, "in the open nothing changes, {metered}");
        }
    }

    #[test]
    fn inside_grows_as_the_sky_goes() {
        let e = on();
        assert!(e.inside(0.0) >= 1.0 && e.inside(0.1) >= 1.0 && e.inside(0.4) <= 0.0 && e.inside(1.0) <= 0.0);
        assert!(e.inside(0.2) > e.inside(0.3) && e.inside(0.3) > 0.0);
        assert!(e.inside(f32::NAN) <= 0.0 && EnclosureSettings::default().inside(0.0) <= 0.0, "off, or nothing known: outside");
        // A mod may let the eye of the open follow more than the room's share: it never loses any.
        let wide = Adaptation { dark_near: 0.9, dark_far: 0.95, ..Adaptation::default() };
        assert_eq!(e.eye(wide, 1.0), wide);
        assert!(e.eye(Adaptation::default(), 1.0).bright_far.total_cmp(&exposure::BRIGHT_FAR.default_value()).is_eq(), "the bright side is left alone");
    }

    #[test]
    fn the_look_round() {
        for i in 0..RAYS {
            assert!((ray(i).length() - 1.0).abs() < 1e-5 && ray(i).y >= LOWEST, "{i}: {:?}", ray(i));
        }
        let mut s = SkyShare::default();
        assert!(s.look(0.0, 0.4, |_| false) >= 1.0, "all at the first look");
        // Through a door: under a roof now, and it goes down without a jump.
        let mut last = 1.0;
        for _ in 0..240 {
            let now = s.look(1.0 / 60.0, 0.4, |_| true);
            assert!(now <= last && last - now < 0.05, "{last} {now}");
            last = now;
        }
        assert!(last < 0.02, "{last}");
        s.forget();
        assert!(s.look(0.0, 0.4, |d| d.x > 0.0) > 0.3, "at once after a cut");
        assert!(SkyShare::default().look(0.0, 0.4, |d| d.y > 0.8) > 0.6, "an awning overhead is no room");
    }
}
