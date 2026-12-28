//! Emitter classes on the NIF content's glowing surfaces (`openlands/docs/specs/emitters.md` E1): a NIF emissive
//! colour (glowing through the base texture) or a glow map takes the terms of its `ol.render.emitter_class` instead of
//! the classic "fully lit at the interior exposure" ([`crate::emissive_nits`], weight 1).
//!
//! - `render.emitters` ([`EMITTERS`]): `classic` = the materials exactly as before; `classes` = the class terms.
//! - Source kinds this adapter names for the classes' `sources`: [`SOURCE_EMISSIVE`], [`SOURCE_GLOW_MAP`],
//!   [`SOURCE_FLAME`] (E2: emitting particle systems, drawn by `particles.wesl` from [`class_terms`]). A class's
//!   `matches` claim surfaces by their emissive texture's path (models: not yet, the cooked path shares a material
//!   across models).
//! - Each class gets live tunables, `render.emitter.<class>.nits`, `.floor` and `.tint_{r,g,b}`, registered from the records (their
//!   defaults; a records reload writes the new values at the `Mod` layer), so a slider moves every surface of the class.
//!   The start's classes register in `PreStartup`, before a scene kit binds its rows in `PostStartup`.
//! - Materials are made with the terms live when they load (the loaders read [`ACTIVE`]); a switch or slider change
//!   rewrites the ones already loaded ([`EmitterRegistry`]). Materials made at run time by game code
//!   ([`crate::set_emissive`] on a clone: actor effects) take the live terms when they are set, and keep them until set
//!   again. Particle materials follow [`generation`] (`crate::particles::sync_flames`, chained after [`sync`]).

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex, PoisonError, RwLock};

use bevy::prelude::*;
use ol_emitters::{Classes, Terms};
use ol_tunables_bevy::ol_tunables::{Def, Group, RegisterError, Source, Spec, TunableId, def};
use ol_tunables_bevy::{SetBy, TunableSystems, Tunables, TunablesAppExt};

/// The source kinds this adapter names (defined beside the far bake's adapter, which resolves the same classes for
/// blended far proxies, E1c).
pub use mw_bake::far::{SOURCE_EMISSIVE, SOURCE_FLAME, SOURCE_GLOW_MAP};

/// The two sides of [`EMITTERS`].
pub const EMITTER_MODES: &[&str] = &["classic", "classes"];

/// `render.emitters`: `classic` keeps every glowing surface "fully lit at the interior exposure" (black by day, as
/// before); `classes`, the default since 2026-12-15 (the Ghostfence glows only with it, BG-292), gives each its emitter
/// class's brightness (emitters.md). Live.
pub const EMITTERS: Def<&'static str> = def!(choice "render.emitters" = "classes")
    .choices(EMITTER_MODES)
    .help("Glowing surfaces: `classic` as before, `classes` the emitter classes' brightness (emitters.md)")
    .source(Source::Guess)
    .group(Group::Post);

/// Upper end of the per-class sliders, nits (the format's default cap).
// tunables: const (slider range, the class's own `max_nits` caps the value)
const MAX_SLIDER_NITS: f64 = ol_emitters::DEFAULT_MAX_NITS as f64;

/// Upper end of the per-class tint sliders (a tint is a colour in 0-1; a record may go past it).
// tunables: const (slider range)
const MAX_TINT: f64 = 4.0;

/// An emitting surface's content: what its class and terms are computed from.
#[derive(Clone, Debug, PartialEq)]
pub struct Tag {
    pub source: &'static str,
    /// "Fully lit" = 1 (the NIF's linear emissive colour; white for a glow map).
    pub colour: LinearRgba,
    /// The emissive texture's VFS reference, for the classes' `matches`.
    pub texture: Option<String>,
    /// The material's lit look (base colour, reflectance): a self-lit class takes it away
    /// (`ol_emitters::EmitterClass::self_lit`) and any other terms put it back. `None`: a material whose base this
    /// module leaves alone (run-time emissive on a clone, [`crate::set_emissive`]): it takes a class's brightness only.
    pub lit: Option<(Color, f32)>,
}

/// What the loaders and [`crate::set_emissive`] read: the switch, the classes and their live values.
#[derive(Clone, Debug, Default, PartialEq)]
struct Active {
    on: bool,
    classes: Classes,
    /// Live `(nits, floor, tint)` by class (the tunables).
    live: HashMap<String, (f32, f32, [f32; 3])>,
}

static ACTIVE: LazyLock<RwLock<Active>> = LazyLock::new(Default::default);

/// Bumped each time [`ACTIVE`] changes (switch, classes, a slider): materials that read [`class_terms`] re-read them.
static GENERATION: AtomicU64 = AtomicU64::new(0);

/// How many times the live terms changed; a system holding materials made from [`class_terms`] compares it.
pub fn generation() -> u64 {
    GENERATION.load(Ordering::Acquire)
}

/// The terms of the class that takes a surface of `source` with `texture`, or `None` with `render.emitters` on
/// `classic` or when no class takes it (the caller keeps its classic path).
pub fn class_terms(source: &str, texture: Option<&str>) -> Option<Terms> {
    class_terms_in(&ACTIVE.read().unwrap_or_else(PoisonError::into_inner), source, texture)
}

fn class_terms_in(active: &Active, source: &str, texture: Option<&str>) -> Option<Terms> {
    if !active.on {
        return None;
    }
    let name = active.classes.resolve(source, texture, "")?;
    let class = active.classes.get(name)?;
    let (nits, floor, tint) = active.live.get(name).copied().unwrap_or((class.nits, class.min_on_screen, class.tint));
    Some(class.terms_live(nits, floor, tint))
}

/// Every class's live terms, by class name; empty with `render.emitters` on `classic` (the far field's
/// `ol_lod_bevy::FarEmitterTerms`, re-read when [`generation`] changes).
pub fn live_class_terms() -> HashMap<String, Terms> {
    let active = ACTIVE.read().unwrap_or_else(PoisonError::into_inner);
    if !active.on {
        return HashMap::new();
    }
    active
        .classes
        .iter()
        .map(|(name, class)| {
            let (nits, floor, tint) = active.live.get(name).copied().unwrap_or((class.nits, class.min_on_screen, class.tint));
            (name.to_owned(), class.terms_live(nits, floor, tint))
        })
        .collect()
}

/// The terms a surface of `source` with `texture` takes now: classic `(emissive_nits, 1)`, or its class's.
pub fn terms(source: &str, texture: Option<&str>) -> Terms {
    let active = ACTIVE.read().unwrap_or_else(PoisonError::into_inner);
    terms_in(&active, source, texture)
}

fn terms_in(active: &Active, source: &str, texture: Option<&str>) -> Terms {
    class_terms_in(active, source, texture).unwrap_or(Terms { scale: crate::emissive_nits(), weight: 1.0, self_lit: false, tint: [1.0; 3] })
}

/// Sets `material`'s emissive from `tag` with the live terms. A self-lit class also takes the scene light away:
/// no diffuse (black base colour, its alpha kept) and no specular, the texture glowing in the colour's hue.
pub fn apply(material: &mut StandardMaterial, tag: &Tag) {
    let (base_color, reflectance, emissive, weight) = look(tag, material);
    (material.base_color, material.reflectance, material.emissive, material.emissive_exposure_weight) = (base_color, reflectance, emissive, weight);
}

/// What [`apply`] sets: base colour, reflectance, emissive and exposure weight.
fn look(tag: &Tag, material: &StandardMaterial) -> (Color, f32, LinearRgba, f32) {
    let t = terms(tag.source, tag.texture.as_deref());
    let (base, reflectance) = tag.lit.unwrap_or((material.base_color, material.reflectance));
    if let (true, Some(_)) = (t.self_lit, tag.lit) {
        let max = tag.colour.red.max(tag.colour.green).max(tag.colour.blue);
        if max <= 0.0 || !max.is_finite() {
            return (Color::BLACK.with_alpha(base.alpha()), 0.0, LinearRgba::BLACK, t.weight);
        }
        let [r, g, b] = ol_emitters::hue([tag.colour.red, tag.colour.green, tag.colour.blue]);
        return (Color::BLACK.with_alpha(base.alpha()), 0.0, tinted(LinearRgba::rgb(r, g, b), t.tint) * t.scale, t.weight);
    }
    (base, reflectance, tinted(tag.colour, t.tint) * t.scale, t.weight)
}

/// `colour` times a class's tint per channel (white: untouched, bit for bit).
fn tinted(colour: LinearRgba, tint: [f32; 3]) -> LinearRgba {
    LinearRgba { red: colour.red * tint[0], green: colour.green * tint[1], blue: colour.blue * tint[2], alpha: colour.alpha }
}

/// A made material's identity until it reaches `Assets` (loaders run off the main world and the streamed statics'
/// mapper returns a bare material): optional emissive & base textures, emissive, weight, base colour and
/// reflectance bits so distinct untextured materials never collide.
type Key = (Option<AssetId<Image>>, Option<AssetId<Image>>, [u32; 3], u32, [u32; 4], u32);

fn key(material: &StandardMaterial) -> Option<Key> {
    let texture = material.emissive_texture.as_ref().map(Handle::id);
    let e = material.emissive;
    if texture.is_none() && e.red == 0.0 && e.green == 0.0 && e.blue == 0.0 {
        return None;
    }
    let base_tex = material.base_color_texture.as_ref().map(Handle::id);
    let b = material.base_color.to_linear();
    Some((
        texture,
        base_tex,
        [e.red.to_bits(), e.green.to_bits(), e.blue.to_bits()],
        material.emissive_exposure_weight.to_bits(),
        [b.red.to_bits(), b.green.to_bits(), b.blue.to_bits(), b.alpha.to_bits()],
        material.reflectance.to_bits(),
    ))
}

/// Applies an animated NIF emissive colour (`linear`, 1 = "fully lit") to `cur`, preserving the material's
/// emitter class, texture match, `self_lit` mode and tint when tracked in `registry`. Returns the new
/// `(base_color, reflectance, emissive, weight)` only when any value changed beyond the controller's step
/// tolerance, so callers avoid redundant `Assets::get_mut` writes.
pub(crate) fn animated_emissive_look(
    id: AssetId<StandardMaterial>,
    cur: &StandardMaterial,
    linear: LinearRgba,
    registry: Option<&mut EmitterRegistry>,
) -> Option<(Color, f32, LinearRgba, f32)> {
    let next = if let Some(tag) = registry.and_then(|r| r.tagged.get_mut(&id)) {
        tag.colour = linear;
        look(tag, cur)
    } else {
        let fallback = Tag { source: SOURCE_EMISSIVE, colour: linear, texture: None, lit: None };
        look(&fallback, cur)
    };
    let cur_base = cur.base_color.to_linear();
    let next_base = next.0.to_linear();
    let dirty = (cur.emissive.red - next.2.red).abs() > 1e-2
        || (cur.emissive.green - next.2.green).abs() > 1e-2
        || (cur.emissive.blue - next.2.blue).abs() > 1e-2
        || (cur.emissive_exposure_weight - next.3).abs() > 1e-4
        || (cur.reflectance - next.1).abs() > 1e-4
        || (cur_base.red - next_base.red).abs() > 1e-3
        || (cur_base.green - next_base.green).abs() > 1e-3
        || (cur_base.blue - next_base.blue).abs() > 1e-3
        || (cur_base.alpha - next_base.alpha).abs() > 1e-3;
    dirty.then_some(next)
}

/// Updates a tracked emitter's stored lit diffuse RGB (preserving its alpha) so later emissive or slider
/// updates never clobber animated diffuse colours. Returns `true` when the surface is currently drawn by a
/// `self_lit` class (so callers keep `base_color` black).
pub(crate) fn update_animated_diffuse(
    id: AssetId<StandardMaterial>,
    diffuse: Color,
    registry: Option<&mut EmitterRegistry>,
) -> bool {
    let Some(tag) = registry.and_then(|r| r.tagged.get_mut(&id)) else { return false };
    if let Some((base, _)) = &mut tag.lit {
        *base = diffuse.with_alpha(base.alpha());
    }
    terms(tag.source, tag.texture.as_deref()).self_lit
}

/// Updates a tracked emitter's stored lit alpha so later emissive or slider updates never clobber animated alpha.
pub(crate) fn update_animated_alpha(
    id: AssetId<StandardMaterial>,
    alpha: f32,
    registry: Option<&mut EmitterRegistry>,
) {
    if let Some(tag) = registry.and_then(|r| r.tagged.get_mut(&id))
        && let Some((base, _)) = &mut tag.lit
    {
        base.set_alpha(alpha);
    }
}

/// Pending tags of made emitting materials by [`Key`]; [`register_added`] pops one entry per arriving
/// material so later untracked `set_emissive` materials with matching bits are never hijacked.
static NOTED: LazyLock<Mutex<HashMap<Key, VecDeque<Tag>>>> = LazyLock::new(Default::default);

/// Notes a finished emitting material's tag for [`EmitterRegistry`].
pub fn note(material: &StandardMaterial, tag: Tag) {
    if let Some(k) = key(material) {
        NOTED.lock().unwrap_or_else(PoisonError::into_inner).entry(k).or_default().push_back(tag);
    }
}

/// The loaded emitting materials and their tags, rewritten when the switch or a class changes.
#[derive(Resource, Default, Debug)]
pub struct EmitterRegistry {
    pub tagged: HashMap<AssetId<StandardMaterial>, Tag>,
}

/// The content's emitter classes (`ol.render.emitter_class` records); the game sets it from its records (and again
/// after a records reload). Empty: `classes` has no class, every surface stays classic.
#[derive(Resource, Default, Clone, Debug, PartialEq)]
pub struct EmitterClasses(pub Classes);

/// [`EMITTERS`] bound.
#[derive(Resource, Default, Clone, Copy, Debug, PartialEq, Eq)]
pub struct EmitterSwitch {
    pub classes: bool,
}

/// One class's live tunables.
struct ClassIds {
    name: String,
    nits: TunableId,
    floor: TunableId,
    /// `tint_r`, `tint_g`, `tint_b`.
    tint: [TunableId; 3],
}

/// The per-class tunables registered so far.
#[derive(Resource, Default)]
struct ClassTunables(Vec<ClassIds>);

/// Adds the switch, the registry and their systems (`MwAssetsPlugin` does; tests of the switch do it alone).
pub fn add(app: &mut App) {
    app.init_resource::<EmitterSwitch>()
        .init_resource::<EmitterRegistry>()
        .init_resource::<EmitterClasses>()
        .init_resource::<ClassTunables>();
    let _ = app.add_tunable(&EMITTERS).bind_resource(|s: &mut EmitterSwitch, v| s.classes = v == "classes").id();
    // The classes the app starts with (inserted while plugins build) get their tunables before `PostStartup`, where a
    // scene kit checks its rows' bindings; later classes (a records reload) in `PreUpdate`.
    app.add_systems(PreStartup, register_class_tunables);
    // Particle materials exist where the particle material is (the game; not the switch's own tests).
    let flames = crate::particles::sync_flames.run_if(resource_exists::<Assets<crate::ParticleMaterial>>);
    app.add_systems(PreUpdate, (register_added, register_class_tunables, sync, flames).chain().after(TunableSystems::Bind));
}

/// Registers one class's `render.emitter.<class>.nits` / `.floor` / `.tint_r` / `.tint_g` / `.tint_b`, its record's
/// values as the defaults.
fn register_class(tunables: &mut Tunables, name: &str, class: &ol_emitters::EmitterClass) -> Result<ClassIds, Vec<RegisterError>> {
    let [nits, floor, r, g, b] = class_values(class);
    let spec = |field: &str, v: f64, max: f64, help: &str| {
        // tunables: not in the catalog (one set per emitter class of the loaded records; `register_classes` puts them in the generated folder)
        Spec::float(&format!("render.emitter.{name}.{field}"), v).float_range(0.0, max).help(help).group(Group::Post)
    };
    let tint_help = "Colour the class's light is multiplied by (linear); only its hue counts, the luminance is divided out so the glow keeps its brightness";
    let results = [
        tunables.0.register(spec("nits", nits, MAX_SLIDER_NITS, "Physical brightness of the class's texture value 1, nits (scaled by the exposure)")),
        tunables.0.register(spec("floor", floor, 10.0, "Brightness the class never goes under on screen (1 = its texture), whatever the exposure")),
        tunables.0.register(spec("tint_r", r, MAX_TINT, tint_help)),
        tunables.0.register(spec("tint_g", g, MAX_TINT, tint_help)),
        tunables.0.register(spec("tint_b", b, MAX_TINT, tint_help)),
    ];
    if let [Ok(nits), Ok(floor), Ok(r), Ok(g), Ok(b)] = results {
        Ok(ClassIds { name: name.to_owned(), nits, floor, tint: [r, g, b] })
    } else {
        Err(results.into_iter().filter_map(Result::err).collect())
    }
}

/// A class record's values, in the order of [`register_class`].
fn class_values(class: &ol_emitters::EmitterClass) -> [f64; 5] {
    [class.nits, class.min_on_screen, class.tint[0], class.tint[1], class.tint[2]].map(f64::from)
}

/// Every class's tunables in a store without an app (the generated tunables folder); the game warns about a class
/// it can't register.
pub fn register_classes(tunables: &mut Tunables, classes: &Classes) {
    for (name, class) in classes.iter() {
        let _warned_at_the_start = register_class(tunables, name, class);
    }
}

/// Registers the tunables of new classes; writes a changed record's values as what the content says, so a mod's line
/// stands above them.
fn register_class_tunables(classes: Res<EmitterClasses>, mut tunables: ResMut<Tunables>, mut known: ResMut<ClassTunables>) {
    if !classes.is_changed() {
        return;
    }
    for (name, class) in classes.0.iter() {
        if let Some(ids) = known.0.iter().find(|k| k.name == name) {
            let all = [ids.nits, ids.floor, ids.tint[0], ids.tint[1], ids.tint[2]];
            for (id, v) in all.into_iter().zip(class_values(class)) {
                if let Err(e) = tunables.0.set_by(id, v.into(), SetBy::Content) {
                    warn!("emitters: class {name}: {e}");
                }
            }
            continue;
        }
        match register_class(&mut tunables, name, class) {
            Ok(ids) => known.0.push(ids),
            Err(e) => warn!("emitters: class {name} has no live tunables: {e:?}"),
        }
    }
}

/// Puts the switch, the classes and their live values in [`ACTIVE`]; when they changed, rewrites the loaded materials.
fn sync(
    switch: Res<EmitterSwitch>,
    classes: Res<EmitterClasses>,
    tunables: Res<Tunables>,
    known: Res<ClassTunables>,
    registry: Res<EmitterRegistry>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let live = known
        .0
        .iter()
        .map(|k| {
            let tint = k.tint.map(|id| narrow(tunables.float(id)));
            (k.name.clone(), (narrow(tunables.float(k.nits)), narrow(tunables.float(k.floor)), tint))
        })
        .collect();
    let next = Active { on: switch.classes, classes: classes.0.clone(), live };
    {
        let mut active = ACTIVE.write().unwrap_or_else(PoisonError::into_inner);
        if *active == next {
            return;
        }
        *active = next;
        GENERATION.fetch_add(1, Ordering::AcqRel);
    }
    for (id, tag) in &registry.tagged {
        if let Some(mut m) = materials.get_mut(*id) {
            apply(&mut m, tag);
        }
    }
    info!("emitters: {} ({} classes), {} loaded surfaces rewritten", if switch.classes { "classes" } else { "classic" }, classes.0.iter().count(), registry.tagged.len());
}

/// A slider's value as the material's `f32` (its range is far inside `f32`).
#[allow(clippy::cast_possible_truncation)]
fn narrow(v: f64) -> f32 {
    v as f32
}

/// Tags arriving emitting materials ([`note`]) and drops removed ones. One made before a switch or slider change
/// that arrives after it is brought to the live terms.
fn register_added(mut events: MessageReader<AssetEvent<StandardMaterial>>, mut materials: ResMut<Assets<StandardMaterial>>, mut registry: ResMut<EmitterRegistry>) {
    let mut noted = None;
    for event in events.read() {
        match *event {
            AssetEvent::Added { id } => {
                let Some(k) = materials.get(id).and_then(key) else { continue };
                let noted = noted.get_or_insert_with(|| NOTED.lock().unwrap_or_else(PoisonError::into_inner));
                let tag = match noted.get_mut(&k) {
                    Some(queue) => {
                        let popped = queue.pop_front();
                        if queue.is_empty() {
                            noted.remove(&k);
                        }
                        let Some(tag) = popped else { continue };
                        tag
                    }
                    None => continue,
                };
                if materials.get(id).is_some_and(|m| (m.base_color, m.reflectance, m.emissive, m.emissive_exposure_weight) != look(&tag, m))
                    && let Some(mut m) = materials.get_mut(id)
                {
                    apply(&mut m, &tag);
                }
                registry.tagged.insert(id, tag);
            }
            AssetEvent::Removed { id } => {
                registry.tagged.remove(&id);
            }
            _ => {}
        }
    }
}

#[cfg(test)]
#[path = "emitters_tests.rs"]
mod tests;
