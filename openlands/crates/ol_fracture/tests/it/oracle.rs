//! The port against the original: `oracle/oracle.json` holds what Overclock.js e2c84df answered in Node (`oracle/make.mjs`).

use glam::{DQuat, DVec3};
use ol_fracture::bodies::{bodies_wanted, groups, release};
use ol_fracture::{Cell, Form, Matter, Order, Pattern, Pose, Recipe, Side, Structure, cook};
use serde_json::Value;

const NEAR: f64 = 1e-9;

pub(crate) fn oracle() -> Value {
    serde_json::from_str(include_str!("../../oracle/oracle.json")).unwrap()
}

/// The original's numbers (`materials.js`, `physics/matter.js`).
pub(crate) fn matter(name: &str) -> Matter {
    use Pattern::{Aggregate, Courses, Grain, Radial};
    let of = |pattern, strength, pitch, reach, dust, splinters, (density, friction, bounce): (f64, f64, f64)| Matter {
        pattern,
        strength,
        pitch,
        reach,
        dust,
        splinters,
        density,
        friction,
        bounce,
        support: if pattern == Radial { vec![Side::Left, Side::Right, Side::Top, Side::Base] } else { vec![Side::Base] },
        limit: 512,
        life: 10.0,
        crumb: 0.048,
        crush: if name == "wood" { 6.0 } else { 3.0 },
    };
    match name {
        "brick" => of(Courses, 85.0, 0.24, 0.31, 1.0, 8, (1900.0, 0.65, 0.2)),
        "wood" => of(Grain, 55.0, 0.095, 0.46, 0.32, 34, (600.0, 0.45, 0.35)),
        "glass" => of(Radial, 6.0, 0.21, 0.55, 0.04, 26, (2500.0, 0.45, 0.65)),
        "concrete" => of(Aggregate, 160.0, 0.21, 0.38, 1.5, 12, (2400.0, 0.65, 0.2)),
        "stone" => of(Aggregate, 220.0, 0.32, 0.37, 0.8, 8, (2650.0, 0.65, 0.3)),
        other => panic!("{other}"),
    }
}

fn v3(v: &Value) -> DVec3 {
    DVec3::from_array(std::array::from_fn(|i| v[i].as_f64().unwrap()))
}

fn list(v: &Value) -> &[Value] {
    v.as_array().unwrap()
}

fn ids(v: &Value) -> Vec<u32> {
    list(v).iter().map(|i| u32::try_from(i.as_u64().unwrap()).unwrap()).collect()
}

fn recipe(v: &Value) -> Recipe {
    Recipe::new(matter(v["material"].as_str().unwrap()), v3(&v["size"]), u32::try_from(v["seed"].as_u64().unwrap()).unwrap()).unwrap()
}

fn side(v: &str) -> Side {
    match v {
        "left" => Side::Left,
        "right" => Side::Right,
        "base" => Side::Base,
        "top" => Side::Top,
        "back" => Side::Back,
        "front" => Side::Front,
        "joint" => Side::Joint,
        id => Side::Cell(id.parse().unwrap()),
    }
}

fn order(v: &Value) -> Order {
    match v["type"].as_str().unwrap() {
        "hit" => Order::Hit { at: v3(&v["at"]), energy: v["energy"].as_f64().unwrap() },
        "cut" => Order::Cut(side(v["side"].as_str().unwrap())),
        "release" => Order::Release(side(v["side"].as_str().unwrap())),
        "settle" => Order::Settle,
        other => panic!("{other}"),
    }
}

#[track_caller]
fn near(a: DVec3, b: &Value, what: &str) {
    assert!((a - v3(b)).abs().max_element() < NEAR, "{what}: {a} is not {b}");
}

#[track_caller]
fn close(a: f64, b: &Value, what: &str) {
    let b = b.as_f64().unwrap();
    assert!((a - b).abs() <= NEAR * b.abs().max(1.0), "{what}: {a} is not {b}");
}

#[test]
fn the_cells_are_the_originals() {
    for case in list(&oracle()["cells"]) {
        let name = format!("{} {}", case["material"], case["size"]);
        let hit = (!case["hit"].is_null()).then(|| v3(&case["hit"]));
        let cells = cook(&recipe(case), hit);
        let theirs = list(&case["cells"]);
        assert_eq!(cells.len(), theirs.len(), "{name}");
        for (c, t) in cells.iter().zip(theirs) {
            let name = format!("{name}, cell {}", c.id);
            near(c.at, &t["at"], &name);
            close(c.volume, &t["volume"], &name);
            assert_eq!(c.links, ids(&t["links"]), "{name}");
            if case["whole"] != true {
                continue;
            }
            near(c.lo, &t["lo"], &name);
            near(c.hi, &t["hi"], &name);
            assert_eq!(c.sides, list(&t["sides"]).iter().map(|s| side(s.as_str().unwrap())).collect::<Vec<_>>(), "{name}");
            assert_eq!(c.faces.len(), list(&t["faces"]).len(), "{name}");
            for (f, t) in c.faces.iter().zip(list(&t["faces"])) {
                assert_eq!(f.side, side(t["side"].as_str().unwrap()), "{name}");
                assert_eq!(f.points.len(), list(&t["points"]).len(), "{name}");
                for (p, t) in f.points.iter().zip(list(&t["points"])) {
                    near(*p, t, &name);
                }
            }
        }
    }
}

#[test]
fn a_blow_frees_and_drops_what_the_originals_does() {
    for case in list(&oracle()["damage"]) {
        let mut s = Structure::new(recipe(case));
        for (n, o) in list(&case["orders"]).iter().enumerate() {
            let name = format!("{} order {n}", case["material"]);
            let r = s.apply(order(o));
            assert_eq!(r.broken, ids(&o["broken"]), "{name}");
            assert_eq!(r.cracked, ids(&o["cracked"]), "{name}");
            assert_eq!(r.fall, ids(&o["fall"]), "{name}");
            assert_eq!(r.recut, o["recut"].as_bool().unwrap(), "{name}");
            let free: Vec<u32> = s.cells().iter().map(|c| c.id).filter(|&id| s.is_free(id)).collect();
            assert_eq!(free, ids(&o["free"]), "{name}");
            let weak = s.state().weak;
            assert_eq!(weak.len(), list(&o["weak"]).len(), "{name}");
            for ((id, damage), t) in weak.iter().zip(list(&o["weak"])) {
                assert_eq!(u64::from(*id), t[0].as_u64().unwrap(), "{name}");
                close(*damage, &t[1], &name);
            }
        }
    }
}

#[test]
fn clumps_hold_the_same_cells() {
    for case in list(&oracle()["clumps"]) {
        let (r, n) = (recipe(case), |key: &str| usize::try_from(case[key].as_u64().unwrap()).unwrap());
        let cells = cook(&r, None);
        let some: Vec<&Cell> = cells.iter().take(n("take")).collect();
        let fall = case["fall"].as_u64().map(|s| u32::try_from(s).unwrap());
        let theirs: Vec<Vec<u32>> = list(&case["packs"]).iter().map(ids).collect();
        assert_eq!(groups(&some, n("slots"), r.size, fall), theirs, "{}", case["material"]);
    }
}

fn same_form(ours: &Form, t: &Value, name: &str) {
    match ours {
        Form::Box { size, at } => {
            assert_eq!(t["type"], "box", "{name}");
            near(*size, &t["size"], name);
            near(*at, &t["at"], name);
        }
        Form::Hull { points, at, most, stretch } => {
            assert_eq!(t["type"], "hull", "{name}");
            near(*at, &t["at"], name);
            assert_eq!(u64::from(*most), t["most"].as_u64().unwrap(), "{name}");
            close(*stretch, &t["stretch"], name);
            // Theirs went through 32-bit numbers.
            assert_eq!(points.len() as u64, t["count"].as_u64().unwrap(), "{name}");
            let sum: DVec3 = points.iter().sum();
            assert!((sum - v3(&t["sum"])).abs().max_element() < 1e-4, "{name}: {sum} is not {}", t["sum"]);
        }
    }
}

#[test]
fn pieces_are_thrown_as_the_originals() {
    for case in list(&oracle()["breaks"]) {
        let r = recipe(case);
        let turn: Vec<f64> = list(&case["turn"]).iter().map(|v| v.as_f64().unwrap()).collect();
        let pose = Pose { at: v3(&case["at"]), turn: DQuat::from_xyzw(turn[0], turn[1], turn[2], turn[3]) };
        let most = usize::try_from(case["maxMoving"].as_u64().unwrap()).unwrap();
        let mut s = Structure::new(r);
        let mut active = 0;
        for (n, o) in list(&case["orders"]).iter().enumerate() {
            let name = format!("{} order {n}", case["material"]);
            // The blow as the world gave it, back in the thing's space.
            let mut order = order(o);
            if let Order::Hit { at, .. } = &mut order {
                *at = pose.turn.conjugate() * (*at - pose.at);
            }
            let outcome = s.apply(order);
            let direction = (!o["direction"].is_null()).then(|| v3(&o["direction"]));
            let moving = outcome.broken.len() + outcome.fall.len() - list(&o["crumbs"]).len();
            active = active.min(most - bodies_wanted(most, moving, outcome.fall.len()));
            let b = release(&s, &outcome, order, direction, &pose, most - active);
            active += b.clumps.len();
            assert_eq!(b.crumbs, ids(&o["crumbs"]), "{name}");
            close(b.dust_kg, &o["dustKg"], &name);
            assert_eq!(b.piles.len(), list(&o["piles"]).len(), "{name}");
            for (p, t) in b.piles.iter().zip(list(&o["piles"])) {
                close(p.x, &t["x"], &name);
                close(p.z, &t["z"], &name);
                close(p.kg, &t["kg"], &name);
                close(p.radius, &t["radius"], &name);
            }
            assert_eq!(b.clumps.len(), list(&o["bodies"]).len(), "{name}");
            assert_eq!(active as u64, o["moving"].as_u64().unwrap(), "{name}");
            for (c, t) in b.clumps.iter().zip(list(&o["bodies"])) {
                near(c.launch.at, &t["at"], &name);
                close(c.mass, &t["mass"], &name);
                near(c.launch.speed, &t["speed"], &name);
                near(c.launch.spin, &t["spin"], &name);
                let pieces = if t["shape"]["type"] == "pieces" { list(&t["shape"]["pieces"]) } else { std::slice::from_ref(&t["shape"]) };
                assert_eq!(c.shape.len(), pieces.len(), "{name}");
                for (f, t) in c.shape.iter().zip(pieces) {
                    same_form(f, t, &name);
                }
            }
        }
    }
}

#[test]
fn a_state_brings_a_broken_thing_back() {
    for name in ["brick", "wood", "glass", "stone"] {
        let r = Recipe::new(matter(name), DVec3::new(2.0, 1.6, 0.1), 5).unwrap();
        let mut s = Structure::new(r.clone());
        let _ = s.apply(Order::Hit { at: DVec3::new(0.2, 0.1, 0.05), energy: 900.0 });
        let _ = s.apply(Order::Hit { at: DVec3::new(-0.8, -0.6, 0.05), energy: 4.0 });
        let _ = s.apply(Order::Release(Side::Left));
        let bytes = postcard::to_stdvec(&s.state()).unwrap();
        let mut back = Structure::new(r);
        assert_eq!(back.restore(&postcard::from_bytes(&bytes).unwrap()), Ok(name == "glass"), "{name}");
        assert_eq!(back.state(), s.state(), "{name}");
        assert_eq!(back.cells(), s.cells(), "{name}");
        // What happens next is the same too.
        let blow = Order::Hit { at: DVec3::new(-0.3, 0.5, 0.05), energy: 700.0 };
        assert_eq!(back.apply(blow), s.apply(blow), "{name}");
        let mut other = Structure::new(Recipe::new(matter(name), DVec3::new(2.0, 1.6, 0.1), 6).unwrap());
        assert!(other.restore(&s.state()).is_err(), "{name}");
    }
}
