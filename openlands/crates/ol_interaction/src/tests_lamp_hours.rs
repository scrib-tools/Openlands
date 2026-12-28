//! The lamps' hours (`docs/specs/lamp-hours.md`): the day, the weather, the spread, the hand and the round.

use std::collections::BTreeSet;
use std::sync::Arc;

use ol_world::PlacementId;

use crate::lamp_hours::{LampHours, LampRules, LampWorld};

const RULES: LampRules = LampRules { enabled: true, spread_s: 6.0, weather_on: 0.5, weather_off: 0.3, tended_grace_h: 2.0 };
const A: PlacementId = PlacementId(1);

fn at(hour: f32, weather: f32) -> LampWorld {
    LampWorld { hour, dusk_h: 19.0, dawn_h: 6.0, weather }
}

/// The hours with `n` lamps, read once at `hour` in clear weather.
fn street(hour: f32, n: u128) -> LampHours {
    let mut h = LampHours::default();
    h.read(&at(hour, 0.0), &RULES, 0.0);
    for i in 1..=n {
        h.add(PlacementId(i), true);
    }
    let _ = h.step(0.0);
    h
}

fn burning(h: &LampHours, n: u128) -> usize {
    (1..=n).filter(|i| h.burns(PlacementId(*i)) == Some(true)).count()
}

/// The world goes on until everything has followed.
fn settle(h: &mut LampHours, world: LampWorld, from_s: f64) {
    h.read(&world, &RULES, from_s);
    let _ = h.step(from_s + 100.0);
}

#[test]
fn out_by_day_lit_at_night_and_in_bad_weather() {
    assert_eq!(burning(&street(12.0, 5), 5), 0, "noon, clear");
    assert_eq!(burning(&street(22.0, 5), 5), 5, "night");
    assert_eq!(burning(&street(3.0, 5), 5), 5, "after midnight");
    let mut h = street(12.0, 5);
    settle(&mut h, at(12.0, 0.4), 1.0);
    assert_eq!(burning(&h, 5), 0, "not bad enough yet");
    settle(&mut h, at(12.0, 0.5), 2.0);
    assert_eq!(burning(&h, 5), 5, "bad weather by day");
    settle(&mut h, at(12.0, 0.35), 200.0);
    assert_eq!(burning(&h, 5), 5, "it clears slowly: still lit between the two thresholds");
    settle(&mut h, at(12.0, 0.2), 400.0);
    assert_eq!(burning(&h, 5), 0, "clear again");
}

#[test]
fn a_street_follows_one_after_another_and_a_jump_at_once() {
    const N: u128 = 40;
    let mut h = street(18.99, N);
    h.read(&at(19.0, 0.0), &RULES, 10.0);
    let _ = h.step(10.0);
    let first = burning(&h, N);
    let _ = h.step(13.0);
    let half = burning(&h, N);
    let _ = h.step(16.1);
    assert!(first < 5 && (8..32).contains(&half) && burning(&h, N) == 40, "{first}, {half}, {}", burning(&h, N));
    assert!(h.step(17.0).is_empty(), "nothing is left to do");
    // Rain that ends before the last lamp has followed: the ones still out stay out.
    let mut h = street(12.0, N);
    h.read(&at(12.0, 1.0), &RULES, 10.0);
    let _ = h.step(11.0);
    let some = burning(&h, N);
    h.read(&at(12.0, 0.0), &RULES, 11.0);
    let lit = h.step(11.5).into_iter().filter(|(_, lit)| *lit).count();
    assert!(some > 0 && lit == 0, "{some} lit, then {lit} more");
    // A wait until the night.
    let mut h = street(12.0, N);
    h.read(&at(22.0, 0.0), &RULES, 10.0);
    assert_eq!(h.step(10.0).len(), 40);
}

#[test]
fn what_people_do_holds() {
    // Put out at night: out until somebody lights it.
    let mut h = street(22.0, 1);
    h.touched(A, false);
    assert_eq!((h.burns(A), h.left_lit(A)), (Some(false), Some(false)));
    for (hour, s) in [(12.0, 1.0), (22.0, 200.0)] {
        settle(&mut h, at(hour, 0.0), s);
        assert_eq!(h.burns(A), Some(false), "{hour} h");
    }
    h.touched(A, true);
    assert_eq!(h.burns(A), Some(true));
    // Lit by day: until the next change but one, and never saved as anything but lit.
    let mut h = street(12.0, 1);
    h.touched(A, true);
    let _ = h.step(50.0);
    assert_eq!(h.burns(A), Some(true), "it burns on by day");
    settle(&mut h, at(22.0, 0.0), 100.0);
    settle(&mut h, at(12.0, 0.0), 300.0);
    assert_eq!((h.burns(A), h.left_lit(A)), (Some(false), Some(true)), "the next morning it rests");
    // Put out by day: it only rests.
    h.touched(A, true);
    h.touched(A, false);
    assert_eq!((h.burns(A), h.left_lit(A)), (Some(false), Some(true)));
    settle(&mut h, at(22.0, 0.0), 500.0);
    assert_eq!(h.burns(A), Some(true));
}

#[test]
fn a_tended_lamp_waits_for_its_lamplighter() {
    let mut h = street(18.0, 2);
    h.set_tended(&Arc::new(BTreeSet::from([A])));
    settle(&mut h, at(19.5, 0.0), 1.0);
    assert_eq!((h.burns(A), h.burns(PlacementId(2))), (Some(false), Some(true)), "dusk: only the free one");
    h.touched(A, true);
    settle(&mut h, at(20.0, 0.0), 200.0);
    assert_eq!(h.burns(A), Some(true), "he lit it");
    settle(&mut h, at(6.5, 0.0), 400.0);
    assert_eq!((h.burns(A), h.burns(PlacementId(2))), (Some(true), Some(false)), "dawn: it waits again");
    h.touched(A, false);
    assert_eq!(h.left_lit(A), Some(true), "put out by day, it only rests");
    settle(&mut h, at(7.0, 1.0), 600.0);
    assert_eq!(h.burns(A), Some(true), "bad weather lights it without him");
    settle(&mut h, at(12.0, 0.0), 800.0);
    // He never comes.
    settle(&mut h, at(20.9, 0.0), 1000.0);
    assert_eq!(h.burns(A), Some(false));
    settle(&mut h, at(21.0, 0.0), 1200.0);
    assert_eq!(h.burns(A), Some(true), "after the grace it comes on by itself");
}

#[test]
fn off_every_lamp_burns_as_it_was_left_at_once() {
    let mut h = street(12.0, 3);
    let off = LampRules { enabled: false, ..RULES };
    h.read(&at(12.0, 0.0), &off, 10.0);
    assert_eq!(h.step(10.0).len(), 3);
    h.touched(A, false);
    assert_eq!(h.left_lit(A), Some(false), "off, a lamp put out by day stays out");
    h.read(&at(12.0, 0.0), &RULES, 20.0);
    assert_eq!(h.step(20.0).len(), 2, "on again, at once");
}
