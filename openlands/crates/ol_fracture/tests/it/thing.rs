//! A whole thing broken at once.

use glam::{DQuat, DVec3, Vec3};
use ol_fracture::{Blow, Breakage, Cut, Pose, Recipe, Structure, arrange, shards, shatter};

use crate::oracle::matter;
use crate::shell::chest;

fn crate_of_boards() -> Structure {
    let recipe = Recipe::new(matter("wood"), DVec3::ONE, 5).unwrap();
    let cells = arrange(&recipe, Cut::Faces, 0.03);
    let pieces = shards(&chest(Vec3::splat(0.5)), DVec3::ZERO, 0.03, &cells, 5);
    Structure::of_cells(recipe, pieces.into_iter().map(|s| s.cell).collect())
}

fn ids(b: &Breakage) -> Vec<u32> {
    let mut all: Vec<u32> = b.clumps.iter().flat_map(|c| &c.cells).chain(&b.crumbs).chain(&b.lost).copied().collect();
    all.sort_unstable();
    all
}

#[test]
fn a_blow_throws_what_is_near_and_the_rest_falls_in_clumps() {
    let whole = crate_of_boards();
    let n = u32::try_from(whole.cells().len()).unwrap();
    let pose = Pose { at: DVec3::new(10.0, 1.0, 0.0), turn: DQuat::IDENTITY };
    let blow = Blow { at: DVec3::new(0.0, 0.1, 0.5), direction: DVec3::NEG_Z, force: 2.0 };
    let broken = shatter(&whole, Some(&blow), &pose, 24);
    assert_eq!(ids(&broken), (0..n).collect::<Vec<_>>(), "every piece is somewhere, once");
    assert!(broken.clumps.len() <= 24, "{}", broken.clumps.len());
    let (thrown, falling): (Vec<_>, Vec<_>) = broken.clumps.iter().partition(|c| c.launch.speed.length() > 2.0);
    assert!(!thrown.is_empty() && !falling.is_empty(), "{} thrown, {} fall", thrown.len(), falling.len());
    // The way of the blow, from the side it landed on.
    assert!(thrown.iter().all(|c| c.launch.speed.z < 0.0 && c.centre.z > 0.0), "{thrown:?}");
    assert_eq!(broken, shatter(&whole, Some(&blow), &pose, 24), "the same on every machine");
}

#[test]
fn what_burns_through_only_falls() {
    let whole = crate_of_boards();
    let pose = Pose { at: DVec3::ZERO, turn: DQuat::IDENTITY };
    let broken = shatter(&whole, None, &pose, 12);
    assert_eq!(ids(&broken).len(), whole.cells().len());
    assert!(broken.clumps.len() <= 12 && broken.clumps.iter().all(|c| c.launch.speed.length() < 1.0));
    // A clump stays on its side of the hollow, as far as there are bodies for all six.
    assert!(broken.clumps.iter().all(|c| c.radius < 0.8), "{:?}", broken.clumps.iter().map(|c| c.radius).collect::<Vec<_>>());
    assert_eq!(shatter(&whole, None, &pose, 0).lost.len() + shatter(&whole, None, &pose, 0).crumbs.len(), whole.cells().len());
    assert_eq!(shatter(&whole, None, &pose, 1).clumps.len(), 1);
}
