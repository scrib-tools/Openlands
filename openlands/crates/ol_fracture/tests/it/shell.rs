//! A thing's own mesh in pieces.

use glam::{DVec3, Vec2, Vec3, Vec4};
use ol_fracture::{Corner, Cut, Matter, Pattern, Recipe, Shard, Skin, arrange, shards};

use crate::oracle::matter;

/// A turned pot: `rings` of (radius, height) from the foot up, open at the top.
fn pot(rings: &[(f32, f32)], sides: u16) -> Skin {
    let mut skin = Skin::default();
    let foot = rings[0].1;
    let push = |skin: &mut Skin, at: Vec3, normal: Vec3, uv: Vec2| {
        skin.corners.push(Corner { at, normal, uv, colour: Vec4::ONE, ..Corner::default() });
        u32::try_from(skin.corners.len() - 1).unwrap()
    };
    // Corners are doubled at the seam, as a real model's are.
    let grid: Vec<Vec<u32>> = rings
        .iter()
        .map(|&(r, y)| {
            (0..=sides)
                .map(|i| {
                    let share = f32::from(i) / f32::from(sides);
                    let way = Vec2::from_angle(std::f32::consts::TAU * f32::from(i % sides) / f32::from(sides));
                    push(&mut skin, Vec3::new(way.x * r, y, way.y * r), Vec3::new(way.x, 0.0, way.y), Vec2::new(share, y))
                })
                .collect()
        })
        .collect();
    for pair in grid.windows(2) {
        for i in 0..usize::from(sides) {
            let (a, b, c, d) = (pair[0][i], pair[0][i + 1], pair[1][i + 1], pair[1][i]);
            skin.triangles.extend([[a, c, b], [a, d, c]]);
        }
    }
    let middle = push(&mut skin, Vec3::new(0.0, foot, 0.0), Vec3::NEG_Y, Vec2::ZERO);
    let rim: Vec<u32> = (0..=sides)
        .map(|i| {
            let at = skin.corners[grid[0][usize::from(i)] as usize].at;
            push(&mut skin, at, Vec3::NEG_Y, Vec2::ZERO)
        })
        .collect();
    skin.triangles.extend(rim.windows(2).map(|p| [middle, p[0], p[1]]));
    skin.surfaces = vec![3; skin.triangles.len()];
    skin
}

/// A closed box with its own corners on every side.
pub(crate) fn chest(half: Vec3) -> Skin {
    let mut skin = Skin::default();
    for axis in 0..3 {
        for way in [-1.0, 1.0] {
            let n = Vec3::AXES[axis] * way;
            let (u, v) = (Vec3::AXES[(axis + 1) % 3], Vec3::AXES[(axis + 2) % 3]);
            let first = u32::try_from(skin.corners.len()).unwrap();
            for (a, b) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                skin.corners.push(Corner { at: (n + u * a + v * b) * half, normal: n, uv: Vec2::new(a, b), colour: Vec4::ONE, ..Corner::default() });
            }
            skin.triangles.extend([[first, first + 1, first + 2], [first, first + 2, first + 3]]);
            skin.surfaces.extend([0, 0]);
        }
    }
    skin
}

fn broken(skin: &Skin, m: Matter, cut: Cut, wall: f64) -> Vec<Shard> {
    let lo = skin.corners.iter().fold(Vec3::INFINITY, |l, c| l.min(c.at)).as_dvec3();
    let hi = skin.corners.iter().fold(Vec3::NEG_INFINITY, |h, c| h.max(c.at)).as_dvec3();
    let cells = arrange(&Recipe::new(m, hi - lo, 11).unwrap(), cut, wall);
    shards(skin, (lo + hi) / 2.0, wall, &cells, 11)
}

fn volume(pieces: &[Shard]) -> f64 {
    pieces.iter().map(|s| s.cell.volume).sum()
}

fn area(corners: &[Corner], triangles: &[[u32; 3]]) -> f64 {
    let at = |i: u32| corners[i as usize].at.as_dvec3();
    triangles.iter().map(|t| (at(t[1]) - at(t[0])).cross(at(t[2]) - at(t[0])).length() / 2.0).sum()
}

fn sound(pieces: &[Shard]) {
    for (n, s) in pieces.iter().enumerate() {
        assert_eq!(s.cell.id as usize, n);
        assert!(s.cell.volume > 0.0 && s.points.len() >= 4, "piece {n}");
        assert!(s.cell.contains(s.cell.at), "the middle of piece {n} is in its cell");
        for part in s.outer.values().chain([&s.inside]) {
            assert!(part.corners.iter().all(|c| c.at.is_finite() && c.normal.is_normalized() && c.uv.is_finite()), "piece {n}");
            for c in &part.corners {
                let p = c.at.as_dvec3() + s.cell.at;
                assert!(p.cmpge(s.cell.lo - 1e-4).all() && p.cmple(s.cell.hi + 1e-4).all(), "piece {n}");
            }
        }
        for &other in &s.cell.links {
            assert!(pieces[other as usize].cell.links.contains(&s.cell.id), "{n} and {other} know each other");
        }
    }
}

fn clay(pitch: f64) -> Matter {
    Matter { pitch, ..matter("stone") }
}

const JUG: [(f32, f32); 5] = [(0.06, 0.0), (0.12, 0.08), (0.13, 0.16), (0.07, 0.26), (0.08, 0.3)];

#[test]
fn a_pot_without_a_lid_breaks_into_shards_of_itself() {
    let skin = pot(&JUG, 16);
    let whole = broken(&skin, clay(10.0), Cut::Body, 0.01);
    let pieces = broken(&skin, clay(0.09), Cut::Body, 0.01);
    assert_eq!(whole.len(), 1);
    assert!((10..60).contains(&pieces.len()), "{}", pieces.len());
    sound(&pieces);
    // Nothing is lost and nothing is twice: neither of the wall nor of the skin.
    assert!((volume(&pieces) / volume(&whole) - 1.0).abs() < 1e-6);
    let skin_area: f64 = pieces.iter().flat_map(|s| s.outer.iter()).map(|(_, p)| area(&p.corners, &p.triangles)).sum();
    assert!((skin_area / area(&skin.corners, &skin.triangles) - 1.0).abs() < 1e-5);
    assert!(pieces.iter().all(|s| s.outer.keys().all(|k| *k == 3)), "the surface of the pot");
    // A wall of its thickness, not a lump: its volume is near its area times the wall.
    let ratio = volume(&pieces) / (skin_area * 0.01);
    assert!((0.8..1.05).contains(&ratio), "{ratio}");
    // Curved: some shard's skin looks in clearly different ways.
    let bent = |s: &Shard| s.outer.values().flat_map(|p| &p.corners).any(|c| c.normal.dot(s.outer[&3].corners[0].normal) < 0.8);
    assert!(pieces.iter().any(bent));
}

#[test]
fn the_picture_stays_where_it_was() {
    let skin = pot(&JUG, 16);
    for s in broken(&skin, clay(0.09), Cut::Body, 0.01) {
        for c in s.outer.values().flat_map(|p| &p.corners).filter(|c| c.normal.y == 0.0) {
            // The pot's v is its height.
            let y = f64::from(c.at.y) + s.cell.at.y + 0.15;
            assert!((f64::from(c.uv.y) - y).abs() < 1e-5, "{} at {y}", c.uv.y);
        }
    }
}

#[test]
fn a_crate_breaks_into_boards_along_its_sides() {
    let half = Vec3::new(0.45, 0.35, 0.4);
    let pieces = broken(&chest(half), matter("wood"), Cut::Faces, 0.03);
    sound(&pieces);
    assert!((30..140).contains(&pieces.len()), "{}", pieces.len());
    let (outer, inner) = (half.as_dvec3() * 2.0, half.as_dvec3() * 2.0 - 0.06);
    let wall = outer.element_product() - inner.element_product();
    assert!((volume(&pieces) / wall - 1.0).abs() < 1e-4, "{} of {wall}", volume(&pieces));
    // Boards: long one way and flat the other. None turns a corner.
    let flat = pieces.iter().filter(|s| (s.cell.hi - s.cell.lo).min_element() < 0.0301).count();
    assert_eq!(flat, pieces.len());
    let long = pieces.iter().filter(|s| {
        let size = s.cell.hi - s.cell.lo;
        size.max_element() > 2.0 * (size.element_sum() - size.max_element() - size.min_element())
    });
    assert!(long.count() * 2 > pieces.len());
}

#[test]
fn a_barrel_breaks_into_staves_and_ends() {
    let mut skin = pot(&[(0.3, 0.0), (0.36, 0.3), (0.36, 0.6), (0.3, 0.9)], 20);
    // Its lid.
    let n = u32::try_from(skin.corners.len()).unwrap();
    let foot: Vec<Corner> = skin.corners.iter().copied().filter(|c| c.normal == Vec3::NEG_Y).collect();
    skin.corners.extend(foot.iter().map(|c| Corner { at: c.at + Vec3::Y * 0.9, normal: Vec3::Y, ..*c }));
    skin.triangles.extend((1..21).map(|i| [n, n + i + 1, n + i]));
    let pieces = broken(&skin, matter("wood"), Cut::Staves { sides: 10, ends: 2 }, 0.025);
    sound(&pieces);
    assert_eq!(pieces.len(), 24, "ten staves snapped once, two ends of two boards");
    let whole = broken(&skin, clay(10.0), Cut::Body, 0.025);
    assert!((volume(&pieces) / volume(&whole) - 1.0).abs() < 1e-6);
}

#[test]
fn a_flat_or_empty_mesh_gives_no_nonsense() {
    assert!(shards(&Skin::default(), DVec3::ZERO, 0.01, &[], 1).is_empty());
    // One sheet of cloth: two triangles, no inside to speak of.
    let c = |x: f32, y: f32| Corner { at: Vec3::new(x, y, 0.0), normal: Vec3::Z, uv: Vec2::ZERO, colour: Vec4::ONE, ..Corner::default() };
    let sheet = Skin { corners: vec![c(0.0, 0.0), c(1.0, 0.0), c(1.0, 1.0), c(0.0, 1.0)], triangles: vec![[0, 1, 2], [0, 2, 3]], surfaces: vec![0, 0] };
    let m = Matter { pattern: Pattern::Aggregate, ..clay(0.3) };
    let cells = arrange(&Recipe::new(m, DVec3::new(1.0, 1.0, 0.01), 4).unwrap(), Cut::Body, 0.004);
    let pieces = shards(&sheet, DVec3::new(0.5, 0.5, 0.0), 0.004, &cells, 4);
    sound(&pieces);
    assert!((volume(&pieces) - 0.004).abs() < 1e-7, "{}", volume(&pieces));
}
