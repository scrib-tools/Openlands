//! The pictures of the inside against the original's, and the shipped materials.

use ol_fracture::{Grain, Material, maps, register_kinds};
use ol_records::{RecordDb, RecordFormat, RecordId, apply_record_file};

use crate::oracle::{matter, oracle};

#[test]
fn the_pictures_are_the_originals() {
    for picture in oracle()["pictures"].as_array().unwrap() {
        let grain = if picture["grain"] == "fibres" { Grain::Fibres } else { Grain::Mineral };
        let ours = maps(grain, 1.0);
        for (name, bytes) in [("colour", &ours.colour), ("normal", &ours.normal)] {
            let theirs = &picture[name];
            for (i, texel) in theirs["texels"].as_array().unwrap().iter().enumerate() {
                for k in 0..3 {
                    let (a, b) = (i64::from(bytes[i * 524 + k]), texel[k].as_i64().unwrap());
                    // Bytes are cut off, not rounded: the last bit of a cosine may tip one over.
                    assert!((a - b).abs() <= 1, "{grain:?} {name}, texel {i}.{k}: {a} is not {b}");
                }
            }
            for k in 0..3 {
                let (sum, theirs) = (bytes.iter().skip(k).step_by(4).map(|b| i64::from(*b)).sum::<i64>(), theirs["sums"][k].as_i64().unwrap());
                assert!((sum - theirs).abs() <= 64, "{grain:?} {name}, channel {k}: {sum} is not {theirs}");
            }
        }
    }
}

fn load(db: &mut RecordDb, name: &str, text: &str) {
    let source = db.add_source(name, &[]);
    let outcome = apply_record_file(db, source, text, RecordFormat::Ron).unwrap();
    assert!(outcome.errors.is_empty(), "{:?}", outcome.errors);
}

fn shipped() -> RecordDb {
    let mut db = RecordDb::new();
    register_kinds(&mut db).unwrap();
    load(&mut db, "framework", include_str!("../../../../base/framework/records/fracture_materials.ron"));
    db
}

#[test]
fn the_shipped_materials_are_sound_and_the_originals_five_are_its_own() {
    let db = shipped();
    let get = |name: &str| db.get::<Material>(&RecordId::new(name)).unwrap();
    for name in ["brick", "wood", "glass", "concrete", "stone"] {
        assert_eq!(get(name).breaks, matter(name), "{name}");
    }
    for name in ["clay", "glassware", "cloth", "straw", "iron"] {
        assert_eq!(get(name).check(), Ok(()), "{name}");
    }
}

#[test]
fn one_more_material_is_a_file() {
    let mut db = shipped();
    let text = r#"[define(kind: "ol.fracture.material", id: "frost", value: (
        breaks: (pattern: aggregate, strength: 9.0, pitch: 0.1, reach: 0.3, dust: 0.1, splinters: 9, density: 917.0, friction: 0.05,
          bounce: 0.3, support: [base], limit: 64, life: 5.0, crumb: 0.01, crush: 2.0),
        wall_m: 0.02, inside: (colour: (220, 240, 255), roughness: 0.2))),
      patch(kind: "ol.fracture.material", id: "clay", set: { "wall_m": 0.02 })]"#;
    load(&mut db, "winter", text);
    let get = |name: &str| db.get::<Material>(&RecordId::new(name)).unwrap();
    assert_eq!((get("frost").check(), get("frost").inside.grain), (Ok(()), None));
    assert!((get("clay").wall_m - 0.02).abs() < 1e-12);
}
