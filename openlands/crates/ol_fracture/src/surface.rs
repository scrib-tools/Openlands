//! What the inside of a broken thing looks like (`surface.js`, with the blocks of `layered/volumes.js` it is cut from): a pair of small
//! pictures per [`Grain`], made in code once. No file is loaded, so nothing is late at the first break.
//!
//! The pictures repeat after one metre: [`crate::shell`]'s places on them are metres. The colour picture is a brightness, linear light: the
//! material's own colour and each face's shade are multiplied with it.

use serde::{Deserialize, Serialize};

use crate::stream::Stream;

/// The two pictures of the original.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Grain {
    /// Long fibres along the picture's width.
    Fibres,
    /// Grains side by side with pits between them.
    Mineral,
}

/// A pair of square pictures, RGBA, rows from v = 0 up.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Maps {
    /// Texels along a side.
    pub side: u32,
    /// Brightness, linear.
    pub colour: Vec<u8>,
    /// Which way it looks: x along u, y along v, z out, 128 is nought.
    pub normal: Vec<u8>,
}

/// Texels along a side of the pictures.
const SIDE: u32 = 256; // tunables: const (layout, the original's)
/// Texels along an edge of a block, and the cells in it.
const N: usize = 64; // tunables: const (layout, the original's)
const CELLS: usize = 8; // tunables: const (layout, the original's)
/// Steps in which the noise is evened out.
const BINS: usize = 512; // tunables: const (layout, the original's)

/// A block of value and slope that repeats, read between its texels.
struct Block(Vec<[f32; 4]>);

/// What is left of a number kept in 16 bits: the original keeps its blocks so, and cuts the rest off.
#[allow(clippy::cast_possible_truncation)] // the original's own steps: single, then half precision
fn halved(v: f64) -> f32 {
    const LEAST: f32 = 6.103_515_6e-5; // tunables: const (format: the least normal half)
    const STEP: f32 = 16_777_216.0; // tunables: const (format: steps of a half below that)
    let v = v as f32;
    if v.abs() < LEAST { (v * STEP).trunc() / STEP } else { f32::from_bits(v.to_bits() & !0x1fff) }
}

/// Index arithmetic in the order of the original; every number here is far below 2^24.
#[allow(clippy::cast_precision_loss)]
fn real(i: usize) -> f64 {
    i as f64
}

impl Block {
    /// `p`: 1 is once through all of it.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss, clippy::cast_possible_wrap)] // a texel's number, wrapped into the block
    fn read(&self, p: [f64; 3]) -> [f64; 4] {
        let at = p.map(|v| v * real(N) - 0.5);
        let low = at.map(f64::floor);
        let share: [f64; 3] = std::array::from_fn(|a| at[a] - low[a]);
        let first = low.map(|v| (v as i64).rem_euclid(N as i64) as usize);
        let mut sum = [0.0; 4];
        for c in 0..8usize {
            let far: [bool; 3] = std::array::from_fn(|a| c >> a & 1 == 1);
            let side = |a: usize| if far[a] { share[a] } else { 1.0 - share[a] };
            let weight = side(0) * side(1) * side(2);
            let [x, y, z] = std::array::from_fn(|a| (first[a] + usize::from(far[a])) % N);
            for (s, v) in sum.iter_mut().zip(self.0[(z * N + y) * N + x]) {
                *s += weight * f64::from(v);
            }
        }
        sum
    }
}

/// How often each value comes, added up: bends values until all from 0 to 1 are as likely.
struct Even {
    lo: f64,
    /// Steps for one of the values.
    per: f64,
    count: Vec<f64>,
}

impl Even {
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // a step's number, clamped into the list
    fn step(q: f64, bins: usize) -> usize {
        (q.floor().max(0.0) as usize).min(bins - 1)
    }

    fn new(values: &[f32], lo: f64, hi: f64, bins: usize) -> Self {
        let per = real(bins) / (hi - lo);
        let mut count = vec![0.0; bins + 1];
        for v in values {
            count[1 + Self::step((f64::from(*v) - lo) * per, bins)] += 1.0;
        }
        for i in 1..=bins {
            count[i] += count[i - 1];
        }
        Self { lo, per, count }
    }

    /// The step a value lies in, and how far into it.
    fn place(&self, v: f32) -> (usize, f64) {
        let q = (f64::from(v) - self.lo) * self.per;
        let b = Self::step(q, self.count.len() - 1);
        (b, q - real(b))
    }
}

/// Soft noise and the way it rises (`noiseVolume`).
#[allow(clippy::cast_possible_truncation)] // the original keeps values in single precision
fn cloud() -> Block {
    let mut rng = Stream::new(1_234_567);
    let dirs: Vec<[f64; 3]> = (0..CELLS.pow(3))
        .map(|_| {
            let z = rng.draw() * 2.0 - 1.0;
            let a = rng.draw() * std::f64::consts::PI * 2.0;
            let q = (1.0 - z * z).sqrt();
            [q * a.cos(), q * a.sin(), z].map(|v| f64::from(v as f32))
        })
        .collect();
    let fade = |t: f64| t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
    let turn = |t: f64| 30.0 * t * t * (t * (t - 2.0) + 1.0);
    // Along each axis: the cell, how far into it, and how much its far side counts.
    let axis: Vec<(usize, f64, f64, f64)> = (0..N)
        .map(|i| {
            let into = (real(i) + 0.5) / real(N) * real(CELLS) - real(i * CELLS / N);
            (i * CELLS / N, into, fade(into), turn(into))
        })
        .collect();
    let mut value = Vec::with_capacity(N.pow(3));
    let mut slope = Vec::with_capacity(N.pow(3));
    for i in 0..N.pow(3) {
        let at = [axis[i % N], axis[i / N % N], axis[i / (N * N)]];
        let mut v = 0.0;
        let mut g = [0.0; 3];
        for c in 0..8usize {
            let far: [bool; 3] = std::array::from_fn(|a| c >> a & 1 == 1);
            let cell = |a: usize| (at[a].0 + usize::from(far[a])) % CELLS;
            let dir = dirs[(cell(2) * CELLS + cell(1)) * CELLS + cell(0)];
            let share: [f64; 3] = std::array::from_fn(|a| if far[a] { at[a].2 } else { 1.0 - at[a].2 });
            let way: [f64; 3] = std::array::from_fn(|a| if far[a] { at[a].3 } else { -at[a].3 });
            let along: f64 = (0..3).map(|a| dir[a] * (at[a].1 - f64::from(u8::from(far[a])))).sum();
            let weight = share[0] * share[1] * share[2];
            v += weight * along;
            for a in 0..3 {
                g[a] += weight * dir[a] + along * way[a] * share[(a + 1) % 3] * share[(a + 2) % 3];
            }
        }
        value.push(v as f32);
        slope.push(g.map(|v| v as f32));
    }
    let even = Even::new(&value, -0.9, 0.9, BINS);
    let all = real(value.len());
    let texel = |(v, s): (&f32, &[f32; 3])| {
        let (b, into) = even.place(*v);
        let up = (even.count[b + 1] - even.count[b]) / all;
        let rise = |a: usize| halved(f64::from(s[a]) * up * real(BINS) / 1.8 * real(CELLS));
        [halved(even.count[b] / all + up * into), rise(0), rise(1), rise(2)]
    };
    Block(value.iter().zip(&slope).map(texel).collect())
}

/// One of the balls a block is stamped with.
struct Ball {
    middle: [f64; 3],
    wide: f64,
    number: f64,
    there: bool,
}

/// Grains side by side, or pits here and there with a raised rim, and the way they rise (`stampVolume`).
#[allow(clippy::cast_possible_truncation)] // the original keeps values in single precision
fn stamped(pits: bool) -> Block {
    let mut rng = Stream::new(if pits { 7331 } else { 4242 });
    let balls: Vec<Ball> = (0..CELLS.pow(3))
        .map(|_| {
            let middle = std::array::from_fn(|_| rng.draw() * 0.9 + 0.05);
            let wide = if pits { 0.3 + 0.28 * rng.draw() } else { 0.62 + 0.4 * rng.draw().powi(2) };
            Ball { middle, wide, number: rng.draw(), there: !pits || rng.draw() < 0.7 }
        })
        .collect();
    let mut tone = Vec::with_capacity(N.pow(3));
    let mut slope = Vec::with_capacity(N.pow(3));
    for i in 0..N.pow(3) {
        let p = [i % N, i / N % N, i / (N * N)];
        let at = p.map(|v| (real(v) + 0.5) / real(N) * real(CELLS));
        let mut best: Option<(f64, &Ball, [f64; 3])> = None;
        // The 27 cells around, one step beyond the block's edge counted as its other side.
        for c in 0..27usize {
            let step = [c % 3, c / 3 % 3, c / 9];
            let cell: [usize; 3] = std::array::from_fn(|a| p[a] * CELLS / N + step[a]);
            let wrapped = cell.map(|v| (v + CELLS - 1) % CELLS);
            let ball = &balls[(wrapped[2] * CELLS + wrapped[1]) * CELLS + wrapped[0]];
            if !ball.there {
                continue;
            }
            let d: [f64; 3] = std::array::from_fn(|a| at[a] - (real(cell[a]) - 1.0) - ball.middle[a]);
            let h = 1.0 - (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) / (ball.wide * ball.wide);
            if best.as_ref().is_none_or(|b| h > b.0) {
                best = Some((h, ball, d));
            }
        }
        let Some((h, ball, d)) = best else {
            tone.push(0.5f32);
            slope.push([0.0f32; 3]);
            continue;
        };
        let (wide, far) = (ball.wide, (1.0 - h).sqrt());
        let turn = if pits {
            // far: 0 in its middle, 1 at its edge. A ring round it stands up a little.
            let rim = (-((far - 1.12) / 0.16).powi(2)).exp();
            let deep = h.max(0.0);
            tone.push((0.5 - 0.5 * (deep * 2.2).min(1.0) + 0.5 * rim * (0.4 + 0.6 * ball.number)) as f32);
            ((if deep > 0.0 { 2.0 * far } else { 0.0 }) - 0.56 * rim * (far - 1.12) / 0.0256) / wide / (far * wide).max(1e-6)
        } else {
            tone.push((ball.number + 0.45 * (h.max(0.0) / 0.4).min(1.0)) as f32);
            -2.0 / (wide * wide) * (1.0 / far.max(1e-6)).min(1.0)
        };
        slope.push(d.map(|v| (v * turn) as f32));
    }
    if !pits {
        let (lo, hi) = tone.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), v| (l.min(f64::from(*v)), h.max(f64::from(*v))));
        let even = Even::new(&tone, lo, hi, 4096);
        let all = real(tone.len());
        for v in &mut tone {
            let (b, into) = even.place(*v);
            *v = ((even.count[b] + (even.count[b + 1] - even.count[b]) * into) / all) as f32;
        }
    }
    let texel = |(t, s): (&f32, &[f32; 3])| {
        let rise = |a: usize| halved(f64::from(s[a]) * real(CELLS));
        [halved(f64::from(*t)), rise(0), rise(1), rise(2)]
    };
    Block(tone.iter().zip(&slope).map(texel).collect())
}

/// The pair of pictures of `grain`. `relief`: how much steeper than cut (the original's `normalScale`, 1.65 inside).
#[must_use]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // bytes of a picture, cut off as the original's
pub fn maps(grain: Grain, relief: f64) -> Maps {
    let cloud = cloud();
    let mineral = (grain == Grain::Mineral).then(|| (stamped(false), stamped(true)));
    let texels = (SIDE * SIDE) as usize * 4;
    let (mut colour, mut normal) = (Vec::with_capacity(texels), Vec::with_capacity(texels));
    for y in 0..SIDE {
        for x in 0..SIDE {
            let (u, v) = ((f64::from(x) + 0.5) / f64::from(SIDE), (f64::from(y) + 0.5) / f64::from(SIDE));
            let broad = cloud.read([u, v, 0.43])[0];
            let (shade, dx, dy) = if let Some((grains, pits)) = &mineral {
                let [a, ax, ay, _] = grains.read([u * 5.0, v * 5.0, u + v]);
                let [b, bx, by, _] = pits.read([u * 13.0, v * 13.0, v - u]);
                (0.36 + 0.24 * broad + 0.23 * a + 0.37 * b, 0.009 * ax + 0.006 * bx, 0.009 * ay + 0.006 * by)
            } else {
                // Along a split, the long grain and the finer fibres bend together.
                let row = v + 0.027 * broad;
                let [a, ax, ay, _] = cloud.read([u, 7.0 * row, 0.12]);
                let [b, bx, by, _] = cloud.read([u * 2.0, row * 19.0, 0.81]);
                (0.42 + 0.19 * broad + 0.29 * a + 0.19 * b, 0.0017 * ax + 0.0012 * bx, 0.012 * ay + 0.011 * by)
            };
            let bright = (255.0 * shade.min(1.0)) as u8;
            colour.extend([bright, bright, bright, 255]);
            let (dx, dy) = (dx * relief, dy * relief);
            let s = 127.0 / (1.0 + dx * dx + dy * dy).sqrt();
            normal.extend([(128.0 - dx * s) as u8, (128.0 - dy * s) as u8, (128.0 + s) as u8, 255]);
        }
    }
    Maps { side: SIDE, colour, normal }
}
