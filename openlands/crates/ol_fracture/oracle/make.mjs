// Runs the original (Overclock.js e2c84df, MIT) on fixed inputs and writes what it answers: the numbers the Rust port is tested against.
//   node openlands/crates/ol_fracture/oracle/make.mjs <folder of Overclock.js>   writes oracle.json beside this file
import {writeFileSync} from 'node:fs'
import {dirname, join, resolve} from 'node:path'
import {fileURLToPath, pathToFileURL} from 'node:url'

const from = join(resolve(process.argv[2]), 'engine/src/destruction')
const load = name => import(pathToFileURL(join(from, name)))
const [{cookCells}, {recipe}, {createStructure}, {groups, worldPoint}, {createDestruction}, {turnVector}, {surfaces}] =
  await Promise.all(['cells.js', 'materials.js', 'structure.js', 'bodies.js', 'destruction.js', '../physics/turns.js', 'surface.js'].map(load))

const ids = list => list.map(c => c.id)
const whole = c => ({at: c.at, lo: c.lo, hi: c.hi, volume: c.volume, links: c.links, sides: c.sides,
  faces: c.faces.map(f => ({side: String(f.side), points: f.points}))})
const short = c => ({at: c.at, volume: c.volume, links: c.links})

// Cells: small ones whole, large ones by middle, volume and neighbours.
const CELLS = [
  ['brick', [.9, .5, .14], 1, null, whole], ['wood', [.6, .3, .04], 3, null, whole], ['stone', [.7, .7, .5], 9, null, whole],
  ['glass', [.8, .6, .01], 4, [.1, -.05, 0], whole], ['glass', [.8, .6, .01], 4, null, whole],
  ['brick', [3, 2.4, .2], 7, null, short], ['stone', [2.6, 2.4, .4], 8, null, short], ['wood', [2.6, 2.4, .08], 9, null, short],
  ['glass', [2.2, 2.2, .02], 10, [-.7, .9, .01], short], ['concrete', [2.6, 2.4, .25], 11, null, short]]
const cells = CELLS.map(([material, size, seed, hit, show]) =>
  ({material, size, seed, hit, whole: show === whole, cells: cookCells(recipe({material, size, seed}), hit).map(show)}))

// Damage: orders one after the other on one structure, in its own space.
const DAMAGE = [
  ['brick', [3, 2.4, .2], 7, [{at: [.3, .2, .1], energy: 60}, {at: [.3, .2, .1], energy: 60}, {at: [-.9, -.8, .1], energy: 700},
    {type: 'cut', side: 'base'}]],
  ['wood', [2.6, 2.4, .08], 9, [{at: [.2, .1, .04], energy: 300}, {at: [-.6, .5, .04], energy: 4000}, {type: 'release', side: 'base'}]],
  ['glass', [2.2, 2.2, .02], 10, [{at: [-.7, .9, .01], energy: 3}, {at: [-.7, .9, .01], energy: 40}, {at: [.4, -.3, .01], energy: 90}]],
  ['concrete', [2.6, 2.4, .25], 11, [{at: [0, -.9, .125], energy: 1500}, {at: [.8, -.9, .125], energy: 2500},
    {at: [-.8, -.9, .125], energy: 2500}, {at: [9, 0, 0], energy: 2500}]],
  ['stone', [1, 1, .4], 2, [{type: 'settle'}, {at: [0, .3, .2], energy: 900}, {type: 'release', side: 'base'}]]]
const damage = DAMAGE.map(([material, size, seed, orders]) => {
  const s = createStructure({material, size, seed})
  return {material, size, seed, orders: orders.map(order => {
    const r = s.apply(order)
    return {type: order.type ?? 'hit', at: order.at ?? null, energy: order.energy ?? 0, side: order.side ?? null,
      broken: ids(r.broken), cracked: ids(r.cracked), fall: ids(r.fall), recut: r.recut,
      free: ids(s.cells.filter(c => c.free)), weak: s.cells.filter(c => !c.free && c.damage).map(c => [c.id, c.damage])}
  })}
})

// Clumps: the first `take` cells of a panel into so many bodies.
const CLUMPS = [['wood', [2.6, 2.4, .08], 9, 90, 24, null], ['brick', [3, 2.4, .2], 7, 74, 20, 7], ['stone', [2.6, 2.4, .4], 8, 40, 64, null],
  ['concrete', [2.6, 2.4, .25], 11, 100, 12, 11]]
const clumps = CLUMPS.map(([material, size, seed, take, slots, fall]) =>
  ({material, size, seed, take, slots, fall, packs: groups(cookCells(recipe({material, size, seed})).slice(0, take), slots, size, fall ?? undefined).map(ids)}))

// The whole way of a blow, with a physics world that only writes down what it is given.
function flat(shape) {
  if (shape.type === 'pieces') return {type: 'pieces', pieces: shape.pieces.map(flat)}
  if (shape.type === 'box') return {type: 'box', size: shape.size, at: shape.at ?? [0, 0, 0]}
  const p = shape.points
  return {type: 'hull', count: p.length / 3, most: shape.most, stretch: shape.stretch, at: shape.at ?? [0, 0, 0],
    sum: [0, 1, 2].map(j => Array.from(p).filter((_, i) => i % 3 === j).reduce((a, b) => a + b, 0))}
}
const BREAKS = [
  ['brick', [3, 2.4, .2], 7, 96, [{at: [.3, .2, .1], energy: 700, direction: [0, 0, -1]}, {type: 'cut', side: 'base'}]],
  ['wood', [2.6, 2.4, .08], 9, 96, [{at: [.2, .1, .04], energy: 300, direction: [.6, .1, -.8]}, {type: 'release', side: 'base'}]],
  ['stone', [2.6, 2.4, .4], 8, 30, [{at: [.2, -1, .2], energy: 1200, direction: [0, 0, -1]}, {type: 'release', side: 'base'}]],
  ['glass', [2.2, 2.2, .02], 10, 96, [{at: [-.7, .9, .01], energy: 40, direction: [0, 0, -1]}]],
  ['concrete', [2.6, 2.4, .25], 11, 96, [{at: [0, -.2, .125], energy: 1500, direction: [0, 0, -1]}]]]
const breaks = BREAKS.map(([material, size, seed, maxMoving, orders]) => {
  let made = []
  const thing = what => ({gone: false, on: () => () => {}, remove() { this.gone = true }, what, at: what.at, turn: what.turn})
  const physics = {time: 0, still: thing, add(what) { made.push(what); return thing(what) }}
  const system = createDestruction({physics, maxMoving, onPile: pile => piles.push(pile)})
  let piles = []
  const turn = [0, 30, 0], panel = system.add({material, size, seed, at: [0, size[1] / 2, 0], turn})
  // Blows are written in the panel's own space and given in the world's.
  return {material, size, seed, maxMoving, at: panel.at, turn: panel.turn, orders: orders.map(own => {
    made = []; piles = []
    const order = {...own}
    if (own.at) order.at = worldPoint(panel, own.at)
    if (own.direction) order.direction = turnVector(panel.turn, own.direction)
    const r = panel.apply(order)
    return {type: order.type ?? 'hit', at: order.at ?? null, energy: order.energy ?? 0, direction: order.direction ?? null, side: order.side ?? null,
      crumbs: ids(r.crumbs ?? []), dustKg: r.dustKg ?? 0, piles, moving: system.moving,
      bodies: made.map(b => ({at: b.at, mass: b.mass, speed: b.speed, spin: b.spin, shape: flat(b.shape)}))}
  })}
})

// The pictures of the inside: every 131st texel, and the sum of each channel.
const made = surfaces(), pictures = [['fibres', 'wood'], ['mineral', 'stone']].map(([grain, kind]) => {
  const {map, normalMap} = made.get({kind}, true), show = ({image: {data}}) => ({
    sums: [0, 1, 2].map(k => data.reduce((s, v, i) => i % 4 === k ? s + v : s, 0)),
    texels: Array.from({length: Math.ceil(data.length / 4 / 131)}, (_, i) => Array.from(data.slice(i * 524, i * 524 + 3)))})
  return {grain, colour: show(map), normal: show(normalMap)}
})

const out = join(dirname(fileURLToPath(import.meta.url)), 'oracle.json')
writeFileSync(out, JSON.stringify({source: 'Overclock.js e2c84df', cells, damage, clumps, breaks, pictures}) + '\n')
console.log(out, cells.map(c => `${c.material} ${c.cells.length}`).join(', '))
for (const b of breaks) console.log(b.material, b.orders.map(o => `${o.bodies.length} bodies, ${o.crumbs.length} crumbs`).join(' | '))
for (const d of damage) console.log(d.material, d.orders.map(o => `${o.broken.length}/${o.fall.length}`).join(' | '))
