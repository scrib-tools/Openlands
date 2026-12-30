#!/usr/bin/env node
// Tests the gates against wide test runs and long agents: `node tools/work_gate_test.mjs` (~10 s, no cargo).
import assert from 'node:assert/strict';
import { copyFileSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { spawnSync } from 'node:child_process';
import { missingSpec, missingWiki, tooWide, wikiMap } from './work_gate.mjs';

// Briefs.
const ok = (t) => assert.equal(tooWide(t), '', t);
const no = (t) => assert.notEqual(tooWide(t), '', t);
ok('run `test -p ol_ai -p mw_ai`, then `test -p mw_walkers_bevy doing`');
ok('Do NOT run `test --workspace`.');
ok('First test the level, then report.');
no('run `test --workspace`');
no('at the end `test -p mw_exterior_bevy --lib`');
no('test -p mw_walkers_bevy plus the cores you touched');
no('`test -p a -p b`, then `test -p c -p d`');

// Wiki pages named in briefs, from SYSTEMS.md rows.
const systems = [
  '| System | Wiki | Spec | Adapter | Crates |',
  '| Water | [terrain-and-water](wiki/engine/terrain-and-water.md) | x | x | ol_water(_bevy) ol_water_fx_bevy mw_water |',
  '| UI | [ui-and-menus](wiki/engine/ui-and-menus.md); ledger [ui](ledger/ui.md) | x | x | ol_ui(_bevy) ol_ui_screens |',
  '| Worldgen | ledger [worldgen](ledger/worldgen.md) | x | x | ol_worldgen(_gpu) |',
].join('\n');
const map = wikiMap(systems);
assert.deepEqual(missingWiki('Fix the foam in `ol_water_bevy/src/foam.rs`.', map), ['terrain-and-water']);
assert.deepEqual(missingWiki('Fix ol_water_fx_bevy. Read docs/wiki/engine/terrain-and-water.md "Foam".', map), []);
assert.deepEqual(missingWiki('Build the bake in ol_worldgen_gpu.', map), [], 'a system without a page');
assert.deepEqual(missingWiki('Build the screen in ol_ui_screens.\nNot ours: ol_water*, mw_water.', map), ['ui-and-menus']);
assert.deepEqual(missingWiki('Wire the setting. Do not touch ol_water_bevy.', map), [], 'ruled-out crates do not count');

// Specs named in briefs that build a feature.
const free = (t) => assert.equal(missingSpec(t), '', t);
const asks = (t) => assert.notEqual(missingSpec(t), '', t);
asks('Build a new kite system in `ol_kite`.');
asks('Implement the wind effect, then report.');
asks('Add a\nfeature switch `kite.enabled`.');
asks('Create the test level `kite-lab`.');
free('Build a new kite system. Spec: openlands/docs/specs/kite.md "Design".');
free('Fix the crash in the kite system; the switch stays off.');
free('Add a test for the wind effect.');
free('Do not add any new system.');
free('Move `kite.rs` into the crate `ol_kite`, no change of behaviour.');

// Commands: a copy of cargo_turn.sh in an empty repo, stopped before its queue.
const tools = dirname(fileURLToPath(import.meta.url));
const repo = mkdtempSync(join(tmpdir(), 'work-gate-'));
mkdirSync(join(repo, 'scrib/tools'), { recursive: true });
copyFileSync(join(tools, '../scrib/tools/cargo_turn.sh'), join(repo, 'scrib/tools/cargo_turn.sh'));
const run = (who, args, env = {}) => spawnSync('bash', ['scrib/tools/cargo_turn.sh', ...args.split(' ')], {
  cwd: repo, encoding: 'utf8',
  env: { ...process.env, SCRIB_GATE_DRY_RUN: '1', SCRIB_WIDE_TEST: '', CLAUDE_CODE_SESSION_ID: who, ...env },
}).status;
try {
  const ordered = (prompt, type = 'lean-routing:builder') => spawnSync('node', [join(tools, 'work_gate.mjs'), 'brief'], {
    encoding: 'utf8', env: { ...process.env, SCRIB_WORK_GATE_DIR: repo },
    input: JSON.stringify({ tool_name: 'Agent', tool_input: { prompt, subagent_type: type, description: 'kites' } }),
  }).stdout;
  assert.match(ordered('Build a new kite system.'), /deny.*names no spec/);
  assert.match(ordered('Build a new kite system.\nDESIGN-GATE: ok'), /deny/, 'ok is not a reason');
  assert.equal(ordered('Build a new kite system.\nDESIGN-GATE: moved out of ol_rope, nothing new'), '');
  assert.match(readFileSync(join(repo, 'work-gate.log'), 'utf8'), /design-exception kites .*moved out of ol_rope/);
  assert.equal(ordered('How do games build a kite system?', 'lean-routing:researcher'), '');
  assert.equal(ordered('Review the branch that adds a kite system.', 'lean-routing:reviewer'), '');

  assert.equal(run('s1', 'test --workspace'), 2);
  assert.equal(run('s1', 'test -p a -p b -p c -p d'), 2);
  assert.equal(run('s1', 'test -p mw_exterior_bevy --lib'), 2);
  assert.equal(run('s1', 'test -p mw_exterior_bevy --lib village'), 0);
  assert.equal(run('s1', 'test -p a -p b -p c'), 0);
  assert.equal(run('s1', 'test -p d'), 2, 'a wide run split in two is a wide run');
  assert.equal(run('s1', 'test -p a'), 0, 'the same crates again are fine');
  assert.equal(run('s2', 'test -p d'), 0, 'another session has its own hour');
  assert.equal(run('s1', 'test -p mw_exterior_bevy', { SCRIB_WIDE_TEST: 'saves: a bug could destroy data' }), 0);
} finally {
  rmSync(repo, { recursive: true, force: true });
}
console.log('work gates: ok');
