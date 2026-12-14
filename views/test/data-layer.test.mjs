// Headless checks of views/index.html: its data layer runs under node against the committed
// sample trace, and the page makes no network request. Run from the repository root:
//   node --test views/test/
// What this does not check: layout, colour, legibility and interaction in a real browser.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

const views = join(dirname(fileURLToPath(import.meta.url)), '..');
const html = readFileSync(join(views, 'index.html'), 'utf8');

function dataLayer() {
  const m = html.match(/<script id="oal-data">([\s\S]*?)<\/script>/);
  assert.ok(m, 'index.html has a <script id="oal-data"> block');
  const module = { exports: {} };
  new Function('module', m[1])(module);
  return module.exports;
}
const O = dataLayer();

async function sample() {
  const text = readFileSync(join(views, 'samples/split24-pull/trace.js'), 'utf8');
  const { name, files } = await O.decodeBundle(O.parseBundleText(text));
  return O.parseTrace(files, name);
}
const M = await sample();
const role = r => M.header.roles[r];
const E = role('E'), D = role('D'), G = role('G');

test('the page is self-contained and offline', () => {
  const srcs = [...html.matchAll(/<script[^>]*\bsrc="([^"]*)"/g)].map(x => x[1]);
  assert.deepEqual(srcs, ['samples/split24-pull/trace.js'], 'the only script file is the local sample');
  assert.ok(!/<link\b/i.test(html), 'no stylesheet or font links');
  assert.ok(!/@import|url\(\s*['"]?https?:/i.test(html), 'no remote CSS');
  assert.ok(!/\bfetch\s*\(|XMLHttpRequest|WebSocket|EventSource|sendBeacon/.test(html), 'no network calls');
  for (const u of html.matchAll(/(?:src|href)="(https?:[^"]*)"/g)) assert.fail('remote reference ' + u[1]);
  assert.ok(html.includes('prefers-color-scheme:dark') && html.includes('prefers-reduced-motion'));
});

test('the bundled sample decodes and matches its header', () => {
  const header = JSON.parse(readFileSync(join(views, 'samples/split24-pull/header.json'), 'utf8'));
  assert.deepEqual(M.header, header);
  assert.equal(M.header.label, 'simulated');
  assert.equal(M.events.length, M.header.records);
  assert.equal(M.decisions.length, M.header.decisions);
  assert.equal(M.observations.length, M.header.observations);
  assert.equal(M.jobs.length, 30);
  assert.equal(M.header.run.policy.default, 'greedy_pull');
  assert.ok(M.events.every((e, i) => e.seq === i && Array.isArray(e.observers)));
});

test('the JS knowledge fold agrees with every exported decision record', () => {
  let checked = 0;
  for (const d of M.decisions) {
    const k = O.knowledgeAt(M, d.key.node, d.raised, d.raised_record);
    const r = d.record;
    r.peers.forEach((p, i) => {
      const q = k.peers[i];
      assert.equal(q.state, p.link);
      assert.equal(q.last_heard, p.last_heard);
      const valid = q.advert && r.now <= q.advert[0].expires ? q.advert : null;
      assert.equal(valid ? valid[0].sampled : null, p.advert ? p.advert.sampled : null);
      assert.equal(valid ? valid[1] : null, p.advert ? p.advert.received : null);
    });
    const hist = k.history.slice(-8).map(e => [e.at, e.kind]);
    assert.deepEqual(hist, r.history.map(e => [e.at, e.kind]));
    const mine = k.attempts.filter(a => a.id.job === d.job).slice(-4);
    assert.deepEqual(mine.map(a => [a.sent, a.state, a.query_pending]), r.attempts.map(a => [a.sent, a.state, a.query_pending]));
    checked++;
  }
  assert.ok(checked > 50);
});

test('perspectives filter records by observer', () => {
  const ground = { mode: 'ground' }, e = { mode: 'node', node: E }, after = { mode: 'after' };
  for (const r of M.events) {
    assert.equal(O.sees(M, e, r), r.observers.includes(E));
    assert.equal(O.sees(M, ground, r), r.observers.includes(G));
    assert.ok(O.sees(M, after, r));
  }
  const le = O.lanes(M, e, E), la = O.lanes(M, after, E);
  assert.ok(le.points.length > 0 && la.points.length >= le.points.length);
  assert.ok(le.points.every(p => M.events[p.seq].observers.includes(E)));
  assert.deepEqual(new Set(la.points.map(p => p.lane)), new Set(['jobs', 'messages', 'health', 'ground']));
  const lg = O.lanes(M, ground, E);
  assert.ok(lg.points.every(p => M.events[p.seq].observers.includes(G)));
  // A cause chain never reveals a record its perspective did not observe.
  const credit = M.events.find(r => r.kind === 'ground_received');
  const chain = O.causeChain(M, ground, credit.seq);
  assert.ok(chain.some(c => c.hidden != null));
  assert.ok(chain.every(c => c.hidden != null || c.observers.includes(G)));
});

test('mission control: ground hears only E and R, and stale status becomes unknown', () => {
  const g0 = O.mission(M, { mode: 'ground' }, 0, 300e6);
  assert.ok(g0.rows.every(r => r.status === 'unknown' && r.why === 'never heard'));
  const end = M.header.horizon_us;
  const g = O.mission(M, { mode: 'ground' }, end, 300e6);
  const row = name => g.rows.find(r => r.label === name);
  assert.equal(row('E').status, 'current');
  assert.notEqual(row('R').why, 'never heard');
  assert.ok(row('R').status === 'current' || /old/.test(row('R').why));
  for (const n of ['A', 'B', 'C', 'D', 'F']) assert.equal(row(n).why, 'never heard');
  assert.equal(g.deadlines.length, 30);
  assert.equal(g.unresolved.length, 0, 'every job reached ground by the horizon');
  const strict = O.mission(M, { mode: 'ground' }, end, 1);
  assert.equal(strict.rows.find(r => r.label === 'E').status, 'unknown');
  assert.match(strict.rows.find(r => r.label === 'E').why, /old/);
  const mid = O.mission(M, { mode: 'ground' }, 300e6, 300e6);
  assert.ok(mid.unresolved.some(u => u.job === 1), 'E has not returned job 1 at 5:00');
  const contacts = mid.contacts.map(c => c.link).sort();
  assert.deepEqual(contacts, ['E–G', 'R–G']);
  const e = O.mission(M, { mode: 'node', node: E }, 300e6, 300e6);
  assert.deepEqual(e.rows.map(r => r.label), ['peer 0 · D', 'peer 1 · F', 'station · G']);
  assert.ok(e.own && e.own.at <= 300e6);
  assert.equal(e.contacts.length, 1, 'E knows its one ground forecast');
  const after = O.mission(M, { mode: 'after' }, 300e6, 300e6);
  assert.ok(after.rows.every(r => r.status === 'truth'));
});

test('topology: predicted, acquired, unknown and the job path', () => {
  const at = (p, t) => O.topologyAt(M, p, t, null);
  const link = (x, a, b) => x.links.find(l => l.a === role(a) && l.b === role(b)).state;
  const t0 = at({ mode: 'after' }, 0);
  assert.equal(link(t0, 'E', 'D'), 'acquired');
  assert.equal(link(t0, 'E', 'G'), 'none');
  assert.equal(link(t0, 'C', 'D'), 'none');
  const open = at({ mode: 'ground' }, 610e6);
  assert.equal(link(open, 'E', 'G'), 'acquired');
  const dview = at({ mode: 'node', node: D }, 610e6);
  assert.equal(link(dview, 'E', 'G'), 'unknown');
  assert.equal(link(dview, 'E', 'D'), 'acquired');
  // An input on the air at 2 s, seen by its sender.
  const input = M.spans.find(s => s.kind === 'input' && s.sender === E);
  const mid = Math.floor((input.start + input.finished) / 2);
  assert.ok(at({ mode: 'node', node: E }, mid).messages.some(x => x.s === input));
  assert.ok(!at({ mode: 'node', node: role('A') }, mid).messages.some(x => x.s === input));
  // The path of a job offered to D: input E→D, result D→E, then ground.
  const job = M.decisions.find(d => d.key.node === E && typeof d.action === 'object' && 'offer' in d.action && O.peerRole(M, E, d.action.offer.peer) === 'D').job;
  const path = O.topologyAt(M, { mode: 'after' }, M.header.horizon_us, job).path;
  assert.deepEqual(path.map(p => [O.roleOf(M, p.from), O.roleOf(M, p.to), p.kind]), [['E', 'D', 'input'], ['D', 'E', 'result'], ['E', 'G', 'result']]);
  assert.equal(path[2].credited, 'credited');
  assert.ok(path.every(p => p.done));
  const early = O.topologyAt(M, { mode: 'after' }, 1, job).path;
  assert.ok(early.length <= 1, 'no hop is drawn before its events');
  const pos = O.layout(M, 640, 400);
  for (const p of pos.values()) assert.ok(p.x > 0 && p.x < 640 && p.y > 0 && p.y < 400);
});

test('a fork is found at its first differing record', () => {
  assert.equal(O.forkPoint(M, M), null);
  const B = Object.assign({}, M, { events: M.events.map(e => Object.assign({}, e)) });
  B.events[800] = Object.assign({}, B.events[800], { bytes: B.events[800].bytes + 1 });
  const f = O.forkPoint(M, B);
  assert.equal(f.seq, 800);
  assert.equal(f.time, M.events[800].time);
  const shorter = Object.assign({}, M, { events: M.events.slice(0, 900) });
  assert.equal(O.forkPoint(M, shorter).seq, 900);
});

test('formatting is exact', () => {
  assert.equal(O.fmtClock(605_500_000), '10:05.5');
  assert.equal(O.fmtClock(3_725_000_000), '1:02:05');
  assert.equal(O.fmtClock(1), '0:00.000001');
  assert.equal(O.fmtDur(30e6), '30 s');
  assert.equal(O.outcomeText({ fallback: ['defer', 'timed_out'] }), 'fallback defer (timed out)');
  assert.equal(O.actionPeer({ offer: { peer: 1, duplicate: false } }), 1);
});

test('the interface script compiles', () => {
  const m = html.match(/<script id="oal-ui">([\s\S]*?)<\/script>/);
  assert.ok(m, 'index.html has a <script id="oal-ui"> block');
  // Parses without running: a syntax error here would leave the page blank.
  assert.doesNotThrow(() => new Function(m[1]));
});
