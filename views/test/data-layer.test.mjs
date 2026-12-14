// Headless checks of views/index.html: its data layer runs under node against the committed
// sample trace, and the page makes no network request. Run from the repository root:
//   node --test views/test/data-layer.test.mjs
// The job 42 checks need traces exported by crates/oal-conformance/tests/capture_viewer.rs,
// which passes their folder in OAL_VIEW_FIXTURES; without it they are skipped and say so.
// What this does not check: layout, colour and legibility. views/test/ui.chromium.mjs drives
// the interface itself in headless chromium.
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

// Job 42 under the trust rule, receipt and late (lost-receipt.md), exported by the Rust test.
const FIX = process.env.OAL_VIEW_FIXTURES;
const NO_FIX = FIX ? false : 'OAL_VIEW_FIXTURES is not set: run crates/oal-conformance/tests/capture_viewer.rs';
async function fixture(name) {
  const text = readFileSync(join(FIX, name, 'trace.js'), 'utf8');
  const { name: n, files } = await O.decodeBundle(O.parseBundleText(text));
  return O.parseTrace(files, n);
}
const J = FIX ? { receipt: await fixture('job42-receipt'), late: await fixture('job42-late') } : null;
const jrole = r => J.receipt.header.roles[r];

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

test('every kind in the trace kinds table has exactly one viewer class', () => {
  const classified = Object.values(O.KIND_CLASSES).flat();
  assert.equal(new Set(classified).size, classified.length, 'no kind is in two classes');
  const table = M.kinds.map(k => k.name);
  assert.ok(table.length >= 94 && table.includes('bulk_resumed'));
  for (const k of table) assert.ok(O.KIND_CLASS.has(k), k + ' is in kinds.json but the viewer does not classify it');
  for (const k of classified) assert.ok(table.includes(k), k + ' is classified but not a kind');
  // The custody kinds of the first fix wave, named because they were once missing.
  for (const k of ['result_retransmitted', 'custody_refused', 'attempt_withdrawn', 'reservation_released', 'work_restarted', 'attempt_aborted']) assert.ok(O.KIND_CLASS.has(k), k);
});

test('a header without its records is rejected, not shown with its digest', () => {
  const header = readFileSync(join(views, 'samples/split24-pull/header.json'), 'utf8');
  assert.throws(() => O.parseTrace({ 'header.json': header }, 'header only'), /counts \d+ records but events\.jsonl has 0 \(the file is missing\)/);
  // A file set whose counts disagree with the header is refused the same way.
  const one = { 'header.json': header, 'events.jsonl': '', 'decisions.jsonl': '', 'observations.jsonl': '' };
  assert.throws(() => O.parseTrace(one, 'empty'), /header\.json counts/);
});

test('a record is shown only in a perspective that observed it, and only once it happened', () => {
  const e = { mode: 'node', node: E }, d = { mode: 'node', node: D }, ground = { mode: 'ground' }, after = { mode: 'after' };
  const dec = M.decisions.find(x => x.key.node === E);
  const r = M.events[dec.raised_record];
  assert.ok(O.showable(M, e, r.time, r) && !O.showable(M, e, r.time - 1, r), 'not before it happened');
  assert.ok(!O.showable(M, d, M.horizon, r) && !O.showable(M, ground, M.horizon, r));
  assert.ok(O.showable(M, after, 0, r), 'after-action holds every record at every time');
  assert.ok(!O.showable(M, e, M.horizon, null));
  // The menu and local choice belong to the deciding node only.
  assert.ok(O.decisionVisible(e, dec) && O.decisionVisible(after, dec));
  assert.ok(!O.decisionVisible(d, dec) && !O.decisionVisible(ground, dec));
  // Lanes outside after-action hold nothing later than the time.
  const t = r.time;
  const le = O.lanes(M, e, E, t);
  assert.ok(le.points.every(p => p.time <= t) && le.bars.every(b => b.end <= t));
  assert.ok(O.lanes(M, after, E, t).points.some(p => p.time > t), 'after-action is not cut');
});

test('a withdrawn message ends withdrawn, off the air, and is drawn no further', () => {
  const tx = M.events.find(r => r.kind === 'tx_started' && O.subject(r).kind === 'input');
  const at = tx.time, subj = tx.subject, sender = tx.actor, receiver = tx.peer;
  const rec = (seq, kind, time, extra) => Object.assign({ seq, kind, time, subject: subj, actor: sender, peer: receiver, observers: [sender], round: 0, cause: null, bytes: 0 }, extra || {});
  const events = [rec(0, 'msg_queued', at, { bytes: 1000 }), rec(1, 'tx_started', at), rec(2, 'tx_suspended', at + 5e6, { peer: null }), rec(3, 'msg_withdrawn', at + 9e6)];
  const m = Object.assign({}, M, { events });
  const [s] = O.spans(m);
  assert.equal(s.fate, 'withdrawn');
  assert.equal(s.end, at + 9e6);
  assert.equal(s.withdrawnSeq, 3);
  assert.deepEqual(s.air, [[at, at + 5e6]], 'the suspension closes the transmission');
  assert.ok(O.onAir(s, at + 1) && !O.onAir(s, at + 6e6));
  m.spans = [s];
  const view = t => O.topologyAt(m, { mode: 'node', node: sender }, t, null).messages.length;
  assert.equal(view(at + 1), 1);
  assert.equal(view(at + 10e6), 0, 'nothing is drawn after the withdrawal');
  // A sender's lane closes the bar at the suspension.
  const bars = O.lanes(m, { mode: 'after' }, sender).bars;
  assert.deepEqual(bars.map(b => [b.start, b.end, b.how]), [[at, at + 5e6, 'suspended']]);
});

test('job 42: work ends finished or aborted, and work still running is drawn open', { skip: NO_FIX }, () => {
  const m = J.receipt, e = jrole('E');
  const bars = O.lanes(m, { mode: 'after' }, e).bars.filter(b => b.lane === 'jobs');
  const aborted = bars.filter(b => b.how === 'aborted');
  assert.equal(aborted.length, 1);
  assert.equal(m.events[aborted[0].endSeq].kind, 'attempt_aborted');
  assert.ok(bars.filter(b => b.how === 'finished').every(b => m.events[b.endSeq].kind === 'work_finished'));
  // At a time inside the aborted run, E's own view shows the bar open to that time.
  const mid = Math.floor((aborted[0].start + aborted[0].end) / 2);
  const open = O.lanes(m, { mode: 'node', node: e }, e, mid).bars.filter(b => b.lane === 'jobs' && b.seq === aborted[0].seq);
  assert.deepEqual(open.map(b => [b.end, b.how, b.endSeq]), [[mid, 'open', null]]);
});

test('job 42: the fork is computed over what each perspective could see', { skip: NO_FIX }, () => {
  const { receipt: A, late: B } = J;
  // After-action: the input to D is lost at 20:00 (record #42), which no node observed.
  const g = O.forkIn(A, B, { mode: 'after' });
  assert.equal(g.seq, 42);
  assert.equal(g.time, 20 * 60e6);
  assert.deepEqual(A.events[42].observers, []);
  assert.deepEqual(B.events[42].observers, []);
  // E, the sender, cannot tell the two apart until D's advertisement differs at 50:00.
  const e = O.forkIn(A, B, { mode: 'node', node: jrole('E') });
  assert.equal(e.seq, null);
  assert.equal(e.time, 50 * 60e6);
  // D sees the input arrive, or not, at 20:00.
  assert.equal(O.forkIn(A, B, { mode: 'node', node: jrole('D') }).time, 20 * 60e6);
  // F holds identical evidence in both.
  assert.equal(O.forkIn(A, B, { mode: 'node', node: jrole('F') }), null);
  // Ground first hears a difference at 2:00:02.
  assert.equal(O.forkIn(A, B, { mode: 'ground' }).time, 2 * 3600e6 + 2e6);
  for (const p of [{ mode: 'ground' }, { mode: 'node', node: jrole('E') }]) {
    const f = O.forkIn(A, B, p);
    assert.ok(f.time > g.time, 'a hidden difference is never named in ' + JSON.stringify(p));
  }
});

test('job 42: ground starts from the operator\'s provisioned report and knows only ground links', { skip: NO_FIX }, () => {
  const m = J.receipt, e = jrole('E');
  assert.equal(m.staleAfter, 3600e6);
  assert.deepEqual([...m.reports.keys()], [e]);
  assert.match(O.describePerspective(m, { mode: 'ground' }), /the 1 satellite reports its operator held at the start/);
  const g0 = O.mission(m, { mode: 'ground' }, 0, m.staleAfter);
  const row = l => g0.rows.find(r => r.label === l);
  assert.equal(row('E').status, 'current');
  assert.equal(row('E').sampled, -600e6);
  assert.match(row('E').detail, /operator's report held at the start \(station G\): nominal, configuration 17/);
  for (const l of ['D', 'F']) assert.equal(row(l).why, 'never heard');
  // The report is an hour old at 50:00 and goes stale under the operator's own limit just after.
  const at = t => O.mission(m, { mode: 'ground' }, t, m.staleAfter).rows.find(r => r.label === 'E');
  assert.equal(at(3000e6).status, 'current');
  assert.equal(at(3000e6 + 1).status, 'unknown');
  assert.match(at(3000e6 + 1).why, /60\.0 min old/);
  // Something newer that reached ground replaces it.
  const later = at(m.horizon);
  assert.ok(later.sampled > 0 && !/held at the start/.test(later.detail));
  // Ground knows the plan of its own contacts only: E–D is not a ground link.
  const link = (x, a, b) => x.links.find(l => (l.a === jrole(a) && l.b === jrole(b)) || (l.a === jrole(b) && l.b === jrole(a))).state;
  const t = 16 * 60e6;
  assert.equal(link(O.topologyAt(m, { mode: 'after' }, t, null), 'E', 'D'), 'acquired');
  assert.equal(link(O.topologyAt(m, { mode: 'ground' }, t, null), 'E', 'D'), 'unknown');
  assert.equal(link(O.topologyAt(m, { mode: 'node', node: e }, t, null), 'E', 'D'), 'acquired');
});

test('the time slider announces the formatted clock, not microseconds', () => {
  assert.match(html, /<input type="range" id="t"[^>]*aria-valuetext="0:00"/);
  assert.match(html, /\$\('t'\)\.setAttribute\('aria-valuetext', O\.fmtClock\(S\.t\)\)/);
});
