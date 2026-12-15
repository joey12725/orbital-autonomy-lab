// The interface of views/index.html in headless chromium: selection, detail pane and fork note
// keep to the chosen perspective. The page is opened from disk with two job 42 traces (trust
// rule, receipt and late; lost-receipt.md) in place of the bundled sample, a driver script
// works its controls as a user would, and the results are read back from the dumped DOM.
//
// Run by crates/oal-conformance/tests/capture_viewer.rs, which exports the traces and sets
// OAL_VIEW_FIXTURES, OAL_VIEW_SCRATCH and CHROMIUM. OAL_VIEW_PAGE names another copy of the
// page to drive (for example an older revision); it defaults to views/index.html.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { dirname, join, resolve } from 'node:path';

const views = join(dirname(fileURLToPath(import.meta.url)), '..');
const FIX = process.env.OAL_VIEW_FIXTURES, SCRATCH = process.env.OAL_VIEW_SCRATCH;
const CHROMIUM = process.env.CHROMIUM;
const SKIP = FIX && SCRATCH && CHROMIUM ? false : 'needs OAL_VIEW_FIXTURES, OAL_VIEW_SCRATCH and CHROMIUM: run crates/oal-conformance/tests/capture_viewer.rs';

// Runs inside the page after the interface script. Every step goes through the page's own
// controls and events; nothing reads or writes the interface's private state.
function driver() {
  const $ = id => document.getElementById(id);
  const out = { steps: [] };
  const fire = (el, type) => el.dispatchEvent(new Event(type, { bubbles: true }));
  const persp = (mode, role) => {
    if (mode === 'node') { const sel = $('persp-node'); sel.value = [...sel.options].find(o => o.textContent === role).value; fire(sel, 'change'); }
    else { const r = document.querySelector('input[name=persp][value=' + mode + ']'); r.checked = true; fire(r, 'change'); }
  };
  const time = us => { $('t').value = String(us); fire($('t'), 'input'); };
  const click = seq => {
    let el = document.querySelector('#p-incident [data-seq="' + seq + '"]');
    // A record the lanes do not draw is clicked through a stand-in carrying its number, the
    // way a stale or hand-made element would reach the handler.
    if (!el) { el = document.createElement('button'); el.dataset.seq = String(seq); $('p-incident').appendChild(el); }
    el.dispatchEvent(new MouseEvent('click', { bubbles: true }));
  };
  const look = name => {
    const d = $('detail'), notes = [...document.querySelectorAll('#p-incident > p.note')].map(p => p.textContent);
    out.steps.push({ name, detail: d ? d.querySelector('h3').textContent : null, decision: d ? /Local decision/.test(d.textContent) : null,
      marked: document.querySelectorAll('#p-incident circle.sel').length, live: $('live').textContent, fork: notes.join(' '),
      clock: $('clock').textContent, valuetext: $('t').getAttribute('aria-valuetext') });
  };
  const run = () => {
    $('tab-incident').click();
    const m = 60e6;
    // 1. After-action, select E's procedure change at 35:00 (#67, observed by E only); then ground.
    persp('after'); time(40 * m); click(67); look('after #67');
    persp('ground'); look('ground after #67');
    // 2. E's own decision at 25:00 (#57), then the same record seen as D, then earlier in time.
    persp('node', 'E'); time(25 * m); click(57); look('E #57');
    persp('node', 'D'); look('D after E #57');
    persp('node', 'E'); click(57); look('E #57 again');
    time(24 * m); look('E #57 at 24:00');
    // 3. A record outside the perspective cannot be selected.
    persp('ground'); time(40 * m); click(67); look('ground clicks #67');
    persp('node', 'E'); time(30 * m); click(67); look('E clicks #67 before it happened');
    // 4. The fork with the late trace in each perspective.
    $('compare').value = '1'; fire($('compare'), 'change');
    for (const [mode, role] of [['after'], ['ground'], ['node', 'E'], ['node', 'D'], ['node', 'F']]) { persp(mode, role); look('fork ' + (role || mode)); }
    time(605e6); look('slider');
    return out;
  };
  let tries = 0;
  const wait = () => {
    if ($('which').options.length >= 2) {
      let r; try { r = run(); } catch (e) { r = { error: String(e && e.stack || e) }; }
      const pre = document.createElement('pre'); pre.id = 'oal-ui-result'; pre.textContent = encodeURIComponent(JSON.stringify(r)); document.body.appendChild(pre);
    } else if (++tries < 400) setTimeout(wait, 25);
    else { const pre = document.createElement('pre'); pre.id = 'oal-ui-result'; pre.textContent = encodeURIComponent(JSON.stringify({ error: 'traces did not load: ' + $('live').textContent })); document.body.appendChild(pre); }
  };
  wait();
}

function drive() {
  const page = resolve(process.env.OAL_VIEW_PAGE || join(views, 'index.html'));
  let html = readFileSync(page, 'utf8');
  const bundles = ['job42-receipt', 'job42-late'].map(n => '<script src="' + pathToFileURL(join(FIX, n, 'trace.js')).href + '"></script>').join('\n');
  const sample = '<script src="samples/split24-pull/trace.js"></script>';
  assert.ok(html.includes(sample), 'the page loads the bundled sample by a script tag');
  html = html.replace(sample, bundles).replace('</body>', '<script>(' + driver.toString() + ')();</script>\n</body>');
  mkdirSync(SCRATCH, { recursive: true });
  const harness = join(SCRATCH, 'harness.html');
  writeFileSync(harness, html);
  // Chromium puts a socket in TMPDIR, and a socket path has a limit of about 108 bytes. The
  // gate's TMPDIR lies inside the checkout, so a deep checkout would crash the browser.
  const sockets = mkdtempSync('/tmp/oal-ui-');
  let dom;
  try { dom = execFileSync(CHROMIUM, ['--headless=new', '--no-sandbox', '--disable-gpu', '--no-first-run', '--user-data-dir=' + join(SCRATCH, 'profile'), '--allow-file-access-from-files', '--virtual-time-budget=60000', '--dump-dom', pathToFileURL(harness).href], { encoding: 'utf8', maxBuffer: 64 << 20, timeout: 120000, env: { ...process.env, TMPDIR: sockets }, stdio: ['ignore', 'pipe', 'pipe'] }); } finally { rmSync(sockets, { recursive: true, force: true }); }
  const m = dom.match(/<pre id="oal-ui-result">([^<]*)<\/pre>/);
  assert.ok(m, 'the driver reported back');
  const r = JSON.parse(decodeURIComponent(m[1]));
  assert.ok(!r.error, r.error);
  return Object.fromEntries(r.steps.map(s => [s.name, s]));
}

const R = SKIP ? null : drive();
const NONE = 'Select an event';

test('a selection made in after-action is cleared when the perspective changes', { skip: SKIP }, () => {
  assert.equal(R['after #67'].detail, '#67 procedure changed');
  assert.equal(R['after #67'].marked, 1);
  assert.equal(R['ground after #67'].detail, NONE, 'ground never observed #67');
  assert.equal(R['ground after #67'].marked, 0);
});

test('a decision record and its menu stay with the node that decided', { skip: SKIP }, () => {
  assert.equal(R['E #57'].detail, '#57 decision raised');
  assert.ok(R['E #57'].decision, 'E sees its own menu and choice');
  assert.equal(R['D after E #57'].detail, NONE);
  assert.ok(!R['D after E #57'].decision);
  assert.ok(R['E #57 again'].decision);
});

test('the detail pane and the selection follow the time', { skip: SKIP }, () => {
  assert.equal(R['E #57 at 24:00'].detail, NONE, 'at 24:00 the decision has not been raised');
  assert.equal(R['E #57 at 24:00'].marked, 0);
});

test('a record outside the perspective, or not yet happened, cannot be selected', { skip: SKIP }, () => {
  for (const k of ['ground clicks #67', 'E clicks #67 before it happened']) {
    assert.equal(R[k].detail, NONE, k);
    assert.match(R[k].live, /Record #67 is not visible in this perspective at this time/, k);
  }
});

test('the fork shown is the one each perspective could see', { skip: SKIP }, () => {
  assert.match(R['fork after'].fork, /first differ at record #42 at 20:00/);
  assert.match(R['fork ground'].fork, /Fork in what ground knew\..*first differ at 2:00:02/);
  assert.match(R['fork E'].fork, /Fork in what E knew\..*first differ at 50:00/);
  assert.match(R['fork D'].fork, /Fork in what D knew\..*first differ at 20:00/);
  assert.match(R['fork F'].fork, /indistinguishable in what F knew/);
  for (const k of ['fork ground', 'fork E', 'fork D', 'fork F']) assert.doesNotMatch(R[k].fork, /#42/, k);
});

test('the time slider announces the clock', { skip: SKIP }, () => {
  assert.equal(R.slider.clock, '10:05');
  assert.equal(R.slider.valuetext, '10:05', 'not 605000000');
});
