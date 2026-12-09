"""The memory graph: built from what memos say, served only to this session, drawn without markup.

Red proof, 2026-10-05, each mutation alone, failing for the stated reason (JUnit XML), then restored;
all green after. Against `recall/dashboard/graph.py`:
- G1 a declared supersession does not mark the older memo: assert 'current' == 'superseded'.
- G2 wiki links ignored: the link edges are missing.
- G3 the `.recall` sidecar read as memos: an extra node.
- G4 `valid_until` ignored: assert 'current' == 'expired'.
- G5 the hub threshold made exclusive: assert set() == {'index.md'}.
- G6 a queued claim does not mark its memo pending: ('current', ...) == ('pending', ...).
Against `recall/dashboard/server.py`:
- G7 the graph data served without a session: 200 instead of 403.
- G8 any path under /static/ served from disk: `/static/../server.py` returned 200 instead of 404,
  i.e. the server's own source was readable.
- G9 `'unsafe-inline'` added to script-src: AssertionError on the policy.
Against `recall/dashboard/static/graph.js` (the static guard, labelled as such in its test):
- G10 one `textContent` assignment turned into a markup assignment: the guard names it.
Added 2026-10-06 for the date, issue and isolation fields, against `recall/dashboard/graph.py`:
- G11 the `modified:` stamp ignored: the file's own date instead of 2026-05-06.
- G12 the file-name date ignored: the file's own date instead of 2026-03-04.
- G13 lint issues not attached: [] instead of ['self-supersedes'].
- G14 links through index pages counted as real links: m2 not isolated.
Added 2026-10-06 after CodeQL (py/bad-tag-filter) flagged the script count as case-sensitive, on a
Linux host, against `recall/dashboard/server.py`:
- G15 `<SCRIPT>1</SCRIPT>` appended to the graph page's scripts (now `database_pages.py`):
  `test_the_page_loads_only_the_packaged_script`, the count found the extra '<SCRIPT>'. The
  previous, case-sensitive pattern found only the packaged tag under the same mutation, so it
  would have passed with an injected uppercase script on the page.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path

import pytest

from recall.dashboard.graph import HUB_OUT_LINKS, build_graph
from recall.dashboard.server import STATIC, DashboardApp, security_headers
from recall.stale_reports import StaleReportQueue, default_queue_path

TODAY = datetime(2026, 10, 5, tzinfo=UTC)
HOST = {"Host": "127.0.0.1:8765"}


def _write(root: Path, name: str, text: str) -> None:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _graph(root: Path) -> dict:
    return build_graph(root, today=TODAY)


def _edges(graph: dict) -> set[tuple[str, str, str]]:
    return {(e["source"], e["target"], e["kind"]) for e in graph["edges"]}


def _state(graph: dict, name: str) -> str:
    return next(n["state"] for n in graph["nodes"] if n["id"] == name)


def test_a_declared_supersession_is_an_edge_and_marks_the_older_memo(tmp_path: Path) -> None:
    _write(tmp_path, "old.md", "# Old\nThe port is 8080.\n")
    _write(tmp_path, "new.md", "---\nsupersedes: old.md\n---\n# New\nThe port is 9090.\n")
    _write(tmp_path, "dangling.md", "---\nsupersedes: nowhere.md\n---\n# Dangling\n")
    graph = _graph(tmp_path)
    assert ("new.md", "old.md", "supersedes") in _edges(graph)
    assert _state(graph, "old.md") == "superseded"
    assert _state(graph, "new.md") == "current"
    assert not any(e[0] == "dangling.md" for e in _edges(graph))


def test_wiki_and_markdown_links_are_edges_and_the_sidecar_is_not_a_memo(tmp_path: Path) -> None:
    _write(tmp_path, "a.md", "# A\nSee [[b]] and [c](notes/c.md) and [[missing]].\n")
    _write(tmp_path, "b.md", "# B\n")
    _write(tmp_path, "notes/c.md", "# C\n")
    _write(tmp_path, ".recall/hidden.md", "# Not a memo\n")
    graph = _graph(tmp_path)
    assert {("a.md", "b.md", "link"), ("a.md", "notes/c.md", "link")} <= _edges(graph)
    assert {n["id"] for n in graph["nodes"]} == {"a.md", "b.md", "notes/c.md"}


def test_a_memo_past_its_validity_is_expired(tmp_path: Path) -> None:
    _write(tmp_path, "ended.md", "---\nvalid_until: 2026-01-01\n---\n# Ended\n")
    _write(tmp_path, "open.md", "---\nvalid_until: 2027-01-01\n---\n# Open\n")
    graph = _graph(tmp_path)
    assert _state(graph, "ended.md") == "expired"
    assert _state(graph, "open.md") == "current"


def test_an_index_page_is_flagged_as_a_hub(tmp_path: Path) -> None:
    links = " ".join(f"[[m{i}]]" for i in range(HUB_OUT_LINKS))
    _write(tmp_path, "index.md", f"# Index\n{links}\n")
    for i in range(HUB_OUT_LINKS):
        _write(tmp_path, f"m{i}.md", f"# M{i}\n")
    _write(tmp_path, "small.md", "# Small\n[[m1]]\n")
    hubs = {n["id"] for n in _graph(tmp_path)["nodes"] if n["hub"]}
    assert hubs == {"index.md"}


def test_a_queued_claim_is_a_pending_edge_with_its_claim(tmp_path: Path) -> None:
    _write(tmp_path, "old.md", "# Old\nThe release is still being prepared for PyPI.\n")
    _write(tmp_path, "new.md", "# New\nThe release was published to PyPI on 2 September.\n")
    with StaleReportQueue(default_queue_path(tmp_path)) as queue:
        report = queue.submit(
            tmp_path, stale_source="old.md", replacing_source="new.md",
            stale_quote="is still being prepared for PyPI", current_quote="was published to PyPI on 2 September",
            client="mcp:test", task=None, reported_at=TODAY,
        )
    graph = _graph(tmp_path)
    assert ("new.md", "old.md", "pending") in _edges(graph)
    old = next(n for n in graph["nodes"] if n["id"] == "old.md")
    assert (old["state"], old["claim"]) == ("pending", report.claim_key)


@pytest.fixture
def app(tmp_path: Path, monkeypatch) -> DashboardApp:
    monkeypatch.delenv("RECALL_SUPERSESSION_ARBITER", raising=False)
    _write(tmp_path, "a.md", "# A <b>bold</b>\n[[b]]\n")
    _write(tmp_path, "b.md", "# B\n")
    return DashboardApp(tmp_path, port=8765, token="tok")


def test_the_graph_data_needs_the_session(app: DashboardApp) -> None:
    assert app.handle("GET", "/api/graph.json", HOST).status == 403
    response = app.handle("GET", "/api/graph.json", {**HOST, "Authorization": "Bearer tok"})
    assert response.status == 200
    payload = json.loads(response.body)
    assert {n["id"] for n in payload["nodes"]} == {"a.md", "b.md"}


def test_the_page_loads_only_the_packaged_script(app: DashboardApp) -> None:
    signed = {**HOST, "Authorization": "Bearer tok"}
    page = app.handle("GET", "/graph", signed).body.decode()
    # Any case: a browser runs <SCRIPT> as readily as <script>, so a case-sensitive count would
    # miss an injected tag (CodeQL py/bad-tag-filter on PR 886).
    assert re.findall(r"<script\b[^>]*>", page, flags=re.IGNORECASE) == ["<script src='/static/graph.js' defer>"]
    assert "<script src='/static/graph.js' defer></script>" in page
    script = app.handle("GET", "/static/graph.js", signed)
    assert script.status == 200 and dict(script.headers)["Content-Type"].startswith("text/javascript")
    assert app.handle("GET", "/static/graph.js", HOST).status == 403
    assert app.handle("GET", "/static/../server.py", signed).status == 404
    policy = dict(security_headers())["Content-Security-Policy"]
    assert "default-src 'none'" in policy and "script-src 'self';" in policy
    assert "unsafe-inline" not in policy.split("script-src", 1)[1].split(";", 1)[0]


#: APIs that parse a string as markup or as code. Spelled in parts so this guard does not itself
#: read as a use of them to a scanner.
_MARKUP_OR_CODE_SINKS = (
    "inner" + "HTML",
    "outer" + "HTML",
    "insertAdjacent" + "HTML",
    "document." + "write",
    "ev" + "al(",
    "new " + "Function",
)


def test_the_script_never_writes_markup() -> None:
    """A static guard, not a behaviour test: memo text reaches the page only through textContent.

    The script cannot be executed here, so this pins the property at the source: none of the APIs
    that parse a string as markup or code appear in it.
    """
    source = (STATIC / "graph.js").read_text(encoding="utf-8")
    for api in _MARKUP_OR_CODE_SINKS:
        assert api not in source, api
    assert "textContent" in source


def test_each_memo_carries_its_date_validity_and_lint_issues(tmp_path: Path) -> None:
    _write(tmp_path, "2026-03-04-plan.md", "# Plan\nThe deploy port is 8080.\n")
    _write(tmp_path, "stamped.md", "---\nmetadata:\n  modified: 2026-05-06T10:00:00Z\nvalid_from: 2026-05-01\n---\n# S\n")
    _write(tmp_path, "self.md", "---\nsupersedes: self.md\n---\n# Self\n")
    graph = _graph(tmp_path)
    by_id = {n["id"]: n for n in graph["nodes"]}
    assert by_id["2026-03-04-plan.md"]["born"] == "2026-03-04"
    assert by_id["stamped.md"]["born"] == "2026-05-06"
    assert by_id["stamped.md"]["valid_from"] == "2026-05-01"
    assert [i["code"] for i in by_id["self.md"]["issues"]] == ["self-supersedes"]
    assert graph["counts"]["issues"] == 1


def test_a_memo_only_an_index_page_links_to_is_isolated(tmp_path: Path) -> None:
    links = " ".join(f"[[m{i}]]" for i in range(HUB_OUT_LINKS))
    _write(tmp_path, "index.md", f"# Index\n{links}\n")
    for i in range(HUB_OUT_LINKS):
        _write(tmp_path, f"m{i}.md", f"# M{i}\n")
    _write(tmp_path, "m0.md", "# M0\n[[m1]]\n")
    by_id = {n["id"]: n for n in _graph(tmp_path)["nodes"]}
    assert by_id["m0"+".md"]["isolated"] is False and by_id["m1.md"]["isolated"] is False
    assert by_id["m2.md"]["isolated"] is True
    assert by_id["index.md"]["isolated"] is False


@pytest.mark.parametrize("case", ["modified keyboard", "empty wheel", "hover frames"])
def test_graph_input_and_frame_regressions(case: str) -> None:
    """Execute the shipped handlers and frame loop with controlled graph state.

    Red proof at ac67de930, each parameter failed its intended Node assertion.
    Modified Home was consumed, empty wheel scrolling was trapped, and a stable
    hovered graph produced 30 draws. The same nodes pass after FIX-002 to FIX-004.
    """
    import shutil
    import subprocess

    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required to execute graph renderer regressions")
    script = r"""

const assert = require('node:assert/strict');
const vm = require('node:vm');
const fs = require('node:fs');
const src = fs.readFileSync(process.argv[1], 'utf8');
const pick = (start, end) => {
  const i = src.indexOf(start);
  assert(i >= 0 && src.indexOf(end, i) > i);
  return src.slice(i, src.indexOf(end, i));
};
const handlers = {};
const input = {
  canvas: {addEventListener(name, callback) {handlers[name] = callback;}},
  canInteract: () => true, active: [{}], panX: 0, panY: 0, steer() {},
  zoom() {}, fits: 0, fitGraph: () => {input.fits++;},
};
vm.runInNewContext(pick('  canvas.addEventListener("wheel"', '  document.getElementById("zoom-in")'), input);
function prevented(name, props) {
  let result = false;
  handlers[name]({...props, preventDefault() {result = true;}});
  return result;
}
function rendered(overrides) {
  const ctx = {
    alpha:0, selected:null, flight:null, cameraAdjusted:false, drag:null, hover:{},
    lastInteraction:0, cam:{yaw:0}, activeEdges:[], active:[{state:"current"}],
    stateAt:node=>node.state, lensEl:{value:"state"}, moving:()=>true,
    draw:()=>{ctx.draws++;}, draws:0, requestAnimationFrame() {}, ...overrides,
  };
  vm.runInNewContext(pick('  let needsDraw = true;', '  function flyTo(')
    + '\nneedsDraw=false; for (let i = 0; i < 30; i++) frameLoop(3000 + i*16);', ctx);
  return ctx.draws;
}
let failures = 0;
function check(name, fn) {
  if (name !== process.argv[2]) return;
  try {fn(); console.log(name + ': passed');}
  catch (error) {failures++; console.error(name + ': ' + error.message);}
}
check('modified keyboard',()=>{
  assert(prevented('keydown',{key:'Home'}),'bare Home did not fit');
  assert.equal(input.fits,1);
  for(const key of ['ctrlKey','metaKey','altKey']) assert(!prevented('keydown',{key:'Home',[key]:true}),key+'+Home was consumed');
  assert.equal(input.fits,1);
});
check('empty wheel',()=>{
  assert(prevented('wheel',{deltaY:30}),'a populated graph did not zoom');
  input.active = [];
  assert(!prevented('wheel',{deltaY:30}),'the empty canvas trapped wheel scrolling');
});
check('hover frames',()=>{
  assert.equal(rendered({hover:null}),30,'camera drift must redraw');
  assert.equal(rendered({activeEdges:[{kind:'supersedes'}]}),30,'supersession pulses must redraw');
  assert.equal(rendered({activeEdges:[{kind:'pending'}]}),30,'pending edge dashes must redraw');
  assert.equal(rendered({active:[{state:'pending'}]}),30,'pending nodes must glow');
  assert.equal(rendered({}),0,'steady hovered graph redrew');
});
process.exitCode = failures ? 1 : 0;

"""
    result = subprocess.run(
        [node, "-e", script, str(STATIC / "graph.js"), case],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_graph_pinch_keeps_the_world_point_under_its_midpoint() -> None:
    """Exercise shipped pointer handlers, zoom and projection, in CSS pixels.

    NUM-002 red proof, 2026-11-16: the pre-fix pointermove handler projected the
    off-centre anchor at x=980 instead of x=730 after a stationary-midpoint pinch.
    A centred pinch is a control; offsets, existing pan, translation and both
    zoom clamps must retain the same world point beneath the new midpoint.
    A requested-ratio mutation failed the clamp anchors at x=580 and x=771.6667.
    """
    import shutil
    import subprocess

    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required to execute graph renderer regressions")
    script = r"""
const assert = require('node:assert/strict');
const vm = require('node:vm');
const src = require('node:fs').readFileSync(process.argv[1], 'utf8');
function pick(start, end) {
  const i = src.indexOf(start), j = src.indexOf(end, i);
  assert(i >= 0 && j > i);
  return src.slice(i, j);
}
const shipped = pick('  function clampZoom(', '  function fitDistance(')
  + pick('  function project(', '  function fog(')
  + pick('  function steer(', '  function endDrag(');
const cases = [
  {name:'off-centre', a:[680,430], b:[780,430], nextA:[630,430], nextB:[830,430]},
  {name:'centred control', a:[430,330], b:[530,330], nextA:[380,330], nextB:[580,330]},
  {name:'offset and pan', a:[680,430], b:[780,430], nextA:[630,430], nextB:[830,430],
    left:73, top:41, panX:37, panY:-29, zoom:2},
  {name:'translated midpoint', a:[680,430], b:[780,430], nextA:[650,510], nextB:[850,510],
    left:73, top:41, panX:37, panY:-29},
  {name:'upper clamp', a:[680,430], b:[780,430], nextA:[630,430], nextB:[830,430],
    zoom:10, expectedZoom:14},
  {name:'lower clamp', a:[680,430], b:[780,430], nextA:[705,430], nextB:[755,430],
    zoom:0.15, expectedZoom:0.1},
];
const failures = [];
for (const test of cases) {
  const handlers = {};
  const left = test.left || 0, top = test.top || 0;
  const cam = {yaw:0, pitch:0, px:0, py:0, pz:0, dist:900, zoom:test.zoom || 1};
  const panX = test.panX || 0, panY = test.panY || 0;
  const x = (test.a[0] + test.b[0]) / 2, y = (test.a[1] + test.b[1]) / 2;
  const point = {x:(x - 480 - panX) / cam.zoom, y:(y - 330 - panY) / cam.zoom, z:0};
  const canvas = {
    clientWidth:960, clientHeight:660, setPointerCapture() {},
    getBoundingClientRect:()=>({left, top}),
    addEventListener(name, callback) {handlers[name] = callback;},
  };
  const context = vm.createContext({
    canvas, cam, active:[point], panX, panY, projected:[], resizeScale:null,
    canInteract:()=>true, at:()=>point, performance:{now:()=>0},
    flight:null, cameraAdjusted:false, lastInteraction:0, needsDraw:false,
  });
  vm.runInContext(shipped, context);
  function pointer(name, id, pos) {
    handlers[name]({pointerId:id, button:0, clientX:pos[0] + left, clientY:pos[1] + top});
  }
  pointer('pointerdown', 1, test.a);
  pointer('pointerdown', 2, test.b);
  pointer('pointermove', 1, test.nextA);
  pointer('pointermove', 2, test.nextB);
  vm.runInContext('project();', context);
  function near(actual, expected, label) {
    assert(Math.abs(actual - expected) < 1e-8, `${label}: ${actual} != ${expected}`);
  }
  try {
    near(point.sx, (test.nextA[0] + test.nextB[0]) / 2, 'anchor x');
    near(point.sy, (test.nextA[1] + test.nextB[1]) / 2, 'anchor y');
    near(cam.zoom, test.expectedZoom || (test.zoom || 1) * 2, 'zoom');
  } catch (error) {failures.push(test.name + ': ' + error.message);}
}
assert.equal(failures.length, 0, failures.join('\n'));
"""
    result = subprocess.run(
        [node, "-e", script, str(STATIC / "graph.js")],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_graph_resize_preserves_zoom_intent() -> None:
    """Execute shipped resize, zoom and fit functions through viewport round trips.

    NUM-001 red proof, 2026-11-16, at 392aa49: resize discarded the scale beyond either clamp,
    returning 0.2 instead of 0.1 and 7 instead of 14. Interior cycles are a control.
    Explicit zoom and fit must replace any scale retained by a clamped resize.
    Removing their scale reset lines separately failed "user zoom was lost" and "fit was lost".
    """
    import shutil
    import subprocess

    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required to execute graph renderer regressions")
    script = r"""
const assert = require('node:assert/strict');
const vm = require('node:vm');
const src = require('node:fs').readFileSync(process.argv[1], 'utf8');
function pick(start, end) {
  const i = src.indexOf(start), j = src.indexOf(end, i);
  assert(i >= 0 && j > i);
  return src.slice(i, j);
}
const canvas = {clientWidth:960, clientHeight:660};
const shipped = pick('  let cameraAdjusted = false;', '  function readPalette(')
  + pick('  function clampZoom(', '  // ------------------------------------------------------------ projection')
  + pick('  function resize(', '  function dotRadius(')
  + pick('  function steer(', '  let drag = null;');
vm.runInNewContext(shipped + String.raw`
const failures = [];
function check(name, run) {
  try {run();} catch (error) {failures.push(name + ': ' + error.message);}
}
function size(w, h) {
  canvas.clientWidth = w; canvas.clientHeight = h;
  resize();
  assert(cam.zoom >= 0.1 && cam.zoom <= 14, 'effective zoom escaped its bounds');
}
function start(value) {
  selected = {};
  size(960, 660);
  zoom(value / cam.zoom);
}
check('lower limit', () => {
  start(0.1);
  for (let i = 0; i < 3; i++) {
    size(330, 660); assert.equal(cam.zoom, 0.1);
    size(960, 660); assert.equal(cam.zoom, 0.1, 'lower limit drifted');
  }
});
check('upper limit', () => {
  start(14);
  for (let i = 0; i < 3; i++) {
    size(1920, 1320); assert.equal(cam.zoom, 14);
    size(960, 660); assert.equal(cam.zoom, 14, 'upper limit drifted');
  }
});
check('interior control', () => {
  start(2);
  for (let i = 0; i < 3; i++) {
    size(330, 660); assert.equal(cam.zoom, 1);
    size(960, 660); assert.equal(cam.zoom, 2);
    size(1920, 1320); assert.equal(cam.zoom, 4);
    size(960, 660); assert.equal(cam.zoom, 2);
  }
});
check('user zoom replaces resize intent', () => {
  start(0.1);
  size(330, 660);
  zoom(2); assert.equal(cam.zoom, 0.2);
  size(960, 660); assert.equal(cam.zoom, 0.4, 'user zoom was lost');
  size(330, 660); assert.equal(cam.zoom, 0.2);
});
check('fit replaces resize intent', () => {
  start(14);
  size(1920, 1320);
  fitGraph();
  selected = {};
  const fitted = cam.zoom;
  assert(fitted > 0.2 && fitted < 14);
  size(960, 660); assert.equal(cam.zoom, fitted / 2, 'fit was lost');
});
assert.equal(failures.length, 0, failures.join('\n'));
`, {
  assert, canvas, selected:null, data:{}, active:[{x:0, y:0, z:0}],
  ctx:{setTransform() {}}, window:{devicePixelRatio:1}, hash:()=>0.5,
  needsDraw:false, stars:[], performance:{now:()=>0},
  select(value) {this.selected = value;},
});
"""
    result = subprocess.run(
        [node, "-e", script, str(STATIC / "graph.js")],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
