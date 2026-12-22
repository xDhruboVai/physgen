"""tools/annotate.html: stays offline, and its file format follows docs/real_test_protocol.md (runs the page's own code in node)."""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import a7_adjudicate as adj  # noqa: E402

HTML = (ROOT / "tools" / "annotate.html").read_text(encoding="utf-8")
PURE = HTML[HTML.index("// PURE-BEGIN"):HTML.index("// PURE-END")]
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")


def js(code):
    r = subprocess.run(["node", "-"], input=PURE + "\nconst out = (() => {" + code + "})();\nconsole.log(JSON.stringify(out));",
                       capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_page_loads_nothing_from_the_internet():
    assert not re.search(r"https?://|//cdn|@import|<link|<script[^>]+src|fetch\(|XMLHttpRequest|WebSocket|sendBeacon", HTML)


@needs_node
def test_frame_conversion_rounds_halves_up_and_survives_a_reload():
    # protocol section 4: a 30 fps clip with native frames 25 and 45 is stored as 20 and 36
    assert js("return [toFile(25, 30), toFile(45, 30), toFile(1, 48), toFile(5, 48), toFile(37, 24)]") == [20, 36, 1, 3, 37]
    assert js("""let bad = 0;
        for (const fps of [15, 16, 23.976, 24, 25, 29.97, 30, 50, 59.94, 60])
          for (let n = 0; n < 400; n++) if (toFile(fromFile(toFile(n, fps), fps), fps) !== toFile(n, fps)) bad++;
        return bad""") == 0


LABELS = """const labels = {
  "v0003.mp4": {cls: 2, on: 25, off: 45, art: 0, notes: 'box "slides", then stops', fps: 30, frames: 90},
  "v0001.mp4": {cls: 0, on: 3, off: null, art: 1, notes: "", fps: 24, frames: 72},
  "v0002.mp4": {cls: 1, on: 9, off: 9, art: 0, notes: "", fps: 24, frames: 72},
  "v0004.mp4": {cls: null, on: null, off: null, art: 0, notes: "", fps: 24, frames: 72}};"""


@needs_node
def test_file_has_the_protocol_columns_and_a7_reads_it(tmp_path):
    r = js(LABELS + 'return buildCsv(labels, "gg")')
    assert r["text"].splitlines() == [
        "clip_file,source,generator,class,onset_frame,offset_frame,fps,artefact,annotator_a,annotator_b,notes",
        "v0001.mp4,,,0,,,24,1,gg,,",
        'v0003.mp4,,,2,20,36,30,0,gg,,"box ""slides"", then stops"']
    assert r["rows"] == 2 and len(r["skipped"]) == 1 and "v0002.mp4" in r["skipped"][0]
    f = tmp_path / "labels.csv"
    f.write_text(r["text"], encoding="utf-8")
    rep = adj.compare(str(f), str(f), str(tmp_path / "a7"))
    assert rep["clips_both"] == 2 and rep["disagreements"] == 0


@needs_node
def test_reload_keeps_native_frames_and_refuses_another_annotators_file():
    r = js(LABELS + """const text = buildCsv(labels, "gg").text, again = readCsv(text, "gg", {});
        let err = ""; try { readCsv(text, "mi", {}); } catch (e) { err = e.message; }
        return {same: buildCsv(again, "gg").text === text, on: readCsv(text, "gg", labels)["v0003.mp4"].on, err}""")
    assert r["same"] and r["on"] == 25 and "not by you" in r["err"]


MP4 = """const u32 = n => [n >>> 24 & 255, n >>> 16 & 255, n >>> 8 & 255, n & 255], str = s => [...s].map(c => c.charCodeAt(0));
  const box = (t, ...b) => { const x = b.flat(); return [...u32(x.length + 8), ...str(t), ...x]; };
  const table = rows => [...u32(0), ...u32(rows.length), ...rows.flat().flatMap(u32)];
  const mp4 = (stts, ctts, start) => new Uint8Array(box("moov", box("trak",
    box("edts", box("elst", table([[1000, start, 65536]]))),
    box("mdia", box("mdhd", u32(0), u32(0), u32(0), u32(600), u32(0)), box("hdlr", u32(0), u32(0), str("vide")),
      box("minf", box("stbl", box("stts", table(stts)), ctts ? box("ctts", table(ctts)) : [])))))).buffer;"""


@needs_node
def test_mp4_frame_times():
    # 4 frames of 20/600 s (30 fps), stored out of display order (B-frames) with the usual edit-list start
    r = js(MP4 + "return mp4Info(mp4([[4, 20]], [[1, 40], [1, 80], [1, 20], [1, 20]], 40))")
    assert r["frames"] == 4 and r["fps"] == pytest.approx(30) and r["even"]
    assert r["times"] == pytest.approx([0, 1 / 30, 2 / 30, 3 / 30])
    # uneven phone clip: stepping to the middle of each frame must land on that frame
    r = js(MP4 + """const i = mp4Info(mp4([[5, 20], [5, 60], [5, 20]], null, 0));
        return {even: i.even, hit: i.times.map((_, n) => frameAt(i.times, midTime(i.times, n))), start: i.times.map(t => frameAt(i.times, t - 1e-6))}""")
    assert not r["even"] and r["hit"] == list(range(15)) and r["start"] == list(range(15))
