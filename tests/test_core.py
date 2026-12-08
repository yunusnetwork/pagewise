import json

from PIL import Image

from pagewise import gates, hocr, images, ledger, settle, gemini


def test_spread_hits_ends():
    assert ledger.spread(list(range(100)), 5) == [0, 25, 50, 74, 99]
    assert ledger.spread([1, 2], 5) == [1, 2]


def test_ledger_and_estimate(tmp_path):
    L = ledger.Ledger()
    L.add("gemini-pro", {"promptTokenCount": 1_000_000, "candidatesTokenCount": 100_000, "thoughtsTokenCount": 0})
    assert abs(L.cost() - 3.0) < 1e-9
    assert abs(L.cost(batch=True) - 1.5) < 1e-9
    est = ledger.estimate(L, done=10, total=1000)
    assert abs(est.full_live - 300) < 1e-6 and abs(est.full_batch - 150) < 1e-6
    L.save(tmp_path / "l.json")
    assert ledger.Ledger.load(tmp_path / "l.json").usage == L.usage


def test_price_fuzzy_match():
    assert ledger.price_of("gemini-3.8-flash") == ledger.PRICES["gemini-flash"]


def test_coverage_and_gate():
    ref = "Le tamajaq est parlé au Niger, au Mali et au Burkina"
    assert gates.coverage(ref, ref) == 1.0
    half = gates.coverage(ref, "Le tamajaq est parlé")
    assert 0.3 < half < 0.7
    assert gates.coverage("Ṭăbo ẓăra", "tabo zara") == 1.0           # folded: noisy reference layers still count
    g = gates.Gate(floor=0.85)
    assert not g.check("p1", old=0.6, new=0.8)                         # better, but below floor
    assert g.check("p2", old=0.6, new=0.9)
    assert not g.check("p3", old=0.95, new=0.9)                        # worse
    assert g.report().startswith("1 of 3 accepted")


def test_levenshtein():
    assert gates.levenshtein("kitten", "sitting") == 3
    assert gates.letters_changed("abc", "abc") == 0


def test_compare_flags_runs_words_together():
    flags = settle.compare("wad əgănăt das", "waddəgănăt das")
    assert [f.flag for f in flags][-1] == "s"
    assert all(f.flag in "sc" for f in flags)
    flags = settle.compare("alpha beta gamma", "alpha zzzz gamma")
    assert [f.flag for f in flags] == ["s", "d", "s"]
    assert settle.agreement("abc", "abc") == 1.0


def test_guard_refuses_invented_words():
    a, b = "yəkka lăkkol", "yəkka lakol"
    assert settle.guard("yəkka lakol", a, b) == ("yəkka lakol", [])   # letters from reading B
    kept, bad = settle.guard("yəkka madrasa", a, b)
    assert kept == a and bad == ["madrasa"]
    assert settle.guard("yəkka madrasa", a, b, known={"madrasa"})[1] == []


def test_join_text_drops_overlap():
    top = "line one\nline two\nline three"
    bottom = "line three\nline four"
    assert images.join_text(top, bottom) == "line one\nline two\nline three\nline four"


def test_halves_and_stack():
    im = Image.new("L", (100, 200), 255)
    a, b = images.halves(im, overlap=0.1, zoom=2)
    assert a.size == (200, 2 * 120) and b.size == (200, 2 * 120)
    sheet = images.stack([Image.new("L", (300, 40), 0)] * 3, width=500)
    assert sheet.width == 500 and sheet.height >= 3 * 40


HOCR = """<html><body><div class='ocr_page' title='bbox 0 0 1000 1000'>
<span class='ocr_line' title='bbox 10 10 500 40'><span class='ocrx_word' title='bbox 10 10 100 40; x_wconf 95'>Abri</span>
<span class='ocrx_word' title='bbox 110 10 200 40; x_wconf 91'>tente</span></span>
<span class='ocr_line' title='bbox 10 50 500 80'><span class='ocrx_word' title='bbox 10 50 100 80; x_wconf 31'>r&#39;bts</span>
<span class='ocrx_word' title='bbox 110 50 200 80; x_wconf 88'>pl.</span></span>
</div></body></html>"""


def test_hocr_parse_and_doubtful():
    lines = hocr.parse(HOCR)
    assert [l.text for l in lines] == ["Abri tente", "r'bts pl."]
    assert [l.text for l in hocr.doubtful(lines)] == ["r'bts pl."]
    s = hocr.summary(lines)
    assert s["words"] == 4 and s["share_lt_50"] == 0.25


def test_gemini_helpers_offline():
    assert gemini.parse_json("```json\n{\"a\": 1}\n```") == {"a": 1}
    assert gemini.parse_json("not json") is None
    r = gemini.request([{"text": "hi"}], thinking=None)
    assert r["generationConfig"] == {"temperature": 0.0, "responseMimeType": "application/json"}
    resp = {"candidates": [{"content": {"parts": [{"text": "x", "thought": True}, {"text": "{\"ok\": true}"}]}}]}
    assert gemini.parse_json(gemini.response_text(resp)) == {"ok": True}


def test_batch_state_never_resubmits(tmp_path, monkeypatch):
    st = tmp_path / "s.json"
    st.write_text(json.dumps({"model": "m", "jobs": [{"job": "batches/1", "keys": ["a", "b"], "done": True}], "tokens": [0, 0]}))
    B = gemini.Batch(st, model="m", key="x")
    assert B.missing(["a", "b", "c"]) == ["c"]
    assert B.finished()
    assert list(B.collect()) == []                # finished jobs are not downloaded again
