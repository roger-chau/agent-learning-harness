"""Course content checks and progress migration. No server needed (runs without FastAPI).

    pytest tests/test_content.py              # structure, quizzes, problems, migration
    GW_SLOW=1 pytest tests/test_content.py    # also run every coding problem's reference solution
"""
import json
import os
import re
from html.parser import HTMLParser
from pathlib import Path

import pytest

from learnharness import content, runner
from learnharness.progress import Progress

ROOT = Path(__file__).resolve().parent.parent / "courses"
SLUGS = sorted(p.name for p in ROOT.iterdir() if (p / "course.json").exists())
ITEM_TYPES = {"chapter", "milestone", "checkpoint", "paper", "scenario", "lab", "exam"}
VOID = {"br", "hr", "img", "input", "meta", "link", "col", "area", "base", "source", "track", "wbr", "path", "rect", "circle",
        "line", "polyline", "polygon", "ellipse", "stop", "use"}


class TagBalance(HTMLParser):
    """Checks that non-void tags are closed in order (catches a missing </section> or </table>)."""
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack, self.errors = [], []

    def handle_starttag(self, tag, attrs):
        if tag not in VOID:
            self.stack.append((tag, self.getpos()))

    def handle_startendtag(self, tag, attrs):
        pass

    def handle_endtag(self, tag):
        if tag in VOID:
            return
        if not self.stack:
            self.errors.append(f"stray </{tag}> at {self.getpos()}")
            return
        top, pos = self.stack[-1]
        if top == tag:
            self.stack.pop()
        elif tag in [t for t, _ in self.stack]:
            # implicit closes (li, p, td, tr...) are legal HTML; pop to the matching tag
            while self.stack and self.stack[-1][0] != tag:
                t, _ = self.stack.pop()
                if t not in ("p", "li", "td", "th", "tr", "dt", "dd", "option", "thead", "tbody"):
                    self.errors.append(f"<{t}> closed by </{tag}> at {self.getpos()}")
            self.stack.pop()
        else:
            self.errors.append(f"stray </{tag}> at {self.getpos()}")


def check_question(q, where):
    assert q.get("id") and q.get("type") in ("single", "multi", "numeric"), where
    assert q.get("prompt"), where
    if q["type"] == "single":
        assert isinstance(q["answer"], int) and 0 <= q["answer"] < len(q["options"]), where
    elif q["type"] == "multi":
        assert q["answer"] and all(isinstance(a, int) and 0 <= a < len(q["options"]) for a in q["answer"]), where
    else:
        assert isinstance(q["answer"], (int, float)), where


@pytest.mark.parametrize("slug", SLUGS)
def test_course_structure(slug):
    c = content.course(slug)
    ids = [it["id"] for it in c["order"]]
    assert len(ids) == len(set(ids)), f"{slug}: duplicate item ids"
    for part in c["parts"]:
        assert isinstance(part.get("n"), int) and part.get("title"), (slug, part.get("id"))
    for it in c["order"]:
        assert it["type"] in ITEM_TYPES, (slug, it["id"])
        assert content.ID_RE.match(it["id"]), (slug, it["id"])
        if it["status"] != "ready":
            continue
        html = content.chapter_html(slug, it["id"])
        if it["type"] in ("chapter", "paper", "milestone", "scenario", "exam", "lab"):
            assert html.strip(), f"{slug}/{it['id']}: ready but no chapter html"
        if html:
            tb = TagBalance()
            tb.feed(html)
            tb.close()
            unclosed = [t for t, _ in tb.stack if t not in ("p", "li", "td", "th", "tr")]
            assert not tb.errors and not unclosed, f"{slug}/{it['id']}: {tb.errors[:3]} unclosed {unclosed[:3]}"
        for pid in it.get("coding", []):
            assert content.coding(slug, pid), f"{slug}/{it['id']}: missing coding/{pid}.json"
        if it["type"] == "exam":
            ex = content.exam(slug, it["id"])
            assert ex and ex.get("minutes"), f"{slug}/{it['id']}: exam file"
            for pid in ex.get("coding", []):
                assert content.coding(slug, pid), f"{slug}/{it['id']}: exam needs coding/{pid}.json"
        if it["type"] == "checkpoint":
            assert it["has_quiz"], f"{slug}/{it['id']}: checkpoint without quiz"


@pytest.mark.parametrize("slug", SLUGS)
def test_quizzes_and_problem_sets(slug):
    for f in sorted((ROOT / slug / "quizzes").glob("*.json")):
        q = json.loads(f.read_text())
        assert q["questions"], f
        qids = [x["id"] for x in q["questions"]]
        assert len(qids) == len(set(qids)), f
        for x in q["questions"]:
            check_question(x, f"{f}:{x.get('id')}")
    for f in sorted((ROOT / slug / "problems").glob("*.json")):
        ps = json.loads(f.read_text())
        pids = [p["id"] for p in ps["problems"]]
        assert len(pids) == len(set(pids)), f
        for p in ps["problems"]:
            assert p.get("parts") and p.get("solution"), f"{f}:{p['id']}"
            for part in p["parts"]:
                check_question(part, f"{f}:{p['id']}:{part.get('id')}")
    for f in sorted((ROOT / slug / "exams").glob("*.json")):
        ex = json.loads(f.read_text())
        for p in ex.get("problems", []):
            for part in p["parts"]:
                check_question(part, f"{f}:{p['id']}")


@pytest.mark.parametrize("slug", SLUGS)
def test_coding_problem_files(slug):
    for f in sorted((ROOT / slug / "coding").glob("*.json")):
        p = json.loads(f.read_text())
        assert p["id"] == f.stem, f
        assert p["tests"] and any(t.get("sample") for t in p["tests"]), f"{f}: needs sample tests"
        assert p["entry"].get("python") or p.get("kind") == "class", f
        assert p["starter"].get("python") and p["solution"].get("python"), f
        if p["entry"].get("cpp"):
            assert p["starter"].get("cpp") and p["solution"].get("cpp"), f"{f}: C++ entry without C++ starter/solution"


@pytest.mark.skipif(not os.environ.get("GW_SLOW"), reason="set GW_SLOW=1 to run every reference solution")
@pytest.mark.parametrize("slug", SLUGS)
def test_reference_solutions_pass(slug):
    for f in sorted((ROOT / slug / "coding").glob("*.json")):
        p = json.loads(f.read_text())
        for lang in ("python", "cpp"):
            if lang == "cpp" and not (p["entry"].get("cpp") and p["solution"].get("cpp")):
                continue
            res = runner.run(p, lang, p["solution"][lang], p["tests"])
            assert not res.get("compile_error"), f"{f} {lang}: {res.get('compile_error')}"
            bad = [i for i, r in enumerate(res["results"]) if not r["pass"]]
            assert not bad, f"{f} {lang}: failing tests {bad[:5]} {res['results'][bad[0]]}"


def test_catalog_entries():
    cat = content.catalog()
    slugs = [c["slug"] for c in cat]
    assert len(slugs) == len(set(slugs))
    for c in cat:
        assert c["status"] in ("available", "planned") and c["track"] and c["title"] and c["summary"]
        if c["status"] == "available":
            assert (ROOT / c["slug"] / "course.json").exists(), c["slug"]
            assert len(c.get("card", [])) == 5, f"{c['slug']}: card needs five [name, tag] blocks"


def test_interview_ready_progress_migrates(tmp_path):
    table = content.migrations()["interview-ready"]
    old = {"courses": {"interview-ready": {
        "items": {"1-1": {"exercises": {}, "quiz": {"passed": True, "best": 1}, "completed_at": "x",
                          "coding": {"two-sum": {"solved": True}}},
                  "13-1": {"exercises": {}, "quiz": {"passed": True, "best": 0.8}, "completed_at": "y"},
                  "20-4": {"exercises": {}, "quiz": None, "completed_at": None, "read": True},
                  "p11-checkpoint": {"exercises": {}, "quiz": {"passed": True}, "completed_at": "z"}},
        "review": {"q~13-1~q2": {"due": 1, "interval": 1.0, "ease": 2.5, "reps": 1, "lapses": 0, "first": 0},
                   "c~two-sum": {"due": 2, "interval": 1.0, "ease": 2.5, "reps": 1, "lapses": 0, "first": 0}}}},
        "qa": {"interview-ready/9-2": [{"q": "hi", "a": "hello"}]}}
    path = tmp_path / "p.json"
    path.write_text(json.dumps(old))
    pr = Progress(path)
    cs = pr.data["courses"]
    assert "interview-ready" not in cs and "interview-ready" in pr.data["migrated"]
    assert cs["coding-interviews"]["items"]["1-1"]["coding"]["two-sum"]["solved"]
    assert cs["quant-interviews"]["items"]["1-1"]["quiz"]["passed"]
    assert cs["behavioural-interviews"]["items"]["2-1"]["read"]
    assert cs["systems-interviews"]["items"]["p3-checkpoint"]["quiz"]["passed"]
    assert "q~1-1~q2" in cs["quant-interviews"]["review"] and "c~two-sum" in cs["coding-interviews"]["review"]
    assert pr.data["qa"] == {"systems-interviews/1-2": [{"q": "hi", "a": "hello"}]}
    assert json.loads(path.read_text())["courses"].keys() == cs.keys()  # saved
    # every old id has a home that exists
    for old_id, (slug, nid) in table["items"].items():
        content.item(slug, nid)
    for pid, owners in table["coding"].items():
        for s in owners:
            assert content.coding(s, pid), (pid, s)


def test_chapter_links_point_at_real_items():
    """Links like #/c/<slug>/<id> inside chapters must resolve."""
    link = re.compile(r'href="#/c/([a-z0-9-]+)(?:/([A-Za-z0-9_.-]+))?"')
    for slug in SLUGS:
        for f in (ROOT / slug / "chapters").glob("*.html"):
            for s, iid in link.findall(f.read_text()):
                assert (ROOT / s / "course.json").exists(), f"{f}: link to unknown course {s}"
                if iid:
                    content.item(s, iid)


@pytest.mark.parametrize("slug", SLUGS)
def test_answer_positions_are_spread(slug):
    """If the correct option keeps the same position, learners learn the position instead of the material."""
    positions = []
    for sub in ("quizzes", "problems", "exams"):
        for f in sorted((ROOT / slug / sub).glob("*.json")):
            d = json.loads(f.read_text())
            qs = list(d.get("questions", [])) + [pt for p in d.get("problems", []) for pt in p.get("parts", [])]
            positions += [q["answer"] for q in qs if q.get("type") == "single"]
    if len(positions) >= 20:
        top = max(positions.count(i) for i in set(positions))
        assert top / len(positions) <= 0.5, f"{slug}: {top} of {len(positions)} single-choice answers share one position"
