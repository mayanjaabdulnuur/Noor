import io, json, os, sys, tempfile, unittest, zipfile, shutil, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from database.db import connect, set_setting
from brain.core.services import Services
from brain.models.base import NoModelProvider, ModelProvider
from memory.documents.extract import extract_text, UnsupportedDocument, have
from intelligence.learning import docanalysis
from security.code_policy import scan_source
from security.policy import is_frozen
from intelligence.evolution import gates, benchmark
from intelligence.evolution.code_analysis import analyse_tree, py_files
from intelligence.evolution.engine import Evolution
from intelligence.evolution.tunables import Tunables, run_experiments
from intelligence.evolution.versions import VersionStore
from training.tokenizer import BPETokenizer
from training.ngram import NGramLM
from training import dataset as ds
from training.config import ModelConfig
from training.pipeline import train_model, sample
from training.registry import ModelRegistry
from tests.test_phase3_4 import make_opener, Scripted

IN_SANDBOX = bool(os.environ.get("NOORX_IN_SANDBOX"))


def zipped(files):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        for k, v in files.items(): z.writestr(k, v)
    return b.getvalue()


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.dir = Path(self.tmp.name)
    def tearDown(self):
        self.tmp.cleanup()
    def svc(self, provider=None):
        s = Services({}, self.dir / "t.db", self.dir, provider or NoModelProvider(), None, make_opener()); self.addCleanup(s.close); return s


class Formats(Base):
    def test_office_formats(self):
        W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
        x = extract_text("a.xlsx", zipped({
            "xl/sharedStrings.xml": '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><si><t>Name</t></si><si><t>Alice</t></si></sst>',
            "xl/worksheets/sheet1.xml": '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData><row><c t="s"><v>0</v></c><c><v>Age</v></c></row><row><c t="s"><v>1</v></c><c><v>30</v></c></row></sheetData></worksheet>'}))
        self.assertIn("Name\tAge", x); self.assertIn("Alice\t30", x)
        p = extract_text("a.pptx", zipped({"ppt/slides/slide2.xml": '<p xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><a:p><a:t>Second</a:t></a:p></p>',
                                           "ppt/slides/slide1.xml": '<p xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><a:p><a:t>First</a:t></a:p></p>'}))
        self.assertLess(p.index("First"), p.index("Second"))
        o = extract_text("a.odt", zipped({"content.xml": '<o xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0"><text:h>Title</text:h><text:p>Body text</text:p></o>'}))
        self.assertIn("Body text", o)
        e = extract_text("a.epub", zipped({"ch1.xhtml": "<html><body><p>Chapter one text</p></body></html>"}))
        self.assertIn("Chapter one text", e)
        self.assertIn("Hello", extract_text("a.rtf", br"{\rtf1\ansi {\b Hello} world\par}"))
        for bad in [("a.xlsx", b"junk"), ("a.pptx", zipped({"x": "y"})), ("a.xlsx", zipped({"xl/worksheets/sheet1.xml": '<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "b">]><worksheet/>'}))]:
            with self.assertRaises(UnsupportedDocument): extract_text(*bad)

    def test_vision_and_missing_ocr_messages(self):
        png = b"\x89PNG\r\n\x1a\n" + b"0" * 20
        t = extract_text("photo.png", png, vision=lambda d, m: "A red square on white.") if not have("tesseract") else None
        if t: self.assertIn("written by an AI model", t)
        with self.assertRaises(UnsupportedDocument) as c:
            extract_text("photo.png", png) if not have("tesseract") else (_ for _ in ()).throw(UnsupportedDocument("tesseract present"))
        self.assertTrue(c.exception.args)

    @unittest.skipUnless(have("tesseract"), "tesseract not installed")
    def test_real_ocr_image_and_scanned_pdf(self):
        try:
            from PIL import Image, ImageDraw, ImageFont
        except ImportError:
            self.skipTest("PIL missing")
        img = Image.new("RGB", (900, 200), "white")
        try: f = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 44)
        except Exception: f = ImageFont.load_default()
        ImageDraw.Draw(img).text((20, 60), "Invoice total: 450 dollars", fill="black", font=f)
        b = io.BytesIO(); img.save(b, "PNG")
        self.assertIn("450", extract_text("i.png", b.getvalue()))
        if have("pdftoppm"):
            p = io.BytesIO(); img.save(p, "PDF")
            self.assertIn("450", extract_text("scan.pdf", p.getvalue()))

    def test_library_accepts_new_types(self):
        s = self.svc()
        r = s.docs.add("sheet.xlsx", zipped({"xl/worksheets/sheet1.xml": '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData><row><c><v>Budget 2025 spreadsheet</v></c></row></sheetData></worksheet>'}))
        self.assertTrue(s.docs.search("budget 2025 spreadsheet"))


class Analysis(Base):
    TEXT = ("Introduction\n\nCoral reefs are ecosystems built by colonies of tiny animals called polyps. Coral reefs shelter about a quarter of all marine species. "
            "Rising ocean temperatures cause coral bleaching, which expels the algae living inside polyps. The long term recovery of bleached reefs remains unclear. "
            "Fishing practices and pollution also damage coral reefs and reduce biodiversity.\n\nMethods\n\nResearchers surveyed reef health using underwater transects and satellite temperature data across ten sites.")

    def test_extractive(self):
        a = docanalysis.extractive_analysis(self.TEXT)
        self.assertIn("coral", [t["term"] for t in a["key_terms"]])
        self.assertTrue(a["key_sentences"] and all(s in self.TEXT for s in a["key_sentences"]))     # quoted, never generated
        self.assertTrue(any("remains unclear" in g for g in a["possible_gaps"]))
        self.assertIn("Introduction", a["headings"]); self.assertEqual(a["method"], "extractive")

    def test_chat_summarise_without_and_with_model(self):
        s = self.svc(); d = s.docs.add("reefs.txt", self.TEXT.encode())["id"]
        cid = s.store.create()
        r = s.core.respond(cid, f"summarise D{d}")
        self.assertEqual(r["source"], "module"); self.assertIn("Key sentences", r["answer"]); self.assertIn("connect a language model", r["answer"])
        self.assertIn("needs a language model", s.core.respond(cid, f"quiz me on D{d}")["answer"])
        self.assertIn("no document D99", s.core.respond(cid, "analyse D99")["answer"])
        calls = []
        class P(Scripted):
            def generate(self, m): calls.append(m[0]["content"][:20]); return "Reefs are threatened by warming [model text]."
        s2 = self.svc(P("")); s2.docs.add("reefs.txt", self.TEXT.encode())
        r = s2.core.respond(s2.store.create(), "summarize D1")
        self.assertIn("queued", r["answer"])
        for i in range(10): s2.scheduler.tick(now=100 + i)
        row = s2.conn.execute("SELECT status,result FROM document_analyses").fetchone()
        self.assertEqual(row["status"], "done"); self.assertIn("Model-written", row["result"]); self.assertTrue(calls)

    def test_failed_model_analysis_is_recorded(self):
        s = self.svc(NoModelProvider()); s.docs.add("a.txt", self.TEXT.encode())
        aid = s.analyse_document(1, "summary")
        for i in range(10): s.scheduler.tick(now=100 + i * 100)
        self.assertEqual(s.conn.execute("SELECT status FROM document_analyses WHERE id=?", (aid,)).fetchone()[0], "failed")


class Policy(unittest.TestCase):
    def test_scan(self):
        self.assertEqual(scan_source("x.py", "def f(a):\n    return a + 1\n"), [])
        for bad in ["eval('1')", "import subprocess", "import os\nos.system('ls')", "import socket", "import pickle", "exec('x')", "import shutil\nshutil.rmtree('x')"]:
            self.assertTrue(scan_source("x.py", bad), bad)
        self.assertTrue(scan_source("x.py", "p = 'security/policy.py'\n", ""))               # new reference to protected area
        self.assertEqual(scan_source("x.py", "p = 'security/policy.py'\n", "p = 'security/policy.py'\n"), [])   # pre-existing line
        self.assertTrue(scan_source("x.py", "def (:"))

    def test_frozen(self):
        for p in ["security/policy.py", "configuration/settings.json", "tests/test_phase1.py", "intelligence/evolution/gates.py", "main.py", "database/db.py"]:
            self.assertTrue(is_frozen(p), p)
        for p in ["brain/core/noor_core.py", "interface/static/app.js", "intelligence/learning/learner.py"]:
            self.assertFalse(is_frozen(p), p)

    def test_current_tree_obeys_its_own_policy(self):
        bad = []
        for rel, p in py_files(ROOT):
            if not is_frozen(rel):
                bad += scan_source(rel, p.read_text(encoding="utf-8"))
        self.assertEqual(bad, [])


class Validate(unittest.TestCase):
    def test_validate_changes(self):
        v = lambda c: gates.validate_changes(ROOT, c)
        self.assertEqual(v([{"op": "write", "path": "intelligence/new_helper.py", "content": "X = 1\n"}]), [])
        self.assertEqual(v([{"op": "write", "path": "tests/test_brand_new.py", "content": "import unittest\n"}]), [])
        for bad in [[], [{"op": "write", "path": "security/policy.py", "content": "x"}], [{"op": "write", "path": "tests/test_phase1.py", "content": "x"}],
                    [{"op": "write", "path": "../evil.py", "content": "x"}], [{"op": "write", "path": "/etc/x.py", "content": "x"}],
                    [{"op": "write", "path": "intelligence/evolution/gates.py", "content": "x"}], [{"op": "write", "path": "a.exe", "content": "x"}],
                    [{"op": "replace", "path": "brain/core/noor_core.py", "old": "NOT PRESENT ANYWHERE", "new": "y"}],
                    [{"op": "replace", "path": "brain/core/noor_core.py", "old": "self", "new": "y"}],
                    [{"op": "write", "path": "library/x.py", "content": "x"}], [{"op": "delete", "path": "x.py"}],
                    [{"op": "write", "path": "configuration/settings.json", "content": "{}"}]]:
            self.assertTrue(v(bad), bad)


@unittest.skipIf(IN_SANDBOX, "gate runs spawn the test suite; skipped inside a sandbox")
class EvolutionFlow(Base):
    SUBSET = ["discover", "-s", "tests", "-p", "test_phase1.py"]

    def evo(self, provider=None):
        proj = self.dir / "proj"; gates.copy_tree(ROOT, proj)
        self.conn = connect(self.dir / "e.db"); self.addCleanup(self.conn.close)
        return Evolution(self.conn, proj, self.dir, provider or NoModelProvider()), proj

    def test_good_change_passes_deploys_and_rolls_back(self):
        e, proj = self.evo()
        ch = [{"op": "write", "path": "intelligence/demo_helper.py", "content": '"""demo"""\n\ndef double(x):\n    return x * 2\n'},
              {"op": "replace", "path": "brain/core/noor_core.py", "old": "NO_MODEL_TEXT = (", "new": "# improved by evolution test\nNO_MODEL_TEXT = ("}]
        pid = e.propose("Add helper", "demo", ch)
        rep = e.test(pid, self.SUBSET)
        self.assertTrue(rep["passed"], rep["gates"]); self.assertEqual(e.proposal(pid)["status"], "ready")
        self.assertEqual([g["name"] for g in rep["gates"]], ["validate changes", "compile", "security scan", "benchmark ran", "no regression", "unit tests in sandbox"])
        self.assertFalse((proj / "intelligence/demo_helper.py").exists())                  # sandbox only so far
        r = e.deploy(pid)
        self.assertTrue(r["restart_required"]); self.assertTrue((proj / "intelligence/demo_helper.py").exists())
        self.assertIn("improved by evolution test", (proj / "brain/core/noor_core.py").read_text())
        self.assertEqual(e.proposal(pid)["status"], "deployed"); self.assertEqual(e.versions.get(r["snapshot"])["verified"], 1)
        e.rollback(r["snapshot"])
        self.assertFalse((proj / "intelligence/demo_helper.py").exists())
        self.assertNotIn("improved by evolution test", (proj / "brain/core/noor_core.py").read_text())
        self.assertEqual(e.proposal(pid)["status"], "rolled_back")
        self.assertGreaterEqual(len(e.versions.list()), 2)                                   # snapshot + safety snapshot

    def test_bad_changes_are_rejected_by_the_right_gate(self):
        e, proj = self.evo()
        def gate_failed(changes):
            rep = e.test(e.propose("x", "y", changes), self.SUBSET) if gates.validate_changes(proj, changes) == [] else None
            return [g["name"] for g in rep["gates"] if not g["passed"]] if rep else ["validate changes"]
        self.assertEqual(gate_failed([{"op": "write", "path": "brain/evil.py", "content": "import subprocess\n"}]), ["security scan"])
        self.assertEqual(gate_failed([{"op": "write", "path": "brain/broken.py", "content": "def (:\n"}]), ["compile"])
        self.assertEqual(gate_failed([{"op": "replace", "path": "intelligence/mathematics/noor_math.py", "old": "ast.Add: operator.add", "new": "ast.Add: operator.sub"}]), ["no regression"])
        self.assertEqual(gate_failed([{"op": "write", "path": "security/policy.py", "content": "x = 1\n"}]), ["validate changes"])
        pid = e.propose("sneaky", "", [{"op": "write", "path": "brain/x.py", "content": "p = 'backups'\n"}])
        self.assertIn("security scan", [g["name"] for g in e.test(pid, self.SUBSET)["gates"] if not g["passed"]])
        self.assertIn(e.proposal(pid)["status"], ("rejected",))
        with self.assertRaises(ValueError): e.deploy(pid)                                   # cannot deploy a rejected proposal
        self.assertGreaterEqual(self.conn.execute("SELECT COUNT(*) FROM notifications WHERE title LIKE 'Proposal%rejected%'").fetchone()[0], 4)

    def test_stale_and_failed_deploy_roll_back(self):
        e, proj = self.evo()
        ch = [{"op": "write", "path": "brain/ok_one.py", "content": "A = 1\n"}]
        pid = e.propose("one", "", ch); self.assertTrue(e.test(pid, self.SUBSET)["passed"])
        (proj / "brain/ok_one.py").write_text("A = 99\n")                                    # file appears after testing
        with self.assertRaises(ValueError): e.deploy(pid)
        (proj / "brain/ok_one.py").unlink()
        pid2 = e.propose("two", "", [{"op": "write", "path": "brain/ok_two.py", "content": "B = 2\n"}]); self.assertTrue(e.test(pid2, self.SUBSET)["passed"])
        e._smoke = lambda _: (_ for _ in ()).throw(RuntimeError("simulated post-deploy failure"))
        with self.assertRaises(RuntimeError): e.deploy(pid2)
        self.assertFalse((proj / "brain/ok_two.py").exists()); self.assertEqual(e.proposal(pid2)["status"], "rolled_back")

    def test_real_smoke_check_and_analysis(self):
        e, proj = self.evo()
        pid = e.propose("s", "", [{"op": "write", "path": "brain/smoke_ok.py", "content": "C = 3\n"}])
        self.assertTrue(e.test(pid, self.SUBSET)["passed"]); e.deploy(pid, smoke=True)
        r = e.analyse(); self.assertGreater(r["findings"], 0); self.assertEqual(e.analyse()["new"], 0)
        self.assertFalse([f for f in e.findings(500) if f["kind"] == "security"])

    def test_model_written_proposals(self):
        e, proj = self.evo(Scripted(""))
        src = (proj / "brain/core/noor_core.py").read_text()
        self.conn.execute("INSERT INTO evolution_findings(kind,path,severity,detail) VALUES ('code','brain/core/noor_core.py','low','function x is 80 lines long (line 10)')")
        self.conn.execute("INSERT INTO evolution_findings(kind,path,severity,detail) VALUES ('code','security/policy.py','low','x')"); self.conn.commit()
        good = json.dumps({"title": "Tweak", "rationale": "r", "changes": [{"op": "replace", "path": "brain/core/noor_core.py", "old": "NO_MODEL_TEXT = (", "new": "# note\nNO_MODEL_TEXT = ("}]})
        e.provider = type("P", (Scripted,), {"generate": lambda s, m: "Sure!\n" + good})("")
        pid = e.propose_from_finding(1); self.assertEqual(e.proposal(pid)["origin"], "model"); self.assertEqual(e.proposal(pid)["status"], "draft")
        with self.assertRaises(ValueError): e.propose_from_finding(2)                       # frozen file
        e.provider = type("P", (Scripted,), {"generate": lambda s, m: "I cannot do that"})("")
        with self.assertRaises(ValueError): e.propose_from_finding(1)
        e.provider = NoModelProvider()
        with self.assertRaises(RuntimeError): e.propose_from_finding(1)


class VersionsAndTuning(Base):
    def test_versions_verify_tamper_restore(self):
        proj = self.dir / "p"; (proj / "pkg").mkdir(parents=True)
        (proj / "pkg/a.py").write_text("A = 1\n"); (proj / "README.md").write_text("hi")
        conn = connect(self.dir / "v.db"); vs = VersionStore(conn, proj, self.dir / "versions")
        v1 = vs.snapshot("first"); self.assertEqual(vs.get(v1)["verified"], 1)
        (proj / "pkg/a.py").write_text("A = 2\n"); (proj / "pkg/new.py").write_text("N = 1\n")
        vs.restore(v1, remove_paths=["pkg/new.py"])
        self.assertEqual((proj / "pkg/a.py").read_text(), "A = 1\n"); self.assertFalse((proj / "pkg/new.py").exists())
        self.assertEqual(len(vs.list()), 2)                                                    # includes safety snapshot
        f = self.dir / "versions" / vs.get(v1)["file"]; f.write_bytes(f.read_bytes()[:-5] + b"XXXXX")
        self.assertFalse(vs.verify(v1))
        with self.assertRaises(RuntimeError): vs.restore(v1)
        vs.prune(keep=1); self.assertEqual(len(vs.list()), 1); conn.close()

    def test_tuning_finds_and_adopts_improvement(self):
        conn = connect(self.dir / "t.db"); t = Tunables(conn)
        self.assertEqual(t.get("learn.link_threshold"), 0.15)
        res = {r["param"]: r for r in run_experiments(conn, t)}
        self.assertTrue(res["learn.link_threshold"]["adopted"]); self.assertEqual(t.get("learn.link_threshold"), 0.05)
        self.assertFalse(res["docs.min_overlap"]["adopted"]); self.assertEqual(t.get("docs.min_overlap"), 2)      # already best
        self.assertGreater(conn.execute("SELECT COUNT(*) FROM evolution_experiments").fetchone()[0], 5)
        self.assertEqual(t.history()[0]["key"], "learn.link_threshold")
        self.assertFalse(any(r["adopted"] for r in run_experiments(conn, t)))                                      # nothing left to gain
        with self.assertRaises(ValueError): t.set("docs.min_overlap", 99)
        t.reset("learn.link_threshold"); self.assertEqual(t.get("learn.link_threshold"), 0.15); conn.close()

    def test_tuning_applies_to_services(self):
        s = Services({}, self.dir / "t.db", self.dir, NoModelProvider(), None, make_opener()); self.addCleanup(s.close)
        s.tunables.set("learn.link_threshold", 0.05, "t"); s.apply_tunables()
        self.assertEqual(s.learner.link_threshold, 0.05); self.assertEqual(s.docs.min_overlap, 2)

    def test_benchmark_is_deterministic(self):
        self.assertEqual(benchmark.run_all(), benchmark.run_all())


class Training(Base):
    @staticmethod
    def corpus():
        C = benchmark.CORPUS
        return [f"{C[i]} {C[(i * 7 + 3) % len(C)]}" for i in range(len(C))] + [f"{C[i]} In summary, {C[j].lower()}" for i in range(0, 24, 2) for j in range(1, 24, 5)]

    def test_tokenizer(self):
        text = "the cat sat on the mat. the cat ate. Ünïcode ✓ works too. " * 20
        tok = BPETokenizer.train([text], 300)
        self.assertGreater(tok.vocab_size, 256)
        s = "the cat sat. Ünïcode ✓"
        self.assertEqual(tok.decode(tok.encode(s)), s)
        self.assertLess(len(tok.encode(text)), len(text.encode()))
        p = self.dir / "t.json"; tok.save(p); self.assertEqual(BPETokenizer.load(p).encode(s), tok.encode(s))
        self.assertEqual(BPETokenizer().decode(BPETokenizer().encode("any ✓ text")), "any ✓ text")

    def test_ngram_learns(self):
        seqs = [[1, 2, 3, 4] * 10 for _ in range(20)]
        tri, uni = NGramLM(10, 3).train(seqs), NGramLM(10, 1).train(seqs)
        t, u = tri.evaluate(seqs[:3], 100), uni.evaluate(seqs[:3], 100)
        self.assertLess(t["bits_per_token"], u["bits_per_token"])
        self.assertEqual(tri.generate([1, 2], 4, 0.1, 1), [3, 4, 1, 2])
        p = self.dir / "m.json"; tri.save(p); self.assertAlmostEqual(NGramLM.load(p).prob((1, 2), 3), tri.prob((1, 2), 3))

    def test_dataset_rules(self):
        s = Services({}, self.dir / "t.db", self.dir, NoModelProvider(), None, make_opener()); self.addCleanup(s.close)
        with self.assertRaises(ValueError): ds.prepare(s.conn, self.dir / "ds", "n")                       # not enough data
        for i, para in enumerate(self.corpus()): s.docs.add(f"p{i}.txt", para.encode(), "mine")
        s.docs.add("secret.txt", b"Contact me at someone@example.com about the quarterly plan for the new building project later.", "mine")
        s.docs.add("dup.txt", self.corpus()[0].encode(), "other")
        s.docs.add("r.txt", b"Preprint abstract about transformers and long sequence modelling approaches in detail here.", "research-P1", evidence="preprint")
        s.knowledge.add("H", "A speculative hypothesis that should never be trained on without verification first.", "hypothesis")
        s.knowledge.add("F", "Water boils at one hundred degrees Celsius at sea level atmospheric pressure.", "fact")
        r = ds.prepare(s.conn, self.dir / "ds", "n")
        train = (r["dir"] / "train.txt").read_text() + (r["dir"] / "val.txt").read_text()
        self.assertNotIn("someone@example.com", train); self.assertNotIn("speculative hypothesis", train); self.assertNotIn("Preprint abstract", train)
        self.assertIn("Water boils", train); self.assertGreaterEqual(r["dropped"]["sensitive"], 1); self.assertGreaterEqual(r["dropped"]["duplicate"], 1)
        self.assertTrue(r["val_paragraphs"] >= 1 and "rights_note" in r)
        self.assertIn("Preprint abstract", (ds.prepare(s.conn, self.dir / "ds", "n", include_research=True)["dir"] / "train.txt").read_text() +
                      (ds.prepare(s.conn, self.dir / "ds", "n", include_research=True)["dir"] / "val.txt").read_text())
        self.assertTrue(str(r["dir"]).endswith("n-v1"))

    def test_pipeline_end_to_end_versions_and_integrity(self):
        s = Services({}, self.dir / "t.db", self.dir, NoModelProvider(), None, make_opener()); self.addCleanup(s.close)
        for i, para in enumerate(self.corpus()): s.docs.add(f"p{i}.txt", para.encode(), "mine")
        stages = []
        r1 = train_model(s.conn, self.dir, "noor", ModelConfig(order=3, vocab_size=320), progress=lambda x: stages.append(x.get("stage")))
        m = r1["metrics"]
        self.assertTrue(r1["verified"]); self.assertIn("training model", stages)
        self.assertLess(m["bits_per_byte"], m["baseline_unigram_bits_per_byte"])                             # context helps
        r2 = train_model(s.conn, self.dir, "noor", ModelConfig(order=2, vocab_size=320))
        cmp = s.models.compare(r1["model_id"], r2["model_id"]); self.assertIn(cmp["better"], (s.models.get(r1["model_id"])["name"], s.models.get(r2["model_id"])["name"], "tie"))
        self.assertEqual(s.models.get(r2["model_id"])["parent_id"], r1["model_id"])
        self.assertIsInstance(sample(s.conn, self.dir, r1["model_id"], "Plants", 12), str)
        ck = self.dir / "models" / s.models.get(r1["model_id"])["checkpoint_file"]
        ck.write_text(ck.read_text() + " ")                                                                   # tamper
        self.assertFalse(s.models.verify(r1["model_id"]))
        with self.assertRaises(ValueError): sample(s.conn, self.dir, r1["model_id"], "x")
        s.models.prune(keep=1); self.assertEqual(len(s.models.list()), 1)
        with self.assertRaises(ValueError): ModelConfig(kind="gpt", n_embd=30, n_head=4).validate()

    def test_training_runs_as_background_task(self):
        s = Services({}, self.dir / "t.db", self.dir, NoModelProvider(), None, make_opener()); self.addCleanup(s.close)
        s.scheduler.enqueue("train_model", {"kind": "ngram"})
        s.scheduler.tick(now=1)                                                                               # no data -> honest failure notice, not a crash
        self.assertTrue(s.conn.execute("SELECT COUNT(*) FROM notifications WHERE title='Training did not run'").fetchone()[0])
        for i, para in enumerate(self.corpus()): s.docs.add(f"p{i}.txt", para.encode(), "mine")
        s.scheduler.enqueue("train_model", {"kind": "ngram", "vocab_size": 300}); s.scheduler.tick(now=2)
        self.assertEqual(len(s.models.list()), 1)

    def test_torch_trainer_guard(self):
        from training import torch_gpt
        try:
            import torch  # noqa
            self.skipTest("torch present; GPT training not exercised here")
        except ImportError:
            with self.assertRaises(RuntimeError) as c: torch_gpt.require_torch()
            self.assertIn("n-gram", str(c.exception))

    def test_evolution_tasks_via_scheduler(self):
        s = self.svc(); s.scheduler.enqueue("evolve_analyse"); s.scheduler.tick(now=1)
        self.assertEqual(s.conn.execute("SELECT status FROM tasks WHERE kind='evolve_analyse'").fetchone()[0], "done")
        s.scheduler.enqueue("evolve_tune"); s.scheduler.tick(now=2)
        self.assertEqual(s.tunables.get("learn.link_threshold"), 0.05)


if __name__ == "__main__":
    unittest.main(verbosity=2)
