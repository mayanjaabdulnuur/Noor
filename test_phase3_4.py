import io, json, sys, tempfile, time, unittest, zipfile
from pathlib import Path
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from database.db import connect, set_setting
from brain.core.services import Services
from brain.core.scheduler import Scheduler
from brain.models.base import NoModelProvider, ModelProvider, ModelError
from memory.documents.extract import extract_text, UnsupportedDocument
from memory.documents.store import DocumentStore, chunk_text, safe_filename
from research.sources.fetcher import ControlledFetcher, FetchError
from research.sources.adapters import ArxivAdapter, CrossrefAdapter, WikipediaAdapter
from research.analysis.analyze import open_questions, validate_citations, key_terms
from database.backup import run_backup, list_backups
from intelligence.learning.reporting import owner_report

ARXIV = b"""<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom">
<entry><id>http://arxiv.org/abs/2401.00001v1</id><title>Efficient  training of
 small language models</title><published>2024-01-02T00:00:00Z</published>
<summary>We study training of small language models. The mechanism behind data efficiency remains unclear. Future work should test larger scales.</summary>
<author><name>A. Author</name></author><author><name>B. Writer</name></author></entry>
<entry><id>http://arxiv.org/abs/2402.00002v2</id><title>Data quality for language models</title><published>2024-02-03T00:00:00Z</published>
<summary>Data quality drives small language models training outcomes. Limitations include lack of standard benchmarks.</summary><author><name>C. Third</name></author></entry>
</feed>"""
WIKI = json.dumps({"query": {"pages": {"11": {"pageid": 11, "title": "Language model", "index": 1,
      "extract": "A language model is a probabilistic model of text. Training uses large corpora."}}}}).encode()
CROSSREF = json.dumps({"message": {"items": [{"DOI": "10.1/abc", "title": ["Scaling small models"], "author": [{"given": "D", "family": "Eve"}],
      "issued": {"date-parts": [[2023, 5]]}, "abstract": "<jats:p>Small models training scales predictably.</jats:p>", "container-title": ["J. AI"]}]}}).encode()


def make_opener(calls=None, fail_hosts=()):
    def opener(url, timeout, max_bytes, allowed):
        h = urlparse(url).hostname
        if calls is not None: calls.append(h)
        if h in fail_hosts: raise OSError("simulated outage")
        body, ct = {"export.arxiv.org": (ARXIV, "application/atom+xml"), "api.crossref.org": (CROSSREF, "application/json"),
                    "en.wikipedia.org": (WIKI, "application/json")}[h]
        return 200, ct, body
    return opener


class Scripted(ModelProvider):
    name = "scripted"
    def __init__(self, synth, hyp="", ok=True): self.synth, self.hyp, self.ok = synth, hyp, ok
    def available(self): return self.ok
    def info(self): return {"provider": "scripted", "available": self.ok, "model_name": "scripted-1"}
    def generate(self, messages):
        sysmsg = messages[0]["content"]
        if "hypotheses" in sysmsg: return self.hyp
        if "synthesis" in sysmsg: return self.synth
        return "Paris Au 42 366 Mars"


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.dir = Path(self.tmp.name)
    def tearDown(self):
        self.tmp.cleanup()
    def svc(self, provider=None, opener=None, cfg=None):
        s = Services(cfg or {}, self.dir / "t.db", self.dir, provider or NoModelProvider(), None, opener or make_opener())
        self.addCleanup(s.close); return s
    def drive(self, s, n=30, start=1000.0):
        for i in range(n): s.scheduler.tick(now=start + i * 2)


class Documents(Base):
    def test_extract_formats(self):
        self.assertIn("hello", extract_text("a.txt", b"hello"))
        self.assertEqual(extract_text("a.html", b"<html><script>evil()</script><p>Hi there</p></html>"), "Hi there")
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("word/document.xml", '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>Docx paragraph</w:t></w:r></w:p></w:body></w:document>')
        self.assertEqual(extract_text("a.docx", buf.getvalue()), "Docx paragraph")
        for name, data in [("a.exe", b"MZ"), ("a.docx", b"junk"), ("a.txt", b"   ")]:
            with self.assertRaises(UnsupportedDocument): extract_text(name, data)
        bomb = io.BytesIO()
        with zipfile.ZipFile(bomb, "w") as z:
            z.writestr("word/document.xml", '<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "b">]><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"/>')
        with self.assertRaises(UnsupportedDocument): extract_text("b.docx", bomb.getvalue())

    def test_store_search_delete_dedupe(self):
        conn = connect(self.dir / "d.db"); ds = DocumentStore(conn, self.dir / "lib")
        text = ("Mitochondria produce ATP through oxidative phosphorylation.\n\n" * 30) + "Ribosomes translate messenger RNA into proteins.\n\n" + ("filler words here. " * 80)
        r = ds.add("../../evil/../bio notes.txt", text.encode(), "biology")
        self.assertGreater(r["chunks"], 1)
        d = ds.get(r["id"]); self.assertEqual(d["filename"], "bio notes.txt")
        self.assertTrue((self.dir / "lib" / d["stored_path"]).exists())
        self.assertTrue(ds.add("x.txt", text.encode(), "biology")["duplicate"])
        hits = ds.search("ribosomes translate messenger RNA")
        self.assertEqual(hits[0]["doc_id"], r["id"]); self.assertIn("Ribosomes", hits[0]["text"])
        self.assertEqual(ds.search("zzzz qqqq"), [])
        self.assertIn("Ribosomes", ds.text(r["id"])["text"])
        ds.delete(r["id"])
        self.assertEqual(ds.search("ribosomes translate"), []); self.assertFalse((self.dir / "lib" / d["stored_path"]).exists())
        with self.assertRaises(ValueError): ds.add("big.txt", b"x" * (10 * 1024 * 1024 + 1))
        self.assertEqual(safe_filename("a/b\\c<>.txt"), "c__.txt")
        conn.close()

    def test_chunking(self):
        ch = chunk_text("para one\n\n" + "word " * 600 + "\n\nlast para", 500)
        self.assertTrue(all(len(c) <= 520 for c in ch)); self.assertIn("last para", ch[-1])

    def test_fallback_search_without_fts(self):
        conn = connect(self.dir / "d.db"); ds = DocumentStore(conn, self.dir / "lib"); ds.fts = False
        r = ds.add("n.txt", b"The quick brown fox jumps over the lazy dog near the river bank.")
        self.assertEqual(ds.search("quick brown fox")[0]["doc_id"], r["id"]); conn.close()


class Fetcher(Base):
    def test_policy(self):
        conn = connect(self.dir / "f.db"); calls = []
        f = ControlledFetcher(["export.arxiv.org"], conn, make_opener(calls), max_per_hour=2)
        for bad in ["http://export.arxiv.org/x", "https://evil.com/x", "ftp://export.arxiv.org/x"]:
            with self.assertRaises(FetchError): f.get(bad)
        self.assertEqual(calls, [])                                   # opener never reached
        self.assertEqual(f.get("https://export.arxiv.org/api/query?x=1"), ARXIV)
        f.get("https://export.arxiv.org/api/query?x=2")
        with self.assertRaises(FetchError): f.get("https://export.arxiv.org/api/query?x=3")   # hourly limit
        self.assertEqual(conn.execute("SELECT COUNT(*) FROM research_access_log WHERE ok=0").fetchone()[0], 4)
        conn.close()

    def test_size_type_and_errors(self):
        mk = lambda st, ct, body: (lambda u, t, m, a: (st, ct, body))
        for opener in (mk(200, "application/octet-stream", b"x"), mk(200, "text/plain", b"x" * 50), mk(500, "text/plain", b"x")):
            with self.assertRaises(FetchError):
                ControlledFetcher(["a.org"], None, opener, max_bytes=10).get("https://a.org/")
        def boom(*a): raise OSError("down")
        with self.assertRaises(FetchError): ControlledFetcher(["a.org"], None, boom).get("https://a.org/")


class Adapters(unittest.TestCase):
    def test_parsers(self):
        a = ArxivAdapter().parse(ARXIV)
        self.assertEqual(a[0]["source_ref"], "arXiv:2401.00001v1"); self.assertEqual(a[0]["title"], "Efficient training of small language models")
        self.assertEqual(a[0]["authors"], "A. Author, B. Writer"); self.assertIn("not peer-reviewed", a[0]["evidence"])
        c = CrossrefAdapter().parse(CROSSREF)[0]
        self.assertEqual(c["source_ref"], "doi:10.1/abc"); self.assertEqual(c["abstract"], "Small models training scales predictably."); self.assertEqual(c["published"], "2023-5")
        w = WikipediaAdapter().parse(WIKI)[0]
        self.assertEqual(w["url"], "https://en.wikipedia.org/wiki/Language_model")
        for p in (ArxivAdapter(), CrossrefAdapter(), WikipediaAdapter()):
            self.assertEqual(p.parse(b"garbage"), []); self.assertEqual(p.parse(b"{}"), [])
        self.assertEqual(ArxivAdapter().parse(b'<?xml version="1.0"?><!DOCTYPE f [<!ENTITY x "y">]><feed/>'), [])

    def test_analysis_helpers(self):
        srcs = ArxivAdapter().parse(ARXIV)
        oq = open_questions(srcs)
        self.assertTrue(any("remains unclear" in o["sentence"] for o in oq))
        self.assertIn("language", [t["term"] for t in key_terms(srcs)])
        t, bad, ok = validate_citations("A [S1] B [S7]", 2)
        self.assertEqual((bad, ok), ([7], 1)); self.assertIn("[S7: INVALID]", t)


class Research(Base):
    def test_pipeline_without_model(self):
        s = self.svc()
        r = s.core.respond(s.store.create(), "research: small language model training")
        self.assertIn("P1", r["answer"]); self.assertEqual(r["used"], ["NOOR RESEARCH"])
        self.drive(s)
        p = s.engine.project(1); self.assertEqual(p["status"], "done")
        self.assertEqual(len(s.engine.sources(1)), 4)
        rep = s.engine.report_text(1)
        self.assertIn("preprint (not peer-reviewed)", rep); self.assertIn("arXiv:2401.00001v1", rep)
        self.assertIn("remains unclear", rep); self.assertIn("No language model connected", rep)
        self.assertEqual(s.conn.execute("SELECT COUNT(*) FROM research_hypotheses").fetchone()[0], 0)   # nothing invented
        hits = s.docs.search("training small language models")
        self.assertTrue(hits and hits[0]["source_url"].startswith("http") and hits[0]["evidence"])
        ans = s.core.respond(s.store.create(), "what do we know about small language models training?")["answer"]
        self.assertIn("library", ans); self.assertIn("preprint", ans)
        self.assertEqual(s.conn.execute("SELECT COUNT(*) FROM notifications WHERE title LIKE 'Research complete%'").fetchone()[0], 1)

    def test_pipeline_with_model_validates_citations(self):
        prov = Scripted("Small models train well on quality data [S1][S2]. Also a fake claim [S9].",
                        "H: Data quality matters more than size [S2]\nH: Invented idea with no source\nH: Cites ghost [S8]")
        s = self.svc(prov); s.start_research("small language model training"); self.drive(s)
        rep = s.engine.report_text(1)
        self.assertIn("Model output discarded", rep); self.assertIn("[9]", rep)       # fake [S9] -> synthesis discarded
        hyps = [r[0] for r in s.conn.execute("SELECT text FROM research_hypotheses")]
        self.assertEqual(hyps, ["Data quality matters more than size [S2]"])
        s2 = self.svc(Scripted("Good [S1][S3]."))
        s2.start_research("another small language model topic"); self.drive(s2)
        self.assertIn("Good [S1][S3].", s2.engine.report_text(2))

    def test_resume_after_interruption(self):
        s = self.svc(); pid = s.start_research("small language model training")
        s.engine.run_step(pid)                                   # search done, then "crash"
        s.conn.execute("UPDATE tasks SET status='running', attempts=1 WHERE id=1"); s.conn.commit()
        s.close()
        s2 = Services({}, self.dir / "t.db", self.dir, NoModelProvider(), None, make_opener())
        self.addCleanup(s2.close)
        self.assertEqual(s2.scheduler.recover(), 1); self.assertEqual(s2.engine.project(pid)["step"], "ingest")
        self.drive(s2); self.assertEqual(s2.engine.project(pid)["status"], "done")
        self.assertEqual(len(s2.engine.sources(pid)), 4)         # no duplicate sources

    def test_partial_outage_and_total_outage(self):
        s = self.svc(opener=make_opener(fail_hosts={"api.crossref.org"})); s.start_research("small language model training"); self.drive(s)
        self.assertEqual(s.engine.project(1)["status"], "done"); self.assertIn("crossref", s.engine.report_text(1))
        s2 = self.svc(opener=make_opener(fail_hosts={"export.arxiv.org", "api.crossref.org", "en.wikipedia.org"}))
        s2.scheduler.backoff = 1
        s2.start_research("will fail"); self.drive(s2, 40)
        self.assertEqual(s2.engine.project(2)["status"], "failed")
        self.assertEqual(s2.scheduler.counts().get("failed"), 1)
        self.assertGreaterEqual(s2.conn.execute("SELECT COUNT(*) FROM notifications WHERE level='error'").fetchone()[0], 1)


class Autonomy(Base):
    def test_autonomy_gate_and_catchup(self):
        s = self.svc(); sch = s.scheduler; sch.ensure_schedules(now=0)
        n = sch.enqueue_due(now=10_000)                          # autonomy off: only backup + snapshot
        kinds = sorted(r[0] for r in s.conn.execute("SELECT kind FROM tasks")); self.assertEqual(kinds, ["backup", "snapshot"]); self.assertEqual(n, 2)
        self.assertEqual(sch.enqueue_due(now=10_001), 0)         # not due again / no duplicates
        set_setting(s.conn, "autonomy_enabled", "1")
        sch.enqueue_due(now=10_000 + 90_000)                     # long downtime -> one catch-up each, not a flood
        c = {r[0]: r[1] for r in s.conn.execute("SELECT kind,COUNT(*) FROM tasks GROUP BY kind")}
        self.assertEqual(c["learn"], 1); self.assertEqual(c["evaluate"], 1); self.assertEqual(c["auto_research"], 1)

    def test_retry_backoff_then_fail(self):
        conn = connect(self.dir / "q.db"); calls = []
        def bad(p, t): calls.append(t["attempts"]); raise RuntimeError("boom")
        sch = Scheduler(conn, {"x": bad}, backoff=10); sch.enqueue("x", max_attempts=3)
        sch.tick(now=0); self.assertEqual(sch.counts(), {"pending": 1})
        self.assertFalse(sch.tick(now=5)); sch.tick(now=10); sch.tick(now=30)
        self.assertEqual(calls, [1, 2, 3]); self.assertEqual(sch.counts(), {"failed": 1})
        sch.enqueue("nohandler"); sch.tick(now=100); self.assertEqual(sch.counts()["failed"], 2); conn.close()

    def test_planner_auto_research_budget_cooldown_followups(self):
        s = self.svc(cfg={"autonomy": {"max_auto_projects_per_day": 2, "topic_cooldown_days": 7}})
        set_setting(s.conn, "autonomy_enabled", "1")
        s.conn.execute("INSERT INTO research_topics(topic) VALUES ('small language model training')")
        s.conn.commit()
        s.scheduler.enqueue("auto_research"); self.drive(s)
        self.assertEqual(s.conn.execute("SELECT COUNT(*) FROM research_projects WHERE origin='auto'").fetchone()[0], 1)
        self.assertEqual(s.engine.project(1)["status"], "done")
        f = s.planner.harvest_followups(); self.assertGreaterEqual(f, 1)           # open questions -> follow-up topics
        self.assertEqual(s.planner.harvest_followups(), 0)                          # idempotent
        s.scheduler.enqueue("auto_research"); self.drive(s, 40, 5000)
        self.assertEqual(s.conn.execute("SELECT COUNT(*) FROM research_projects WHERE origin='auto'").fetchone()[0], 2)
        s.scheduler.enqueue("auto_research"); self.drive(s, 40, 9000)
        self.assertEqual(s.conn.execute("SELECT COUNT(*) FROM research_projects WHERE origin='auto'").fetchone()[0], 2)  # daily budget stops it
        set_setting(s.conn, "autonomy_enabled", "0"); s.conn.execute("DELETE FROM research_projects WHERE origin='auto'"); s.conn.commit()
        s.scheduler.enqueue("auto_research"); self.drive(s, 5, 20000)
        self.assertEqual(s.conn.execute("SELECT COUNT(*) FROM research_projects").fetchone()[0], 0)               # gate respected


class WorkerThread(Base):
    def test_worker_runs_research_in_background(self):
        from brain.core.scheduler import Worker
        s = self.svc()
        w = Worker(lambda: Services({}, self.dir / "t.db", self.dir, NoModelProvider(), None, make_opener()).scheduler, poll=0.05)
        w.start()
        try:
            pid = s.start_research("small language model training")        # main connection enqueues, worker connection executes
            for _ in range(100):
                time.sleep(0.1)
                if s.engine.project(pid)["status"] == "done": break
            self.assertEqual(s.engine.project(pid)["status"], "done"); self.assertIsNone(w.last_error)
            self.assertTrue(w.is_alive())
        finally:
            w.stop(); w.join(2)
        c = connect(self.dir / "t.db")
        self.assertEqual(c.execute("SELECT COUNT(*) FROM schedules").fetchone()[0], 8); c.close()


class LearningAndEval(Base):
    def test_learner_links_and_snapshots(self):
        s = self.svc()
        a = s.knowledge.add("Transformers", "Transformer neural networks use attention to model language sequences.", "fact")
        b = s.knowledge.add("Attention", "Attention mechanism lets neural networks weigh language sequence tokens.", "fact")
        c = s.knowledge.add("Cooking", "Boil pasta in salted water for ten minutes.", "user_note")
        out = s.learner.run()
        self.assertEqual(out["items_scanned"], 3); self.assertGreaterEqual(out["auto_links"], 1)
        self.assertTrue(any(l["id"] == b for l in s.knowledge.get(a)["links"])); self.assertEqual(s.knowledge.get(c)["links"], [])
        self.assertEqual(s.conn.execute("SELECT origin FROM knowledge_links").fetchone()[0], "auto")
        self.assertEqual(s.learner.run()["items_scanned"], 0)                      # only new items next time
        self.assertEqual(s.conn.execute("SELECT COUNT(*) FROM metrics_snapshots").fetchone()[0], 2)

    def test_evaluation_suites_and_regression(self):
        s = self.svc(); ev = s.evaluator
        self.assertEqual(ev.math_suite()["score"], 1.0)
        self.assertEqual(ev.invariants_suite()["score"], 1.0, ev.invariants_suite())
        self.assertEqual(ev.retrieval_suite()["total"], 0)                         # nothing stored yet -> honest 'no data'
        for i, t in enumerate(["Mitochondria generate ATP via oxidative phosphorylation in eukaryotic cells.",
                               "Plate tectonics explains continental drift and seismic activity worldwide.",
                               "Photosynthesis converts sunlight carbon dioxide and water into glucose.",
                               "Quantum entanglement correlates measurement outcomes between separated particles."]):
            s.knowledge.add(f"Item {i}", t, "fact")
        s.docs.add("n.txt", b"Ribosomes translate messenger RNA into protein chains inside every living cell.")
        r = ev.retrieval_suite(); self.assertGreaterEqual(r["total"], 4); self.assertGreaterEqual(r["score"], 0.8)
        self.assertEqual(ev.model_suite()["total"], 0)                             # no model -> not measured
        s.evaluator.provider = Scripted("")                                         # good model
        self.assertEqual(ev.model_suite()["score"], 1.0)
        class Bad(Scripted):
            def generate(self, m): return "no idea"
        s.evaluator.provider = Bad("")
        r = ev.model_suite(); self.assertEqual(r["score"], 0.0); self.assertTrue(r["regression"])
        self.assertEqual(s.conn.execute("SELECT COUNT(*) FROM notifications WHERE title LIKE 'Evaluation regression%'").fetchone()[0], 1)
        self.assertTrue(any(x["suite"] == "model_qa" for x in ev.latest()))

    def test_backup_and_restore(self):
        s = self.svc(); s.knowledge.add("Keep me", "important knowledge must survive", "fact")
        for _ in range(3): r = run_backup(s.conn, self.dir / "bk", keep=2)
        self.assertEqual(len(list_backups(self.dir / "bk")), 2)
        c = connect(self.dir / "bk" / r["file"])
        self.assertEqual(c.execute("SELECT title FROM knowledge_items").fetchone()[0], "Keep me"); c.close()

    def test_owner_report(self):
        s = self.svc(); s.evaluator.run_all()
        f = owner_report(s.conn, self.dir / "rep")["file"]
        txt = (self.dir / "rep" / f).read_text()
        self.assertIn("math", txt); self.assertIn("Requests blocked by policy", txt)

    def test_core_integration_documents(self):
        s = self.svc(); s.docs.add("physics.txt", b"Entropy measures the number of microscopic states consistent with a macroscopic state.")
        a = s.core.respond(s.store.create(), "what does entropy measure about microscopic states?")["answer"]
        self.assertIn("D1#0", a); self.assertIn("physics.txt", a)


try:
    import fastapi, httpx  # noqa
    HAVE_API = True
except ImportError:
    HAVE_API = False


@unittest.skipUnless(HAVE_API, "fastapi/httpx not installed here")
class Api(unittest.TestCase):
    def test_api(self):
        from fastapi.testclient import TestClient
        from interface.server import create_app
        with tempfile.TemporaryDirectory() as d:
            c = TestClient(create_app(db_path=Path(d) / "a.db", data_dir=Path(d), provider=NoModelProvider(), opener=make_opener(), start_worker=False))
            r = c.post("/api/documents?filename=a.txt&collection=x", content=b"hello library text").json()
            self.assertFalse(r["duplicate"]); self.assertEqual(c.get("/api/documents/search", params={"q": "hello library"}).json()[0]["doc_id"], r["id"])
            self.assertEqual(c.post("/api/documents?filename=a.exe", content=b"MZ").status_code, 400)
            pid = c.post("/api/research", json={"question": "small language model training"}).json()["id"]
            self.assertEqual(c.get(f"/api/research/{pid}").json()["project"]["status"], "queued")
            self.assertEqual(c.post("/api/autonomy", json={"enabled": True}).json()["enabled"], True)
            self.assertIn("tasks", c.get("/api/autonomy").json())
            self.assertEqual(c.post("/api/tasks/run", json={"kind": "rm -rf"}).status_code, 400)


if __name__ == "__main__":
    unittest.main(verbosity=2)
