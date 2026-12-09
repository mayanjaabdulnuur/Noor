import json, sys, tempfile, threading, unittest, sqlite3
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from database.db import connect
from memory.conversations.store import ConversationStore
from memory.knowledge.store import KnowledgeStore, KINDS
from brain.core.noor_core import NoorCore, NO_MODEL_TEXT
from brain.models.base import NoModelProvider, OpenAICompatProvider, ModelError

SYN = [("car", "automobile", "vehicle"), ("star", "sun", "stellar"), ("water", "liquid")]


def fake_vec(text):
    t = text.lower()
    return [1.0 if any(w in t for w in group) else 0.0 for group in SYN] + [0.01]


class Fake(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, obj):
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
        self.wfile.write(json.dumps(obj).encode())
    def do_GET(self): self._send({"data": []})
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path.endswith("/embeddings"):
            inp = body["input"]
            return self._send({"data": [{"index": i, "embedding": fake_vec(t)} for i, t in enumerate(inp)]})
        sys_text = " || ".join(m["content"] for m in body["messages"] if m["role"] == "system")
        self._send({"choices": [{"message": {"content": "SYSTEM_SAW: " + sys_text}}]})


def serve():
    srv = HTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, "http://127.0.0.1:%d/v1" % srv.server_port


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "t.db"
        self.conn = connect(self.db)
    def tearDown(self):
        self.conn.close(); self.tmp.cleanup()


class Knowledge(Base):
    def test_add_search_delete_validation(self):
        k = KnowledgeStore(self.conn)
        a = k.add("Photosynthesis", "Plants convert light energy into chemical energy in chloroplasts.", "fact", "Biology textbook ch.4")
        k.add("Dark matter", "Unseen mass inferred from galaxy rotation curves.", "hypothesis")
        hits = k.search("how do plants use light?")
        self.assertEqual(hits[0]["id"], a); self.assertEqual(hits[0]["kind"], "fact")
        self.assertEqual(hits[0]["source"], "Biology textbook ch.4")
        self.assertEqual(k.search("zzzqqq nothing"), [])
        with self.assertRaises(ValueError): k.add("x", "y", "gospel")
        with self.assertRaises(ValueError): k.add("x", "   ")
        k.delete(a); self.assertIsNone(k.get(a)); self.assertEqual(k.search("chloroplasts"), [])
        self.assertTrue(set(k.counts()["by_kind"]) <= set(KINDS))

    def test_fts_injection_safe(self):
        k = KnowledgeStore(self.conn); k.add("t", "hello world content", "fact")
        for q in ['" OR 1=1 --', "NEAR(", "a* b* \"", "'; DROP TABLE knowledge_items;--"]:
            k.search(q)
        self.assertEqual(k.counts()["items"], 1)

    def test_fallback_search_without_fts(self):
        k = KnowledgeStore(self.conn); k.fts = False
        i = k.add("Gravity", "Mass attracts mass; general relativity describes it as spacetime curvature.", "theory")
        self.assertEqual(k.search("spacetime curvature")[0]["id"], i)

    def test_links(self):
        k = KnowledgeStore(self.conn)
        a = k.add("A", "alpha claim", "hypothesis"); b = k.add("B", "beta evidence", "fact")
        k.link(b, a, "supports"); k.link(b, a, "supports")   # duplicate ignored
        self.assertEqual(len(k.get(a)["links"]), 1)
        self.assertEqual(k.get(a)["links"][0]["direction"], "in")
        with self.assertRaises(ValueError): k.link(a, a)
        with self.assertRaises(ValueError): k.link(a, 999)
        with self.assertRaises(ValueError): k.link(a, b, "loves")
        k.delete(b); self.assertEqual(k.get(a)["links"], [])   # cascade

    def test_persistence_across_restart(self):
        k = KnowledgeStore(self.conn); i = k.add("Persist", "survives restart", "fact"); self.conn.close()
        c2 = connect(self.db); k2 = KnowledgeStore(c2)
        self.assertEqual(k2.search("survives restart")[0]["id"], i); c2.close()
        self.conn = connect(self.db)

    def test_semantic_hybrid(self):
        srv, url = serve()
        emb = OpenAICompatProvider(url, "e", 5)
        k = KnowledgeStore(self.conn, emb)
        a = k.add("Engines", "How an automobile engine burns fuel.", "fact")
        k.add("Cooking", "Boil pasta in salted water.", "user_note")
        self.assertEqual(k.counts()["embedded"], 2)
        hits = k.search("car")                       # no shared keyword; only semantic can find it
        self.assertEqual(hits[0]["id"], a); self.assertEqual(hits[0]["via"], "semantic")
        srv.shutdown(); srv.server_close()
        self.assertEqual(KnowledgeStore(self.conn, NoModelProvider()).search("engine")[0]["id"], a)  # keyword still works

    def test_embed_missing_and_failure_is_safe(self):
        k = KnowledgeStore(self.conn); i = k.add("Late", "added before embeddings existed", "fact")
        srv, url = serve()
        k.embedder = OpenAICompatProvider(url, "e", 5)
        self.assertEqual(k.embed_missing(), 1); self.assertEqual(k.counts()["embedded"], 1)
        srv.shutdown(); srv.server_close()
        k.embedder = OpenAICompatProvider("http://127.0.0.1:1/v1", "e", 1)
        k.add("More", "added while embedder is down", "fact")     # must not raise
        self.assertIsNotNone(k.last_embed_error)

    def test_phase1_database_upgrades(self):
        p = Path(self.tmp.name) / "old.db"
        c = sqlite3.connect(p)
        c.executescript("""CREATE TABLE conversations (id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL DEFAULT 'New conversation',
            created_at TEXT NOT NULL DEFAULT (datetime('now')), updated_at TEXT NOT NULL DEFAULT (datetime('now')));
            INSERT INTO conversations(title) VALUES ('old chat');""")
        c.commit(); c.close()
        c2 = connect(p)
        self.assertEqual(ConversationStore(c2).list()[0]["title"], "old chat")
        self.assertEqual(c2.execute("PRAGMA user_version").fetchone()[0], __import__("database.db", fromlist=["x"]).SCHEMA_VERSION)
        KnowledgeStore(c2).add("n", "works after upgrade", "fact"); c2.close()


class CoreWithMemory(Base):
    def make(self, provider=None):
        self.store = ConversationStore(self.conn); self.k = KnowledgeStore(self.conn)
        return NoorCore(self.store, provider or NoModelProvider(), self.k)

    def test_remember_command_and_recall_without_model(self):
        core = self.make(); cid = self.store.create()
        r = core.respond(cid, "Remember that the lab password policy is rotate every 90 days")
        self.assertIn("K1", r["answer"]); self.assertEqual(self.k.get(1)["kind"], "user_note")
        r = core.respond(cid, "what is the password policy?")
        self.assertIn("K1", r["answer"]); self.assertIn("NOOR MEMORY", r["used"]); self.assertEqual(r["source"], "module")

    def test_math_still_works_and_no_model_message(self):
        core = self.make(); cid = self.store.create()
        self.assertEqual(core.respond(cid, "calculate 7*6")["answer"], "7*6 = 42")
        self.assertEqual(core.respond(cid, "Why is the sky blue")["answer"], NO_MODEL_TEXT)

    def test_model_gets_domain_prompt_memory_and_labels(self):
        srv, url = serve()
        core = self.make(OpenAICompatProvider(url, "m", 5)); cid = self.store.create()
        i = self.k.add("Entropy", "Entropy of an isolated system never decreases.", "theory", "Thermodynamics notes")
        r = core.respond(cid, "Explain entropy in physics")
        a = r["answer"]
        self.assertEqual(r["source"], "model")
        self.assertIn("careful scientist", a)                    # NOOR SCIENCE prompt
        self.assertIn(f"K{i} | theory | source: Thermodynamics notes", a)   # memory with label + source
        self.assertIn("NOT established facts", a)
        self.assertIn("NOOR SCIENCE", r["used"]); self.assertIn(f"[Consulted: K{i}]", a)
        r2 = core.respond(cid, "Is gravity a force? Teach me step by step")   # multi-module collaboration
        self.assertIn("patient tutor", r2["answer"]); self.assertIn("careful scientist", r2["answer"])
        srv.shutdown(); srv.server_close()

    def test_model_failure_falls_back_to_local_info(self):
        core = self.make(OpenAICompatProvider("http://127.0.0.1:1/v1", "m", 1)); cid = self.store.create()
        r = core.respond(cid, "calculate 2+2")
        self.assertEqual(r["answer"], "2+2 = 4"); self.assertEqual(r["source"], "module")  # unavailable -> local path


try:
    import fastapi, httpx  # noqa
    HAVE_API = True
except ImportError:
    HAVE_API = False


@unittest.skipUnless(HAVE_API, "fastapi/httpx not installed here")
class Api(unittest.TestCase):
    def test_knowledge_api(self):
        from fastapi.testclient import TestClient
        from interface.server import create_app
        with tempfile.TemporaryDirectory() as d:
            c = TestClient(create_app(db_path=Path(d) / "a.db", provider=NoModelProvider()))
            i = c.post("/api/knowledge", json={"content": "Mitochondria produce ATP", "kind": "fact", "source": "x"}).json()["id"]
            self.assertEqual(c.get("/api/knowledge", params={"q": "ATP"}).json()[0]["id"], i)
            self.assertEqual(c.post("/api/knowledge", json={"content": "", "kind": "fact"}).status_code, 400)
            self.assertEqual(c.get("/api/knowledge/999").status_code, 404)
            self.assertEqual(c.delete(f"/api/knowledge/{i}").status_code, 200)
            self.assertIn("knowledge", c.get("/api/owner").json())


if __name__ == "__main__":
    unittest.main(verbosity=2)
