import json, sys, tempfile, threading, unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from database.db import connect
from memory.conversations.store import ConversationStore
from brain.core.noor_core import NoorCore, NO_MODEL_TEXT
from brain.models.base import NoModelProvider, OpenAICompatProvider
from intelligence.mathematics.noor_math import evaluate, NoorMath
from security.policy import safe_join, is_protected


class FakeModel(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
        self.wfile.write(b'{"data":[]}')
    def do_POST(self):
        n = int(self.headers["Content-Length"]); body = json.loads(self.rfile.read(n))
        reply = {"choices": [{"message": {"content": "fake-model saw %d messages" % len(body["messages"])}}]}
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
        self.wfile.write(json.dumps(reply).encode())


class Phase1(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Path(self.tmp.name) / "t.db"
        self.conn = connect(self.db)
        self.store = ConversationStore(self.conn)

    def tearDown(self):
        self.conn.close(); self.tmp.cleanup()

    def test_math(self):
        self.assertEqual(evaluate("12*(3+4)^2"), 588)
        self.assertAlmostEqual(evaluate("sqrt(16)+pi"), 4 + 3.141592653589793)
        for bad in ["__import__('os').system('ls')", "2**999999", "open('x')", "a+1"]:
            with self.assertRaises(Exception):
                evaluate(bad)
        self.assertEqual(NoorMath().handle("what is 2+2?")["finding"], "2+2 = 4")
        self.assertIsNone(NoorMath().handle("tell me about 3 philosophers"))

    def test_core_no_model_and_persistence(self):
        core = NoorCore(self.store, NoModelProvider())
        cid = self.store.create()
        r = core.respond(cid, "calculate 7*6")
        self.assertEqual(r["answer"], "7*6 = 42"); self.assertEqual(r["source"], "module")
        r = core.respond(cid, "What is consciousness?")
        self.assertEqual(r["answer"], NO_MODEL_TEXT); self.assertIn("NOOR PHILOSOPHY", r["modules"])
        self.conn.close()
        conn2 = connect(self.db); s2 = ConversationStore(conn2)
        msgs = s2.messages(cid)
        self.assertEqual([m["role"] for m in msgs], ["user", "assistant", "user", "assistant"])
        self.assertEqual(s2.list()[0]["title"], "calculate 7*6")
        s2.clear(cid); self.assertEqual(s2.messages(cid), [])
        s2.delete(cid); self.assertFalse(s2.exists(cid)); conn2.close()
        self.conn = connect(self.db)

    def test_core_with_model_server(self):
        srv = HTTPServer(("127.0.0.1", 0), FakeModel)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        prov = OpenAICompatProvider("http://127.0.0.1:%d/v1" % srv.server_port, "x", 5)
        self.assertTrue(prov.available())
        core = NoorCore(self.store, prov); cid = self.store.create()
        r = core.respond(cid, "Explain quantum physics")
        self.assertEqual(r["source"], "model"); self.assertIn("fake-model", r["answer"])
        srv.shutdown(); srv.server_close()
        r = core.respond(cid, "hello again")   # server gone -> reported honestly, no crash
        self.assertIn(r["source"], ("error", "no_model"))

    def test_security_helpers(self):
        base = Path(self.tmp.name)
        self.assertEqual(safe_join(base, "a.txt"), (base / "a.txt").resolve())
        with self.assertRaises(ValueError):
            safe_join(base, "../etc/passwd")
        root = Path(__file__).resolve().parent.parent
        self.assertTrue(is_protected(root / "security" / "policy.py"))
        self.assertFalse(is_protected(root / "reports"))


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
            c = TestClient(create_app(db_path=Path(d) / "a.db", provider=NoModelProvider()))
            self.assertEqual(c.get("/").status_code, 200)
            r = c.post("/api/chat", json={"message": "2+3"}).json()
            self.assertEqual(r["answer"], "2+3 = 5")
            self.assertEqual(c.post("/api/chat", json={"message": " "}).status_code, 400)
            self.assertEqual(c.get("/api/conversations/999").status_code, 404)
            self.assertIn("storage", c.get("/api/owner").json())


if __name__ == "__main__":
    unittest.main(verbosity=2)
