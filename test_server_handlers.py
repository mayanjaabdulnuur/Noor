"""Exercises interface/server.py handler logic with a tiny stand-in for FastAPI (used only when FastAPI is absent).
This catches typos/logic errors; the real FastAPI tests in test_phase3_4.py run when FastAPI is installed."""
import asyncio, sys, tempfile, types, unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    import fastapi  # noqa
    REAL = True
except ImportError:
    REAL = False

from tests.test_phase3_4 import make_opener
from brain.models.base import NoModelProvider


def install_stub():
    routes = {}
    class HTTPException(Exception):
        def __init__(self, status, detail=""): self.status, self.detail = status, detail
    class _U:
        def __init__(self, p): self.path = p
    class _C:
        host = "1.2.3.4"
    class Request:
        def __init__(self, body=b"", js=None, headers=None, cookies=None, path="/", method="GET"):
            self._b, self._j, self.headers, self.cookies, self.url, self.method, self.client = body, js, headers or {}, cookies or {}, _U(path), method, _C()
        async def json(self):
            if self._j is None: raise ValueError("bad")
            return self._j
        async def body(self): return self._b
    class JSONResponse:
        def __init__(self, content, status_code=200): self.content, self.status_code, self.headers, self.cookies = content, status_code, {}, {}
        def set_cookie(self, k, v, **kw): self.cookies[k] = (v, kw)
        def delete_cookie(self, k): self.cookies[k] = (None, {})
    class App:
        def __init__(self, **k): self.lifespan = k.get("lifespan")
        def middleware(self, kind):
            def deco(fn): routes[("MW", kind)] = fn; return fn
            return deco
        def _reg(self, m, path):
            def deco(fn): routes[(m, path)] = fn; return fn
            return deco
        def get(self, p): return self._reg("GET", p)
        def post(self, p): return self._reg("POST", p)
        def delete(self, p): return self._reg("DELETE", p)
        def mount(self, *a, **k): pass
    async def run_in_threadpool(fn, *a, **k): return fn(*a, **k)
    mods = {"fastapi": types.ModuleType("fastapi"), "fastapi.responses": types.ModuleType("fastapi.responses"),
            "fastapi.staticfiles": types.ModuleType("fastapi.staticfiles"), "fastapi.concurrency": types.ModuleType("fastapi.concurrency")}
    mods["fastapi"].FastAPI, mods["fastapi"].Request, mods["fastapi"].HTTPException = App, Request, HTTPException
    mods["fastapi.responses"].FileResponse = lambda p, **k: ("file", p, k)
    mods["fastapi.responses"].JSONResponse = JSONResponse
    mods["fastapi.staticfiles"].StaticFiles = lambda **k: None
    mods["fastapi.concurrency"].run_in_threadpool = run_in_threadpool
    sys.modules.update(mods)
    return routes, Request, HTTPException


@unittest.skipIf(REAL, "real FastAPI present; see test_phase3_4.Api")
class Handlers(unittest.TestCase):
    def test_handlers(self):
        routes, Request, HTTPException = install_stub()
        from interface.server import create_app
        with tempfile.TemporaryDirectory() as d:
            create_app(db_path=Path(d) / "a.db", data_dir=Path(d), provider=NoModelProvider(), opener=make_opener(), start_worker=False)
            R = lambda m, p: routes[(m, p)]
            run = asyncio.run
            up = run(R("POST", "/api/documents")(Request(b"hello library text about entropy", headers={"content-length": "30"}), "a.txt", "x"))
            self.assertFalse(up["duplicate"])
            self.assertEqual(R("GET", "/api/documents/search")("hello library", 8)[0]["doc_id"], up["id"])
            with self.assertRaises(HTTPException): run(R("POST", "/api/documents")(Request(b"MZ", headers={}), "a.exe", "x"))
            self.assertIn("text", R("GET", "/api/documents/{did}")(up["id"], 0))
            pid = run(R("POST", "/api/research")(Request(js={"question": "small language model training"})))["id"]
            self.assertEqual(R("GET", "/api/research/{pid}")(pid)["project"]["status"], "queued")
            self.assertEqual(run(R("POST", "/api/autonomy")(Request(js={"enabled": True})))["enabled"], True)
            a = R("GET", "/api/autonomy")(); self.assertTrue(a["enabled"]); self.assertIn("tasks", a)
            with self.assertRaises(HTTPException): run(R("POST", "/api/tasks/run")(Request(js={"kind": "rm -rf"})))
            self.assertIn("task_id", run(R("POST", "/api/tasks/run")(Request(js={"kind": "evaluate"}))))
            run(R("POST", "/api/research/topics")(Request(js={"topic": "continual learning"})))
            self.assertEqual(len(R("GET", "/api/research/topics")()), 1)
            run(R("POST", "/api/evaluations/cases")(Request(js={"question": "2+2?", "expected": ["4"]})))
            o = R("GET", "/api/owner")(); self.assertEqual(o["documents"]["documents"], 1)
            self.assertEqual(R("GET", "/api/notifications")()["unread"], 0)
            self.assertEqual(R("GET", "/api/reports")(), [])
            with self.assertRaises(HTTPException): R("GET", "/api/reports/{name}")("../../etc/passwd")
            r = run(R("POST", "/api/chat")(Request(js={"message": "research: entropy in physics"})))
            self.assertIn("queued", r["answer"])
            self.assertIn("report", R("GET", "/api/modules")()[0] or {}) if False else None
            self.assertTrue(any(m["name"] == "NOOR RESEARCH" for m in R("GET", "/api/modules")()))
            cap = R("GET", "/api/capabilities")(); self.assertIn("image_ocr", cap); self.assertFalse(cap["language_model"])
            self.assertTrue(cap["native_reader"]); self.assertFalse(cap["native_semantic"])
            with self.assertRaises(HTTPException): R("GET", "/api/training/models/{mid}/neighbours")(99, "car")
            self.assertIn("task_id", run(R("POST", "/api/training/run")(Request(js={"kind": "semantic"}))))
            an = R("GET", "/api/documents/{did}/analysis")(up["id"]); self.assertEqual(an["extractive"]["method"], "extractive")
            with self.assertRaises(HTTPException): run(R("POST", "/api/documents/{did}/analyse")(up["id"], Request(js={"mode": "summary"})))   # no model
            evo = R("GET", "/api/evolution")(); self.assertEqual(evo["auto_deploy"], False); self.assertEqual(len(evo["tunables"]), 2)
            r = run(R("POST", "/api/evolution/proposals")(Request(js={"title": "bad", "changes": [{"op": "write", "path": "security/policy.py", "content": "x"}]})))
            self.assertEqual(r["status"], "rejected")
            self.assertEqual(R("GET", "/api/evolution/proposals/{pid}")(r["id"])["status"], "rejected")
            with self.assertRaises(HTTPException): R("POST", "/api/evolution/proposals/{pid}/{action}")(r["id"], "deploy")           # not ready
            with self.assertRaises(HTTPException): R("POST", "/api/evolution/findings/{fid}/propose")(1)                               # no model
            with self.assertRaises(HTTPException): R("POST", "/api/evolution/tunables/{key}/reset")("nope")
            self.assertTrue(R("POST", "/api/evolution/tunables/{key}/reset")("docs.min_overlap")["ok"])
            self.assertIn("task_id", run(R("POST", "/api/tasks/run")(Request(js={"kind": "evolve_tune"}))))
            tr = R("GET", "/api/training")(); self.assertEqual(tr["models"], [])
            with self.assertRaises(HTTPException): run(R("POST", "/api/training/run")(Request(js={"kind": "rm"})))
            self.assertIn("task_id", run(R("POST", "/api/training/run")(Request(js={"kind": "ngram"}))))
            with self.assertRaises(HTTPException): R("GET", "/api/training/models/{mid}/sample")(99, "")
            hw = R("GET", "/api/hardware")(); self.assertIn("notes", hw["recommendation"]); self.assertIn("disk_free_gb", hw["hardware"])
            self.assertEqual(R("GET", "/api/migration/status")()["mirror_dir"], "")
            self.assertEqual(R("GET", "/api/migration/exports")(), []); self.assertEqual(R("GET", "/api/finetune/exports")(), [])
            self.assertIn("task_id", run(R("POST", "/api/migration/export")(Request(js={}))))
            self.assertIn("task_id", run(R("POST", "/api/finetune/export")(Request(js={}))))
            with self.assertRaises(HTTPException): R("GET", "/api/migration/exports/{name}")("noorx-export-nope.zip")
            with self.assertRaises(HTTPException): R("GET", "/api/migration/exports/{name}")("../../etc/passwd")
            with self.assertRaises(HTTPException): run(R("POST", "/api/training/register-external")(Request(js={"name": "x", "path": "relative.gguf"})))
            self.assertEqual(run(R("POST", "/api/auth/login")(Request(js={"token": "anything"})))["role"], "owner")      # local mode: no sign-in needed
            self.assertFalse(R("GET", "/api/auth/me")(Request())["auth_enabled"])
            cid = run(R("POST", "/api/chat")(Request(js={"message": "calculate 2+2"})))
            self.assertIn("message_id", cid)
            self.assertTrue(run(R("POST", "/api/messages/{mid}/feedback")(cid["message_id"], Request(js={"rating": 1})))["ok"])
            with self.assertRaises(HTTPException): run(R("POST", "/api/messages/{mid}/feedback")(cid["message_id"], Request(js={"rating": 9})))
            R("DELETE", "/api/documents/{did}")(up["id"]); self.assertEqual(R("GET", "/api/documents")()["documents"], [])


class Pdf(unittest.TestCase):
    def test_pdf_extraction_if_pypdf(self):
        try:
            import pypdf  # noqa
        except ImportError:
            self.skipTest("pypdf not installed")
        from memory.documents.extract import extract_text
        pdf = (b"%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n"
               b"3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 300 100]/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>endobj\n")
        stream = b"BT /F1 12 Tf 10 50 Td (Hello PDF world) Tj ET"
        pdf += b"4 0 obj<</Length %d>>stream\n" % len(stream) + stream + b"\nendstream endobj\n5 0 obj<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>endobj\n"
        pdf += b"trailer<</Root 1 0 R/Size 6>>\nstartxref\n0\n%%EOF"
        self.assertIn("Hello PDF world", extract_text("x.pdf", pdf))


if __name__ == "__main__":
    unittest.main()
