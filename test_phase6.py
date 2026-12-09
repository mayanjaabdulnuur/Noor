import asyncio, io, json, os, sqlite3, subprocess, sys, tempfile, types, unittest, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import migrate
from brain.core.services import Services
from brain.models.base import NoModelProvider, OpenAICompatProvider, provider_from_config, ModelProvider
from compute.hardware import parse_meminfo, recommend
from database.backup import mirror
from database.db import connect, SCHEMA_VERSION
from migration.bundle import export_bundle, verify_bundle, import_bundle
from security.auth import Authenticator, hash_token, verify_token, required_role, allowed, startup_problems, new_token, MAX_FAILS, LOCK_SECONDS, SESSION_SECONDS
from security.policy import is_frozen
from training.export import export_finetune
from training.registry import ModelRegistry
from tests.test_phase3_4 import make_opener
try:
    import fastapi  # noqa
    REAL = True
except ImportError:
    REAL = False


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.dir = Path(self.tmp.name)
    def tearDown(self):
        self.tmp.cleanup()
    def svc(self, name="a", cfg=None):
        d = self.dir / name; d.mkdir(exist_ok=True)
        s = Services(cfg or {}, d / "noorx.db", d, NoModelProvider(), None, make_opener()); self.addCleanup(s.close); return s, d


class Auth(Base):
    def test_hashing_and_routes(self):
        h = hash_token("x" * 30); self.assertTrue(verify_token("x" * 30, h)); self.assertFalse(verify_token("y" * 30, h)); self.assertFalse(verify_token("a", "garbage"))
        self.assertNotIn("x" * 30, h); self.assertNotEqual(hash_token("x" * 30), h)                      # salted
        for p, need in [("/", "none"), ("/static/app.js", "none"), ("/login", "none"), ("/api/auth/login", "none"), ("/api/health", "none"),
                        ("/api/chat", "user"), ("/api/documents", "user"), ("/api/research", "user"), ("/api/owner", "owner"),
                        ("/api/evolution/proposals", "owner"), ("/api/training/run", "owner"), ("/api/migration/exports/x.zip", "owner"),
                        ("/api/finetune/exports", "owner"), ("/api/hardware", "owner"), ("/api/research/topics", "owner"), ("/api/auth/set-user-token", "owner")]:
            self.assertEqual(required_role("GET", p), need, p)
        self.assertTrue(allowed("owner", "user") and allowed("user", "user") and allowed("anon", "none"))
        self.assertFalse(allowed("user", "owner") or allowed("anon", "user"))

    def test_login_sessions_lockout_bearer(self):
        conn = connect(self.dir / "a.db"); now = [1000.0]
        a = Authenticator(conn, clock=lambda: now[0]); owner, user = new_token(), new_token()
        with self.assertRaises(ValueError): a.set_token("owner", "short")
        a.set_token("owner", owner); a.set_token("user", user); self.assertTrue(a.has_token("owner"))
        role, sid = a.login(user, "1.1.1.1"); self.assertEqual(role, "user"); self.assertEqual(a.session_role(sid), "user")
        self.assertEqual(a.role_for(None, sid), "user"); self.assertEqual(a.role_for("Bearer " + owner, None), "owner")
        self.assertEqual(a.role_for("Bearer nope", None), "anon"); self.assertEqual(a.role_for(None, "forged"), "anon")
        self.assertIn(hash_token(owner, "00" * 16)[:6], "pbkdf2")
        self.assertNotIn(owner, str(conn.execute("SELECT group_concat(value) FROM settings").fetchone()[0]))
        now[0] += SESSION_SECONDS + 1; self.assertIsNone(a.session_role(sid))                              # expiry
        _, s2 = a.login(owner, "2.2.2.2"); a.logout(s2); self.assertIsNone(a.session_role(s2))
        for _ in range(MAX_FAILS):
            with self.assertRaises(PermissionError): a.login("wrong", "9.9.9.9")
        with self.assertRaises(PermissionError) as c: a.login(owner, "9.9.9.9")                           # locked even with the right token
        self.assertIn("too many", str(c.exception))
        now[0] += LOCK_SECONDS + 1; self.assertEqual(a.login(owner, "9.9.9.9")[0], "owner")               # lock expires
        self.assertEqual(Authenticator(conn, public_user_access=True).role_for(None, None), "user")        # public mode: anonymous = user, never owner
        a.set_token("owner", new_token()); self.assertEqual(a.role_for("Bearer " + owner, None), "anon")   # token rotation kills the old one
        conn.close()

    def test_startup_guard(self):
        self.assertEqual(startup_problems({}, False), [])                                                  # local mode: nothing needed
        self.assertEqual(len(startup_problems({"host": "0.0.0.0"}, False)), 2)
        self.assertEqual(startup_problems({"host": "0.0.0.0", "server": {"behind_https_proxy": True}}, True), [])
        self.assertEqual(startup_problems({"server": {"mode": "remote", "ssl_certfile": "c", "ssl_keyfile": "k"}}, True), [])
        self.assertEqual(len(startup_problems({"server": {"mode": "remote"}}, True)), 1)
        self.assertEqual(startup_problems({"server": {"mode": "remote"}}, True, insecure=True), [])

    @unittest.skipIf(REAL, "stand-in test")
    def test_middleware_and_login_flow(self):
        from tests.test_server_handlers import install_stub
        routes, Request, HTTPException = install_stub()
        d = self.dir / "srv"; d.mkdir()
        c = connect(d / "n.db"); a = Authenticator(c); owner, user = new_token(), new_token(); a.set_token("owner", owner); a.set_token("user", user); c.close()
        from interface.server import create_app
        create_app(db_path=d / "n.db", data_dir=d, provider=NoModelProvider(), opener=make_opener(), start_worker=False, auth=True)
        guard = routes[("MW", "http")]; run = asyncio.run
        async def nxt(req): return types.SimpleNamespace(headers={}, status_code=200)
        call = lambda path, **kw: run(guard(Request(path=path, **kw), nxt))
        self.assertEqual(call("/api/chat", method="POST").status_code, 401)                                 # no credentials
        self.assertEqual(call("/api/owner").status_code, 401)
        r = call("/api/health"); self.assertEqual(r.status_code, 200); self.assertEqual(r.headers["X-Content-Type-Options"], "nosniff"); self.assertIn("frame-ancestors", r.headers["Content-Security-Policy"])
        self.assertEqual(call("/api/owner", headers={"authorization": "Bearer " + owner}).status_code, 200)
        self.assertEqual(call("/api/chat", headers={"authorization": "Bearer " + user}).status_code, 200)
        self.assertEqual(call("/api/owner", headers={"authorization": "Bearer " + user}).status_code, 403)   # user cannot reach admin
        login = routes[("POST", "/api/auth/login")]
        bad = run(login(Request(js={"token": "nope"}))); self.assertEqual(bad.status_code, 401)
        ok = run(login(Request(js={"token": user}))); sid, kw = ok.cookies["noorx_session"]
        self.assertTrue(kw["httponly"] and kw["samesite"] == "strict")
        self.assertEqual(call("/api/documents", cookies={"noorx_session": sid}).status_code, 200)
        self.assertEqual(call("/api/evolution", cookies={"noorx_session": sid}).status_code, 403)
        self.assertEqual(routes[("GET", "/api/auth/me")](Request(cookies={"noorx_session": sid}))["role"], "user")
        routes[("POST", "/api/auth/logout")](Request(cookies={"noorx_session": sid}))
        self.assertEqual(call("/api/documents", cookies={"noorx_session": sid}).status_code, 401)
        tok = routes[("POST", "/api/auth/set-user-token")]()["token"]
        self.assertEqual(call("/api/chat", headers={"authorization": "Bearer " + user}).status_code, 401)   # old user token revoked
        self.assertEqual(call("/api/chat", headers={"authorization": "Bearer " + tok}).status_code, 200)


class Migration(Base):
    def populated(self):
        s, d = self.svc("src")
        cid = s.store.create(); s.store.add_message(cid, "user", "hello"); mid = s.store.add_message(cid, "assistant", "hi there", "NOOR CORE")
        a = s.knowledge.add("Alpha", "Alpha is the first letter of the Greek alphabet.", "fact"); b = s.knowledge.add("Beta", "Beta is the second letter.", "fact"); s.knowledge.link(a, b, "related_to")
        s.docs.add("notes.txt", b"Mitochondria produce ATP through oxidative phosphorylation in cells.", "bio")
        (d / "models").mkdir(exist_ok=True); (d / "models" / "m.json").write_text('{"x":1}')
        ModelRegistry(s.conn, d / "models").register("t", "ngram", {}, "ds", "tok.json", "m.json", {"bits_per_byte": 1.0})
        Authenticator(s.conn).set_token("owner", new_token())
        s.conn.execute("INSERT INTO sessions(id_hash,role,expires) VALUES ('h','owner',9e12)"); s.conn.commit()
        return s, d

    def test_roundtrip_to_fresh_install(self):
        s, d = self.populated()
        r = export_bundle(s.conn, d, d / "exports"); b = d / "exports" / r["file"]
        v = verify_bundle(b); self.assertTrue(v["ok"], v["problems"]); self.assertEqual(r["counts"]["knowledge_items"], 2); self.assertGreaterEqual(r["files"], 2)
        with zipfile.ZipFile(b) as z:
            names = z.namelist(); self.assertFalse([n for n in names if "local.json" in n or n.startswith("backups")])
            z.extract("noorx.db", self.dir / "peek")
        pk = sqlite3.connect(self.dir / "peek" / "noorx.db")
        self.assertEqual(pk.execute("SELECT COUNT(*) FROM sessions").fetchone()[0], 0); self.assertEqual(pk.execute("SELECT COUNT(*) FROM settings WHERE key LIKE 'auth:%'").fetchone()[0], 0); pk.close()
        d2 = self.dir / "dst"; res = import_bundle(b, d2, d2 / "noorx.db")
        self.assertTrue(res["counts_match"]); self.assertGreaterEqual(res["files_restored"], 2)
        s2 = Services({}, d2 / "noorx.db", d2, NoModelProvider(), None, make_opener()); self.addCleanup(s2.close)
        self.assertEqual(s2.knowledge.search("Greek alphabet")[0]["title"], "Alpha"); self.assertTrue(s2.docs.search("mitochondria ATP"))
        self.assertEqual(len(s2.knowledge.get(1)["links"]), 1); self.assertTrue(ModelRegistry(s2.conn, d2 / "models").verify(1))
        self.assertTrue((d2 / "library").exists() and any((d2 / "library").iterdir()))
        self.assertEqual(s2.store.messages(1)[1]["content"], "hi there")
        self.assertFalse(Authenticator(s2.conn).has_token("owner"))                                          # tokens did not travel

    def _rewrite(self, bundle, edit):
        out = self.dir / "edited.zip"
        with zipfile.ZipFile(bundle) as zi, zipfile.ZipFile(out, "w") as zo:
            items = {n: zi.read(n) for n in zi.namelist()}
            edit(items)
            for n, data in items.items(): zo.writestr(n, data)
        return out

    def test_tampered_and_hostile_bundles_are_refused(self):
        s, d = self.populated(); b = d / "exports" / export_bundle(s.conn, d, d / "exports")["file"]
        lib = next(n for n in zipfile.ZipFile(b).namelist() if n.startswith("library/"))
        def flip(it): it[lib] = it[lib] + b"X"
        self.assertTrue(any("hash mismatch" in p for p in verify_bundle(self._rewrite(b, flip))["problems"]))
        self.assertTrue(any("not in manifest" in p for p in verify_bundle(self._rewrite(b, lambda it: it.update({"library/extra.txt": b"x"})))["problems"]))
        self.assertTrue(any("unsafe" in p for p in verify_bundle(self._rewrite(b, lambda it: it.update({"../evil.txt": b"x"})))["problems"]))
        self.assertTrue(any("unsafe" in p for p in verify_bundle(self._rewrite(b, lambda it: it.update({"evil.py": b"x"})))["problems"]))
        def newer(it):
            m = json.loads(it["manifest.json"]); m["schema_version"] = SCHEMA_VERSION + 5; it["manifest.json"] = json.dumps(m).encode()
        self.assertTrue(any("newer" in p for p in verify_bundle(self._rewrite(b, newer))["problems"]))
        def nodb(it): del it["noorx.db"]
        self.assertFalse(verify_bundle(self._rewrite(b, nodb))["ok"])
        (self.dir / "junk.zip").write_bytes(b"not a zip"); self.assertFalse(verify_bundle(self.dir / "junk.zip")["ok"])
        with self.assertRaises(ValueError): import_bundle(self.dir / "junk.zip", self.dir / "x", self.dir / "x" / "noorx.db")
        self.assertFalse((self.dir / "x" / "noorx.db").exists())                                               # nothing was written

    def test_import_protects_existing_data(self):
        s, d = self.populated(); b = d / "exports" / export_bundle(s.conn, d, d / "exports")["file"]
        s2, d2 = self.svc("other"); s2.knowledge.add("Mine", "I already have my own data here.", "fact"); (d2 / "library").mkdir(exist_ok=True); (d2 / "library" / "old.txt").write_text("old"); s2.close()
        with self.assertRaises(ValueError) as c: import_bundle(b, d2, d2 / "noorx.db")
        self.assertIn("already has data", str(c.exception))
        r = import_bundle(b, d2, d2 / "noorx.db", replace=True)
        saved = Path(r["previous_install_saved_to"]); self.assertTrue((saved / "noorx.db").exists()); self.assertTrue((saved / "library" / "old.txt").exists())
        c3 = sqlite3.connect(saved / "noorx.db"); self.assertEqual(c3.execute("SELECT title FROM knowledge_items").fetchone()[0], "Mine"); c3.close()
        self.assertTrue(r["counts_match"]); self.assertFalse((d2 / "library" / "old.txt").exists())

    def test_cli(self):
        s, d = self.populated(); s.close(); out = self.dir / "cli-out"
        self.assertEqual(migrate.main(["export", "--db", str(d / "noorx.db"), "--data-dir", str(d), "--out", str(out)]), 0)
        z = next(out.glob("*.zip")); self.assertEqual(migrate.main(["verify", str(z)]), 0)
        d2 = self.dir / "cli-dst"; self.assertEqual(migrate.main(["import", str(z), "--db", str(d2 / "noorx.db"), "--data-dir", str(d2)]), 0)
        self.assertEqual(migrate.main(["import", str(z), "--db", str(d2 / "noorx.db"), "--data-dir", str(d2)]), 1)     # refuses to overwrite
        (self.dir / "bad.zip").write_bytes(b"x"); self.assertEqual(migrate.main(["verify", str(self.dir / "bad.zip")]), 1)

    def test_export_task_and_mirror(self):
        mdir = self.dir / "mirror"
        s, d = self.svc("m", {"backup": {"mirror_dir": str(mdir)}}); s.knowledge.add("K", "some knowledge to keep safe", "fact")
        s.scheduler.enqueue("export_bundle"); s.scheduler.tick(now=1); s.scheduler.enqueue("backup"); s.scheduler.tick(now=2)
        self.assertEqual(s.conn.execute("SELECT status FROM tasks WHERE kind='export_bundle'").fetchone()[0], "done")
        self.assertTrue(list(mdir.glob("noorx-*.db")) and list(mdir.glob("noorx-export-*.zip")))
        self.assertTrue(s.conn.execute("SELECT COUNT(*) FROM notifications WHERE title='Export ready'").fetchone()[0])

    def test_mirror_rules(self):
        src = self.dir / "b"; src.mkdir()
        for i in range(4): (src / f"noorx-2025010{i}.db").write_bytes(b"x" * (i + 1))
        t = self.dir / "t"; t.mkdir(); (t / "keep-me.txt").write_text("foreign")
        self.assertEqual(mirror([(src, "noorx-*.db")], t, keep=2), ["noorx-20250103.db"])
        self.assertEqual(mirror([(src, "noorx-*.db")], t, keep=2), [])                                         # nothing new
        self.assertTrue((t / "keep-me.txt").exists())
        with self.assertRaises(ValueError): mirror([(src, "noorx-*.db")], "relative/dir")


class Compute(unittest.TestCase):
    SAMPLE = "MemTotal:        7864320 kB\nMemFree:          200000 kB\nMemAvailable:    3145728 kB\nSwapTotal: 0 kB\n"
    def test_parse_and_recommend(self):
        m = parse_meminfo(self.SAMPLE); self.assertEqual(m["MemAvailable"], 3145728)
        r = recommend({"mem_available_gb": 3.0, "torch": False}); self.assertAlmostEqual(r["max_model_billion_params"], 2.9, places=1); self.assertIn("1.5B", " ".join(r["notes"]))
        self.assertLess(recommend({"mem_available_gb": 1.0})["max_model_billion_params"], 0.1); self.assertIn("too little", recommend({"mem_available_gb": 1.0})["notes"][0])
        self.assertGreater(recommend({"mem_available_gb": 16})["max_model_billion_params"], 7); self.assertIsNone(recommend({"mem_available_gb": None})["max_model_billion_params"])


class ApiKey(unittest.TestCase):
    def test_bearer_key_sent_and_not_leaked(self):
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer
        class H(BaseHTTPRequestHandler):
            def log_message(self, *a): pass
            def _ok(self):
                if self.headers.get("Authorization") != "Bearer sekret": self.send_response(401); self.end_headers(); return False
                return True
            def do_GET(self):
                if self._ok(): self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(b"{}")
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                if self._ok(): self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(b'{"choices":[{"message":{"content":"authed"}}]}')
        srv = HTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
        url = "http://127.0.0.1:%d/v1" % srv.server_port
        good, bad = OpenAICompatProvider(url, "m", 5, "sekret"), OpenAICompatProvider(url, "m", 5)
        self.assertTrue(good.available()); self.assertEqual(good.generate([{"role": "user", "content": "hi"}]), "authed"); self.assertFalse(bad.available())
        self.assertNotIn("sekret", json.dumps(good.info())); self.assertTrue(good.info()["api_key_set"])
        os.environ["NOOR_MODEL_API_KEY"] = "sekret"
        try: self.assertTrue(provider_from_config({"model": {"provider": "openai-compatible", "base_url": url}}).available())
        finally: del os.environ["NOOR_MODEL_API_KEY"]
        srv.shutdown(); srv.server_close()


class FineTune(Base):
    def test_feedback_and_kit(self):
        s, d = self.svc("ft"); cid = s.store.create()
        def turn(q, a): s.store.add_message(cid, "user", q); return s.store.add_message(cid, "assistant", a)
        good = turn("What is ATP?", "ATP is the cell's energy currency."); bad = turn("Capital of Peru?", "Quito."); skip = turn("Hi", "No language model is connected, so I can't answer.")
        other = turn("Email me at someone@example.com", "Sure thing.")
        s.store.set_feedback(good, 1); s.store.set_feedback(bad, -1, "The capital of Peru is Lima."); s.store.set_feedback(skip, 1); s.store.set_feedback(other, 1)
        with self.assertRaises(ValueError): s.store.set_feedback(good - 1, 1)                                  # a user message
        with self.assertRaises(ValueError): s.store.set_feedback(good, 5)
        self.assertEqual({m["id"]: m["rating"] for m in s.store.messages(cid) if m["role"] == "assistant"}[good], 1)
        s.knowledge.add("Dark matter", "Unseen mass inferred from rotation curves.", "hypothesis"); s.knowledge.add("Pi", "Pi is about 3.14159.", "fact", "textbook")
        s.docs.add("bio.txt", b"Ribosomes translate messenger RNA into proteins inside every cell of the body.", "bio")
        s.docs.add("r.txt", b"A preprint abstract about transformers and attention in long sequences of tokens.", "research-P1", evidence="preprint")
        s.docs.add("sec.txt", b"My password: hunter2hunter2 should never leave this machine, written in a note.", "bio")
        r = export_finetune(s.conn, d); self.assertEqual(r["counts"]["chat_examples"], 2); self.assertEqual(r["counts"]["rejected_answers"], 1)
        self.assertTrue(any("Only 2" in w for w in r["warnings"])); self.assertGreaterEqual(r["dropped"]["boilerplate"], 1); self.assertGreaterEqual(r["dropped"]["sensitive"], 2)
        with zipfile.ZipFile(d / "exports" / r["file"]) as z:
            n = set(z.namelist()); self.assertTrue({"chat.jsonl", "knowledge.jsonl", "corpus.jsonl", "rejected.jsonl", "manifest.json", "train_lora.py", "README_FINETUNE.md"} <= n)
            lines = lambda f: [json.loads(l) for l in z.read(f).decode().splitlines()]
            chat, kn, corpus = lines("chat.jsonl"), lines("knowledge.jsonl"), lines("corpus.jsonl")
            self.assertEqual({c["source"] for c in chat}, {"thumbs_up", "user_correction"})
            self.assertTrue(any(c["messages"][2]["content"] == "The capital of Peru is Lima." for c in chat)); self.assertFalse(any("Quito" in json.dumps(c) for c in chat))
            self.assertFalse(any("someone@example.com" in json.dumps(c) for c in chat))
            self.assertTrue(any("unverified hypothesis, not established fact" in k["messages"][2]["content"] for k in kn))
            self.assertTrue(any("(source: textbook)" in k["messages"][2]["content"] for k in kn))
            text = " ".join(c["text"] for c in corpus); self.assertIn("Ribosomes", text); self.assertNotIn("preprint abstract", text); self.assertNotIn("hunter2", text)
            self.assertEqual(json.loads(z.read("manifest.json"))["counts"]["corpus_paragraphs"], len(corpus))
        compile((ROOT / "cloud/finetune/train_lora.py").read_text(), "train_lora.py", "exec")                    # the script is at least valid Python
        s2, d2 = self.svc("empty")
        with self.assertRaises(ValueError): export_finetune(s2.conn, d2)
        s.scheduler.enqueue("finetune_export", {"include_research": True}); s.scheduler.tick(now=1)
        self.assertTrue(s.conn.execute("SELECT COUNT(*) FROM notifications WHERE title='Fine-tuning kit ready'").fetchone()[0])

    def test_register_external_model(self):
        s, d = self.svc("ext"); f = self.dir / "noor-ft.gguf"; f.write_bytes(b"GGUF" + b"0" * 100)
        reg = s.models; mid = reg.register_external("noor-ft", f, "Qwen2.5-1.5B", "first fine-tune")
        self.assertTrue(reg.verify(mid)); self.assertEqual(reg.get(mid)["kind"], "gguf"); self.assertEqual(reg.get(mid)["config"]["base_model"], "Qwen2.5-1.5B")
        for bad in ["relative/x.gguf", str(self.dir / "missing.gguf"), str(self.dir / "x.exe")]:
            (self.dir / "x.exe").write_bytes(b"x")
            with self.assertRaises(ValueError): reg.register_external("n", bad)
        reg.prune(keep=0); self.assertTrue(f.exists())                                                       # pruning never deletes your model file
        mid2 = reg.register_external("again", f); f.write_bytes(b"changed"); self.assertFalse(reg.verify(mid2))

    def test_chat_returns_message_id(self):
        s, d = self.svc("id"); r = s.core.respond(s.store.create(), "calculate 2+3"); self.assertEqual(s.store.messages(r["conversation_id"])[-1]["id"], r["message_id"])


class Environment(unittest.TestCase):
    def test_data_paths_from_environment(self):
        with tempfile.TemporaryDirectory() as t:
            env = {**os.environ, "NOORX_DB": f"{t}/x.db", "NOORX_DATA": t}
            out = subprocess.run([sys.executable, "-c", "import sys;sys.path.insert(0,%r);from database.db import DEFAULT_DB;from brain.core.services import Services;"
                                  "s=Services({});print(DEFAULT_DB, s.data_dir)" % str(ROOT)], capture_output=True, text=True, env=env, cwd=t)
            self.assertEqual(out.stdout.split(), [f"{t}/x.db", t], out.stderr[-300:])
            self.assertTrue(Path(t, "x.db").exists())

    def test_frozen_and_policy(self):
        for p in ("migration/bundle.py", "migrate.py", "security/auth.py", "database/backup.py", "main.py"): self.assertTrue(is_frozen(p), p)
        self.assertFalse(is_frozen("compute/hardware.py"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
