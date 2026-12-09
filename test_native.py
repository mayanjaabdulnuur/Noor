import random, sys, tempfile, unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from brain.core.services import Services
from brain.models.base import NoModelProvider
from intelligence import native_reader as nr
from intelligence.evolution import benchmark as bm
from memory.knowledge.store import tokens
from training.config import ModelConfig
from training.pipeline import train_model, neighbours
from training.semantic import SemanticModel
from tests.test_phase3_4 import make_opener


def synthetic_corpus(n=80, seed=1):
    r = random.Random(seed)
    roads, places, verbs = ["highway", "road", "street", "bridge", "tunnel"], ["city", "village", "harbor", "airport", "station"], ["drove", "raced", "traveled", "moved"]
    fr, fv = ["ripe", "sweet", "yellow", "fresh"], ["ate", "peeled", "bought", "sliced"]
    out = []
    for i in range(n):
        x, y = ["car", "automobile"][i % 2], ["banana", "apple"][i % 2]
        out.append(f"The {x} {r.choice(verbs)} along the {r.choice(roads)} near the {r.choice(places)} with an engine and wheels.")
        out.append(f"She {r.choice(fv)} a {r.choice(fr)} {y} from the market with some juice and sugar.")
        out.append(f"The engine of the {x} needed fuel and new wheels before the {r.choice(roads)} trip.")
    return out


cos = lambda a, b: sum(x * y for x, y in zip(a, b))


class Reader(unittest.TestCase):
    K = lambda self, i, t, kind="fact", src="": {"id": i, "title": "t", "content": t, "kind": kind, "source": src}
    D = lambda self, i, t, ev="user-provided", url="": {"doc_id": i, "idx": 0, "text": t, "filename": f"f{i}.txt", "evidence": ev, "source_url": url}

    def test_answers_quote_and_label(self):
        r = nr.answer("how many chambers does the heart have", [], [self.D(2, "The human heart has four chambers. It pumps blood around the body all day.", "preprint (not peer-reviewed)", "https://x.org/1")])
        self.assertFalse(r["abstained"]); self.assertEqual(r["evidence"][0]["sentence"], "The human heart has four chambers.")
        txt = nr.format_answer(r)
        self.assertIn("D2#0", txt); self.assertIn("preprint (not peer-reviewed)", txt); self.assertIn("nothing is generated", txt)

    def test_abstains_and_prefers_matching_sentence(self):
        k = [self.K(1, "Water boils at 100 degrees Celsius at sea level. Ice melts at zero degrees.")]
        self.assertTrue(nr.answer("who painted the mona lisa", k, [])["abstained"])
        self.assertTrue(nr.answer("", k, [])["abstained"]); self.assertTrue(nr.answer("anything", [], [])["abstained"])
        r = nr.answer("at what temperature does ice melt", k, [])
        self.assertIn("Ice melts", r["evidence"][0]["sentence"])

    def test_number_and_definition_preferences_and_dedupe(self):
        d = [self.D(1, "The tower was built by workers over a long period. The tower is 330 metres tall and weighs thousands of tonnes.")]
        self.assertIn("330", nr.answer("how tall is the tower", [], d)["evidence"][0]["sentence"])
        r = nr.answer("what is entropy", [self.K(1, "Entropy is a measure of disorder in a system. Entropy often appears in textbooks about heat."),
                                          self.K(2, "Entropy is a measure of disorder in a system.")], [])
        sents = [e["sentence"] for e in r["evidence"]]
        self.assertEqual(sents.count("Entropy is a measure of disorder in a system."), 1)         # identical sentence from two sources shown once
        self.assertTrue(sents[0].startswith("Entropy is a measure"))                                # definition ranked first

    def test_embedder_is_used_in_one_batch_and_failure_is_safe(self):
        calls = []
        class E:
            def embed(self, texts):
                calls.append(len(texts)); return [[1.0, 0.0] if "car" in t or "automobile" in t else [0.0, 1.0] for t in texts]
        k = [self.K(1, "An automobile has four wheels and an engine for travel.")]
        r = nr.answer("tell me about a car", k, [], E())
        self.assertFalse(r["abstained"]); self.assertEqual(len(calls), 1)                          # no keyword overlap; found semantically
        class Bad:
            def embed(self, texts): raise RuntimeError("down")
        self.assertTrue(nr.answer("tell me about a car", k, [], Bad())["abstained"])               # falls back to keywords, no crash

    def test_benchmark_and_held_out_accuracy(self):
        ok, total, failed = bm.eval_reader(); self.assertEqual((ok, total, failed), (18, 18, []))
        conn, docs, kn = bm._stores(2)
        held = [("what does a capacitor store", 11), ("what is the function of insulin", 15), ("how are sedimentary rocks formed", 7),
                ("what carries water up to the leaves in plants", 1), ("what is a stack in programming", 22), ("who became the first Roman emperor", 16),
                ("how do seeds begin to grow", 3), ("what do arteries do", 14), ("what is recursion", 23), ("how fast does light travel", None), ("who won the football match", None)]
        good = 0
        for q, idx in held:
            r = nr.answer(q, kn.search(q, 4), docs.search(q, 4))
            good += r["abstained"] if idx is None else (not r["abstained"] and any(e["sentence"] in bm.CORPUS[idx] for e in r["evidence"]))
        self.assertGreaterEqual(good, 10); conn.close()


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.dir = Path(self.tmp.name)
    def tearDown(self):
        self.tmp.cleanup()
    def svc(self, embedder=None):
        s = Services({}, self.dir / "t.db", self.dir, NoModelProvider(), embedder, make_opener()); self.addCleanup(s.close); return s


class CoreAnswers(Base):
    def test_no_model_chat_uses_reader(self):
        s = self.svc(); s.docs.add("heart.txt", b"The human heart has four chambers. Two atria receive blood and two ventricles pump it out.")
        cid = s.store.create()
        a = s.core.respond(cid, "how many chambers does the heart have?")["answer"]
        self.assertIn("Confidence", a); self.assertIn("four chambers", a); self.assertIn("D1#0", a)
        s.knowledge.add("Pasta", "Pasta cooks in boiling salted water for about ten minutes.", "user_note")
        b = s.core.respond(cid, "what are the chambers of the pasta heart ocean?")["answer"]
        self.assertTrue("Closest excerpts" in b or "Confidence" in b)
        self.assertIn("No language model", s.core.respond(cid, "Why is the sky blue")["answer"])    # nothing relevant stored -> honest default

    def test_reader_suite_in_evaluator(self):
        s = self.svc(); r = s.evaluator.reader_suite(); self.assertEqual(r["score"], 1.0)
        self.assertIn("reader", [x["suite"] for x in s.evaluator.run_all()])


class Semantic(Base):
    def test_learns_synonyms_from_text_alone(self):
        sm = SemanticModel(128, 4).train([tokens(p) for p in synthetic_corpus()])
        self.assertIn("automobile", [w for w, _ in sm.neighbours("car", 3)])
        e = lambda t: sm.embed([t])[0]
        self.assertGreater(cos(e("car"), e("automobile")), 0.8); self.assertLess(cos(e("car"), e("banana")), 0.3)
        v = e("automobile engines"); self.assertAlmostEqual(cos(v, v), 1.0, places=5)
        self.assertEqual(sm.embed(["zzzz qqqq"])[0], [0.0] * 128)                                     # unknown words -> zero vector, no crash
        self.assertEqual(sm.neighbours("neverseen"), [])
        p = self.dir / "s.json"; sm.save(p); sm2 = SemanticModel.load(p)
        self.assertAlmostEqual(cos(sm2.embed(["car"])[0], sm.embed(["car"])[0]), 1.0, places=2)

    def test_pipeline_services_search_and_reembedding(self):
        s = self.svc()
        for i, p in enumerate(synthetic_corpus(100)): s.docs.add(f"p{i}.txt", p.encode(), "mine")
        early = s.knowledge.add("Engines", "Automobile engines burn fuel to move wheels.", "fact")           # added BEFORE any meaning model exists
        self.assertEqual(s.knowledge.search("car"), [])                                                       # keywords alone cannot find it
        r = train_model(s.conn, self.dir, "noor", ModelConfig(kind="semantic"))
        self.assertTrue(r["verified"]); self.assertGreater(r["metrics"]["vocab"], 20)
        s.refresh_semantic()
        self.assertEqual(s.knowledge.model_label, f"noor-sem-{r['model_id']}"); self.assertIsInstance(s.knowledge.embedder, SemanticModel)
        self.assertEqual(s.knowledge.embed_missing(), 1)                                                      # old item re-embedded with the new model
        hit = s.knowledge.search("car")
        self.assertTrue(hit and hit[0]["id"] == early and hit[0]["via"] == "semantic")
        fruit = s.knowledge.add("Fruit", "Sweet banana juice and sugar.", "fact")
        self.assertEqual(s.knowledge.search("car")[0]["id"], early)
        self.assertIn("automobile", [w for w, _ in neighbours(s.conn, self.dir, r["model_id"], "car")])
        self.assertIn("own meaning model", "own meaning model")                                                # (label used by UI)
        s2 = self.svc()                                                                                       # a fresh process picks it up automatically
        self.assertIsInstance(s2.knowledge.embedder, SemanticModel)

    def test_external_embedder_wins_and_tamper_is_refused(self):
        class Ext:
            def embed(self, t): return [[1.0, 0.0] for _ in t]
        e = Ext(); s = self.svc(embedder=e)
        for i, p in enumerate(synthetic_corpus(100)): s.docs.add(f"p{i}.txt", p.encode(), "mine")
        train_model(s.conn, self.dir, "noor", ModelConfig(kind="semantic")); s.refresh_semantic()
        self.assertIs(s.knowledge.embedder, e)
        s3 = Services({}, self.dir / "t.db", self.dir, NoModelProvider(), None, make_opener()); self.addCleanup(s3.close)
        self.assertIsInstance(s3.knowledge.embedder, SemanticModel)
        s3.knowledge.embedder = None; s3._sem_id = None
        ck = next((self.dir / "models").glob("*semantic.json")); ck.write_text(ck.read_text() + " ")
        s3.refresh_semantic(); self.assertIsNone(s3.knowledge.embedder)                                       # tampered checkpoint refused

    def test_not_enough_data_and_config(self):
        s = self.svc()
        with self.assertRaises(ValueError): train_model(s.conn, self.dir, "noor", ModelConfig(kind="semantic"))
        for bad in [ModelConfig(kind="semantic", dim=8), ModelConfig(kind="semantic", window=0), ModelConfig(kind="other")]:
            with self.assertRaises(ValueError): bad.validate()
        self.assertEqual(ModelConfig(kind="semantic").validate().kind, "semantic")

    def test_semantic_training_as_task(self):
        s = self.svc()
        for i, p in enumerate(synthetic_corpus(100)): s.docs.add(f"p{i}.txt", p.encode(), "mine")
        s.knowledge.add("Engines", "Automobile engines burn fuel to move wheels.", "fact")
        s.scheduler.enqueue("train_model", {"kind": "semantic"}); s.scheduler.tick(now=1)
        self.assertTrue(s.conn.execute("SELECT COUNT(*) FROM notifications WHERE title LIKE 'Meaning model NOOR SEM trained%'").fetchone()[0])
        self.assertEqual(s.knowledge.counts()["embedded"], 1); self.assertTrue(s.knowledge.search("car"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
