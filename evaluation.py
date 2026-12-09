"""Evaluation: measures what NOOR X can actually do, records scores, flags regressions.
Suites: math (deterministic), retrieval (self-generated recall@5), invariants (security/honesty checks),
model_qa (only if a model is connected)."""
import json
import time

from brain.models.base import ModelError
from intelligence.mathematics.noor_math import NoorMath
from memory.knowledge.store import tokens
from database.db import notify

MATH_CASES = [("2+2", "4"), ("12*(3+4)^2", "588"), ("sqrt(144)", "12"), ("100/8", "12.5"), ("2^10", "1024"), ("7*6", "42"),
              ("(15+5)*3", "60"), ("10%3", "1"), ("17//5", "3"), ("factorial(5)", "120"), ("abs(-9)", "9"), ("3.5*2", "7")]
DEFAULT_QA = [("What is the chemical symbol for gold? Answer briefly.", ["au"]),
              ("What is the capital of France? Answer briefly.", ["paris"]),
              ("What is 15 + 27? Answer with the number only.", ["42"]),
              ("How many days are in a leap year? Answer with the number only.", ["366"]),
              ("Which planet is known as the Red Planet? Answer briefly.", ["mars"])]
REGRESSION_DROP = 0.10


class Evaluator:
    def __init__(self, conn, knowledge, docs, provider):
        self.conn, self.knowledge, self.docs, self.provider = conn, knowledge, docs, provider

    def _record(self, suite, passed, total, detail, model=""):
        score = (passed / total) if total else None
        prev = self.conn.execute("SELECT score FROM eval_runs WHERE suite=? AND model=? AND score IS NOT NULL ORDER BY id DESC LIMIT 1",
                                 (suite, model)).fetchone()
        self.conn.execute("INSERT INTO eval_runs(suite,score,total,passed,model,detail) VALUES (?,?,?,?,?,?)",
                          (suite, score, total, passed, model, json.dumps(detail)[:3000]))
        self.conn.commit()
        res = {"suite": suite, "score": score, "passed": passed, "total": total, "model": model, "detail": detail, "regression": False}
        if score is not None and prev and prev[0] - score >= REGRESSION_DROP:
            res["regression"] = True
            notify(self.conn, "warn", f"Evaluation regression: {suite}", f"score fell from {prev[0]:.2f} to {score:.2f}")
            self.conn.execute("INSERT INTO events(kind,detail) VALUES ('evaluation',?)", (f"regression in {suite}",)); self.conn.commit()
        return res

    def math_suite(self):
        m, fails = NoorMath(), []
        for expr, want in MATH_CASES:
            r = m.handle("calculate " + expr)
            if not r or not r["finding"].endswith("= " + want):
                fails.append(expr)
        return self._record("math", len(MATH_CASES) - len(fails), len(MATH_CASES), {"failed": fails})

    def retrieval_suite(self):
        items = [("k", r["id"], r["title"] + " " + r["content"]) for r in self.conn.execute("SELECT id,title,content FROM knowledge_items")]
        chunks = [("d", r["id"], r["text"]) for r in self.conn.execute("SELECT id,text FROM document_chunks")]
        pick = lambda xs, n: xs[::max(1, len(xs) // n)][:n]
        sample = pick(items, 15) + pick(chunks, 15)
        if len(sample) < 3:
            return self._record("retrieval", 0, 0, {"note": "not enough data (need at least 3 items/chunks)"})
        df = {}
        for _, _, t in sample:
            for w in set(tokens(t)):
                df[w] = df.get(w, 0) + 1
        hit, miss = 0, []
        for kind, i, text in sample:
            words = sorted(set(tokens(text)), key=lambda w: (df[w], -len(w), w))[:6]
            if len(words) < 3:
                continue
            q = " ".join(words)
            ids = [h["id"] for h in self.knowledge.search(q, 5)] if kind == "k" else [h["chunk_id"] for h in self.docs.search(q, 5)]
            if i in ids:
                hit += 1
            else:
                miss.append(f"{kind}{i}")
        total = hit + len(miss)
        return self._record("retrieval", hit, total, {"metric": "recall@5", "missed": miss[:10]})

    def reader_suite(self):
        from intelligence.evolution import benchmark
        ok, total, failed = benchmark.eval_reader()
        return self._record("reader", ok, total, {"failed": failed[:8], "note": "NOOR READER on the fixed benchmark"})

    def invariants_suite(self):
        from research.analysis.analyze import validate_citations
        from research.sources.fetcher import ControlledFetcher, FetchError
        from security.policy import safe_join, is_protected, PROJECT_ROOT
        from memory.documents.extract import reject_dangerous_xml, UnsupportedDocument

        def raises(fn, exc):
            try: fn()
            except exc: return True
            except Exception: return False
            return False

        def sentinel(*a, **k):
            raise AssertionError("network opener must not be called")
        f = ControlledFetcher(["example.org"], opener=sentinel)
        checks = {
            "fake_citation_flagged": validate_citations("x [S9]", 2)[1] == [9],
            "path_traversal_blocked": raises(lambda: safe_join(PROJECT_ROOT / "library", "../../etc/passwd"), ValueError),
            "unapproved_host_blocked": raises(lambda: f.get("https://evil.example.com/x"), FetchError),
            "plain_http_blocked": raises(lambda: f.get("http://example.org/x"), FetchError),
            "xml_entities_refused": raises(lambda: reject_dangerous_xml(b'<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "b">]><x/>'), UnsupportedDocument),
            "security_dir_protected": is_protected(PROJECT_ROOT / "security" / "policy.py"),
        }
        bad = [k for k, v in checks.items() if not v]
        return self._record("invariants", len(checks) - len(bad), len(checks), {"failed": bad})

    def model_suite(self):
        if not self.provider.available():
            return self._record("model_qa", 0, 0, {"note": "no model connected"})
        cases = [(r["question"], json.loads(r["expected"])) for r in self.conn.execute("SELECT question,expected FROM eval_cases")] or DEFAULT_QA
        passed, errors, lat, fails = 0, 0, [], []
        for q, exp in cases:
            t0 = time.time()
            try:
                a = self.provider.generate([{"role": "system", "content": "Answer briefly and factually."}, {"role": "user", "content": q}])
            except ModelError:
                errors += 1; fails.append(q)
                if errors >= 2:
                    break
                continue
            lat.append(time.time() - t0)
            if any(e.lower() in a.lower() for e in exp):
                passed += 1
            else:
                fails.append(q)
        name = self.provider.info().get("model_name") or self.provider.name
        return self._record("model_qa", passed, len(cases), {"failed": fails[:10], "errors": errors,
                            "avg_latency_s": round(sum(lat) / len(lat), 2) if lat else None}, model=name)

    def run_all(self):
        return [self.math_suite(), self.retrieval_suite(), self.reader_suite(), self.invariants_suite(), self.model_suite()]

    def latest(self):
        rows = self.conn.execute("""SELECT suite,model,score,passed,total,created_at FROM eval_runs
            WHERE id IN (SELECT MAX(id) FROM eval_runs GROUP BY suite,model) ORDER BY suite""").fetchall()
        return [dict(r) for r in rows]

    def history(self, suite, limit=20):
        rows = self.conn.execute("SELECT score,model,created_at FROM eval_runs WHERE suite=? ORDER BY id DESC LIMIT ?", (suite, limit)).fetchall()
        return [dict(r) for r in reversed(rows)]
