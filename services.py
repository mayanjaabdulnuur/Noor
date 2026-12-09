"""Builds every NOOR X component around one database connection. The web app and the background worker
each build their own Services (own connection) so threads never share a connection."""
import json
import os
import threading
import time
from pathlib import Path

from database.db import connect, DEFAULT_DB, get_setting
from memory.conversations.store import ConversationStore
from memory.knowledge.store import KnowledgeStore
from memory.documents.store import DocumentStore
from brain.core.noor_core import NoorCore
from brain.core.scheduler import Scheduler
from brain.models.base import provider_from_config, embedder_from_config
from research.sources.fetcher import ControlledFetcher
from research.discovery.engine import ResearchEngine, Planner
from intelligence.learning.learner import ContinuousLearner, snapshot
from intelligence.learning.evaluation import Evaluator
from intelligence.learning.reporting import owner_report
import intelligence.learning.docanalysis as docanalysis
from database.backup import run_backup, mirror
from training.export import export_finetune
from migration.bundle import export_bundle, verify_bundle
from intelligence.evolution.engine import Evolution
from intelligence.evolution.tunables import Tunables
from training.config import ModelConfig
from training.pipeline import train_model
from training.registry import ModelRegistry
from training.semantic import SemanticModel
from database.db import notify

ROOT = Path(__file__).resolve().parent.parent.parent


def load_json(path):
    return json.loads(Path(path).read_text())


class Services:
    def __init__(self, cfg, db_path=None, data_dir=None, provider=None, embedder=None, opener=None, sources_cfg=None):
        self.cfg = cfg
        self.db_path = Path(db_path or DEFAULT_DB)
        self.data_dir = Path(data_dir or os.environ.get("NOORX_DATA") or ROOT)
        self.provider = provider or provider_from_config(cfg)
        self.embedder = embedder if embedder is not None else embedder_from_config(cfg)
        self.opener = opener
        self.sources_cfg = sources_cfg or load_json(ROOT / "configuration" / "sources.json")
        self.conn = connect(self.db_path)
        self.store = ConversationStore(self.conn)
        self.knowledge = KnowledgeStore(self.conn, self.embedder)
        self.docs = DocumentStore(self.conn, self.data_dir / "library")
        if cfg.get("vision", {}).get("enabled"):
            self.docs.vision = lambda data, mime: self.provider.describe_image(data, mime)
        enabled = [s for s in self.sources_cfg["sources"] if s.get("enabled")]
        lim = self.sources_cfg.get("limits", {})
        self.fetcher = ControlledFetcher([s["host"] for s in enabled], self.conn, opener, lim.get("max_bytes", 2_000_000),
                                         lim.get("timeout_seconds", 20), lim.get("max_requests_per_hour", 60))
        self.engine = ResearchEngine(self.conn, self.docs, self.fetcher, [s["id"] for s in enabled], self.provider, self.data_dir / "reports")
        auto = cfg.get("autonomy", {})
        self.planner = Planner(self.conn, auto.get("topic_cooldown_days", 7), auto.get("max_auto_projects_per_day", 3), auto.get("max_followup_topics", 10))
        self.learner = ContinuousLearner(self.conn, self.knowledge)
        self.evaluator = Evaluator(self.conn, self.knowledge, self.docs, self.provider)
        self.tunables = Tunables(self.conn)
        self.evolution = Evolution(self.conn, ROOT, self.data_dir, self.provider, bool(cfg.get("evolution", {}).get("auto_deploy", False)))
        self.models = ModelRegistry(self.conn, self.data_dir / "models")
        self._external_embedder = self.embedder is not None
        self._sem_id = None
        self.refresh_semantic()
        self.apply_tunables()
        self.scheduler = Scheduler(self.conn, self._handlers())
        self.lock = threading.RLock()          # one lock shared by all stores: the web app shares this connection across threads
        self.store.lock = self.knowledge.lock = self.docs.lock = self.lock
        self.core = NoorCore(self.store, self.provider, self.knowledge, self.docs, self.start_research,
                             (docanalysis, self.analyse_document))

    def refresh_semantic(self):
        """Use our own NOOR SEM model for semantic search unless an external embedding model is configured."""
        if self._external_embedder:
            return
        r = self.conn.execute("SELECT id FROM model_versions WHERE kind='semantic' ORDER BY id DESC LIMIT 1").fetchone()
        if not r or r[0] == self._sem_id or not self.models.verify(r[0]):
            return
        m = self.models.get(r[0])
        self.knowledge.embedder = SemanticModel.load(self.models.dir / m["checkpoint_file"])
        self.knowledge.model_label = f"noor-sem-{r[0]}"
        self._sem_id = r[0]

    def refresh(self):
        self.apply_tunables(); self.refresh_semantic()

    def apply_tunables(self):
        self.docs.min_overlap = self.tunables.get("docs.min_overlap")
        self.learner.link_threshold = self.tunables.get("learn.link_threshold")

    # ---- actions ----
    def start_research(self, question, origin="user"):
        with self.lock:
            pid = self.engine.create_project(question, origin)
            self.scheduler.enqueue("research_step", {"project_id": pid}, max_attempts=4)
            self.store.log_event("research", f"project P{pid} queued ({origin}): {question[:80]}")
            return pid

    def analyse_document(self, doc_id, mode="summary"):
        with self.lock:
            cur = self.conn.execute("INSERT INTO document_analyses(doc_id,mode) VALUES (?,?)", (doc_id, mode)); self.conn.commit()
            self.scheduler.enqueue("doc_analyse", {"analysis_id": cur.lastrowid}, max_attempts=2)
            return cur.lastrowid

    def _mirror(self):
        d = self.cfg.get("backup", {}).get("mirror_dir")
        if not d:
            return {}
        try:
            return {"mirrored": mirror([(self.data_dir / "backups", "noorx-*.db"), (self.data_dir / "exports", "noorx-export-*.zip")], d,
                                       self.cfg.get("autonomy", {}).get("backups_to_keep", 7))}
        except (ValueError, OSError) as e:
            notify(self.conn, "warn", "Backup mirror failed", str(e)[:200])
            return {"mirror_error": str(e)[:100]}

    def _handlers(self):
        def research_step(payload, task):
            pid = payload["project_id"]
            try:
                r = self.engine.run_step(pid)
            except Exception as e:
                if task["attempts"] >= task["max_attempts"]:
                    self.engine.mark_failed(pid, e)
                raise
            return {"done": True} if r["done"] else {"requeue_in": 1, "payload": payload}

        def auto_research(payload, task):
            if not self.scheduler.autonomy_enabled():
                return {"skipped": "autonomy disabled"}
            t = self.planner.next_topic()
            if not t:
                return {"skipped": "no topic available (watch-list empty, cooling down, or daily budget used)"}
            self.planner.mark_run(t[0])
            return {"started": self.start_research(t[1], "auto")}

        def backup(payload, task):
            r = run_backup(self.conn, self.data_dir / "backups", keep=self.cfg.get("autonomy", {}).get("backups_to_keep", 7))
            return {**r, **self._mirror()}

        def doc_analyse(payload, task):
            aid = payload["analysis_id"]
            row = self.conn.execute("SELECT doc_id,mode FROM document_analyses WHERE id=?", (aid,)).fetchone()
            if not row:
                return {"skipped": "analysis deleted"}
            try:
                if not self.provider.available():
                    raise RuntimeError("no model connected")
                text = self.docs.text(row["doc_id"], 0, 10**9)["text"]
                r = docanalysis.model_analysis(self.provider, text, row["mode"])
                note = f"\n\n[Model-written from {r['chunks_used']} of {r['total_chunks']} sections of the document; may contain errors.]"
                self.conn.execute("UPDATE document_analyses SET status='done', result=? WHERE id=?", (r["text"] + note, aid))
            except Exception as e:
                self.conn.execute("UPDATE document_analyses SET status='failed', error=? WHERE id=?", (str(e)[:200], aid))
                self.conn.commit()
                if task["attempts"] >= task["max_attempts"]:
                    return {"failed": str(e)[:100]}
                raise
            self.conn.commit()
            return {"done": aid}

        def evolve_test(payload, task):
            pid = payload["proposal_id"]
            rep = self.evolution.test(pid)
            if rep.get("passed") and self.evolution.auto_deploy and self.scheduler.autonomy_enabled():
                self.scheduler.enqueue("evolve_deploy", {"proposal_id": pid}, max_attempts=1)
            return {"passed": rep.get("passed", False)}

        def evolve_deploy(payload, task):
            try:
                return self.evolution.deploy(payload["proposal_id"])
            except (ValueError, RuntimeError) as e:
                notify(self.conn, "error", f"Deployment of P{payload['proposal_id']} failed", str(e)[:200])
                return {"failed": str(e)[:200]}

        def evolve_propose(payload, task):
            try:
                pid = self.evolution.propose_from_finding(payload["finding_id"])
            except (ValueError, RuntimeError) as e:
                notify(self.conn, "warn", "No proposal created", str(e)[:200])
                return {"failed": str(e)[:200]}
            self.scheduler.enqueue("evolve_test", {"proposal_id": pid}, max_attempts=1)
            return {"proposal": pid}

        def train_handler(payload, task):
            cfg = ModelConfig(kind=payload.get("kind", "ngram"), dim=int(payload.get("dim", 128)), order=int(payload.get("order", 3)), vocab_size=int(payload.get("vocab_size", 400)))
            try:
                r = train_model(self.conn, self.data_dir, payload.get("name", "noor"), cfg, payload.get("collections"),
                                bool(payload.get("include_research", False)),
                                lambda x: self.store.log_event("training", json.dumps(x)[:200]))
            except (ValueError, RuntimeError) as e:
                notify(self.conn, "warn", "Training did not run", str(e)[:250])
                return {"failed": str(e)[:200]}
            if payload.get("kind") == "semantic":
                self.refresh_semantic()
                n = self.knowledge.embed_missing()
                notify(self.conn, "info", f"Meaning model NOOR SEM trained (version {r['model_id']})", f"Semantic search is now on; {n} knowledge items indexed.")
                return {"model_id": r["model_id"], "embedded": n}
            notify(self.conn, "info", f"Model trained (version {r['model_id']})", "bits/byte: %s" % r["metrics"].get("bits_per_byte"))
            return {"model_id": r["model_id"], "bits_per_byte": r["metrics"].get("bits_per_byte")}

        def learn(payload, task):
            self.refresh()
            return self.learner.run()

        def export_handler(payload, task):
            r = export_bundle(self.conn, self.data_dir, self.data_dir / "exports", bool(payload.get("include_datasets")))
            ok = verify_bundle(self.data_dir / "exports" / r["file"])["ok"]
            self._mirror()
            notify(self.conn, "info" if ok else "error", "Export ready" if ok else "Export FAILED verification",
                   f"{r['file']} ({r['bytes'] // 1024} KB). Download it from Owner Dashboard -> Migration. It contains your private data.")
            return {**r, "verified": ok}

        def finetune_handler(payload, task):
            r = export_finetune(self.conn, self.data_dir, bool(payload.get("include_research")))
            notify(self.conn, "info", "Fine-tuning kit ready", f"{r['file']}: {r['counts']}. " + " ".join(r["warnings"]))
            return r

        return {"finetune_export": finetune_handler, "export_bundle": export_handler, "evolve_analyse": lambda p, t: self.evolution.analyse(), "evolve_tune": lambda p, t: {"tuned": [(r["param"], r["best"], r["adopted"]) for r in self.evolution.tune()]},
                "evolve_test": evolve_test, "evolve_deploy": evolve_deploy, "evolve_propose": evolve_propose,
                "evolve_rollback": lambda p, t: self.evolution.rollback(p["version_id"]), "train_model": train_handler,
                "doc_analyse": doc_analyse, "research_step": research_step, "auto_research": auto_research, "backup": backup,
                "learn": learn,
                "snapshot": lambda p, t: snapshot(self.conn),
                "evaluate": lambda p, t: {"suites": [(r["suite"], r["score"]) for r in self.evaluator.run_all()]},
                "report": lambda p, t: owner_report(self.conn, self.data_dir / "reports")}

    def close(self):
        self.conn.close()
