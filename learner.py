"""NOOR LEARN (continuous knowledge acquisition). Acquisition only: indexing, embedding, linking, growth tracking.
It does NOT train neural networks (that is a separate, later pipeline)."""
import json
from memory.knowledge.store import tokens
from database.db import get_setting, set_setting


def snapshot(conn):
    c = lambda q: conn.execute(q).fetchone()[0]
    data = {"knowledge_items": c("SELECT COUNT(*) FROM knowledge_items"), "links": c("SELECT COUNT(*) FROM knowledge_links"),
            "documents": c("SELECT COUNT(*) FROM documents"), "chunks": c("SELECT COUNT(*) FROM document_chunks"),
            "research_done": c("SELECT COUNT(*) FROM research_projects WHERE status='done'"),
            "sources": c("SELECT COUNT(*) FROM research_sources")}
    conn.execute("INSERT INTO metrics_snapshots(data) VALUES (?)", (json.dumps(data),))
    conn.commit()
    return data


def history(conn, limit=48):
    rows = conn.execute("SELECT created_at,data FROM metrics_snapshots ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [{"at": r["created_at"], **json.loads(r["data"])} for r in reversed(rows)]


class ContinuousLearner:
    LINK_THRESHOLD = 0.15

    def __init__(self, conn, knowledge):
        self.conn, self.knowledge = conn, knowledge
        self.link_threshold = self.LINK_THRESHOLD

    def run(self):
        out = {"embedded": 0, "auto_links": 0, "items_scanned": 0}
        if self.knowledge.embedder:
            out["embedded"] = self.knowledge.embed_missing()
        last = int(get_setting(self.conn, "learn_last_item_id", "0"))
        rows = self.conn.execute("SELECT id,title,content FROM knowledge_items WHERE id>? ORDER BY id LIMIT 50", (last,)).fetchall()
        for r in rows:
            mine = set(tokens(r["title"] + " " + r["content"]))
            for h in self.knowledge.search(r["title"] + " " + r["content"][:300], limit=5):
                if h["id"] == r["id"]:
                    continue
                theirs = set(tokens(h["title"] + " " + h["content"]))
                u = mine | theirs
                if u and len(mine & theirs) / len(u) >= self.link_threshold:
                    before = self.conn.total_changes
                    self.knowledge.link(r["id"], h["id"], "related_to", origin="auto")
                    out["auto_links"] += 1 if self.conn.total_changes > before else 0
            last = r["id"]; out["items_scanned"] += 1
        set_setting(self.conn, "learn_last_item_id", last)
        snapshot(self.conn)
        self.conn.execute("INSERT INTO events(kind,detail) VALUES ('learning',?)", (json.dumps(out),))
        self.conn.commit()
        return out
