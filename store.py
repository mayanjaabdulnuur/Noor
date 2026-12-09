"""Persistent conversation history (part of NOOR MEMORY)."""
import threading


class ConversationStore:
    def __init__(self, conn):
        self.conn = conn
        self.lock = threading.RLock()

    def create(self, title="New conversation") -> int:
        with self.lock:
            cur = self.conn.execute("INSERT INTO conversations(title) VALUES (?)", (title,))
            self.conn.commit()
            return cur.lastrowid

    def exists(self, cid) -> bool:
        with self.lock:
            return self.conn.execute("SELECT 1 FROM conversations WHERE id=?", (cid,)).fetchone() is not None

    def list(self):
        with self.lock:
            rows = self.conn.execute(
                "SELECT id,title,created_at,updated_at FROM conversations ORDER BY updated_at DESC, id DESC"
            ).fetchall()
            return [dict(r) for r in rows]

    def messages(self, cid):
        with self.lock:
            rows = self.conn.execute(
                "SELECT m.id,m.role,m.content,m.module,m.created_at,f.rating FROM messages m "
                "LEFT JOIN message_feedback f ON f.message_id=m.id WHERE m.conversation_id=? ORDER BY m.id",
                (cid,),
            ).fetchall()
            return [dict(r) for r in rows]

    def add_message(self, cid, role, content, module=None) -> int:
        with self.lock:
            cur = self.conn.execute(
                "INSERT INTO messages(conversation_id,role,content,module) VALUES (?,?,?,?)",
                (cid, role, content, module),
            )
            self.conn.execute("UPDATE conversations SET updated_at=datetime('now') WHERE id=?", (cid,))
            self.conn.commit()
            return cur.lastrowid

    def set_feedback(self, message_id, rating, correction=""):
        if rating not in (1, -1):
            raise ValueError("rating must be 1 (good) or -1 (bad)")
        with self.lock:
            row = self.conn.execute("SELECT role FROM messages WHERE id=?", (message_id,)).fetchone()
            if not row or row["role"] != "assistant":
                raise ValueError("feedback can only be given on NOOR X answers")
            self.conn.execute("INSERT OR REPLACE INTO message_feedback(message_id,rating,correction) VALUES (?,?,?)",
                              (message_id, rating, (correction or "").strip()[:4000]))
            self.conn.commit()

    def set_title(self, cid, title):
        with self.lock:
            self.conn.execute("UPDATE conversations SET title=? WHERE id=?", (title[:60], cid))
            self.conn.commit()

    def clear(self, cid):
        with self.lock:
            self.conn.execute("DELETE FROM messages WHERE conversation_id=?", (cid,))
            self.conn.commit()

    def delete(self, cid):
        with self.lock:
            self.conn.execute("DELETE FROM conversations WHERE id=?", (cid,))
            self.conn.commit()

    def log_event(self, kind, detail):
        with self.lock:
            self.conn.execute("INSERT INTO events(kind,detail) VALUES (?,?)", (kind, detail))
            self.conn.commit()

    def recent_events(self, limit=15):
        with self.lock:
            rows = self.conn.execute(
                "SELECT kind,detail,created_at FROM events ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]

    def counts(self):
        with self.lock:
            c = self.conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
            m = self.conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
            return {"conversations": c, "messages": m}
