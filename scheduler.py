"""Resumable task queue + scheduler. All state lives in SQLite, so a killed app (Android!) resumes cleanly.
Self-initiated work (schedules that require autonomy) only happens when the owner has enabled autonomy."""
import json
import threading
import time
import traceback

from database.db import get_setting, notify

DEFAULT_SCHEDULES = [
    # name, kind, interval_seconds, requires_autonomy
    ("backup", "backup", 86400, 0),
    ("snapshot", "snapshot", 3600, 0),
    ("learn", "learn", 3600, 1),
    ("evaluate", "evaluate", 86400, 1),
    ("auto_research", "auto_research", 21600, 1),
    ("owner_report", "report", 86400, 1),
    ("evolve_analyse", "evolve_analyse", 604800, 1),
    ("evolve_tune", "evolve_tune", 604800, 1),
]


class Scheduler:
    def __init__(self, conn, handlers, backoff=30):
        self.conn, self.handlers, self.backoff = conn, handlers, backoff

    def autonomy_enabled(self):
        return get_setting(self.conn, "autonomy_enabled", "0") == "1"

    def enqueue(self, kind, payload=None, run_after=0.0, max_attempts=3, schedule_id=None):
        cur = self.conn.execute("INSERT INTO tasks(kind,payload,run_after,max_attempts,schedule_id) VALUES (?,?,?,?,?)",
                                (kind, json.dumps(payload or {}), run_after, max_attempts, schedule_id))
        self.conn.commit()
        return cur.lastrowid

    def ensure_schedules(self, now=None):
        now = time.time() if now is None else now
        for name, kind, interval, req in DEFAULT_SCHEDULES:
            self.conn.execute("INSERT OR IGNORE INTO schedules(name,kind,interval_seconds,next_run,requires_autonomy) VALUES (?,?,?,?,?)",
                              (name, kind, interval, now + 120, req))
        self.conn.commit()

    def recover(self):
        """After a restart/crash: tasks left 'running' go back to pending (or fail if they keep crashing)."""
        rows = self.conn.execute("SELECT id,attempts,max_attempts FROM tasks WHERE status='running'").fetchall()
        for r in rows:
            st = "failed" if r["attempts"] >= r["max_attempts"] else "pending"
            self.conn.execute("UPDATE tasks SET status=?, error=COALESCE(error,'') || ' [interrupted by restart]' WHERE id=?", (st, r["id"]))
        self.conn.commit()
        return len(rows)

    def enqueue_due(self, now):
        auto = self.autonomy_enabled()
        n = 0
        for s in self.conn.execute("SELECT * FROM schedules WHERE enabled=1 AND next_run<=?", (now,)).fetchall():
            if s["requires_autonomy"] and not auto:
                continue
            busy = self.conn.execute("SELECT 1 FROM tasks WHERE schedule_id=? AND status IN ('pending','running')", (s["id"],)).fetchone()
            if not busy:
                self.enqueue(s["kind"], json.loads(s["payload"]), 0, schedule_id=s["id"]); n += 1
            # one catch-up run after downtime, then continue at the normal interval (no flood)
            self.conn.execute("UPDATE schedules SET next_run=?, last_run=? WHERE id=?", (now + s["interval_seconds"], now, s["id"]))
        self.conn.commit()
        return n

    def run_one(self, now):
        row = self.conn.execute("SELECT * FROM tasks WHERE status='pending' AND run_after<=? ORDER BY run_after,id LIMIT 1", (now,)).fetchone()
        if not row:
            return False
        cur = self.conn.execute("UPDATE tasks SET status='running', attempts=attempts+1, updated_at=datetime('now') WHERE id=? AND status='pending'", (row["id"],))
        self.conn.commit()
        if cur.rowcount != 1:
            return True
        task = dict(row); task["attempts"] += 1
        handler = self.handlers.get(task["kind"])
        if not handler:          # unknown kind can never succeed: fail at once, no retries
            msg = f"no handler for task kind '{task['kind']}'"
            self.conn.execute("UPDATE tasks SET status='failed', error=?, updated_at=datetime('now') WHERE id=?", (msg, task["id"]))
            notify(self.conn, "error", f"Task failed: {task['kind']}", msg)
            self.conn.commit()
            return True
        try:
            res = handler(json.loads(task["payload"]), task) or {}
            if res.get("requeue_in") is not None:      # multi-step work: continue later, attempts reset
                self.conn.execute("UPDATE tasks SET status='pending', run_after=?, payload=?, attempts=0, error=NULL, updated_at=datetime('now') WHERE id=?",
                                  (now + res["requeue_in"], json.dumps(res.get("payload", {})), task["id"]))
            else:
                self.conn.execute("UPDATE tasks SET status='done', result=?, error=NULL, updated_at=datetime('now') WHERE id=?",
                                  (json.dumps(res)[:2000], task["id"]))
        except Exception as e:
            msg = f"{type(e).__name__}: {e}"[:300]
            if task["attempts"] >= task["max_attempts"]:
                self.conn.execute("UPDATE tasks SET status='failed', error=?, updated_at=datetime('now') WHERE id=?", (msg, task["id"]))
                notify(self.conn, "error", f"Task failed: {task['kind']}", msg)
            else:
                delay = self.backoff * (2 ** (task["attempts"] - 1))
                self.conn.execute("UPDATE tasks SET status='pending', run_after=?, error=?, updated_at=datetime('now') WHERE id=?",
                                  (now + delay, msg, task["id"]))
        self.conn.commit()
        return True

    def tick(self, now=None):
        now = now if now is not None else time.time()
        self.enqueue_due(now)
        return self.run_one(now)

    def counts(self):
        return {r[0]: r[1] for r in self.conn.execute("SELECT status,COUNT(*) FROM tasks GROUP BY status")}

    def recent(self, limit=15):
        return [dict(r) for r in self.conn.execute(
            "SELECT id,kind,status,attempts,error,updated_at FROM tasks ORDER BY id DESC LIMIT ?", (limit,))]


class Worker(threading.Thread):
    """Background thread. Uses its OWN database connection (made by make_scheduler)."""
    def __init__(self, make_scheduler, poll=5):
        super().__init__(daemon=True, name="noorx-worker")
        self.make_scheduler, self.poll = make_scheduler, poll
        self.stop_event = threading.Event()
        self.last_tick = None; self.last_error = None

    def run(self):
        try:
            sch = self.make_scheduler()
            sch.recover(); sch.ensure_schedules()
        except Exception as e:
            self.last_error = f"startup: {e}"; return
        while not self.stop_event.is_set():
            try:
                busy = sch.tick()
                self.last_tick = time.time()
            except Exception:
                self.last_error = traceback.format_exc()[-300:]; busy = False
            self.stop_event.wait(0.2 if busy else self.poll)

    def stop(self):
        self.stop_event.set()
