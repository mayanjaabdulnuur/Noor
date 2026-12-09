"""Owner reports: what happened recently, in plain Markdown, saved to reports/ and announced as a notification."""
import time
from pathlib import Path
from database.db import notify


def owner_report(conn, reports_dir, hours=24):
    d = Path(reports_dir); d.mkdir(parents=True, exist_ok=True)
    win = f"-{hours} hours"
    q = lambda sql, *a: conn.execute(sql, a).fetchone()[0]
    L = [f"# NOOR X owner report ({time.strftime('%Y-%m-%d %H:%M')})", "", f"Window: last {hours} hours", "", "## Activity", ""]
    L += [f"- Tasks completed: {q('SELECT COUNT(*) FROM tasks WHERE status=? AND updated_at >= datetime(?, ?)', 'done', 'now', win)}",
          f"- Tasks failed: {q('SELECT COUNT(*) FROM tasks WHERE status=? AND updated_at >= datetime(?, ?)', 'failed', 'now', win)}",
          f"- Research projects completed: {q('SELECT COUNT(*) FROM research_projects WHERE status=? AND updated_at >= datetime(?, ?)', 'done', 'now', win)}",
          f"- Documents added: {q('SELECT COUNT(*) FROM documents WHERE created_at >= datetime(?, ?)', 'now', win)}",
          f"- Knowledge items added: {q('SELECT COUNT(*) FROM knowledge_items WHERE created_at >= datetime(?, ?)', 'now', win)}",
          f"- Auto-created links: {q('SELECT COUNT(*) FROM knowledge_links WHERE origin=? AND created_at >= datetime(?, ?)', 'auto', 'now', win)}",
          "", "## Evaluation (latest per suite)", ""]
    ev = conn.execute("SELECT suite,model,score,passed,total FROM eval_runs WHERE id IN (SELECT MAX(id) FROM eval_runs GROUP BY suite,model)").fetchall()
    L += [f"- {r['suite']}{' / ' + r['model'] if r['model'] else ''}: " + (f"{r['score']:.2f} ({r['passed']}/{r['total']})" if r["score"] is not None else "not measured")
          for r in ev] or ["- no evaluation has run yet"]
    warns = conn.execute("SELECT title,body FROM notifications WHERE level IN ('warn','error') AND created_at >= datetime('now', ?)", (win,)).fetchall()
    L += ["", "## Warnings and errors", ""] + ([f"- {w['title']}: {w['body']}" for w in warns] or ["- none"])
    blocked = q("SELECT COUNT(*) FROM research_access_log WHERE ok=0 AND note LIKE 'blocked%' AND created_at >= datetime(?, ?)", "now", win)
    made = q("SELECT COUNT(*) FROM research_access_log WHERE ok=1 AND created_at >= datetime(?, ?)", "now", win)
    L += ["", "## Security", "", f"- Internet requests made: {made}", f"- Requests blocked by policy: {blocked}", "", "## Stored knowledge", "",
          f"- Knowledge items: {q('SELECT COUNT(*) FROM knowledge_items')}, documents: {q('SELECT COUNT(*) FROM documents')}, "
          f"research projects: {q('SELECT COUNT(*) FROM research_projects')}"]
    path = d / f"owner-report-{time.strftime('%Y%m%d-%H%M%S')}.md"
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    notify(conn, "info", "Owner report ready", path.name)
    return {"file": path.name}
