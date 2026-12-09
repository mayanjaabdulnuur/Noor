"""NOOR EVOLUTION: analyse own code and results -> propose changes -> test in a sandbox -> (owner approves) -> deploy with
verified snapshot and automatic rollback. It can never change frozen paths (security, configuration, its own gates...)."""
import json
import re
import subprocess
import sys
from pathlib import Path

from brain.models.base import ModelError
from database.db import notify
from intelligence.evolution import gates
from intelligence.evolution.code_analysis import analyse_tree, eval_findings
from intelligence.evolution.tunables import Tunables, run_experiments
from intelligence.evolution.versions import VersionStore
from security.policy import is_frozen

PROPOSE_SYSTEM = ("You improve a small Python project. Reply with ONLY one JSON object: "
                  '{"title": str, "rationale": str, "changes": [{"op": "replace", "path": str, "old": str, "new": str}]}. '
                  "Make the smallest safe change that fixes the issue. 'old' must be copied exactly from the file and occur once. "
                  "Never touch security, configuration, tests, or networking.")


class Evolution:
    def __init__(self, conn, root, data_dir, provider, auto_deploy=False):
        self.conn, self.root, self.data_dir, self.provider = conn, Path(root).resolve(), Path(data_dir), provider
        self.auto_deploy = auto_deploy
        self.versions = VersionStore(conn, self.root, self.data_dir / "versions")
        self.tunables = Tunables(conn)
        (self.data_dir / "sandbox").mkdir(parents=True, exist_ok=True)

    def _event(self, detail):
        self.conn.execute("INSERT INTO events(kind,detail) VALUES ('evolution',?)", (detail[:300],)); self.conn.commit()

    # ---- analysis ----
    def analyse(self):
        found = analyse_tree(self.root) + eval_findings(self.conn)
        new = 0
        for f in found:
            if not self.conn.execute("SELECT 1 FROM evolution_findings WHERE kind=? AND path=? AND detail=? AND status='open'", (f["kind"], f["path"], f["detail"])).fetchone():
                self.conn.execute("INSERT INTO evolution_findings(kind,path,severity,detail) VALUES (?,?,?,?)", (f["kind"], f["path"], f["severity"], f["detail"])); new += 1
        # close findings that no longer apply
        current = {(f["kind"], f["path"], f["detail"]) for f in found}
        for r in self.conn.execute("SELECT id,kind,path,detail FROM evolution_findings WHERE status='open'").fetchall():
            if (r["kind"], r["path"], r["detail"]) not in current:
                self.conn.execute("UPDATE evolution_findings SET status='closed' WHERE id=?", (r["id"],))
        self.conn.commit()
        high = sum(1 for f in found if f["severity"] == "high")
        if high:
            notify(self.conn, "warn", f"Evolution analysis: {high} high-severity finding(s)", "See Owner Dashboard -> Evolution")
        self._event(f"analysis: {len(found)} findings ({new} new, {high} high)")
        return {"findings": len(found), "new": new, "high": high}

    def findings(self, limit=40):
        order = "CASE severity WHEN 'high' THEN 0 WHEN 'medium' THEN 1 ELSE 2 END, id"
        return [dict(r) for r in self.conn.execute(f"SELECT * FROM evolution_findings WHERE status='open' ORDER BY {order} LIMIT ?", (limit,))]

    # ---- proposals ----
    def propose(self, title, rationale, changes, origin="owner", finding_id=None):
        errs = gates.validate_changes(self.root, changes)
        status = "rejected" if errs else "draft"
        report = {"passed": False, "gates": [{"name": "validate changes", "passed": False, "detail": "; ".join(errs)}]} if errs else {}
        cur = self.conn.execute("INSERT INTO evolution_proposals(title,rationale,origin,changes,status,gate_report,finding_id) VALUES (?,?,?,?,?,?,?)",
                                (title[:120], rationale[:500], origin, json.dumps(changes), status, json.dumps(report), finding_id))
        self.conn.commit()
        self._event(f"proposal P{cur.lastrowid} ({origin}) {status}: {title[:60]}")
        return cur.lastrowid

    def proposal(self, pid):
        r = self.conn.execute("SELECT * FROM evolution_proposals WHERE id=?", (pid,)).fetchone()
        if not r:
            return None
        d = dict(r); d["changes"] = json.loads(d["changes"]); d["gate_report"] = json.loads(d["gate_report"] or "{}")
        return d

    def proposals(self, limit=20):
        return [{k: v for k, v in dict(r).items() if k != "changes"} | {"gate_report": json.loads(r["gate_report"] or "{}")}
                for r in self.conn.execute("SELECT * FROM evolution_proposals ORDER BY id DESC LIMIT ?", (limit,))]

    def _set(self, pid, **f):
        sets = ["updated_at=datetime('now')"] + [f"{k}=?" for k in f]
        vals = [json.dumps(v) if k == "gate_report" else v for k, v in f.items()]
        self.conn.execute(f"UPDATE evolution_proposals SET {','.join(sets)} WHERE id=?", vals + [pid]); self.conn.commit()

    def propose_from_finding(self, fid):
        if not self.provider.available():
            raise RuntimeError("no model connected: model-written proposals need one (you can write proposals yourself)")
        f = self.conn.execute("SELECT * FROM evolution_findings WHERE id=?", (fid,)).fetchone()
        if not f or not f["path"] or is_frozen(f["path"]):
            raise ValueError("this finding has no editable file (frozen files are owner-only)")
        src = (self.root / f["path"]).read_text(encoding="utf-8")
        m = re.search(r"line (\d+)", f["detail"]); ln = int(m.group(1)) if m else 1
        lines = src.splitlines(); lo = max(0, ln - 40)
        excerpt = "\n".join(lines[lo:ln + 40])[:6000]
        try:
            out = self.provider.generate([{"role": "system", "content": PROPOSE_SYSTEM},
                                          {"role": "user", "content": f"File: {f['path']}\nIssue: {f['detail']}\n\nCode excerpt:\n{excerpt}"}])
        except ModelError as e:
            raise RuntimeError(f"model failed: {e}")
        m = re.search(r"\{.*\}", out, re.S)
        try:
            obj = json.loads(m.group(0)) if m else {}
        except ValueError:
            obj = {}
        if not isinstance(obj.get("changes"), list):
            raise ValueError("the model did not return a usable proposal (small models often can't); nothing was changed")
        return self.propose(str(obj.get("title", f["detail"]))[:120], str(obj.get("rationale", ""))[:500], obj["changes"], "model", fid)

    # ---- testing ----
    def test(self, pid, test_args=None):
        p = self.proposal(pid)
        if not p or p["status"] in ("deployed", "rejected_by_owner"):
            raise ValueError("proposal cannot be tested in its current state")
        self._set(pid, status="testing")
        report = gates.run_gates(self.root, p["changes"], self.data_dir / "sandbox", test_args)
        ok = report.get("passed", False)
        self._set(pid, status="ready" if ok else "rejected", gate_report=report)
        failed = [g["name"] for g in report["gates"] if not g["passed"]]
        notify(self.conn, "info" if ok else "warn", f"Proposal P{pid} {'passed all gates' if ok else 'rejected'}: {p['title'][:50]}",
               ("Ready for your approval." if ok else "Failed: " + ", ".join(failed)))
        self._event(f"proposal P{pid} {'ready' if ok else 'rejected'}")
        return report

    def reject(self, pid):
        self._set(pid, status="rejected_by_owner"); self._event(f"proposal P{pid} rejected by owner")

    # ---- deployment ----
    def deploy(self, pid, smoke=True):
        p = self.proposal(pid)
        if not p or p["status"] != "ready":
            raise ValueError("only proposals that passed all gates can be deployed")
        stale = [rel for rel, h in p["gate_report"].get("base_hashes", {}).items()
                 if (gates.sha((self.root / rel).read_bytes()) if (self.root / rel).exists() else None) != h]
        if stale:
            self._set(pid, status="rejected"); raise ValueError("files changed since testing (" + ", ".join(stale) + "); re-test the proposal")
        vid = self.versions.snapshot(f"before P{pid}", p["title"])
        if not self.versions.get(vid)["verified"]:
            raise RuntimeError("could not create a verified recovery snapshot; deployment cancelled")
        self._set(pid, version_id=vid)
        new_paths = p["gate_report"].get("new_paths", [])
        try:
            for rel, (old, new) in gates.compute_new_files(self.root, p["changes"]).items():
                f = self.root / rel; f.parent.mkdir(parents=True, exist_ok=True); f.write_text(new, encoding="utf-8")
            if smoke:
                self._smoke(None)
        except Exception as e:
            self.versions.restore(vid, remove_paths=new_paths)
            self._set(pid, status="rolled_back")
            notify(self.conn, "error", f"Proposal P{pid} rolled back automatically", str(e)[:200]); self._event(f"proposal P{pid} rolled back: {e}")
            raise RuntimeError(f"deployment failed and was rolled back: {e}")
        self._set(pid, status="deployed")
        notify(self.conn, "info", f"Proposal P{pid} deployed: {p['title'][:50]}", f"Restart NOOR X to load it. Recovery snapshot: version {vid}.")
        self._event(f"proposal P{pid} deployed (snapshot {vid})")
        return {"deployed": pid, "snapshot": vid, "restart_required": True}

    def _smoke(self, _):
        r = subprocess.run([sys.executable, "-m", "compileall", "-q", str(self.root / "brain"), str(self.root / "intelligence"),
                            str(self.root / "memory"), str(self.root / "interface"), str(self.root / "research"), str(self.root / "training")],
                           capture_output=True, text=True, timeout=120)
        if r.returncode != 0:
            raise RuntimeError("compile check failed after applying: " + (r.stdout + r.stderr)[-200:])
        r = subprocess.run([sys.executable, "-c", "import brain.core.services, intelligence.evolution.benchmark"], cwd=str(self.root),
                           capture_output=True, text=True, timeout=120, env={"PATH": "/usr/bin:/bin:/usr/local/bin", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(self.root)})
        if r.returncode != 0:
            raise RuntimeError("import check failed after applying: " + r.stderr[-200:])

    def rollback(self, vid):
        added = []
        for r in self.conn.execute("SELECT gate_report FROM evolution_proposals WHERE status='deployed' AND version_id>=?", (vid,)):
            added += json.loads(r["gate_report"] or "{}").get("new_paths", [])
        res = self.versions.restore(vid, remove_paths=added)
        self.conn.execute("UPDATE evolution_proposals SET status='rolled_back' WHERE status='deployed' AND version_id>=?", (vid,))
        self.conn.commit()
        notify(self.conn, "warn", f"Code rolled back to version {vid}", "Restart NOOR X to load it.")
        self._event(f"rolled back to version {vid}")
        return {**res, "restart_required": True}

    # ---- self-tuning ----
    def tune(self):
        res = run_experiments(self.conn, self.tunables)
        self._event("tuning: " + ", ".join(f"{r['param']} {r['current']}->{r['best']}{' (adopted)' if r['adopted'] else ''}" for r in res))
        return res

    def experiments(self, limit=20):
        return [dict(r) for r in self.conn.execute("SELECT param,value,score,baseline,adopted,created_at FROM evolution_experiments ORDER BY id DESC LIMIT ?", (limit,))]
