"""Version history of NOOR X's own source code: verified snapshots and rollback (recovery mechanism)."""
import hashlib
import io
import json
import time
import zipfile
from pathlib import Path

from security.policy import is_data_path

KEEP_SUFFIX = {".py", ".js", ".css", ".html", ".md", ".json", ".txt", ".sh"}


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def tracked_files(root):
    root = Path(root)
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix in KEEP_SUFFIX:
            rel = p.relative_to(root)
            if not is_data_path(rel.as_posix()) and rel.as_posix() != "configuration/local.json":
                yield rel.as_posix(), p


class VersionStore:
    def __init__(self, conn, root, versions_dir):
        self.conn, self.root = conn, Path(root)
        self.dir = Path(versions_dir); self.dir.mkdir(parents=True, exist_ok=True)

    def snapshot(self, label, reason=""):
        manifest, buf = {}, io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for rel, p in tracked_files(self.root):
                data = p.read_bytes(); manifest[rel] = sha_bytes(data); z.writestr(rel, data)
            z.writestr("MANIFEST.json", json.dumps(manifest, sort_keys=True))
        raw = buf.getvalue()
        name = f"code-{time.strftime('%Y%m%d-%H%M%S')}-{sha_bytes(raw)[:8]}.zip"
        (self.dir / name).write_bytes(raw)
        cur = self.conn.execute("INSERT INTO code_versions(label,file,sha256,file_count,reason) VALUES (?,?,?,?,?)",
                                (label[:80], name, sha_bytes(raw), len(manifest), reason[:200]))
        self.conn.commit()
        vid = cur.lastrowid
        ok = self.verify(vid)
        self.conn.execute("UPDATE code_versions SET verified=? WHERE id=?", (1 if ok else 0, vid)); self.conn.commit()
        return vid

    def get(self, vid):
        r = self.conn.execute("SELECT * FROM code_versions WHERE id=?", (vid,)).fetchone()
        return dict(r) if r else None

    def verify(self, vid):
        """Recovery validation: the archive must match its recorded hash and every file must match the manifest."""
        v = self.get(vid)
        f = self.dir / v["file"] if v else None
        if not v or not f.exists():
            return False
        raw = f.read_bytes()
        if sha_bytes(raw) != v["sha256"]:
            return False
        try:
            with zipfile.ZipFile(io.BytesIO(raw)) as z:
                manifest = json.loads(z.read("MANIFEST.json"))
                return all(sha_bytes(z.read(rel)) == h for rel, h in manifest.items())
        except (zipfile.BadZipFile, KeyError, ValueError):
            return False

    def restore(self, vid, remove_paths=()):
        """Put the code back to a snapshot. A safety snapshot of the current state is taken first."""
        if not self.verify(vid):
            raise RuntimeError("snapshot failed verification; refusing to restore from it")
        v = self.get(vid)
        safety = self.snapshot("pre-rollback safety", f"state before restoring version {vid}")
        with zipfile.ZipFile(self.dir / v["file"]) as z:
            manifest = json.loads(z.read("MANIFEST.json"))
            for rel, h in manifest.items():
                target = (self.root / rel).resolve()
                if self.root.resolve() not in target.parents:
                    raise RuntimeError("unsafe path in snapshot")
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists() or sha_bytes(target.read_bytes()) != h:
                    target.write_bytes(z.read(rel))
        for rel in remove_paths:
            if rel not in manifest:
                t = (self.root / rel).resolve()
                if self.root.resolve() in t.parents and t.exists():
                    t.unlink()
        return {"restored": vid, "safety_snapshot": safety}

    def list(self, limit=20):
        return [dict(r) for r in self.conn.execute("SELECT id,label,file,file_count,reason,verified,created_at FROM code_versions ORDER BY id DESC LIMIT ?", (limit,))]

    def prune(self, keep=15):
        rows = self.conn.execute("SELECT id,file FROM code_versions ORDER BY id DESC").fetchall()[keep:]
        for r in rows:
            (self.dir / r["file"]).unlink(missing_ok=True)
            self.conn.execute("DELETE FROM code_versions WHERE id=?", (r["id"],))
        self.conn.commit()
