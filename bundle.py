"""Portable export/import of a whole NOOR X: database + library files + reports + trained models, in one verified zip.
Never included: access tokens/sessions (a new server sets its own), configuration/local.json (may hold API keys),
code snapshots, backups. Import is refused for unverified, tampered or newer-schema bundles."""
import hashlib
import json
import os
import shutil
import sqlite3
import tempfile
import time
import zipfile
from pathlib import Path, PurePosixPath

from database.db import SCHEMA_VERSION, connect
from security.policy import safe_join

FORMAT = 1
FILE_DIRS = ("library", "reports", "models")
OPTIONAL_DIRS = ("datasets",)
META = ("noorx.db", "manifest.json", "README.txt")
COUNT_TABLES = ("conversations", "messages", "knowledge_items", "knowledge_links", "documents", "document_chunks",
                "research_projects", "research_sources", "model_versions", "eval_runs")
MAX_TOTAL = 8 * 1024 ** 3


def _sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def _sha_stream(fobj):
    h = hashlib.sha256()
    for c in iter(lambda: fobj.read(1 << 20), b""):
        h.update(c)
    return h.hexdigest()


def export_bundle(conn, data_dir, out_dir, include_datasets=False):
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dirs = FILE_DIRS + (OPTIONAL_DIRS if include_datasets else ())
    with tempfile.TemporaryDirectory() as td:
        dbcopy = Path(td) / "noorx.db"
        dest = sqlite3.connect(str(dbcopy))
        try:
            conn.backup(dest)
            if dest.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise RuntimeError("database failed its integrity check; export cancelled")
            dest.execute("DELETE FROM sessions"); dest.execute("DELETE FROM settings WHERE key LIKE 'auth:%'"); dest.commit()
            dest.execute("VACUUM")
            counts = {t: dest.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in COUNT_TABLES}
            version = dest.execute("PRAGMA user_version").fetchone()[0]
            external = [r[0] for r in dest.execute("SELECT name FROM model_versions WHERE checkpoint_file LIKE '/%'")]
        finally:
            dest.close()
        entries, files = [], {}
        for d in dirs:
            base = data_dir / d
            if base.exists():
                for p in sorted(base.rglob("*")):
                    if p.is_file() and not p.name.startswith("."):
                        rel = p.relative_to(data_dir).as_posix()
                        entries.append((rel, p)); files[rel] = _sha_file(p)
        manifest = {"format": FORMAT, "app": "NOOR X", "created_at": time.strftime("%Y-%m-%d %H:%M:%S"), "schema_version": version,
                    "counts": counts, "db_sha256": _sha_file(dbcopy), "files": files, "external_models_not_included": external,
                    "includes_datasets": include_datasets}
        readme = ("NOOR X export bundle.\nIt contains your PRIVATE data (conversations, documents, knowledge). Store it safely.\n"
                  "Restore on a fresh install with:  python migrate.py import <this file>\nAccess tokens are not included; set new ones with python main.py --set-token owner\n")
        name = out_dir / f"noorx-export-{time.strftime('%Y%m%d-%H%M%S')}.zip"
        n = 1
        while name.exists():
            name = out_dir / f"noorx-export-{time.strftime('%Y%m%d-%H%M%S')}-{n}.zip"; n += 1
        tmp = name.with_suffix(".part")
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
            z.write(dbcopy, "noorx.db")
            for rel, p in entries:
                z.write(p, rel)
            z.writestr("manifest.json", json.dumps(manifest, indent=2)); z.writestr("README.txt", readme)
        os.replace(tmp, name)
    return {"file": name.name, "bytes": name.stat().st_size, "sha256": _sha_file(name), "counts": counts, "files": len(files),
            "external_models_not_included": external}


def verify_bundle(path):
    problems, manifest = [], None
    try:
        with zipfile.ZipFile(path) as z:
            infos = z.infolist()
            if sum(i.file_size for i in infos) > MAX_TOTAL:
                return {"ok": False, "problems": ["bundle too large"], "manifest": None}
            names = set()
            for i in infos:
                p = PurePosixPath(i.filename)
                if p.is_absolute() or ".." in p.parts or not p.parts or (len(p.parts) == 1 and i.filename not in META) or \
                        (len(p.parts) > 1 and p.parts[0] not in FILE_DIRS + OPTIONAL_DIRS):
                    problems.append(f"unsafe or unexpected entry: {i.filename}")
                names.add(i.filename)
            if problems:
                return {"ok": False, "problems": problems, "manifest": None}
            if "manifest.json" not in names or "noorx.db" not in names:
                return {"ok": False, "problems": ["not a NOOR X bundle (manifest or database missing)"], "manifest": None}
            manifest = json.loads(z.read("manifest.json"))
            if manifest.get("format") != FORMAT:
                problems.append(f"unsupported bundle format {manifest.get('format')}")
            if manifest.get("schema_version", 0) > SCHEMA_VERSION:
                problems.append("this bundle was made by a newer NOOR X; update NOOR X first")
            with z.open("noorx.db") as f:
                if _sha_stream(f) != manifest.get("db_sha256"):
                    problems.append("database hash mismatch (bundle damaged or tampered)")
            listed = set(manifest.get("files", {})) | set(META)
            for extra in sorted(names - listed):
                problems.append(f"file not in manifest: {extra}")
            for rel, h in manifest.get("files", {}).items():
                if rel not in names:
                    problems.append(f"missing file: {rel}")
                else:
                    with z.open(rel) as f:
                        if _sha_stream(f) != h:
                            problems.append(f"hash mismatch: {rel}")
            if not problems:
                with tempfile.TemporaryDirectory() as td:
                    z.extract("noorx.db", td)
                    c = sqlite3.connect(str(Path(td) / "noorx.db"))
                    try:
                        if c.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                            problems.append("database inside the bundle is corrupt")
                    finally:
                        c.close()
    except (zipfile.BadZipFile, json.JSONDecodeError, OSError) as e:
        problems.append(f"cannot read bundle: {str(e)[:100]}")
    return {"ok": not problems, "problems": problems, "manifest": manifest}


def _has_data(db_path):
    try:
        c = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            return any(c.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ("conversations", "knowledge_items", "documents"))
        finally:
            c.close()
    except sqlite3.Error:
        return False


def import_bundle(bundle, data_dir, db_path, replace=False):
    v = verify_bundle(bundle)
    if not v["ok"]:
        raise ValueError("bundle rejected: " + "; ".join(v["problems"][:3]))
    data_dir, db_path = Path(data_dir), Path(db_path)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    had_data = db_path.exists() and _has_data(db_path)
    if had_data and not replace:
        raise ValueError("this install already has data. Import into a fresh install, or use --replace (everything current is saved first)")
    safety = None
    if db_path.exists():
        if had_data:
            safety = data_dir / "backups" / f"pre-import-{stamp}"
            safety.mkdir(parents=True, exist_ok=True)
            old = sqlite3.connect(str(db_path)); new = sqlite3.connect(str(safety / "noorx.db"))
            try:
                old.backup(new)
            finally:
                old.close(); new.close()
            for d in FILE_DIRS + OPTIONAL_DIRS:
                if (data_dir / d).exists() and any((data_dir / d).iterdir()):
                    shutil.move(str(data_dir / d), str(safety / d))
        for suffix in ("", "-wal", "-shm"):
            Path(str(db_path) + suffix).unlink(missing_ok=True)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    restored = 0
    with zipfile.ZipFile(bundle) as z:
        tmpdb = db_path.with_name(db_path.name + ".importing")
        with z.open("noorx.db") as src, open(tmpdb, "wb") as dst:
            shutil.copyfileobj(src, dst)
        os.replace(tmpdb, db_path)
        for rel in v["manifest"]["files"]:
            target = safe_join(data_dir, rel)
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(rel) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
            restored += 1
    conn = connect(db_path)                                        # upgrades older schemas automatically
    try:
        now = {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in v["manifest"]["counts"]}
    finally:
        conn.close()
    return {"counts": now, "counts_match": now == v["manifest"]["counts"], "files_restored": restored,
            "previous_install_saved_to": str(safety) if safety else None,
            "external_models_not_included": v["manifest"].get("external_models_not_included", []),
            "next_steps": "Set new access tokens if this is a server: python main.py --set-token owner. Re-add configuration/local.json (API keys) by hand."}
