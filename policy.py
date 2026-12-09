"""Permanent security rules (Phase 1: declared + enforced helpers; deeper enforcement arrives with Phase 3/5)."""
from pathlib import Path

PERMANENT_RULES = (
    "Never disable or weaken the security architecture.",
    "Never bypass access controls or modify ownership permissions.",
    "Never expose private information.",
    "Never execute arbitrary downloaded code.",
    "Never destroy recovery mechanisms (backups, version history).",
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROTECTED = [PROJECT_ROOT / "security", PROJECT_ROOT / "configuration"]


def is_protected(path) -> bool:
    p = Path(path).resolve()
    return any(p == b or b in p.parents for b in PROTECTED)


def safe_join(base, name) -> Path:
    """Resolve a user-supplied name inside base; reject path traversal."""
    base = Path(base).resolve()
    target = (base / name).resolve()
    if base != target and base not in target.parents:
        raise ValueError("path escapes allowed directory")
    return target


# ---- Phase 5: what NOOR EVOLUTION may never change ----
from pathlib import PurePosixPath

# Evolution can NOT modify these (the owner can). Includes the gate/rollback code itself, all security and
# configuration, the only internet gateway, the database schema, backups, existing tests and the entry points.
FROZEN = ["security", "configuration", "tests", "intelligence/evolution", "migration", "migrate.py", "research/sources/fetcher.py",
          "database/db.py", "database/backup.py", "brain/models/base.py", "memory/documents/extract.py", "main.py", "check.py"]
EVOLVABLE_SUFFIX = {".py", ".js", ".css", ".html", ".md"}
DATA_DIRS = {"exports", "library", "backups", "versions", "sandbox", "reports", "datasets", "models", "__pycache__", ".git"}


def is_frozen(rel: str) -> bool:
    p = str(PurePosixPath(rel))
    return any(p == f or p.startswith(f + "/") for f in FROZEN)


def is_data_path(rel: str) -> bool:
    """Data/cache locations are only the TOP-LEVEL data folders (e.g. ./models), never source packages like brain/models."""
    parts = PurePosixPath(rel).parts
    return bool(parts) and (parts[0] in DATA_DIRS or "__pycache__" in parts or ".git" in parts)
