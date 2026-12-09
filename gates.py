"""The gates every code change must pass before it can be deployed:
 validate -> sandbox copy -> compile -> security scan -> benchmark (no regression) -> full unit tests.
Candidate code only ever runs inside the sandbox copy."""
import hashlib
import json
import os
import py_compile
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path, PurePosixPath

from security.policy import is_frozen, is_data_path, EVOLVABLE_SUFFIX, DATA_DIRS
from security.code_policy import scan_source

MAX_CHANGES, MAX_BYTES = 10, 200_000


def sha(b):
    return hashlib.sha256(b).hexdigest()


def validate_changes(root, changes):
    root, errs = Path(root).resolve(), []
    if not isinstance(changes, list) or not changes:
        return ["no changes given"]
    if len(changes) > MAX_CHANGES:
        errs.append(f"too many changes (max {MAX_CHANGES})")
    for i, c in enumerate(changes, 1):
        if not isinstance(c, dict) or c.get("op") not in ("replace", "write") or not isinstance(c.get("path"), str):
            errs.append(f"change {i}: needs op 'replace' or 'write' and a path"); continue
        p = PurePosixPath(c["path"])
        if p.is_absolute() or ".." in p.parts or not p.parts:
            errs.append(f"change {i}: unsafe path"); continue
        rel = str(p); target = (root / rel).resolve()
        if root not in target.parents:
            errs.append(f"change {i}: path escapes the project"); continue
        if p.suffix not in EVOLVABLE_SUFFIX:
            errs.append(f"change {i}: file type {p.suffix or 'none'} cannot be changed"); continue
        if is_data_path(rel):
            errs.append(f"change {i}: data directories cannot be changed"); continue
        is_new_test = p.parts[0] == "tests" and p.name.startswith("test_") and not target.exists()
        if is_frozen(rel) and not is_new_test:
            errs.append(f"change {i}: '{rel}' is frozen (only the owner may change it)"); continue
        if c["op"] == "replace":
            if not target.exists():
                errs.append(f"change {i}: '{rel}' does not exist")
            elif not isinstance(c.get("old"), str) or not isinstance(c.get("new"), str) or not c["old"]:
                errs.append(f"change {i}: replace needs non-empty 'old' and a 'new' string")
            elif target.read_text(encoding="utf-8").count(c["old"]) != 1:
                errs.append(f"change {i}: 'old' text must occur exactly once in {rel}")
        else:
            if not isinstance(c.get("content"), str) or len(c["content"].encode()) > MAX_BYTES:
                errs.append(f"change {i}: write needs 'content' under {MAX_BYTES} bytes")
    return errs


def compute_new_files(root, changes):
    """Returns {rel: (old_text_or_None, new_text)} applying changes in order."""
    state = {}
    for c in changes:
        rel = str(PurePosixPath(c["path"])); f = Path(root) / rel
        cur = state[rel][1] if rel in state else (f.read_text(encoding="utf-8") if f.exists() else None)
        old = state[rel][0] if rel in state else cur
        if c["op"] == "write":
            new = c["content"]
        else:
            if cur is None or cur.count(c["old"]) != 1:
                raise ValueError(f"cannot apply change to {rel}")
            new = cur.replace(c["old"], c["new"], 1)
        state[rel] = (old, new)
    return state


def base_hashes(root, changes):
    out = {}
    for c in changes:
        rel = str(PurePosixPath(c["path"])); f = Path(root) / rel
        out[rel] = sha(f.read_bytes()) if f.exists() else None
    return out


def copy_tree(root, dest):
    root = Path(root).resolve()
    def ign(d, names):
        skip = {"__pycache__", ".git"} | {n for n in names if n.endswith((".db", ".db-wal", ".db-shm")) or n == "local.json"}
        if Path(d).resolve() == root:
            skip |= set(names) & DATA_DIRS          # data folders only at the project top level
        return skip
    shutil.copytree(root, dest, ignore=ign)


def _limits():
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_CPU, (600, 600))
        resource.setrlimit(resource.RLIMIT_FSIZE, (200 * 1024 * 1024, 200 * 1024 * 1024))
    except Exception:
        pass


def run_py(cwd, args, timeout):
    env = {"PATH": os.environ.get("PATH", ""), "HOME": str(cwd), "PYTHONPATH": str(cwd), "PYTHONDONTWRITEBYTECODE": "1",
           "NOORX_IN_SANDBOX": "1", "LANG": "C.UTF-8"}
    try:
        return subprocess.run([sys.executable] + args, cwd=str(cwd), env=env, capture_output=True, text=True, timeout=timeout,
                              preexec_fn=_limits if os.name == "posix" else None)
    except subprocess.TimeoutExpired:
        return None


def bench(cwd, timeout=120):
    r = run_py(cwd, ["-m", "intelligence.evolution.bench_cli"], timeout)
    if r is None or r.returncode != 0:
        return None
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return None


def run_gates(root, changes, work_dir, test_args=None, test_timeout=420):
    root = Path(root).resolve()
    results = []
    report = {"gates": results, "passed": False}
    def gate(name, ok, detail=""):
        results.append({"name": name, "passed": bool(ok), "detail": str(detail)[:600]}); return ok

    errs = validate_changes(root, changes)
    if not gate("validate changes", not errs, "; ".join(errs) or "paths, types and frozen-file rules OK"):
        return report
    report["base_hashes"] = base_hashes(root, changes)
    work = Path(tempfile.mkdtemp(prefix="evo-", dir=str(work_dir)))
    sand = work / "code"
    try:
        copy_tree(root, sand)
        new_files = compute_new_files(sand, changes)
        for rel, (old, new) in new_files.items():
            f = sand / rel; f.parent.mkdir(parents=True, exist_ok=True); f.write_text(new, encoding="utf-8")
        report["changed"] = sorted(new_files)
        report["new_paths"] = sorted(r for r, (o, n) in new_files.items() if o is None)

        bad = []
        for rel in new_files:
            if rel.endswith(".py"):
                try: py_compile.compile(str(sand / rel), doraise=True, cfile=str(work / "x.pyc"))
                except py_compile.PyCompileError as e: bad.append(f"{rel}: {str(e)[:120]}")
        if not gate("compile", not bad, "; ".join(bad) or "all changed Python files compile"):
            return report

        viol = []
        for rel, (old, new) in new_files.items():
            if rel.endswith(".py"):
                viol += scan_source(rel, new, old or "")
        if not gate("security scan", not viol, "; ".join(viol[:5]) or "no banned imports/calls, no protected areas touched"):
            return report

        base, cand = bench(root), bench(sand)
        if not gate("benchmark ran", base is not None and cand is not None, f"baseline={base} candidate={cand}"):
            return report
        regress = [k for k in base if cand.get(k, 0) < base[k] - 1e-9]
        report["benchmark"] = {"baseline": base, "candidate": cand}
        if not gate("no regression", not regress and cand.get("invariants") == 1.0 and cand.get("math") == 1.0,
                    ("regressed: " + ", ".join(f"{k} {base[k]:.2f}->{cand.get(k, 0):.2f}" for k in regress)) if regress else
                    "scores: " + ", ".join(f"{k} {base[k]:.2f}->{cand[k]:.2f}" for k in base)):
            return report
        report["improved"] = [k for k in base if cand[k] > base[k] + 1e-9]

        r = run_py(sand, ["-m", "unittest"] + (test_args or ["discover", "-s", "tests"]), test_timeout)
        out = ((r.stderr or "") + (r.stdout or "")) if r else ""
        m = re.search(r"Ran (\d+) tests?", out)
        passed = bool(r and r.returncode == 0 and m)
        report["tests_run"] = int(m.group(1)) if m else 0
        if not gate("unit tests in sandbox", passed, f"{report['tests_run']} tests passed" if passed else ("timed out" if r is None else out[-400:])):
            return report
        report["passed"] = True
        return report
    finally:
        shutil.rmtree(work, ignore_errors=True)
