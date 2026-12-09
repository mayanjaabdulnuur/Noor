"""Static analysis of NOOR X's own source: finds weaknesses worth improving."""
import ast
from pathlib import Path

from security.policy import is_data_path, is_frozen
from security.code_policy import scan_source

BRANCH = (ast.If, ast.For, ast.While, ast.Try, ast.ExceptHandler, ast.BoolOp, ast.IfExp, ast.comprehension, ast.With)


def py_files(root):
    root = Path(root)
    for p in sorted(root.rglob("*.py")):
        rel = p.relative_to(root).as_posix()
        if not is_data_path(rel):
            yield rel, p


def analyse_tree(root):
    out = []
    for rel, p in py_files(root):
        src = p.read_text(encoding="utf-8", errors="replace")
        try:
            tree = ast.parse(src)
        except SyntaxError as e:
            out.append({"kind": "code", "path": rel, "severity": "high", "detail": f"syntax error at line {e.lineno}"}); continue
        frozen = is_frozen(rel)
        tag = " [frozen: owner-only]" if frozen else ""
        if not ast.get_docstring(tree) and not rel.endswith("__init__.py") and len(src.splitlines()) > 30:
            out.append({"kind": "code", "path": rel, "severity": "low", "detail": "module has no docstring" + tag})
        for n in ast.walk(tree):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                length = (n.end_lineno or n.lineno) - n.lineno + 1
                cx = 1 + sum(isinstance(m, BRANCH) for m in ast.walk(n))
                if length > 70:
                    out.append({"kind": "code", "path": rel, "severity": "low", "detail": f"function '{n.name}' is {length} lines long (line {n.lineno}){tag}"})
                if cx > 15:
                    out.append({"kind": "code", "path": rel, "severity": "medium", "detail": f"function '{n.name}' is complex (score {cx}, line {n.lineno}){tag}"})
            elif isinstance(n, ast.ExceptHandler) and n.type is None:
                out.append({"kind": "code", "path": rel, "severity": "medium", "detail": f"bare 'except:' at line {n.lineno}{tag}"})
        if not frozen:
            for v in scan_source(rel, src):
                out.append({"kind": "security", "path": rel, "severity": "high", "detail": v})
        for i, line in enumerate(src.splitlines(), 1):
            if "TODO" in line or "FIXME" in line:
                out.append({"kind": "code", "path": rel, "severity": "low", "detail": f"unfinished work marker at line {i}{tag}"})
    return out


def eval_findings(conn):
    out = []
    for r in conn.execute("SELECT suite,model,score FROM eval_runs WHERE id IN (SELECT MAX(id) FROM eval_runs GROUP BY suite,model) AND score IS NOT NULL"):
        if r["score"] < 0.8:
            out.append({"kind": "eval", "path": "", "severity": "high" if r["score"] < 0.5 else "medium",
                        "detail": f"evaluation suite '{r['suite']}'{' / ' + r['model'] if r['model'] else ''} scores {r['score']:.2f}"})
    return out
