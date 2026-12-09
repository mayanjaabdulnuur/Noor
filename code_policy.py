"""Static safety policy for code changes proposed by NOOR EVOLUTION. This is a heuristic gate, not a proof of safety:
that is why changes are also tested in a sandbox and, by default, need the owner's approval."""
import ast

BANNED_IMPORTS = {"socket", "ssl", "urllib", "http", "requests", "httpx", "aiohttp", "ftplib", "smtplib", "telnetlib", "ctypes",
                  "pickle", "marshal", "subprocess", "importlib", "multiprocessing", "pty"}
BANNED_NAMES = {"eval", "exec", "compile", "__import__", "breakpoint"}
BANNED_ATTR_PREFIX = ("os.system", "os.popen", "os.exec", "os.spawn", "os.fork", "shutil.rmtree", "os.removedirs")
ALLOWED_IMPORTS = {"urllib.parse"}          # pure string handling, no network
PROTECTED_TOKENS = ("security/", "configuration/", "backups", "versions", "sandbox", ".db", "code_policy", "intelligence.evolution",
                    "intelligence/evolution", "NOORX_IN_SANDBOX", "rmtree")


def _chain(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr); node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))


def scan_source(rel, source, old_source=None):
    """Returns a list of violation strings (empty = clean). The protected-area check only applies when old_source is given
    (i.e. to lines that are NEW compared with it); a whole-file audit passes old_source=None."""
    v = []
    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        return [f"{rel}: syntax error line {e.lineno}"]
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                if a.name.split(".")[0] in BANNED_IMPORTS and a.name not in ALLOWED_IMPORTS:
                    v.append(f"{rel}:{n.lineno} banned import '{a.name}'")
        elif isinstance(n, ast.ImportFrom) and n.module and n.module.split(".")[0] in BANNED_IMPORTS and n.module not in ALLOWED_IMPORTS:
            v.append(f"{rel}:{n.lineno} banned import '{n.module}'")
        elif isinstance(n, ast.Call):
            if isinstance(n.func, ast.Name) and n.func.id in BANNED_NAMES:
                v.append(f"{rel}:{n.lineno} banned call '{n.func.id}()'")
            elif isinstance(n.func, ast.Attribute):
                c = _chain(n.func)
                if c.startswith(BANNED_ATTR_PREFIX) or c.startswith(("pickle.", "marshal.", "subprocess.", "ctypes.")):
                    v.append(f"{rel}:{n.lineno} banned call '{c}()'")
    if old_source is None:
        return v
    old_lines = {l.strip() for l in old_source.splitlines()}
    for i, line in enumerate(source.splitlines(), 1):
        s = line.strip()
        if s and s not in old_lines and any(t in s for t in PROTECTED_TOKENS):
            v.append(f"{rel}:{i} new code references a protected area: {s[:70]}")
    return v
