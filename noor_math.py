"""NOOR MATH: real, safe expression evaluator (no eval())."""
import ast
import math
import operator
import re

_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod, ast.Pow: operator.pow}
_UN = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {"sqrt": math.sqrt, "sin": math.sin, "cos": math.cos, "tan": math.tan,
          "log": math.log10, "ln": math.log, "exp": math.exp, "abs": abs,
          "floor": math.floor, "ceil": math.ceil, "factorial": math.factorial}
_CONST = {"pi": math.pi, "e": math.e}


def _ev(n):
    if isinstance(n, ast.Expression):
        return _ev(n.body)
    if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
        return n.value
    if isinstance(n, ast.Name) and n.id in _CONST:
        return _CONST[n.id]
    if isinstance(n, ast.BinOp) and type(n.op) in _BIN:
        a, b = _ev(n.left), _ev(n.right)
        if isinstance(n.op, ast.Pow) and abs(b) > 10000:
            raise ValueError("exponent too large")
        return _BIN[type(n.op)](a, b)
    if isinstance(n, ast.UnaryOp) and type(n.op) in _UN:
        return _UN[type(n.op)](_ev(n.operand))
    if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _FUNCS and not n.keywords:
        args = [_ev(a) for a in n.args]
        if n.func.id == "factorial" and (len(args) != 1 or args[0] > 500):
            raise ValueError("factorial too large")
        return _FUNCS[n.func.id](*args)
    raise ValueError("unsupported expression")


def evaluate(expr: str):
    return _ev(ast.parse(expr.strip().replace("^", "**").replace("×", "*").replace("÷", "/"), mode="eval"))


_PREFIX = re.compile(r"^\s*(please\s+)?(calculate|compute|solve|evaluate|what is|what's|whats|find)\s*:?\s*", re.I)


def extract_expression(text: str):
    t = _PREFIX.sub("", text).strip().rstrip("?=. ").strip()
    if not t or not re.search(r"\d", t):
        return None
    return t


class NoorMath:
    name = "NOOR MATH"
    keywords = ("calculate", "compute", "solve", "sqrt", "equation", "integral", "derivative", "algebra")

    description = "Safe arithmetic/expression solver (no symbolic algebra yet)"

    def score(self, text: str) -> float:
        low = text.lower()
        return 1.0 if (any(k in low for k in self.keywords) or any(c.isdigit() for c in low)) else 0.0

    def handle(self, text: str, ctx=None):
        expr = extract_expression(text)
        if not expr:
            return None
        try:
            val = evaluate(expr)
        except (ValueError, SyntaxError, ZeroDivisionError, OverflowError, TypeError):
            return None
        if isinstance(val, float) and val == int(val) and abs(val) < 1e15:
            val = int(val)
        elif isinstance(val, float):
            val = round(val, 12)
        return {"module": self.name, "finding": f"{expr} = {val}", "computed": True}
