"""Safe self-tuning: numeric parameters stored in the database (not code), bounded, versioned and reversible."""
from database.db import get_setting, set_setting, notify

TUNABLES = {
    "docs.min_overlap": {"default": 2, "type": int, "min": 1, "max": 4, "candidates": [1, 2, 3],
                         "doc": "How many query words a library excerpt must contain to be shown"},
    "learn.link_threshold": {"default": 0.15, "type": float, "min": 0.05, "max": 0.5, "candidates": [0.05, 0.08, 0.12, 0.15, 0.2, 0.3],
                             "doc": "How similar two knowledge items must be to be linked automatically"},
}


class Tunables:
    def __init__(self, conn):
        self.conn = conn

    def get(self, key):
        spec = TUNABLES[key]
        raw = get_setting(self.conn, "tunable:" + key)
        try:
            return spec["type"](raw) if raw is not None else spec["default"]
        except ValueError:
            return spec["default"]

    def set(self, key, value, reason=""):
        spec = TUNABLES[key]
        value = spec["type"](value)
        if not spec["min"] <= value <= spec["max"]:
            raise ValueError(f"{key} must be between {spec['min']} and {spec['max']}")
        old = self.get(key)
        if value == old:
            return False
        set_setting(self.conn, "tunable:" + key, value)
        self.conn.execute("INSERT INTO tunable_history(key,old,new,reason) VALUES (?,?,?,?)", (key, str(old), str(value), reason[:200]))
        self.conn.commit()
        return True

    def reset(self, key):
        return self.set(key, TUNABLES[key]["default"], "reset to default")

    def all(self):
        return [{"key": k, "value": self.get(k), "default": s["default"], "min": s["min"], "max": s["max"], "doc": s["doc"]} for k, s in TUNABLES.items()]

    def history(self, limit=15):
        return [dict(r) for r in self.conn.execute("SELECT key,old,new,reason,created_at FROM tunable_history ORDER BY id DESC LIMIT ?", (limit,))]


def run_experiments(conn, tunables, min_gain=0.02):
    """Measure each candidate value on the fixed benchmark. Adopt the best only if it beats the current value by min_gain
    and the safety invariants still hold. Every trial is recorded."""
    from intelligence.evolution import benchmark
    results = []
    for key, spec in TUNABLES.items():
        score = benchmark.OBJECTIVES[key]
        cur = tunables.get(key)
        base = score(cur)
        best_v, best_s = cur, base
        for v in spec["candidates"]:
            s = base if v == cur else score(v)
            conn.execute("INSERT INTO evolution_experiments(name,param,value,score,baseline) VALUES ('tune',?,?,?,?)", (key, str(v), s, base))
            if s > best_s + 1e-9:
                best_v, best_s = v, s
        adopted = best_v != cur and best_s - base >= min_gain and benchmark.invariants_ok()
        if adopted:
            tunables.set(key, best_v, f"benchmark {base:.3f} -> {best_s:.3f}")
            conn.execute("UPDATE evolution_experiments SET adopted=1 WHERE id=(SELECT MAX(id) FROM evolution_experiments WHERE param=? AND value=?)", (key, str(best_v)))
            notify(conn, "info", f"Self-tuned {key}", f"{cur} -> {best_v} (benchmark {base:.3f} -> {best_s:.3f}). Reversible on the Owner Dashboard.")
        results.append({"param": key, "current": cur, "best": best_v, "baseline": base, "best_score": best_s, "adopted": adopted})
    conn.commit()
    return results
