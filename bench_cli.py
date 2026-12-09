"""python -m intelligence.evolution.bench_cli  -> prints benchmark scores as JSON (run inside a sandbox copy or the live tree)."""
import json
from intelligence.evolution import benchmark

if __name__ == "__main__":
    print(json.dumps(benchmark.run_all()))
