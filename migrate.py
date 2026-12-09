"""Move NOOR X between devices / to a server.
  python migrate.py export [--datasets] [--out DIR]
  python migrate.py verify BUNDLE.zip
  python migrate.py import BUNDLE.zip [--replace]        (stop NOOR X first)"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def main(argv=None, db=None, data_dir=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export"); e.add_argument("--out"); e.add_argument("--datasets", action="store_true")
    sub.add_parser("verify").add_argument("bundle")
    i = sub.add_parser("import"); i.add_argument("bundle"); i.add_argument("--replace", action="store_true")
    for p in (e, i):
        p.add_argument("--db"); p.add_argument("--data-dir")
    a = ap.parse_args(argv)
    from database.db import connect, DEFAULT_DB
    from migration.bundle import export_bundle, verify_bundle, import_bundle
    data_dir = Path(getattr(a, "data_dir", None) or data_dir or os.environ.get("NOORX_DATA") or ROOT)
    db = Path(getattr(a, "db", None) or db or DEFAULT_DB)
    try:
        if a.cmd == "export":
            conn = connect(db)
            r = export_bundle(conn, data_dir, a.out or data_dir / "exports", a.datasets); conn.close()
        elif a.cmd == "verify":
            r = verify_bundle(a.bundle); r.pop("manifest", None)
            print(json.dumps(r, indent=2)); return 0 if r["ok"] else 1
        else:
            r = import_bundle(a.bundle, data_dir, db, a.replace)
    except (ValueError, RuntimeError, OSError) as ex:
        print("ERROR:", ex); return 1
    print(json.dumps(r, indent=2)); return 0


if __name__ == "__main__":
    sys.exit(main())
