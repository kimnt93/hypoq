#!/usr/bin/env python3
"""Compatibility wrapper: `run.py` became the `hph` command. Every flag below maps to one `hph` command line.

    python run.py --search "text"            ->  hph search "text"
    python run.py --list [--status S]        ->  hph list
    python run.py --audit                    ->  hph audit
    python run.py --agents a,b --topic "..." [--execute]   ->  hph run ...
    python run.py --web [--port P]           ->  hph web --port P
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.abspath(os.path.dirname(__file__)), "src"))


def translate(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agents")
    ap.add_argument("--agent")
    ap.add_argument("--topic")
    ap.add_argument("--domain")
    ap.add_argument("--search")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--status")
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--audit", action="store_true")
    ap.add_argument("--web", action="store_true")
    ap.add_argument("--port", type=int)
    ap.add_argument("--db", help="database DSN or SQLite path (sets DATABASE_DSN)")
    a = ap.parse_args(argv)
    if a.db:
        os.environ["DATABASE_DSN"] = a.db if "://" in a.db else f"sqlite:///{a.db}"
    if a.search:
        return ["search", a.search] + (["--status", a.status] if a.status else []) + (["--domain", a.domain] if a.domain else [])
    if a.list:
        return ["list"] + (["--status", a.status] if a.status else []) + (["--domain", a.domain] if a.domain else [])
    if a.audit:
        return ["audit"]
    if a.web:
        return ["web"] + (["--port", str(a.port)] if a.port else [])
    if a.agents or a.agent:
        out = ["run"] + (["--agents", a.agents] if a.agents else ["--agent", a.agent])
        return out + (["--topic", a.topic] if a.topic else []) + (["--domain", a.domain] if a.domain else []) + (["--execute"] if a.execute else [])
    return ["--help"]


if __name__ == "__main__":
    from hypo_harness.cli import main

    sys.exit(main(translate(sys.argv[1:])))
