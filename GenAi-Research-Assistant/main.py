"""CLI entrypoint for quick pipeline tests without Streamlit."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agents import critique_as_markdown
from src.pipeline import run_research


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-agent AI research CLI")
    parser.add_argument("query", nargs="?", help="Research topic")
    args = parser.parse_args()
    query = args.query or input("Research topic: ").strip()

    def on_progress(stage: str, _state) -> None:
        print(f"[{stage}] running...")

    state = run_research(query, on_progress=on_progress)
    print("\n=== REPORT ===\n")
    print(state.get("report") or "")
    print("\n=== CRITIC ===\n")
    print(critique_as_markdown(state.get("critique") or {}))
    if state.get("errors"):
        print("\n=== NOTES ===")
        for err in state["errors"]:
            print(f"- {err}")


if __name__ == "__main__":
    main()
