"""CLI for Agent Trajectory Bisector."""
import argparse
import json
from pathlib import Path
from typing import List, Optional
from .core import BisectorError, TrajectoryBisector


def _default_runs():
    passing = [
        {"step_index": 0, "tool_name": "grep", "args": {"q": "auth"}, "state_snapshot": {"hits": 3}, "prompt_hash": "h0"},
        {"step_index": 1, "tool_name": "edit_file", "args": {"path": "auth.py"}, "state_snapshot": {"edited": True}, "prompt_hash": "h1"},
        {"step_index": 2, "tool_name": "pytest", "args": {"target": "tests/"}, "state_snapshot": {"pass": True}, "prompt_hash": "h2", "status": "ok"},
    ]
    failing = [
        {"step_index": 0, "tool_name": "grep", "args": {"q": "auth"}, "state_snapshot": {"hits": 3}, "prompt_hash": "h0"},
        {"step_index": 1, "tool_name": "edit_file", "args": {"path": "legacy_auth.py"}, "state_snapshot": {"edited": True}, "prompt_hash": "h1"},
        {"step_index": 2, "tool_name": "pytest", "args": {"target": "tests/"}, "state_snapshot": {"pass": False}, "prompt_hash": "h2", "status": "fail"},
    ]
    return passing, failing


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Bisect passing vs failing agent trajectories")
    parser.add_argument("--passing", help="Path to passing trajectory JSON list")
    parser.add_argument("--failing", help="Path to failing trajectory JSON list")
    args = parser.parse_args(argv)

    bisector = TrajectoryBisector()
    try:
        if args.passing and args.failing:
            passing_raw = json.loads(Path(args.passing).read_text(encoding="utf-8"))
            failing_raw = json.loads(Path(args.failing).read_text(encoding="utf-8"))
        elif args.passing or args.failing:
            raise BisectorError("Both --passing and --failing must be provided together")
        else:
            passing_raw, failing_raw = _default_runs()

        passing = bisector.load_steps(passing_raw)
        failing = bisector.load_steps(failing_raw)
        report = bisector.bisect(passing, failing)
        print(json.dumps(report.to_dict(), indent=2))
        return 0
    except (BisectorError, OSError, json.JSONDecodeError) as exc:
        print(json.dumps({"error": str(exc)}, indent=2))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
