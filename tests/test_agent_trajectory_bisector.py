import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from agent_trajectory_bisector import BisectorError, TrajectoryBisector, TrajectoryStep
from agent_trajectory_bisector.cli import main


class TestAgentTrajectoryBisector(unittest.TestCase):
    def test_tool_and_args_divergence(self):
        passing = [
            TrajectoryStep(0, "search", {"q": "db"}, "ok", {"found": 2}, prompt_hash="a"),
            TrajectoryStep(1, "patch", {"file": "db.py", "mode": "safe"}, "ok", {"clean": True}, prompt_hash="b"),
        ]
        failing = [
            TrajectoryStep(0, "search", {"q": "db"}, "ok", {"found": 2}, prompt_hash="a"),
            TrajectoryStep(1, "patch", {"file": "db.py", "mode": "force"}, "err", {"clean": False}, prompt_hash="b"),
        ]
        rep = TrajectoryBisector().bisect(passing, failing)
        self.assertTrue(rep.diverged)
        self.assertEqual(rep.divergence_index, 1)
        self.assertEqual(rep.cause_kind, "args_delta")
        self.assertIn("mode", rep.args_diff)

    def test_prompt_delta_precedence_and_state_delta(self):
        passing = [
            TrajectoryStep(0, "plan", {}, "ok", {"stage": 1}, prompt_hash="v1"),
            TrajectoryStep(1, "exec", {}, "ok", {"stage": 2}, prompt_hash="v2"),
        ]
        failing = [
            TrajectoryStep(0, "plan", {}, "ok", {"stage": 1, "retry": 1}, prompt_hash="v1-mut"),
            TrajectoryStep(1, "exec", {}, "ok", {"stage": 2}, prompt_hash="v2"),
        ]
        rep = TrajectoryBisector().bisect(passing, failing)
        self.assertEqual(rep.divergence_index, 0)
        self.assertEqual(rep.cause_kind, "prompt_delta")
        self.assertEqual(rep.state_delta.added, {"retry": 1})

    def test_truncated_and_identical_trajectories(self):
        steps = [TrajectoryStep(0, "init", {}, "ok", {}, prompt_hash="p0")]
        rep_same = TrajectoryBisector().bisect(steps, list(steps))
        self.assertFalse(rep_same.diverged)
        self.assertEqual(rep_same.cause_kind, "identical")

        longer = steps + [TrajectoryStep(1, "deploy", {}, "fail", {}, prompt_hash="p1")]
        rep_trunc = TrajectoryBisector().bisect(steps, longer)
        self.assertTrue(rep_trunc.diverged)
        self.assertEqual(rep_trunc.cause_kind, "truncated_trajectory")
        self.assertEqual(rep_trunc.divergence_index, 1)

        with self.assertRaises(BisectorError):
            TrajectoryBisector().bisect([], [])

    def test_cli_default_and_file_inputs(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = main([])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertTrue(data["diverged"])
        self.assertEqual(data["cause_kind"], "args_delta")

        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "p.json"
            p2 = Path(tmp) / "f.json"
            p1.write_text(json.dumps([{"tool_name": "a"}, {"tool_name": "b"}]), encoding="utf-8")
            p2.write_text(json.dumps([{"tool_name": "a"}, {"tool_name": "c"}]), encoding="utf-8")
            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                rc2 = main(["--passing", str(p1), "--failing", str(p2)])
            self.assertEqual(rc2, 0)
            self.assertEqual(json.loads(buf2.getvalue())["cause_kind"], "tool_mismatch")


if __name__ == "__main__":
    unittest.main()
