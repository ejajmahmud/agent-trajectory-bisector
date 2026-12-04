"""Core trajectory alignment, binary-search bisection, and delta classification."""
import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple


class BisectorError(ValueError):
    """Raised when trajectory inputs are malformed or cannot be compared."""


@dataclass
class TrajectoryStep:
    step_index: int
    tool_name: str
    args: Dict[str, Any] = field(default_factory=dict)
    output_summary: str = ""
    state_snapshot: Dict[str, Any] = field(default_factory=dict)
    prompt_hash: str = ""
    prompt_text: str = ""
    status: str = "ok"

    @classmethod
    def from_dict(cls, data: Dict[str, Any], default_index: int = 0) -> "TrajectoryStep":
        if not isinstance(data, dict):
            raise BisectorError("Each trajectory step must be a dictionary")
        if "tool_name" not in data or not isinstance(data["tool_name"], str):
            raise BisectorError("Trajectory step requires string 'tool_name'")
        prompt_text = str(data.get("prompt_text", ""))
        prompt_hash = str(data.get("prompt_hash", ""))
        if not prompt_hash and prompt_text:
            prompt_hash = hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()[:12]
        return cls(
            step_index=int(data.get("step_index", default_index)),
            tool_name=data["tool_name"],
            args=dict(data.get("args") or {}),
            output_summary=str(data.get("output_summary", "")),
            state_snapshot=dict(data.get("state_snapshot") or {}),
            prompt_hash=prompt_hash,
            prompt_text=prompt_text,
            status=str(data.get("status", "ok")),
        )


@dataclass
class StateDelta:
    added: Dict[str, Any] = field(default_factory=dict)
    removed: Dict[str, Any] = field(default_factory=dict)
    changed: Dict[str, Tuple[Any, Any]] = field(default_factory=dict)

    @property
    def is_empty(self) -> bool:
        return not (self.added or self.removed or self.changed)


@dataclass
class DivergenceReport:
    diverged: bool
    divergence_index: Optional[int]
    cause_kind: str
    summary: str
    passing_step: Optional[TrajectoryStep] = None
    failing_step: Optional[TrajectoryStep] = None
    args_diff: Dict[str, Tuple[Any, Any]] = field(default_factory=dict)
    state_delta: StateDelta = field(default_factory=StateDelta)
    prompt_changed: bool = False
    probes_executed: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "diverged": self.diverged,
            "divergence_index": self.divergence_index,
            "cause_kind": self.cause_kind,
            "summary": self.summary,
            "args_diff": {k: list(v) for k, v in self.args_diff.items()},
            "state_delta": {
                "added": self.state_delta.added,
                "removed": self.state_delta.removed,
                "changed": {k: list(v) for k, v in self.state_delta.changed.items()},
            },
            "prompt_changed": self.prompt_changed,
            "probes_executed": self.probes_executed,
        }


def _canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, default=str)


def diff_states(passing_state: Dict[str, Any], failing_state: Dict[str, Any]) -> StateDelta:
    """Compute added, removed, and changed keys between two state snapshots."""
    added = {k: v for k, v in failing_state.items() if k not in passing_state}
    removed = {k: v for k, v in passing_state.items() if k not in failing_state}
    changed = {
        k: (passing_state[k], failing_state[k])
        for k in passing_state
        if k in failing_state and _canonical(passing_state[k]) != _canonical(failing_state[k])
    }
    return StateDelta(added=added, removed=removed, changed=changed)


def diff_dicts(left: Dict[str, Any], right: Dict[str, Any]) -> Dict[str, Tuple[Any, Any]]:
    keys = sorted(set(left.keys()) | set(right.keys()))
    out: Dict[str, Tuple[Any, Any]] = {}
    for k in keys:
        lv = left.get(k, "<missing>")
        rv = right.get(k, "<missing>")
        if _canonical(lv) != _canonical(rv):
            out[k] = (lv, rv)
    return out


class TrajectoryBisector:
    """Finds the earliest step where a failing agent trajectory diverges from a passing one."""

    def __init__(self, ignore_output_summary: bool = False) -> None:
        self.ignore_output_summary = ignore_output_summary

    def load_steps(self, records: Sequence[Dict[str, Any]]) -> List[TrajectoryStep]:
        if not isinstance(records, (list, tuple)):
            raise BisectorError("Trajectory records must be a list or tuple")
        return [TrajectoryStep.from_dict(rec, idx) for idx, rec in enumerate(records)]

    def _steps_equal(self, a: TrajectoryStep, b: TrajectoryStep) -> bool:
        if a.tool_name != b.tool_name:
            return False
        if _canonical(a.args) != _canonical(b.args):
            return False
        if a.prompt_hash != b.prompt_hash or a.prompt_text != b.prompt_text:
            return False
        if _canonical(a.state_snapshot) != _canonical(b.state_snapshot):
            return False
        if a.status != b.status:
            return False
        if not self.ignore_output_summary and a.output_summary != b.output_summary:
            return False
        return True

    def bisect(
        self,
        passing: Sequence[TrajectoryStep],
        failing: Sequence[TrajectoryStep],
    ) -> DivergenceReport:
        if not passing and not failing:
            raise BisectorError("Cannot bisect two empty trajectories")

        common_len = min(len(passing), len(failing))
        probes = 0
        lo = 0
        hi = common_len - 1
        first_mismatch: Optional[int] = None

        while lo <= hi:
            mid = (lo + hi) // 2
            probes += 1
            if self._steps_equal(passing[mid], failing[mid]):
                lo = mid + 1
            else:
                first_mismatch = mid
                hi = mid - 1

        # Verify earlier prefix hasn't diverged silently if binary search started after an earlier diff
        if first_mismatch is not None:
            for idx in range(first_mismatch):
                probes += 1
                if not self._steps_equal(passing[idx], failing[idx]):
                    first_mismatch = idx
                    break
        else:
            for idx in range(common_len):
                probes += 1
                if not self._steps_equal(passing[idx], failing[idx]):
                    first_mismatch = idx
                    break

        if first_mismatch is None:
            if len(passing) == len(failing):
                return DivergenceReport(
                    diverged=False,
                    divergence_index=None,
                    cause_kind="identical",
                    summary="Passing and failing trajectories are identical across all steps",
                    probes_executed=probes,
                )
            p_step = passing[common_len] if len(passing) > common_len else None
            f_step = failing[common_len] if len(failing) > common_len else None
            return DivergenceReport(
                diverged=True,
                divergence_index=common_len,
                cause_kind="truncated_trajectory",
                summary=(
                    f"Trajectories matched for {common_len} steps, then length diverged "
                    f"(passing={len(passing)}, failing={len(failing)})"
                ),
                passing_step=p_step,
                failing_step=f_step,
                probes_executed=probes,
            )

        p_step = passing[first_mismatch]
        f_step = failing[first_mismatch]
        args_diff = diff_dicts(p_step.args, f_step.args)
        state_delta = diff_states(p_step.state_snapshot, f_step.state_snapshot)
        prompt_changed = (p_step.prompt_hash != f_step.prompt_hash) or (
            p_step.prompt_text != f_step.prompt_text
        )

        if prompt_changed:
            cause_kind = "prompt_delta"
            summary = f"Step {first_mismatch}: prompt diverged before tool '{f_step.tool_name}'"
        elif p_step.tool_name != f_step.tool_name:
            cause_kind = "tool_mismatch"
            summary = (
                f"Step {first_mismatch}: tool '{p_step.tool_name}' changed to '{f_step.tool_name}'"
            )
        elif args_diff:
            cause_kind = "args_delta"
            summary = (
                f"Step {first_mismatch}: tool '{f_step.tool_name}' arguments diverged on "
                f"{', '.join(sorted(args_diff.keys()))}"
            )
        elif not state_delta.is_empty:
            cause_kind = "state_mutation"
            summary = f"Step {first_mismatch}: state snapshot diverged on tool '{f_step.tool_name}'"
        else:
            cause_kind = "output_divergence"
            summary = (
                f"Step {first_mismatch}: tool '{f_step.tool_name}' produced different status/output "
                f"({p_step.status} -> {f_step.status})"
            )

        return DivergenceReport(
            diverged=True,
            divergence_index=first_mismatch,
            cause_kind=cause_kind,
            summary=summary,
            passing_step=p_step,
            failing_step=f_step,
            args_diff=args_diff,
            state_delta=state_delta,
            prompt_changed=prompt_changed,
            probes_executed=probes,
        )
