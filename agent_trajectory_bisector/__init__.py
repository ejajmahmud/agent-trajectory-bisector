"""Agent Trajectory Bisector: pinpoint diverging steps in agent execution traces."""
from .core import (
    BisectorError,
    DivergenceReport,
    StateDelta,
    TrajectoryBisector,
    TrajectoryStep,
)
__version__ = "0.1.0"
