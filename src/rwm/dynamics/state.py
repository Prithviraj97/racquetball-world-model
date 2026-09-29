"""Shared state representation used by the validator, the runtime solver,
and (later) the estimator's process model."""

from dataclasses import dataclass
import numpy as np


@dataclass
class BallState:
    position: np.ndarray  # (3,) meters, world frame
    velocity: np.ndarray  # (3,) m/s, world frame
    radius: float = 0.0286  # ~regulation racquetball radius (m) -- confirm against your ball

    def copy(self) -> "BallState":
        return BallState(self.position.copy(), self.velocity.copy(), self.radius)


@dataclass
class CollisionEvent:
    time: float
    plane: str
    position: np.ndarray
    velocity_before: np.ndarray
    velocity_after: np.ndarray
