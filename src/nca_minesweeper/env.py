"""A Gymnasium-style, dependency-free wrapper for sequential play."""

import numpy as np
from numpy.typing import NDArray

from .minesweeper import Minesweeper


class MinesweeperEnv:
    """Expose Minesweeper as a sequential RL environment.

    Reveal actions are flat, row-major indices: ``row * cols + col``.
    Revealing a mine gives -1; a safe reveal gives a small positive reward.
    A win or mine hit terminates the episode.
    """

    def __init__(
        self,
        rows: int = 9,
        cols: int = 9,
        mine_count: int = 10,
        *,
        seed: int | None = None,
        first_click_safe: bool = True,
        initial_opening: bool = True,
        safe_reward: float = 0.05,
    ) -> None:
        if not np.isfinite(safe_reward) or safe_reward < 0:
            raise ValueError("safe_reward must be a nonnegative finite number")
        self.game = Minesweeper(
            rows=rows,
            cols=cols,
            mine_count=mine_count,
            seed=seed,
            first_click_safe=first_click_safe,
            initial_opening=initial_opening,
        )
        self.num_actions = rows * cols
        self.observation_shape = (rows, cols)
        self.safe_reward = float(safe_reward)

    def _info(self, observation: NDArray[np.int8]) -> dict:
        legal = (observation == -1).reshape(-1).copy()
        if self.game.status != "playing":
            legal[:] = False
        return {
            "action_mask": legal.astype(np.int8),
            "status": self.game.status,
        }

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple[NDArray[np.int8], dict]:
        """Start a new episode, optionally reproducing a board with ``seed``."""
        if options:
            raise ValueError("reset options are not supported")
        observation = self.game.reset(seed=seed)
        return observation, self._info(observation)

    def step(self, action: int) -> tuple[NDArray[np.int8], float, bool, bool, dict]:
        """Reveal one cell; return (obs, reward, terminated, truncated, info)."""
        if self.game.status != "playing":
            raise RuntimeError("episode has ended; call reset() before step()")
        if isinstance(action, (bool, np.bool_)) or not isinstance(action, (int, np.integer)):
            raise TypeError("action must be an integer cell index")
        if not 0 <= action < self.num_actions:
            raise ValueError(f"action must be in [0, {self.num_actions})")

        row, col = divmod(int(action), self.game.cols)
        if self.game.observation()[row, col] != -1:
            raise ValueError("action must select a hidden, unflagged cell")
        observation = self.game.reveal(row, col)
        reward = -1.0 if self.game.status == "lost" else self.safe_reward
        terminated = self.game.status != "playing"
        return observation, reward, terminated, False, self._info(observation)
