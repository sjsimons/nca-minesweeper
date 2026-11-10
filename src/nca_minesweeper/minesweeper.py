"""A small Minesweeper environment for programmatic play and training.

Coordinates are always (row, column). The public observation contains -2 for a
flag, -1 for a hidden cell, 0–8 for revealed clues, and 9 for a hit mine.
"""

from collections import deque

import numpy as np
from numpy.typing import NDArray


class Minesweeper:
    """Minesweeper rules and state, independent of any user interface."""

    def __init__(
        self,
        rows: int = 9,
        cols: int = 9,
        mine_count: int = 10,
        *,
        seed: int | None = None,
        first_click_safe: bool = True,
        initial_opening: bool = True,
    ) -> None:
        if rows < 1 or cols < 1:
            raise ValueError("rows and cols must be positive")
        if not 0 <= mine_count < rows * cols:
            raise ValueError("mine_count must be between 0 and the number of cells - 1")
        if initial_opening and mine_count > rows * cols - min(rows, 2) * min(cols, 2):
            raise ValueError("too many mines to start with a zero-clue opening")

        self.rows = rows
        self.cols = cols
        self.mine_count = mine_count
        self.first_click_safe = first_click_safe
        self.initial_opening = initial_opening
        self._rng = np.random.default_rng(seed)
        self.reset()

    def reset(self, *, seed: int | None = None) -> NDArray[np.int8]:
        """Start a game with a zero-clue opening, unless disabled."""
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        self._mines = np.zeros((self.rows, self.cols), dtype=bool)
        opening = None
        eligible = np.ones_like(self._mines, dtype=bool)
        if self.initial_opening:
            candidates = [
                (row, col)
                for row in range(self.rows)
                for col in range(self.cols)
                if self.rows * self.cols
                - (min(self.rows, row + 2) - max(0, row - 1))
                * (min(self.cols, col + 2) - max(0, col - 1))
                >= self.mine_count
            ]
            opening = candidates[int(self._rng.integers(len(candidates)))]
            row, col = opening
            # Keep the opening cell and its neighbours clear of mines.
            eligible[max(0, row - 1) : row + 2, max(0, col - 1) : col + 2] = False

        positions = self._rng.choice(np.flatnonzero(eligible), self.mine_count, replace=False)
        self._mines.flat[positions] = True
        self._clues = self._count_neighbours(self._mines)
        self._revealed = np.zeros_like(self._mines)
        self._flags = np.zeros_like(self._mines)
        self.status = "playing"
        self._first_reveal = True
        return self.reveal(*opening) if opening is not None else self.observation()

    @staticmethod
    def _count_neighbours(mines: NDArray[np.bool_]) -> NDArray[np.int8]:
        rows, cols = mines.shape
        padded = np.pad(mines.astype(np.int8), 1)
        counts = np.zeros((rows, cols), dtype=np.int8)
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr or dc:
                    counts += padded[1 + dr : 1 + dr + rows, 1 + dc : 1 + dc + cols]
        return counts

    def _check_cell(self, row: int, col: int) -> None:
        if not 0 <= row < self.rows or not 0 <= col < self.cols:
            raise IndexError(f"cell ({row}, {col}) is outside the board")

    def reveal(self, row: int, col: int) -> NDArray[np.int8]:
        """Reveal a cell and expand connected zero-clue cells."""
        self._check_cell(row, col)
        if self.status != "playing" or self._flags[row, col] or self._revealed[row, col]:
            return self.observation()

        if self._first_reveal:
            self._first_reveal = False
            if self.first_click_safe and self._mines[row, col]:
                # Move this mine to another empty cell, then refresh all clues.
                choices = np.flatnonzero(~self._mines)
                replacement = int(self._rng.choice(choices))
                self._mines[row, col] = False
                self._mines.flat[replacement] = True
                self._clues = self._count_neighbours(self._mines)

        self._revealed[row, col] = True
        if self._mines[row, col]:
            self.status = "lost"
            return self.observation()

        queue = deque([(row, col)])
        while queue:
            current_row, current_col = queue.popleft()
            if self._clues[current_row, current_col] != 0:
                continue
            for next_row in range(max(0, current_row - 1), min(self.rows, current_row + 2)):
                for next_col in range(max(0, current_col - 1), min(self.cols, current_col + 2)):
                    if self._revealed[next_row, next_col] or self._flags[next_row, next_col]:
                        continue
                    self._revealed[next_row, next_col] = True
                    if self._clues[next_row, next_col] == 0:
                        queue.append((next_row, next_col))

        if np.count_nonzero(self._revealed) == self.rows * self.cols - self.mine_count:
            self.status = "won"
        return self.observation()

    def toggle_flag(self, row: int, col: int) -> NDArray[np.int8]:
        """Flag or unflag a hidden cell."""
        self._check_cell(row, col)
        if self.status == "playing" and not self._revealed[row, col]:
            self._flags[row, col] = ~self._flags[row, col]
        return self.observation()

    def observation(self) -> NDArray[np.int8]:
        """Return a fresh array containing only player-visible information."""
        board = np.full((self.rows, self.cols), -1, dtype=np.int8)
        board[self._flags] = -2
        board[self._revealed] = self._clues[self._revealed]
        board[self._revealed & self._mines] = 9
        return board

    @property
    def mine_mask(self) -> NDArray[np.bool_]:
        """Return a copy of the true mine locations for evaluation or plotting."""
        return self._mines.copy()

    @property
    def clue_grid(self) -> NDArray[np.int8]:
        """Return a copy of all adjacent-mine counts for evaluation."""
        return self._clues.copy()


def plot_board(game: Minesweeper, *, show_mines: bool = False, ax=None):
    """Plot an observation, optionally showing true mines for debugging."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    if ax is None:
        _, ax = plt.subplots(figsize=(max(4, game.cols * 0.55), max(4, game.rows * 0.55)))

    board = game.observation()
    mines = game.mine_mask if show_mines else None
    for row in range(game.rows):
        for col in range(game.cols):
            value = int(board[row, col])
            colour = "#b8c0c8" if value < 0 else "#eef1f4"
            if value == 9:
                colour = "#ef7777"
            ax.add_patch(Rectangle((col, row), 1, 1, facecolor=colour, edgecolor="white"))
            label = "F" if value == -2 else "*" if value == 9 else str(value) if value > 0 else ""
            if mines is not None and mines[row, col] and value != 9:
                label = "*"
            if label:
                ax.text(col + 0.5, row + 0.5, label, ha="center", va="center")

    ax.set_xlim(0, game.cols)
    ax.set_ylim(game.rows, 0)
    ax.set_aspect("equal")
    ax.set_xticks(np.arange(game.cols) + 0.5, labels=np.arange(game.cols))
    ax.set_yticks(np.arange(game.rows) + 0.5, labels=np.arange(game.rows))
    ax.tick_params(length=0)
    ax.set_title(f"Minesweeper: {game.status}")
    return ax
