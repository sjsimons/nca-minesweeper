"""Render a trained NCA's Minesweeper decisions as an animated GIF."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import animation, colors
from matplotlib.patches import Rectangle
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .env import MinesweeperEnv
from .nca import NCAModel


INPUT_CHANNELS = 10  # Hidden, then revealed clues 0 through 8.


class Agent(nn.Module):
    """The checkpoint-compatible NCA wrapper needed for playback."""

    def __init__(
        self, hidden_channels: int, heads: int, expansion: int, fire_rate: float,
        settle_steps: int = 64, hidden_bound: float | None = 10.0,
        mine_state_channel: bool = False,
    ) -> None:
        super().__init__()
        if settle_steps < 1:
            raise ValueError("settle_steps must be positive")
        if hidden_bound is not None and hidden_bound <= 0:
            raise ValueError("hidden_bound must be positive")
        self.mine_state_channel = mine_state_channel
        self.hidden_channels = hidden_channels + int(mine_state_channel)
        self.settle_steps = settle_steps
        self.hidden_bound = hidden_bound
        self.nca = NCAModel(INPUT_CHANNELS, self.hidden_channels, heads, expansion, fire_rate)
        self.policy = None if mine_state_channel else nn.Conv2d(self.nca.channels, 1, kernel_size=1)

    def initial_memory(self, rows: int, cols: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(1, self.hidden_channels, rows, cols, device=device)

    def input_state(self, observation: np.ndarray, memory: torch.Tensor, device: torch.device) -> torch.Tensor:
        if np.any((observation < -1) | (observation > 8)):
            raise ValueError("expected a nonterminal, reveal-only observation")
        tokens = torch.as_tensor(observation.astype(np.int64) + 1, device=device)
        visible = F.one_hot(tokens, num_classes=INPUT_CHANNELS).permute(2, 0, 1).unsqueeze(0).float()
        return torch.cat((visible, memory), dim=1)

    def settle(self, state: torch.Tensor) -> torch.Tensor:
        for step in range(self.settle_steps):
            state = self.nca(state)
            if self.hidden_bound is not None:
                state = torch.cat(
                    (state[:, :INPUT_CHANNELS], state[:, INPUT_CHANNELS:].clamp(-self.hidden_bound, self.hidden_bound)),
                    dim=1,
                )
            if not torch.isfinite(state).all():
                raise FloatingPointError(f"nonfinite NCA state after settling step {step + 1}")
        return state

    def mine_scores(self, state: torch.Tensor) -> torch.Tensor:
        if self.mine_state_channel:
            return state[:, -1].flatten()
        return self.policy(state).flatten()


@dataclass
class Frame:
    observation: np.ndarray
    scores: np.ndarray | None
    action: int | None
    status: str
    reward: float


def load_agent(checkpoint_path: Path, device: torch.device) -> tuple[Agent, dict]:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    config = checkpoint["config"]
    agent = Agent(
        hidden_channels=config["hidden_channels"],
        heads=config["heads"],
        expansion=config["expansion"],
        fire_rate=config["fire_rate"],
        settle_steps=config.get("settle_steps", 1),
        hidden_bound=config.get("hidden_bound"),
        mine_state_channel=config.get("mine_state_channel", False),
    ).to(device)
    # Actor-critic checkpoints have two critic tensors that playback never uses.
    incompatible = agent.load_state_dict(checkpoint["agent"], strict=False)
    if incompatible.missing_keys or set(incompatible.unexpected_keys) - {"value.weight", "value.bias"}:
        raise ValueError(f"checkpoint does not match the policy: {incompatible}")
    agent.eval()
    return agent, config


@torch.no_grad()
def collect_frames(
    agent: Agent, config: dict, seed: int, max_decisions: int, device: torch.device,
    *, rows: int | None = None, cols: int | None = None, mines: int | None = None,
) -> list[Frame]:
    supervised = config.get("training_method") in {"supervised", "supervised_snapshots"}
    raw_l2 = config.get("output_mode") in {"raw_l2", "state_l2"}
    env = MinesweeperEnv(
        rows=config["rows"] if rows is None else rows,
        cols=config["cols"] if cols is None else cols,
        mine_count=config["mines"] if mines is None else mines,
        safe_reward=config.get("safe_reward", 0.0),
    )
    observation, info = env.reset(seed=seed)
    memory = agent.initial_memory(env.game.rows, env.game.cols, device)
    frames = []
    if info["status"] != "playing":
        return [Frame(observation.copy(), None, None, info["status"], 0.0)]

    for _ in range(max_decisions):
        state = agent.input_state(observation, memory, device)
        updated = agent.settle(state)
        if not supervised or config.get("carry_hidden", False):
            memory = updated[:, INPUT_CHANNELS:]

        raw_scores = agent.mine_scores(updated)
        if supervised:
            scores = raw_scores.clamp(0, 1) if raw_l2 else raw_scores.sigmoid()
        else:
            scores = raw_scores
        scores = scores.cpu().numpy()
        ranking_scores = raw_scores.cpu().numpy() if raw_l2 else scores
        legal_cells = info["action_mask"].astype(bool)
        heatmap = np.where(legal_cells, scores, np.nan).reshape(env.observation_shape)
        if supervised:
            legal_scores = np.where(legal_cells, ranking_scores, np.inf)
            action = int(np.argmin(legal_scores))
            if scores[action] >= config["threshold"]:
                frames.append(Frame(observation.copy(), heatmap, None, "stalled", 0.0))
                break
        else:
            legal_scores = np.where(legal_cells, scores, -np.inf)
            action = int(np.argmax(legal_scores))

        next_observation, reward, terminated, truncated, next_info = env.step(action)
        frames.append(Frame(observation.copy(), heatmap, action, info["status"], reward))
        observation, info = next_observation, next_info
        if terminated or truncated:
            frames.append(Frame(observation.copy(), None, None, info["status"], reward))
            break

    return frames


def save_gif(
    frames: list[Frame], cols: int, output: Path, fps: int, *,
    supervised: bool = False, raw_l2: bool = False,
) -> None:
    rows = frames[0].observation.shape[0]
    if supervised:
        norm = colors.Normalize(vmin=0, vmax=1)
        score_cmap = plt.colormaps["Reds"].copy()
        score_label = "Mine estimate (clipped 0–1)" if raw_l2 else "Mine probability"
    else:
        finite_scores = [np.abs(frame.scores[np.isfinite(frame.scores)]) for frame in frames if frame.scores is not None]
        scale = max(1.0, *(float(values.max()) for values in finite_scores if values.size))
        norm = colors.TwoSlopeNorm(vmin=-scale, vcenter=0, vmax=scale)
        score_cmap = plt.colormaps["coolwarm"].copy()
        score_label = "Reveal score"
    score_cmap.set_bad("#d4d7da")
    board_cmap = colors.ListedColormap(["#aeb8c2", "#f0f2f4", "#e97878"])

    fig, (board_ax, score_ax) = plt.subplots(1, 2, figsize=(11, 5.5), layout="constrained")
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=score_cmap), ax=score_ax, label=score_label)

    def draw(index: int) -> None:
        frame = frames[index]
        board_ax.clear()
        score_ax.clear()
        board = frame.observation
        board_colours = np.where(board == 9, 2, np.where(board >= 0, 1, 0))
        board_ax.imshow(board_colours, cmap=board_cmap, vmin=0, vmax=2)

        for row in range(rows):
            for col in range(cols):
                value = int(board[row, col])
                label = "*" if value == 9 else str(value) if value > 0 else ""
                if label:
                    board_ax.text(col, row, label, ha="center", va="center", fontsize=11)

        if frame.scores is None:
            score_ax.imshow(np.full((rows, cols), np.nan), cmap=score_cmap, norm=norm)
            action_text = frame.status.upper()
        else:
            score_ax.imshow(frame.scores, cmap=score_cmap, norm=norm)
            if frame.action is None:
                action_text = frame.status.upper()
            else:
                row, col = divmod(frame.action, cols)
                action_text = f"reveal ({row}, {col})"
                for ax in (board_ax, score_ax):
                    ax.add_patch(Rectangle((col - 0.5, row - 0.5), 1, 1, fill=False, edgecolor="gold", linewidth=2.5))

        for ax in (board_ax, score_ax):
            ax.set_xticks(range(cols))
            ax.set_yticks(range(rows))
            ax.set_xticks(np.arange(-0.5, cols, 1), minor=True)
            ax.set_yticks(np.arange(-0.5, rows, 1), minor=True)
            ax.grid(which="minor", color="white", linewidth=0.8)
            ax.tick_params(which="minor", bottom=False, left=False)
            ax.set_aspect("equal")

        board_ax.set_title("Visible board")
        score_title = "Hidden-cell mine estimates" if raw_l2 else "Hidden-cell mine probabilities"
        score_ax.set_title(score_title if supervised else "Legal reveal scores")
        title = f"Decision {index + 1}: {action_text}"
        if not supervised:
            title += f"  |  reward {frame.reward:+.2f}"
        fig.suptitle(title)

    movie = animation.FuncAnimation(fig, draw, frames=len(frames), interval=1000 / fps, repeat=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    movie.save(output, writer=animation.PillowWriter(fps=fps))
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/nca_supervised_state_l2.pt"))
    parser.add_argument("--output", type=Path, default=Path("rollout.gif"))
    parser.add_argument("--seed", type=int, default=0, help="board and NCA firing seed")
    parser.add_argument("--rows", type=int, help="board rows (default: checkpoint setting)")
    parser.add_argument("--cols", type=int, help="board columns (default: checkpoint setting)")
    parser.add_argument("--mines", type=int, help="number of mines (default: checkpoint setting)")
    parser.add_argument("--max-decisions", type=int, default=200)
    parser.add_argument("--fps", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.max_decisions < 1 or args.fps < 1:
        parser.error("max-decisions and fps must be positive")
    if (args.rows is not None and args.rows < 1) or (args.cols is not None and args.cols < 1):
        parser.error("rows and cols must be positive")
    if args.mines is not None and args.mines < 0:
        parser.error("mines must be nonnegative")

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    agent, config = load_agent(args.checkpoint, device)
    frames = collect_frames(
        agent, config, args.seed, args.max_decisions, device,
        rows=args.rows, cols=args.cols, mines=args.mines,
    )
    save_gif(
        frames, frames[0].observation.shape[1], args.output, args.fps,
        supervised=config.get("training_method") in {"supervised", "supervised_snapshots"},
        raw_l2=config.get("output_mode") in {"raw_l2", "state_l2"},
    )
    print(f"Saved {len(frames)} frames to {args.output}")


if __name__ == "__main__":
    main()
