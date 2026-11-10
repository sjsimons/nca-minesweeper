# NCA Minesweeper

This directory contains the core pieces of the original project:

- `minesweeper.py`: NumPy game rules and board plotting
- `env.py`: sequential reveal environment with a Gymnasium-style API
- `nca.py`: PyTorch neural cellular automaton
- `visualise.py`: animated rollout of a saved model checkpoint

The visualiser includes the small agent wrapper needed to read checkpoints from
the original project. Training scripts, checkpoints, generated GIFs, and the
original virtual environment are not included.

Install dependencies with `uv sync`, or install the project with `pip install -e .`.

```python
from nca_minesweeper.env import MinesweeperEnv

env = MinesweeperEnv(rows=9, cols=9, mine_count=10)
observation, info = env.reset(seed=42)
action = int(info["action_mask"].nonzero()[0][0])
observation, reward, terminated, truncated, info = env.step(action)
```

To render an existing checkpoint from the original project:

```bash
uv run python -m nca_minesweeper.visualise \
  --checkpoint ../nca-minesweeper-vibecoded/checkpoints/nca_supervised_state_l2.pt \
  --output rollout.gif --seed 42
```
