import torch
from torch import nn


class NCAModel(nn.Module):
    def __init__(self, n_state, n_hidden, heads, expansion, fire_rate):
        super().__init__()

        self.channels = n_state + n_hidden
        self.fire_rate = fire_rate

        self.perceive = nn.Conv2d(
            self.channels,
            self.channels * heads,
            kernel_size=3,
            padding="same",
            groups=self.channels,
            bias=False,
        )

        perceived_channels = heads * self.channels
        self.update = nn.Sequential(
            nn.Conv2d(perceived_channels, expansion * perceived_channels, 1),
            nn.ReLU(),
            nn.Conv2d(perceived_channels * expansion, self.channels, 1),
        )
        nn.init.zeros_(self.update[-1].weight)
        nn.init.zeros_(self.update[-1].bias)

        mutable = torch.ones(1, self.channels, 1, 1)
        mutable[:, :n_state] = 0
        self.register_buffer("mutable", mutable)

    def forward(self, x):
        perceived = self.perceive(x)
        delta = self.update(perceived) * self.mutable

        fire = (
            torch.rand(x.shape[0], 1, x.shape[2], x.shape[3], device=x.device)
            < self.fire_rate
        )

        return x + fire * delta
