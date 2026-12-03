import torch
import torch.nn as nn


class CopyLast(nn.Module):
    """Repeats the last context frame forever. Any model that can't beat this ignores dynamics."""

    name = "copy-last"

    def start(self, ctx_frames: torch.Tensor, ctx_actions: torch.Tensor) -> None:
        self.last = ctx_frames[:, -1]

    def step(self, actions: torch.Tensor) -> torch.Tensor:
        return self.last
