"""Activation and token transfer between pipeline stages, staged through host memory over a Gloo group.

A boundary carries one ``[rows, width]`` tensor per step, small next to a stage's own work, so there is no GPU-to-GPU
library to configure and two stages can share one GPU in tests.
"""

from __future__ import annotations

import torch


def agree_min(group, *values: int) -> list[int]:
    """The element-wise minimum over every rank."""
    t = torch.tensor(values, dtype=torch.int64)
    opts = torch.distributed.AllreduceOptions()
    opts.reduceOp = torch.distributed.ReduceOp.MIN
    group.allreduce([t], opts).wait()
    return t.tolist()


class StageLink:
    def __init__(self, rank: int, size: int, width: int, dtype: torch.dtype, device: torch.device, group):
        self.rank, self.size, self.width, self.dtype, self.device, self.group = rank, size, width, dtype, device, group
        self._staging: torch.Tensor | None = None

    @property
    def is_first(self) -> bool:
        return self.rank == 0

    @property
    def is_last(self) -> bool:
        return self.rank == self.size - 1

    def _host(self, rows: int) -> torch.Tensor:
        """A pinned ``[rows, width]`` view, grown on demand. Every use ends synchronously, so one buffer is enough."""
        if self._staging is None or self._staging.shape[0] < rows:
            self._staging = None
            self._staging = torch.empty(rows, self.width, dtype=self.dtype, pin_memory=self.device.type == "cuda")
        return self._staging[:rows]

    def send_hidden(self, hidden: torch.Tensor) -> None:
        assert hidden.shape[1] == self.width and hidden.dtype == self.dtype, (hidden.shape, hidden.dtype, self.width, self.dtype)
        host = self._host(hidden.shape[0])
        host.copy_(hidden)  # blocking: waits for the stage's forward
        self.group.send([host.view(torch.uint8)], self.rank + 1, 0).wait()

    def recv_hidden(self, rows: int) -> torch.Tensor:
        host = self._host(rows)
        self.group.recv([host.view(torch.uint8)], self.rank - 1, 0).wait()
        return host.to(self.device)

    def share_tokens(self, tokens: torch.Tensor | None, rows: int) -> torch.Tensor:
        """The last stage's sampled ids on every stage, as a CPU int32 tensor."""
        host = tokens.to("cpu", torch.int32) if self.is_last else torch.empty(rows, dtype=torch.int32)
        self.group.broadcast(host, root=self.size - 1).wait()
        return host

    def agree_min(self, *values: int) -> list[int]:
        return agree_min(self.group, *values)
