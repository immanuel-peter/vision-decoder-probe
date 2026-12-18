from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import torch
from torch import nn


class EarlyStopSignal(Exception):
    """Internal control-flow signal raised after the deepest probed decoder block."""


def _unwrap_hidden(output: Any) -> torch.Tensor:
    return output[0] if isinstance(output, tuple) else output


@contextmanager
def ResidualTap(
    layers: Sequence[nn.Module],
    block_indices: Sequence[int],
    *,
    transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
    early_stop: bool = True,
    to_cpu: bool = True,
) -> Iterator[dict[int, torch.Tensor]]:
    """Capture detached residual-stream states after the requested 0-based blocks."""
    unique_blocks = sorted(set(block_indices))
    if not unique_blocks:
        raise ValueError("block_indices must be non-empty")
    for idx in unique_blocks:
        if not 0 <= idx < len(layers):
            raise IndexError(f"block index {idx} out of range for {len(layers)} layers")

    deepest = unique_blocks[-1]
    captured: dict[int, torch.Tensor] = {}
    handles = []

    def make_hook(block_idx: int):
        def hook(_module: nn.Module, _args: tuple[Any, ...], output: Any) -> None:
            hidden = _unwrap_hidden(output).detach()
            if transform is not None:
                hidden = transform(hidden)
            captured[block_idx] = hidden.cpu() if to_cpu else hidden
            if early_stop and block_idx == deepest:
                raise EarlyStopSignal()

        return hook

    try:
        for idx in unique_blocks:
            handles.append(layers[idx].register_forward_hook(make_hook(idx)))
        yield captured
    finally:
        for handle in handles:
            handle.remove()


def run_with_early_stop(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Invoke a prefill callable and swallow EarlyStopSignal cleanly."""
    try:
        return fn(*args, **kwargs)
    except EarlyStopSignal:
        return None
