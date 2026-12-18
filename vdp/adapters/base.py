from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

import torch
from PIL import Image
from torch import nn

from vdp.types import ParentSpec, PreparedBatch


@runtime_checkable
class ParentAdapter(Protocol):
    """Contract every VLM parent adapter implements."""

    spec: ParentSpec
    resolution: int
    device: str
    dtype: torch.dtype

    def load(self, max_layer: int | None = None) -> None: ...

    def decoder_layers(self) -> Sequence[nn.Module]: ...

    def final_norm(self) -> nn.Module: ...

    def lm_head(self) -> nn.Module: ...

    def prepare_inputs(
        self,
        images: Sequence[Image.Image],
        image_ids: Sequence[str],
        *,
        text_suffix: str = "",
    ) -> PreparedBatch: ...

    def forward_prefill(
        self,
        batch: PreparedBatch,
        *,
        output_hidden_states: bool = False,
    ) -> Any: ...

    def extract_projected(self, batch: PreparedBatch) -> torch.Tensor: ...


_REGISTRY: dict[str, type[ParentAdapter]] = {}


def register_adapter(slug: str):
    def decorator(cls: type[ParentAdapter]) -> type[ParentAdapter]:
        if slug in _REGISTRY:
            raise ValueError(f"adapter {slug!r} already registered")
        _REGISTRY[slug] = cls
        return cls

    return decorator


def get_adapter(slug: str) -> type[ParentAdapter]:
    if slug not in _REGISTRY:
        available = ", ".join(sorted(_REGISTRY))
        raise KeyError(f"unknown parent adapter {slug!r} (available: {available})")
    return _REGISTRY[slug]


def list_adapters() -> list[str]:
    return sorted(_REGISTRY)
