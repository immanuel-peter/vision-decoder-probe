from dataclasses import dataclass
from typing import Any

import torch
from vtb.adapters.common import depth_points


@dataclass(frozen=True)
class ParentSpec:
    slug: str
    model_id: str
    revision: str
    num_layers: int
    hidden_size: int
    default_resolution: int = 448
    dtype_name: str = "bfloat16"


@dataclass(frozen=True)
class ImageSpan:
    """Locates one image's raster patch tokens inside a packed decoder sequence."""

    start: int
    end: int
    patch_indices: torch.Tensor
    grid_hw: tuple[int, int]

    def __post_init__(self) -> None:
        if self.patch_indices.ndim != 1:
            raise ValueError(f"patch_indices must be 1D, got shape {tuple(self.patch_indices.shape)}")
        expected = self.grid_hw[0] * self.grid_hw[1]
        if self.patch_indices.numel() != expected:
            raise ValueError(f"grid {self.grid_hw} expects {expected} patches, got {self.patch_indices.numel()}")

    def extract_tokens(self, sequence_hidden: torch.Tensor) -> torch.Tensor:
        """Select raster-order patch tokens of shape (H * W, D) from (seq_len, D)."""
        if sequence_hidden.ndim != 2:
            raise ValueError(f"expected (seq_len, dim), got {tuple(sequence_hidden.shape)}")
        return sequence_hidden.index_select(0, self.patch_indices.to(sequence_hidden.device))

    def extract_grid(self, sequence_hidden: torch.Tensor) -> torch.Tensor:
        """Select raster-order patch tokens reshaped to (H, W, D)."""
        h, w = self.grid_hw
        tokens = self.extract_tokens(sequence_hidden)
        return tokens.reshape(h, w, tokens.shape[-1])


@dataclass
class PreparedBatch:
    model_inputs: dict[str, Any]
    spans: list[list[ImageSpan]]
    prefix_token_ids: list[int]
    image_ids: list[str]

    def extract_image_tokens(self, hidden_states: torch.Tensor, image_index: int = 0) -> torch.Tensor:
        """Gather (batch, H * W, D) raster patch tokens for the given image slot."""
        if hidden_states.ndim != 3:
            raise ValueError(f"expected (batch, seq_len, dim), got {tuple(hidden_states.shape)}")
        rows = [
            item_spans[image_index].extract_tokens(hidden_states[row_idx])
            for row_idx, item_spans in enumerate(self.spans)
        ]
        return torch.stack(rows, dim=0)


@dataclass(frozen=True)
class DepthSchedule:
    num_layers: int
    num_depths: int = 8

    def layer_indices(self) -> list[int]:
        """1-based layer indices matching vtb's depth_points convention."""
        return depth_points(self.num_layers, self.num_depths)

    def block_indices(self) -> list[int]:
        """0-based decoder block indices."""
        return [layer - 1 for layer in self.layer_indices()]

    def stage_ids(self) -> list[str]:
        return [f"llm@{(k + 1) / self.num_depths:g}" for k in range(self.num_depths)]

    def resolve_stage(self, stage_id: str) -> int:
        """Resolve a stage id like 'llm@0.5' to its 1-based layer index."""
        if not stage_id.startswith("llm@"):
            raise ValueError(f"expected stage id starting with 'llm@', got {stage_id!r}")
        fraction = float(stage_id.split("@", 1)[1])
        if not 0 < fraction <= 1:
            raise ValueError(f"relative depth must be in (0, 1], got {fraction}")
        layer = round(self.num_layers * fraction)
        return max(1, min(self.num_layers, layer))

    def max_layer(self) -> int:
        return max(self.layer_indices())
