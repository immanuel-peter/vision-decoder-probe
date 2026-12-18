import json
from dataclasses import dataclass, replace
from importlib.metadata import PackageNotFoundError, version
from math import isqrt
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

DECODER_STAGES = ("projected", "llm")


def concat_batches(batches: list["DecoderBatch"]) -> "DecoderBatch":
    head = batches[0]
    return replace(
        head,
        tokens=torch.cat([b.tokens for b in batches], dim=0),
        image_ids=[image_id for b in batches for image_id in b.image_ids],
    )


@dataclass(frozen=True)
class DecoderBatch:
    """vtb-compatible feature batch supporting the 'llm' decoder stage."""

    tokens: torch.Tensor
    image_ids: list[str]
    model_id: str
    stage: str
    layer_index: int
    num_layers: int
    resolution: int
    pooled_to: int | None = None

    def __post_init__(self) -> None:
        if self.stage not in DECODER_STAGES:
            raise ValueError(f"stage {self.stage!r} not in {DECODER_STAGES}")
        if self.tokens.ndim != 3:
            raise ValueError(f"tokens must be (batch, token, dim), got {tuple(self.tokens.shape)}")
        if self.tokens.shape[0] != len(self.image_ids):
            raise ValueError(f"{self.tokens.shape[0]} rows but {len(self.image_ids)} image ids")

    @property
    def relative_depth(self) -> float:
        return self.layer_index / self.num_layers

    @property
    def nbytes(self) -> int:
        return self.tokens.nbytes

    def pooled(self, side: int) -> "DecoderBatch":
        count = self.tokens.shape[1]
        grid = isqrt(count)
        if grid * grid != count:
            raise ValueError(f"{count} tokens do not form a square grid")
        if side > grid:
            raise ValueError(f"cannot pool a {grid}x{grid} grid up to {side}x{side}")
        rows, _, dim = self.tokens.shape
        spatial = self.tokens.transpose(1, 2).reshape(rows, dim, grid, grid)
        small = F.adaptive_avg_pool2d(spatial.float(), side).to(self.tokens.dtype)
        return replace(self, tokens=small.flatten(2).transpose(1, 2), pooled_to=side)

    def metadata(self) -> dict[str, str]:
        return {
            "model_id": self.model_id,
            "stage": self.stage,
            "layer_index": str(self.layer_index),
            "num_layers": str(self.num_layers),
            "relative_depth": f"{self.relative_depth:.4f}",
            "resolution": str(self.resolution),
            "pooled_to": str(self.pooled_to) if self.pooled_to else "none",
            "image_ids": "\n".join(self.image_ids),
        }

    def save(self, path: Path) -> None:
        save_file({"tokens": self.tokens.contiguous()}, str(path), metadata=self.metadata())


class VtbFeatureSink:
    """Writes vtb-compatible safetensors shards and a run manifest."""

    def __init__(self, run_dir: Path, images_per_shard: int = 512):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.images_per_shard = images_per_shard
        self._buffers: dict[tuple[str, int], list[DecoderBatch]] = {}
        self._counts: dict[tuple[str, int], int] = {}
        self._shard_counts: dict[tuple[str, int], int] = {}

    def add(self, batch: DecoderBatch) -> None:
        key = (batch.stage, batch.layer_index)
        self._buffers.setdefault(key, []).append(batch)
        self._counts[key] = self._counts.get(key, 0) + batch.tokens.shape[0]
        if self._counts[key] >= self.images_per_shard:
            self.flush(key)

    def flush(self, key: tuple[str, int]) -> None:
        batches = self._buffers.pop(key, None)
        if not batches:
            return
        stage, layer = key
        index = self._shard_counts.get(key, 0)
        concat_batches(batches).save(self.run_dir / f"{stage}_L{layer:02d}_{index:05d}.safetensors")
        self._shard_counts[key] = index + 1
        self._counts[key] = 0

    def close(self) -> None:
        for key in list(self._buffers):
            self.flush(key)

    @property
    def slice_count(self) -> int:
        return len(self._shard_counts)

    def write_manifest(
        self,
        *,
        parent_slug: str,
        model_id: str,
        revision: str,
        prefix_token_ids: list[int],
        layer_indices: list[int],
        num_layers: int,
        resolution: int,
        dtype: str,
        extra: dict[str, Any] | None = None,
    ) -> Path:
        try:
            vtb_version = version("vision-tower-bench")
        except PackageNotFoundError:
            vtb_version = "unknown"
        payload = {
            "parent_slug": parent_slug,
            "model_id": model_id,
            "revision": revision,
            "prefix_token_ids": prefix_token_ids,
            "layer_indices": layer_indices,
            "num_layers": num_layers,
            "resolution": resolution,
            "dtype": dtype,
            "vtb_version": vtb_version,
        }
        if extra:
            payload.update(extra)
        manifest_path = self.run_dir / "manifest.json"
        manifest_path.write_text(json.dumps(payload, indent=2) + "\n")
        return manifest_path
