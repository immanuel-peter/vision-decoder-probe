from collections.abc import Sequence
from math import isqrt
from typing import Any

import torch
from PIL import Image
from torch import nn
from transformers import AutoModelForImageTextToText, AutoTokenizer
from vtb.adapters.common import default_device
from vtb.adapters.qwen3_5 import MERGE_SIZE, PATCH_SIZE, QWEN27B, Preprocess

from vdp.adapters.base import register_adapter
from vdp.types import ImageSpan, ParentSpec, PreparedBatch

QWEN3_8_SPEC = ParentSpec(
    slug="qwen3_8",
    model_id=QWEN27B.repo,
    revision=QWEN27B.revision,
    num_layers=64,
    hidden_size=5120,
    default_resolution=448,
)

IMAGE_TOKEN_ID = 248056
VISION_START_TOKEN_ID = 248053
VISION_END_TOKEN_ID = 248054
DEFAULT_PREFIX_TEXT = "<|im_start|>user\n"


def _locate_spans(input_ids: torch.Tensor, image_token_id: int) -> list[list[ImageSpan]]:
    """Find contiguous runs of image_token_id per batch row and map to square grids."""
    batch_spans: list[list[ImageSpan]] = []
    for row in input_ids:
        positions = torch.nonzero(row == image_token_id, as_tuple=False).flatten()
        if positions.numel() == 0:
            raise ValueError(f"no image tokens (id={image_token_id}) found in input_ids")
        splits = torch.nonzero(positions[1:] != positions[:-1] + 1, as_tuple=False).flatten() + 1
        runs = torch.tensor_split(positions, splits.tolist())
        row_spans: list[ImageSpan] = []
        for run in runs:
            side = isqrt(run.numel())
            if side * side != run.numel():
                raise ValueError(f"image span length {run.numel()} is not a square grid")
            row_spans.append(
                ImageSpan(
                    start=int(run[0].item()),
                    end=int(run[-1].item()) + 1,
                    patch_indices=run.cpu(),
                    grid_hw=(side, side),
                )
            )
        batch_spans.append(row_spans)
    return batch_spans


@register_adapter("qwen3_8")
class Qwen38Adapter:
    """Adapter for Qwen/Qwen3.8-27B using vtb's exact 448x448 PatchPreprocess."""

    spec = QWEN3_8_SPEC

    def __init__(
        self,
        resolution: int | None = None,
        dtype: torch.dtype = torch.bfloat16,
        device: str | None = None,
        prefix_text: str = DEFAULT_PREFIX_TEXT,
    ):
        self.resolution = self.spec.default_resolution if resolution is None else resolution
        self.dtype = dtype
        self.device = default_device() if device is None else device
        self.prefix_text = prefix_text
        self._preprocess = Preprocess(self.resolution)
        self._grid_side = self.resolution // PATCH_SIZE
        self._merged_side = self._grid_side // MERGE_SIZE
        self._tokens_per_image = self._merged_side * self._merged_side
        self.model: Any = None
        self.tokenizer: Any = None
        self._prefix_token_ids: list[int] | None = None

    def load(self, max_layer: int | None = None) -> None:
        if max_layer is not None and not 1 <= max_layer <= self.spec.num_layers:
            raise ValueError(f"max_layer must be in [1, {self.spec.num_layers}], got {max_layer}")

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.spec.model_id,
            revision=self.spec.revision,
        )
        self._prefix_token_ids = self.tokenizer.encode(self.prefix_text, add_special_tokens=False)

        self.model = AutoModelForImageTextToText.from_pretrained(
            self.spec.model_id,
            revision=self.spec.revision,
            dtype=self.dtype,
            device_map=self.device if self.device == "auto" else None,
        ).eval()

        if max_layer is not None and max_layer < self.spec.num_layers:
            lm = self.model.model.language_model
            lm.layers = nn.ModuleList(list(lm.layers)[:max_layer])

        if self.device != "auto":
            self.model.to(self.device)

    def decoder_layers(self) -> Sequence[nn.Module]:
        self._require_loaded()
        return self.model.model.language_model.layers

    def final_norm(self) -> nn.Module:
        self._require_loaded()
        return self.model.model.language_model.norm

    def lm_head(self) -> nn.Module:
        self._require_loaded()
        return self.model.lm_head

    def _build_batch(
        self,
        images_per_row: Sequence[Sequence[Image.Image]],
        row_ids: Sequence[str],
        *,
        text_suffix: str = "",
    ) -> PreparedBatch:
        self._require_loaded()
        if len(images_per_row) != len(row_ids):
            raise ValueError("images_per_row and row_ids must have the same length")
        n_imgs = len(images_per_row[0])
        if any(len(row) != n_imgs for row in images_per_row):
            raise ValueError("every row must have the same number of images")

        flat_images = [img for row in images_per_row for img in row]
        patches = [self._preprocess(img) for img in flat_images]
        pixel_values = torch.cat(patches, dim=0)
        image_grid_thw = torch.tensor(
            [[1, self._grid_side, self._grid_side]] * len(flat_images),
            dtype=torch.long,
        )

        prefix_ids = self._prefix_token_ids or []
        suffix_ids = (
            self.tokenizer.encode(text_suffix, add_special_tokens=False)
            if text_suffix
            else []
        )
        img_block = (
            [VISION_START_TOKEN_ID]
            + [IMAGE_TOKEN_ID] * self._tokens_per_image
            + [VISION_END_TOKEN_ID]
        )
        seq = list(prefix_ids) + img_block * n_imgs + suffix_ids
        input_ids = torch.tensor([seq] * len(images_per_row), dtype=torch.long)
        attention_mask = torch.ones_like(input_ids)
        mm_token_type_ids = (input_ids == IMAGE_TOKEN_ID).to(torch.long)
        spans = _locate_spans(input_ids, IMAGE_TOKEN_ID)

        return PreparedBatch(
            model_inputs={
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "mm_token_type_ids": mm_token_type_ids,
                "pixel_values": pixel_values,
                "image_grid_thw": image_grid_thw,
            },
            spans=spans,
            prefix_token_ids=list(prefix_ids),
            image_ids=list(row_ids),
        )

    def prepare_inputs(
        self,
        images: Sequence[Image.Image],
        image_ids: Sequence[str],
        *,
        text_suffix: str = "",
    ) -> PreparedBatch:
        return self._build_batch([[img] for img in images], image_ids, text_suffix=text_suffix)

    def prepare_multi_image_inputs(
        self,
        images_per_row: Sequence[Sequence[Image.Image]],
        row_ids: Sequence[str],
        *,
        text_suffix: str = "",
    ) -> PreparedBatch:
        return self._build_batch(images_per_row, row_ids, text_suffix=text_suffix)

    @torch.inference_mode()
    def forward_prefill(
        self,
        batch: PreparedBatch,
        *,
        output_hidden_states: bool = False,
    ) -> Any:
        self._require_loaded()
        target_device = next(self.model.parameters()).device
        inputs = {
            k: (
                v.to(device=target_device, dtype=self.dtype)
                if k == "pixel_values"
                else v.to(device=target_device)
            )
            for k, v in batch.model_inputs.items()
        }
        return self.model(
            **inputs,
            use_cache=False,
            output_hidden_states=output_hidden_states,
            return_dict=True,
        )

    @torch.inference_mode()
    def extract_projected(self, batch: PreparedBatch) -> torch.Tensor:
        """Run only the vision Tower + merger/Projector for vtb parity checks."""
        self._require_loaded()
        visual = self.model.model.visual
        target_device = next(visual.parameters()).device
        pixel_values = batch.model_inputs["pixel_values"].to(device=target_device, dtype=self.dtype)
        grid_thw = batch.model_inputs["image_grid_thw"].to(device=target_device)
        out = visual(pixel_values, grid_thw=grid_thw)
        projected = out.pooler_output if hasattr(out, "pooler_output") else out
        return projected.reshape(len(batch.image_ids), self._tokens_per_image, -1).cpu()

    def _require_loaded(self) -> None:
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("call adapter.load() before using the adapter")
