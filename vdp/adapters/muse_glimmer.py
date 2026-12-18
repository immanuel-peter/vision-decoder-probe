from collections.abc import Sequence
from typing import Any

import torch
from PIL import Image
from torch import nn
from transformers import AutoModelForImageTextToText, AutoTokenizer
from vtb.adapters.common import default_device
from vtb.adapters.muse_glimmer import (
    MERGE_SIZE,
    PATCH_SIZE,
    SOURCE_REPO,
    SOURCE_REVISION,
    Preprocess,
)

from vdp.adapters.base import register_adapter
from vdp.adapters.qwen3_8 import _locate_spans
from vdp.types import ParentSpec, PreparedBatch

MUSE_GLIMMER_SPEC = ParentSpec(
    slug="muse_glimmer",
    model_id=SOURCE_REPO,
    revision=SOURCE_REVISION,
    num_layers=52,
    hidden_size=6656,
    default_resolution=448,
)

BEGIN_OF_TEXT_TOKEN_ID = 200000
START_TOKEN_ID = 200022
USER_TOKEN_ID = 1556
MESSAGE_TOKEN_ID = 200023
IMAGE_START_TOKEN_ID = 200080
IMAGE_END_TOKEN_ID = 200081
IMAGE_TOKEN_ID = 200092


@register_adapter("muse_glimmer")
class MuseGlimmerAdapter:
    """Adapter for meta-models/Muse-Glimmer-30B using vtb's exact 448x448 Preprocess."""

    spec = MUSE_GLIMMER_SPEC

    def __init__(
        self,
        resolution: int | None = None,
        dtype: torch.dtype = torch.bfloat16,
        device: str | None = None,
    ):
        self.resolution = self.spec.default_resolution if resolution is None else resolution
        self.dtype = dtype
        self.device = default_device() if device is None else device
        self._preprocess = Preprocess(self.resolution)
        self._grid_side = self.resolution // PATCH_SIZE
        self._merged_side = self._grid_side // MERGE_SIZE
        self._tokens_per_image = self._merged_side * self._merged_side
        self.model: Any = None
        self.tokenizer: Any = None

    def load(self, max_layer: int | None = None) -> None:
        if max_layer is not None and not 1 <= max_layer <= self.spec.num_layers:
            raise ValueError(f"max_layer must be in [1, {self.spec.num_layers}], got {max_layer}")

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.spec.model_id,
            revision=self.spec.revision,
        )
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
        pixel_values = torch.cat([self._preprocess(img) for img in flat_images], dim=0)
        image_grid_thw = torch.tensor(
            [[1, self._grid_side, self._grid_side]] * len(flat_images),
            dtype=torch.long,
        )

        prefix_ids = [BEGIN_OF_TEXT_TOKEN_ID, START_TOKEN_ID, USER_TOKEN_ID, MESSAGE_TOKEN_ID]
        suffix_ids = (
            self.tokenizer.encode(text_suffix, add_special_tokens=False) if text_suffix else []
        )
        img_block = [IMAGE_START_TOKEN_ID] + [IMAGE_TOKEN_ID] * self._tokens_per_image + [IMAGE_END_TOKEN_ID]
        seq = prefix_ids + img_block * n_imgs + suffix_ids
        input_ids = torch.tensor([seq] * len(images_per_row), dtype=torch.long)
        attention_mask = torch.ones_like(input_ids)
        spans = _locate_spans(input_ids, IMAGE_TOKEN_ID)

        return PreparedBatch(
            model_inputs={
                "input_ids": input_ids,
                "attention_mask": attention_mask,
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
        self._require_loaded()
        target_device = next(self.model.model.vision_tower.parameters()).device
        pixel_values = batch.model_inputs["pixel_values"].to(device=target_device, dtype=self.dtype)
        grid_thw = batch.model_inputs["image_grid_thw"].to(device=target_device)
        out = self.model.get_image_features(pixel_values, grid_thw, return_dict=True)
        projected = torch.cat(out.pooler_output, dim=0)
        return projected.reshape(len(batch.image_ids), self._tokens_per_image, -1).cpu()

    def _require_loaded(self) -> None:
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("call adapter.load() before using the adapter")
