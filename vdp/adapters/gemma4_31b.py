from collections.abc import Sequence
from typing import Any

import torch
from PIL import Image
from torch import nn
from transformers import AutoModelForImageTextToText, AutoTokenizer
from vtb.adapters.common import default_device
from vtb.adapters.gemma4 import (
    PATCH_SIZE,
    POOL_SIZE,
    SOURCE_REPO,
    SOURCE_REVISION,
    Preprocess,
    padded_side,
    position_ids,
)

from vdp.adapters.base import register_adapter
from vdp.adapters.qwen3_8 import _locate_spans
from vdp.types import ParentSpec, PreparedBatch

GEMMA4_31B_SPEC = ParentSpec(
    slug="gemma4_31b",
    model_id=SOURCE_REPO,
    revision=SOURCE_REVISION,
    num_layers=60,
    hidden_size=5376,
    default_resolution=448,
)

BOS_TOKEN_ID = 2
TURN_START_TOKEN_ID = 105
USER_TOKEN_ID = 2364
NEWLINE_TOKEN_ID = 107
BOI_TOKEN_ID = 255999
EOI_TOKEN_ID = 258882
IMAGE_TOKEN_ID = 258880


@register_adapter("gemma4_31b")
class Gemma431BAdapter:
    """Adapter for google/gemma-4-31B-it using vtb's exact 448->480 padded 3x3-pooled Preprocess."""

    spec = GEMMA4_31B_SPEC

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
        self._patch_side = padded_side(self.resolution) // PATCH_SIZE
        self._pooled_side = self._patch_side // POOL_SIZE
        self._tokens_per_image = self._pooled_side * self._pooled_side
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
        pixel_values = torch.stack([self._preprocess(img) for img in flat_images], dim=0)
        image_position_ids = position_ids(self._patch_side, len(flat_images))

        prefix_ids = [BOS_TOKEN_ID, TURN_START_TOKEN_ID, USER_TOKEN_ID, NEWLINE_TOKEN_ID]
        suffix_ids = (
            self.tokenizer.encode(text_suffix, add_special_tokens=False) if text_suffix else []
        )
        img_block = [BOI_TOKEN_ID] + [IMAGE_TOKEN_ID] * self._tokens_per_image + [EOI_TOKEN_ID]
        seq = prefix_ids + img_block * n_imgs + suffix_ids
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
                "image_position_ids": image_position_ids,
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
        image_pos = batch.model_inputs["image_position_ids"].to(device=target_device)
        out = self.model.model.get_image_features(pixel_values, image_pos, return_dict=True)
        projected = torch.cat(out.pooler_output, dim=0)
        return projected.reshape(len(batch.image_ids), self._tokens_per_image, -1).cpu()

    def _require_loaded(self) -> None:
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("call adapter.load() before using the adapter")
