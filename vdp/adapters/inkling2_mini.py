from collections.abc import Sequence
from typing import Any

import torch
from PIL import Image
from torch import nn
from transformers import AutoModelForImageTextToText, AutoTokenizer
from vtb.adapters.common import default_device
from vtb.adapters.pe import INKLING2_MINI, InklingPreprocess
from vtb.models.inkling2 import MERGE_SIZE, PATCH_SIZE

from vdp.adapters.base import register_adapter
from vdp.adapters.qwen3_8 import _locate_spans
from vdp.types import ParentSpec, PreparedBatch

INKLING2_MINI_SPEC = ParentSpec(
    slug="inkling2_mini",
    model_id=INKLING2_MINI.repo,
    revision=INKLING2_MINI.revision,
    num_layers=48,
    hidden_size=2304,
    default_resolution=INKLING2_MINI.native_resolution,
)

MESSAGE_USER_TOKEN_ID = 200000
CONTENT_TEXT_TOKEN_ID = 200004
CONTENT_IMAGE_TOKEN_ID = 200005
END_MESSAGE_TOKEN_ID = 200010
IMAGE_TOKEN_ID = 200054


@register_adapter("inkling2_mini")
class Inkling2MiniAdapter:
    """Adapter for thinkingmachines/Inkling-2-Mini (24 physical layers, 48 unrolled loop steps)."""

    spec = INKLING2_MINI_SPEC
    hidden_states_includes_final_norm = False

    def __init__(
        self,
        resolution: int | None = None,
        dtype: torch.dtype = torch.bfloat16,
        device: str | None = None,
    ):
        self.resolution = self.spec.default_resolution if resolution is None else resolution
        if self.resolution != self.spec.default_resolution:
            raise ValueError(f"inkling2_mini requires native resolution {self.spec.default_resolution}")
        self.dtype = dtype
        self.device = default_device() if device is None else device
        self._preprocess = InklingPreprocess(
            self.resolution,
            multiple=PATCH_SIZE * MERGE_SIZE,
            rgb=True,
        )
        self._merged_side = self.resolution // (PATCH_SIZE * MERGE_SIZE)
        self._tile_size = PATCH_SIZE * MERGE_SIZE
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

        if self.device != "auto":
            self.model.to(self.device)

    def decoder_layers(self) -> Sequence[nn.Module]:
        self._require_loaded()
        lm = self.model.model.language_model
        cfg = lm.config
        start = cfg.loop_layer_index_start
        end = cfg.loop_layer_index_end
        passes = cfg.loop_num_passes
        layers = list(lm.layers)
        return layers[:start] + layers[start:end] * passes + layers[end:]

    def final_norm(self) -> nn.Module:
        self._require_loaded()
        return self.model.model.language_model.norm

    def lm_head(self) -> nn.Module:
        self._require_loaded()
        return self.model.lm_head

    def _tile_image(self, img: Image.Image) -> torch.Tensor:
        tensor = self._preprocess(img)
        side = self._merged_side
        tile = self._tile_size
        return (
            tensor.reshape(3, side, tile, side, tile)
            .permute(1, 3, 2, 4, 0)
            .reshape(side * side, tile, tile, 3)
            .contiguous()
        )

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
        pixel_values = torch.cat([self._tile_image(img) for img in flat_images], dim=0)
        image_grid_thw = torch.tensor(
            [[1, self._merged_side, self._merged_side]] * len(flat_images),
            dtype=torch.long,
        )

        prefix_ids = [MESSAGE_USER_TOKEN_ID, CONTENT_IMAGE_TOKEN_ID]
        img_block = [IMAGE_TOKEN_ID] * self._tokens_per_image
        if n_imgs == 1:
            body = prefix_ids + img_block
        else:
            body = []
            for idx in range(n_imgs):
                if idx > 0:
                    body.append(END_MESSAGE_TOKEN_ID)
                body.extend(prefix_ids)
                body.extend(img_block)
        suffix_ids = (
            [END_MESSAGE_TOKEN_ID, MESSAGE_USER_TOKEN_ID, CONTENT_TEXT_TOKEN_ID]
            + self.tokenizer.encode(text_suffix, add_special_tokens=False)
            if text_suffix
            else [END_MESSAGE_TOKEN_ID]
        )
        seq = body + suffix_ids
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
        kwargs: dict[str, Any] = {
            "use_cache": False,
            "output_hidden_states": output_hidden_states,
            "return_dict": True,
        }
        if output_hidden_states:
            kwargs["tie_last_hidden_states"] = False
        return self.model(**inputs, **kwargs)

    @torch.inference_mode()
    def extract_projected(self, batch: PreparedBatch) -> torch.Tensor:
        self._require_loaded()
        vision = self.model.model.vision_tower
        target_device = next(vision.parameters()).device
        pixel_values = batch.model_inputs["pixel_values"].to(device=target_device, dtype=self.dtype)
        grid_thw = batch.model_inputs["image_grid_thw"].to(device=target_device)
        out = vision(pixel_values=pixel_values, image_grid_thw=grid_thw)
        return out.pooler_output.reshape(len(batch.image_ids), self._tokens_per_image, -1).cpu()

    def _require_loaded(self) -> None:
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("call adapter.load() before using the adapter")
