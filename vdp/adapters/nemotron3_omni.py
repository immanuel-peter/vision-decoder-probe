import sys
import types
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.nemotron_h.modeling_nemotron_h import mamba2_chunk_scan
from vtb.adapters.common import default_device
from vtb.adapters.nemotron_omni import (
    DOWNSAMPLE,
    PATCH_SIZE,
    SOURCE_REPO,
    SOURCE_REVISION,
    VISION_SHARD,
    Preprocess,
)
from vtb.shards import load_prefixed

from vdp.adapters.base import register_adapter
from vdp.adapters.qwen3_8 import _locate_spans
from vdp.types import ParentSpec, PreparedBatch

NEMOTRON3_OMNI_SPEC = ParentSpec(
    slug="nemotron3_omni",
    model_id=SOURCE_REPO,
    revision=SOURCE_REVISION,
    num_layers=52,
    hidden_size=2688,
    default_resolution=448,
)

IM_START_TOKEN_ID = 10
USER_TOKEN_ID = 3263
NEWLINE_TOKEN_ID = 1010
IMG_START_TOKEN_ID = 19
IMG_END_TOKEN_ID = 20
IMAGE_TOKEN_ID = 18


def _patch_mamba_prefill(nh_mod: types.ModuleType) -> None:
    """Fix inter-chunk causal sum dim bug in the remote torch_forward via transformers mamba2_chunk_scan."""
    mixer_cls = getattr(nh_mod, "NemotronHMamba2Mixer", None)
    if mixer_cls is None or getattr(mixer_cls.torch_forward, "_vdp_fixed", False):
        return
    orig_torch_forward = mixer_cls.torch_forward

    def fixed_torch_forward(
        self: Any,
        input_states: torch.Tensor,
        cache_params: Any = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if cache_params is not None and cache_params.has_previous_state:
            return orig_torch_forward(
                self, input_states, cache_params=cache_params, attention_mask=attention_mask
            )
        batch_size, seq_len, _ = input_states.shape
        dtype = input_states.dtype
        if attention_mask is not None and not torch.all(attention_mask == 1):
            input_states = (input_states * attention_mask[:, :, None]).to(dtype)
        projected_states = self.in_proj(input_states)
        d_mlp = (
            projected_states.shape[-1]
            - 2 * self.intermediate_size
            - 2 * self.n_groups * self.ssm_state_size
            - self.num_heads
        ) // 2
        _, _, gate, hidden_states, dt = projected_states.split(
            [d_mlp, d_mlp, self.intermediate_size, self.conv_dim, self.num_heads], dim=-1
        )
        hidden_states_t = hidden_states.transpose(1, 2)
        if cache_params is not None:
            conv_state = F.pad(hidden_states_t, (self.conv_kernel_size - hidden_states_t.shape[-1], 0))
            cache_params.conv_states[self.layer_idx].copy_(conv_state)
        hidden_states = self.act(self.conv1d(hidden_states_t)[..., :seq_len].transpose(1, 2))
        if attention_mask is not None and not torch.all(attention_mask == 1):
            hidden_states = (hidden_states * attention_mask[:, :, None]).to(dtype)
        hidden_states, b_mat, c_mat = torch.split(
            hidden_states,
            [
                self.intermediate_size,
                self.n_groups * self.ssm_state_size,
                self.n_groups * self.ssm_state_size,
            ],
            dim=-1,
        )
        a_mat = -torch.exp(self.A_log.float())
        scan_out = mamba2_chunk_scan(
            hidden_states.reshape(batch_size, seq_len, self.num_heads, self.head_dim),
            dt,
            a_mat,
            b_mat.reshape(batch_size, seq_len, self.n_groups, self.ssm_state_size),
            c_mat.reshape(batch_size, seq_len, self.n_groups, self.ssm_state_size),
            chunk_size=self.chunk_size,
            D=self.D,
            dt_bias=self.dt_bias,
            dt_softplus=True,
            dt_limit=(self.time_step_min, float("inf")),
            return_final_states=cache_params is not None,
        )
        if cache_params is not None:
            y, final_state = scan_out
            cache_params.ssm_states[self.layer_idx].copy_(final_state)
        else:
            y = scan_out
        y = y.reshape(batch_size, seq_len, -1)
        scan_output = self.norm(y, gate)
        return self.out_proj(scan_output.to(dtype))

    fixed_torch_forward._vdp_fixed = True  # type: ignore[attr-defined]
    mixer_cls.torch_forward = fixed_torch_forward


@register_adapter("nemotron3_omni")
class Nemotron3OmniAdapter:
    """Adapter for nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16 (C-RADIOv4-H + NemotronH)."""

    spec = NEMOTRON3_OMNI_SPEC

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
        self._merged_side = int(self._grid_side * DOWNSAMPLE)
        self._tokens_per_image = self._merged_side * self._merged_side
        self.model: Any = None
        self.tokenizer: Any = None

    def load(self, max_layer: int | None = None) -> None:
        if max_layer is not None and not 1 <= max_layer <= self.spec.num_layers:
            raise ValueError(f"max_layer must be in [1, {self.spec.num_layers}], got {max_layer}")

        import transformers.integrations as tf_integrations

        if not hasattr(tf_integrations, "use_kernel_func_from_hub"):
            tf_integrations.use_kernel_func_from_hub = tf_integrations.use_kernel_forward_from_hub

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.spec.model_id,
            revision=self.spec.revision,
            trust_remote_code=True,
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            self.spec.model_id,
            revision=self.spec.revision,
            dtype=self.dtype,
            trust_remote_code=True,
            device_map=self.device if self.device == "auto" else None,
        ).eval()

        if max_layer is not None and max_layer < self.spec.num_layers:
            backbone = self.model.language_model.backbone
            backbone.layers = nn.ModuleList(list(backbone.layers)[:max_layer])

        if self.device != "auto":
            self.model.to(self.device)

        nemotron_h_mod = sys.modules[self.model.language_model.__class__.__module__]
        orig_create_causal_mask = nemotron_h_mod.create_causal_mask
        if not getattr(orig_create_causal_mask, "_vdp_compat", False):

            def _compat_create_causal_mask(*args: Any, **kwargs: Any) -> Any:
                if "input_embeds" in kwargs:
                    kwargs["inputs_embeds"] = kwargs.pop("input_embeds")
                kwargs.pop("cache_position", None)
                if "past_key_values" in kwargs and "cache" not in kwargs:
                    kwargs["cache"] = kwargs.pop("past_key_values")
                return orig_create_causal_mask(*args, **kwargs)

            _compat_create_causal_mask._vdp_compat = True  # type: ignore[attr-defined]
            nemotron_h_mod.create_causal_mask = _compat_create_causal_mask

        _patch_mamba_prefill(nemotron_h_mod)

        cache_cls = getattr(nemotron_h_mod, "NemotronHHybridDynamicCache", None)
        if cache_cls is not None:
            if not hasattr(cache_cls, "get_query_offset"):
                cache_cls.get_query_offset = lambda self, layer_idx=0: self.get_seq_length(layer_idx)
            if not hasattr(cache_cls, "get_mask_sizes"):
                cache_cls.get_mask_sizes = (
                    lambda self, query_length, layer_idx=0: (self.get_seq_length(layer_idx) + query_length, 0)
                )
            if not hasattr(cache_cls, "is_sliding"):
                cache_cls.is_sliding = property(lambda self: [False] * len(self.layers_block_type))

        rm = self.model.vision_model.radio_model
        rm.summary_idxs.copy_(torch.arange(rm.summary_idxs.numel(), device=rm.summary_idxs.device))
        cond_weights = load_prefixed(
            self.spec.model_id,
            [VISION_SHARD],
            "vision_model.radio_model.input_conditioner.",
            revision=self.spec.revision,
        )
        target_device = next(self.model.vision_model.parameters()).device
        self._norm_mean = cond_weights["norm_mean"].to(device=target_device, dtype=self.dtype)
        self._norm_std = cond_weights["norm_std"].to(device=target_device, dtype=self.dtype)

    def decoder_layers(self) -> Sequence[nn.Module]:
        self._require_loaded()
        return self.model.language_model.backbone.layers

    def final_norm(self) -> nn.Module:
        self._require_loaded()
        return self.model.language_model.backbone.norm_f

    def lm_head(self) -> nn.Module:
        self._require_loaded()
        return self.model.language_model.lm_head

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
        image_flags = torch.ones((len(flat_images), 1), dtype=torch.long)

        prefix_ids = [IM_START_TOKEN_ID, USER_TOKEN_ID, NEWLINE_TOKEN_ID]
        suffix_ids = (
            self.tokenizer.encode(text_suffix, add_special_tokens=False) if text_suffix else []
        )
        img_block = [IMG_START_TOKEN_ID] + [IMAGE_TOKEN_ID] * self._tokens_per_image + [IMG_END_TOKEN_ID]
        seq = prefix_ids + img_block * n_imgs + suffix_ids
        input_ids = torch.tensor([seq] * len(images_per_row), dtype=torch.long)
        attention_mask = torch.ones_like(input_ids)
        spans = _locate_spans(input_ids, IMAGE_TOKEN_ID)

        return PreparedBatch(
            model_inputs={
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "pixel_values": pixel_values,
                "image_flags": image_flags,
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

    def _condition_pixels(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return (pixel_values - self._norm_mean) / self._norm_std

    @torch.inference_mode()
    def forward_prefill(
        self,
        batch: PreparedBatch,
        *,
        output_hidden_states: bool = False,
    ) -> Any:
        self._require_loaded()
        target_device = next(self.model.parameters()).device
        input_ids = batch.model_inputs["input_ids"].to(target_device)
        attention_mask = batch.model_inputs["attention_mask"].to(target_device)
        pixel_values = self._condition_pixels(
            batch.model_inputs["pixel_values"].to(device=target_device, dtype=self.dtype)
        )

        inputs_embeds = self.model.language_model.get_input_embeddings()(input_ids)
        bsz, seq_len, dim = inputs_embeds.shape
        vit_embeds = self.model.extract_feature(pixel_values).to(device=target_device, dtype=inputs_embeds.dtype)
        flat_embeds = inputs_embeds.reshape(bsz * seq_len, dim)
        selected = input_ids.reshape(bsz * seq_len) == self.model.img_context_token_id
        flat_embeds = flat_embeds.clone()
        flat_embeds[selected] = vit_embeds.reshape(-1, dim)
        inputs_embeds = flat_embeds.reshape(bsz, seq_len, dim)

        return self.model.language_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            use_cache=False,
            output_hidden_states=output_hidden_states,
            return_dict=True,
        )

    @torch.inference_mode()
    def extract_projected(self, batch: PreparedBatch) -> torch.Tensor:
        self._require_loaded()
        target_device = next(self.model.vision_model.parameters()).device
        pixel_values = self._condition_pixels(
            batch.model_inputs["pixel_values"].to(device=target_device, dtype=self.dtype)
        )
        projected = self.model.extract_feature(pixel_values)
        return projected.reshape(len(batch.image_ids), self._tokens_per_image, -1).cpu()

    def _require_loaded(self) -> None:
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("call adapter.load() before using the adapter")
