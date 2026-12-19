import importlib.machinery
import importlib.util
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
from vtb.adapters.nemotron35 import BOLT, DOWNSAMPLE, PATCH_SIZE, Preprocess

from vdp.adapters.base import register_adapter
from vdp.adapters.nemotron3_omni import (
    IM_START_TOKEN_ID,
    IMAGE_TOKEN_ID,
    IMG_END_TOKEN_ID,
    IMG_START_TOKEN_ID,
    NEWLINE_TOKEN_ID,
    USER_TOKEN_ID,
)
from vdp.adapters.qwen3_8 import _locate_spans
from vdp.types import ParentSpec, PreparedBatch

NEMOTRON35_BOLT_SPEC = ParentSpec(
    slug="nemotron35_bolt",
    model_id=BOLT.repo,
    revision=BOLT.revision,
    num_layers=88,
    hidden_size=4096,
    default_resolution=448,
)


def _ensure_rmsnorm_gated_fallback() -> None:
    """Provide pure-PyTorch rmsnorm_fn when mamba_ssm is not installed."""
    if importlib.util.find_spec("mamba_ssm") is not None:
        return
    if "mamba_ssm.ops.triton.layernorm_gated" in sys.modules:
        return

    def rmsnorm_fn(
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        z: torch.Tensor | None = None,
        eps: float = 1e-6,
        group_size: int | None = None,
        norm_before_gate: bool = True,
        upcast: bool = True,
    ) -> torch.Tensor:
        input_dtype = x.dtype
        out = x.to(torch.float32) if upcast else x
        if z is not None and not norm_before_gate:
            out = out * F.silu(z.to(out.dtype))
        if group_size is not None:
            *prefix_dims, last_dim = out.shape
            out = out.view(*prefix_dims, last_dim // group_size, group_size)
            out = out * torch.rsqrt(out.pow(2).mean(-1, keepdim=True) + eps)
            out = out.view(*prefix_dims, last_dim)
        else:
            out = out * torch.rsqrt(out.pow(2).mean(-1, keepdim=True) + eps)
        out = out.to(input_dtype) * weight
        if bias is not None:
            out = out + bias
        if z is not None and norm_before_gate:
            out = out * F.silu(z.to(out.dtype))
        return out

    for name in (
        "mamba_ssm",
        "mamba_ssm.ops",
        "mamba_ssm.ops.triton",
        "mamba_ssm.ops.triton.layernorm_gated",
    ):
        if name not in sys.modules:
            mod = types.ModuleType(name)
            mod.__spec__ = importlib.machinery.ModuleSpec(name, loader=None)
            sys.modules[name] = mod
    sys.modules["mamba_ssm.ops.triton.layernorm_gated"].rmsnorm_fn = rmsnorm_fn  # type: ignore[attr-defined]


def _patch_bolt_mamba_prefill(model: Any) -> None:
    """Fix inter-chunk causal sum dim bug in Bolt's remote torch_forward via transformers mamba2_chunk_scan."""
    nh_mod = sys.modules[model.language_model.model.__class__.__module__]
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


@register_adapter("nemotron35_bolt")
class Nemotron35BoltAdapter:
    """Adapter for nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16 (C-RADIOv4-H + NemotronHPuzzle)."""

    spec = NEMOTRON35_BOLT_SPEC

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
        self._norm_mean: torch.Tensor | None = None
        self._norm_std: torch.Tensor | None = None

    def load(self, max_layer: int | None = None) -> None:
        if max_layer is not None and not 1 <= max_layer <= self.spec.num_layers:
            raise ValueError(f"max_layer must be in [1, {self.spec.num_layers}], got {max_layer}")

        _ensure_rmsnorm_gated_fallback()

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
            key_mapping={
                r"^mlp1\.0\.": "vision_projector.mlp1.norm.",
                r"^mlp1\.1\.": "vision_projector.mlp1.linear1.",
                r"^mlp1\.3\.": "vision_projector.mlp1.linear2.",
                r"^language_model\.backbone\.": "language_model.model.",
                r"^sound_encoder\.": "sound_projector.sound_encoder.",
                r"^sound_projection\.": "sound_projector.sound_projection.",
            },
        ).eval()

        if max_layer is not None and max_layer < self.spec.num_layers:
            lm_model = self.model.language_model.model
            lm_model.layers = nn.ModuleList(list(lm_model.layers)[:max_layer])

        if self.device != "auto":
            self.model.to(self.device)

        _patch_bolt_mamba_prefill(self.model)

        target_device = next(self.model.vision_model.parameters()).device
        self._norm_mean = torch.tensor(
            self.model.config.norm_mean, device=target_device, dtype=torch.float32
        ).view(1, 3, 1, 1)
        self._norm_std = torch.tensor(
            self.model.config.norm_std, device=target_device, dtype=torch.float32
        ).view(1, 3, 1, 1)

    def decoder_layers(self) -> Sequence[nn.Module]:
        self._require_loaded()
        return self.model.language_model.model.layers

    def final_norm(self) -> nn.Module:
        self._require_loaded()
        return self.model.language_model.model.norm_f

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
        assert self._norm_mean is not None and self._norm_std is not None
        return (pixel_values.float() - self._norm_mean) / self._norm_std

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
        image_flags = batch.model_inputs["image_flags"].to(target_device)
        pixel_values = self._condition_pixels(
            batch.model_inputs["pixel_values"].to(device=target_device, dtype=torch.float32)
        )
        return self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            image_flags=image_flags,
            use_cache=False,
            output_hidden_states=output_hidden_states,
            return_dict=True,
        )

    @torch.inference_mode()
    def extract_projected(self, batch: PreparedBatch) -> torch.Tensor:
        self._require_loaded()
        target_device = next(self.model.vision_model.parameters()).device
        pixel_values = self._condition_pixels(
            batch.model_inputs["pixel_values"].to(device=target_device, dtype=torch.float32)
        )
        projected = self.model.vision_projector(pixel_values, self.model.vision_model)
        return projected.reshape(len(batch.image_ids), self._tokens_per_image, -1).cpu()

    def _require_loaded(self) -> None:
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("call adapter.load() before using the adapter")
