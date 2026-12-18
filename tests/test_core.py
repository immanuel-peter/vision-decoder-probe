from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from torch import nn
from vtb import cache as vtb_cache

from vdp.adapters import get_adapter, list_adapters
from vdp.adapters.qwen3_8 import IMAGE_TOKEN_ID, _locate_spans
from vdp.hooks import ResidualTap, run_with_early_stop
from vdp.parity import run_parity_suite
from vdp.sink import DecoderBatch, VtbFeatureSink
from vdp.types import DepthSchedule, ImageSpan, ParentSpec, PreparedBatch


class _CausalBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, num_heads=2, batch_first=True)
        self.mlp = nn.Linear(dim, dim)
        self.calls = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        seq = x.shape[1]
        mask = torch.triu(torch.ones(seq, seq, device=x.device, dtype=torch.bool), diagonal=1)
        out, _ = self.attn(x, x, x, attn_mask=mask, need_weights=False)
        return x + self.mlp(out)


class _FakeCausalVlm(nn.Module):
    def __init__(self, vocab: int = 64, dim: int = 16, num_layers: int = 8):
        super().__init__()
        self.embed = nn.Embedding(vocab, dim)
        self.layers = nn.ModuleList([_CausalBlock(dim) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab)

    def forward(self, input_ids: torch.Tensor, output_hidden_states: bool = False):
        x = self.embed(input_ids)
        states = [x] if output_hidden_states else None
        for layer in self.layers:
            x = layer(x)
            if states is not None:
                states.append(x)
        logits = self.head(self.norm(x))
        return SimpleNamespace(logits=logits, hidden_states=tuple(states) if states is not None else None)


class _FakeAdapter:
    """Minimal synthetic VLM with row separators & a thumbnail token to test token maps."""

    spec = ParentSpec(
        slug="fake",
        model_id="fake/vlm-8L",
        revision="test",
        num_layers=8,
        hidden_size=16,
        default_resolution=32,
    )

    def __init__(self):
        torch.manual_seed(0)
        self.resolution = 32
        self.device = "cpu"
        self.dtype = torch.bfloat16
        self.model = _FakeCausalVlm().to(self.dtype).eval()

    def load(self, max_layer: int | None = None) -> None:
        if max_layer is not None:
            self.model.layers = nn.ModuleList(list(self.model.layers)[:max_layer])

    def decoder_layers(self):
        return self.model.layers

    def final_norm(self):
        return self.model.norm

    def lm_head(self):
        return self.model.head

    def prepare_inputs(self, images, image_ids, *, text_suffix: str = "") -> PreparedBatch:
        # Layout: [BOS=1, SYS=2, THUMB=3, P0=10, P1=11, SEP=4, P2=12, P3=13, ...suffix]
        prefix = [1, 2]
        suffix = [20 + (ord(c) % 30) for c in text_suffix] if text_suffix else [20]
        seq = prefix + [3, 10, 11, 4, 12, 13] + suffix
        input_ids = torch.tensor([seq] * len(images), dtype=torch.long)
        patch_indices = torch.tensor([3, 4, 6, 7], dtype=torch.long)
        spans = [[ImageSpan(start=2, end=8, patch_indices=patch_indices, grid_hw=(2, 2))] for _ in images]
        return PreparedBatch(
            model_inputs={"input_ids": input_ids},
            spans=spans,
            prefix_token_ids=prefix,
            image_ids=list(image_ids),
        )

    @torch.inference_mode()
    def forward_prefill(self, batch: PreparedBatch, *, output_hidden_states: bool = False):
        return self.model(batch.model_inputs["input_ids"], output_hidden_states=output_hidden_states)

    @torch.inference_mode()
    def extract_projected(self, batch: PreparedBatch) -> torch.Tensor:
        emb = self.model.embed(batch.model_inputs["input_ids"])
        return batch.extract_image_tokens(emb, image_index=0).cpu()


def test_depth_schedule_matches_vtb_convention():
    sched = DepthSchedule(num_layers=64, num_depths=8)
    assert sched.layer_indices() == [8, 16, 24, 32, 40, 48, 56, 64]
    assert sched.block_indices() == [7, 15, 23, 31, 39, 47, 55, 63]
    assert sched.stage_ids() == [
        "llm@0.125",
        "llm@0.25",
        "llm@0.375",
        "llm@0.5",
        "llm@0.625",
        "llm@0.75",
        "llm@0.875",
        "llm@1",
    ]
    assert sched.resolve_stage("llm@0.5") == 32
    assert sched.resolve_stage("llm@1.0") == 64


def test_residual_tap_early_stop_skips_deeper_blocks():
    adapter = _FakeAdapter()
    img = Image.new("RGB", (32, 32))
    batch = adapter.prepare_inputs([img], ["img_0"])

    with ResidualTap(adapter.decoder_layers(), [1, 3], early_stop=True, to_cpu=True) as captured:
        run_with_early_stop(adapter.forward_prefill, batch)

    assert sorted(captured) == [1, 3]
    assert [layer.calls for layer in adapter.decoder_layers()] == [1, 1, 1, 1, 0, 0, 0, 0]


def test_token_map_strips_separators_and_thumbnails():
    span = ImageSpan(
        start=2,
        end=8,
        patch_indices=torch.tensor([3, 4, 6, 7], dtype=torch.long),
        grid_hw=(2, 2),
    )
    seq_hidden = torch.arange(10 * 4, dtype=torch.float32).reshape(10, 4)
    grid = span.extract_grid(seq_hidden)
    assert grid.shape == (2, 2, 4)
    assert torch.equal(grid[0, 0], seq_hidden[3])
    assert torch.equal(grid[0, 1], seq_hidden[4])
    assert torch.equal(grid[1, 0], seq_hidden[6])
    assert torch.equal(grid[1, 1], seq_hidden[7])


def test_parity_and_causal_invariance_on_fake_vlm():
    adapter = _FakeAdapter()
    img = Image.new("RGB", (32, 32))
    report = run_parity_suite(adapter, [img], depths=4, atol=0.0, causal_atol=0.0)
    assert report.max_hidden_abs_diff == 0.0
    assert report.max_causal_abs_diff == 0.0
    assert report.grid_hw == (2, 2)
    assert report.checked_layers == [2, 4, 6, 8]


def test_vtb_feature_sink_roundtrip_with_vtb_cache(tmp_path):
    sink = VtbFeatureSink(tmp_path, images_per_shard=2)
    tokens = torch.randn(3, 16, 8, dtype=torch.bfloat16)
    for i in range(3):
        batch = DecoderBatch(
            tokens=tokens[i : i + 1],
            image_ids=[f"img_{i}"],
            model_id="fake/vlm-8L",
            stage="llm",
            layer_index=4,
            num_layers=8,
            resolution=32,
        ).pooled(2)
        sink.add(batch)
    sink.close()
    manifest = sink.write_manifest(
        parent_slug="fake",
        model_id="fake/vlm-8L",
        revision="test",
        prefix_token_ids=[1, 2],
        layer_indices=[4],
        num_layers=8,
        resolution=32,
        dtype="torch.bfloat16",
    )
    assert manifest.is_file()
    assert vtb_cache.slices(tmp_path) == [("llm", 4)]
    loaded_tokens, image_ids, meta = vtb_cache.load(tmp_path, "llm", 4)
    assert loaded_tokens.shape == (3, 4, 8)
    assert image_ids == ["img_0", "img_1", "img_2"]
    assert meta["stage"] == "llm"
    assert meta["pooled_to"] == "2"


def test_qwen38_adapter_registration_and_span_locator():
    assert "qwen3_8" in list_adapters()
    cls = get_adapter("qwen3_8")
    adapter = cls(device="cpu")
    assert adapter.spec.num_layers == 64
    assert adapter.spec.hidden_size == 5120
    assert adapter._tokens_per_image == 196

    seq = [1, 2, 248053] + [IMAGE_TOKEN_ID] * 196 + [248054, 99]
    spans = _locate_spans(torch.tensor([seq], dtype=torch.long), IMAGE_TOKEN_ID)
    assert len(spans) == 1 and len(spans[0]) == 1
    assert spans[0][0].grid_hw == (14, 14)
    assert spans[0][0].start == 3 and spans[0][0].end == 199


def test_depth_schedule_rejects_invalid_stage():
    sched = DepthSchedule(num_layers=64, num_depths=8)
    with pytest.raises(ValueError):
        sched.resolve_stage("tower@0.5")
    with pytest.raises(ValueError):
        sched.resolve_stage("llm@0.0")
