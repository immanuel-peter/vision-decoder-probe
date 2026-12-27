import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vdp import correspondence_run, geometry_run
from vdp.adapters import get_adapter
from vdp.correspondence_run import _channel_stats, _standardize
from vdp.sink import DecoderBatch, VtbFeatureSink

KEY = ("llm", 8)
SIDE = 4


def _views(count: int = 4) -> dict:
    """Each token carries its own position code, hidden under one large channel that varies between tokens."""
    generator = torch.Generator().manual_seed(0)
    codes = torch.randn(SIDE * SIDE, 32, generator=generator)
    bank = {}
    for view in range(count):
        tokens = codes + 0.05 * torch.randn(codes.shape, generator=generator)
        tokens[:, 0] = 500 + 400 * torch.randn(len(tokens), generator=generator)
        bank[view] = {("projected", 8): codes.clone(), KEY: tokens}
    return bank


def test_channel_stats_match_pooled_mean_and_sample_std():
    bank = _views()
    scalers, concentration = _channel_stats(bank, "cpu")
    pooled = torch.cat([entry[KEY] for entry in bank.values()])
    mean, scale = scalers[KEY]
    assert torch.allclose(mean, pooled.mean(dim=0), atol=1e-4)
    assert torch.allclose(scale, pooled.std(dim=0), rtol=1e-4)
    assert concentration["llm:8"]["energy_top1"] > 0.99
    assert concentration["projected:8"]["energy_top1"] < 0.2


def test_standardize_handles_constant_channels():
    bank = {0: {KEY: torch.tensor([[1.0, 7.0], [3.0, 7.0]])}}
    mean, scale = _channel_stats(bank, "cpu")[0][KEY]
    out = _standardize(bank[0][KEY], mean, scale)
    assert torch.isfinite(out).all()
    assert torch.equal(out[:, 1], torch.zeros(2))


class _PairDataset:
    def __init__(self, root, resolution):
        axis = (torch.arange(SIDE) + 0.5) * resolution / SIDE
        yy, xx = torch.meshgrid(axis, axis, indexing="ij")
        self.points = torch.stack((xx, yy), dim=-1).reshape(-1, 2)

    def __len__(self):
        return 3

    def __getitem__(self, index):
        return {
            "id": f"pair_{index}",
            "keypoints": [self.points, self.points],
            "valid": torch.ones(len(self.points), dtype=torch.bool),
            "threshold_scale": 1.0,
            "class": "cat",
            "viewpoint": 0,
        }


@pytest.fixture
def run_matching(tmp_path, monkeypatch):
    spec = SimpleNamespace(num_layers=8, model_id="fake/vlm", revision="test")
    adapter = SimpleNamespace(spec=spec, resolution=32, load=lambda max_layer: None)
    monkeypatch.setattr(correspondence_run, "list_adapters", lambda: ["fake"])
    monkeypatch.setattr(correspondence_run, "get_adapter", lambda slug: lambda device: adapter)
    monkeypatch.setitem(correspondence_run.vtb_corr.DATASETS, "spair", _PairDataset)
    monkeypatch.setattr(correspondence_run, "_unique_views", lambda name, ds: ([None] * 4, [(0, 1), (1, 2), (2, 3)]))
    monkeypatch.setattr(correspondence_run, "_extract_view_bank", lambda *a, **k: (_views(), 0.0))

    def run(name, *flags):
        out = tmp_path / name
        correspondence_run.main(
            ["--parent", "fake", "--datasets", "spair", "--data-root", str(tmp_path), "--out-dir", str(out), "--depths", "1", "--resamples", "50", "--device", "cpu", *flags]
        )
        return {p.stem.removeprefix("fake_correspondence_"): json.loads(p.read_text()) for p in out.glob("*.json")}

    return run


def test_matching_recovers_positions_hidden_by_one_large_channel(run_matching):
    plain = run_matching("plain")
    both = run_matching("both", "--standardize-channels")
    assert set(plain) == {"spair"}
    assert set(both) == {"spair", "spair_standardized"}
    assert both["spair"]["measurements"] == plain["spair"]["measurements"]
    assert both["spair_standardized"]["channel_scaling"] == "standardized"

    def score(payload):
        return next(c["pck_0.1"] for c in payload["cells"] if c["stage"] == "llm")

    assert score(both["spair"]) < score(both["spair_standardized"]) == 1.0


def test_matching_scores_on_one_device_when_the_model_is_split(run_matching, monkeypatch):
    monkeypatch.setattr(correspondence_run, "default_device", lambda: "cpu")
    split = run_matching("split", "--standardize-channels", "--device", "auto")
    single = run_matching("single", "--standardize-channels")
    assert {k: v["measurements"] for k, v in split.items()} == {k: v["measurements"] for k, v in single.items()}


@pytest.mark.parametrize("slug", ["nemotron35_bolt", "nemotron35_super"])
def test_pixels_follow_the_vision_tower_device(slug):
    adapter = get_adapter(slug)(device="auto")
    adapter._norm_mean = adapter._norm_std = torch.ones(1, 3, 1, 1, device="meta")
    assert adapter._condition_pixels(torch.zeros(1, 3, 4, 4)).device.type == "meta"


def test_geometry_probe_records_and_applies_standardization(tmp_path):
    torch.manual_seed(0)
    ids = [f"img_{i:02d}" for i in range(20)]
    sink = VtbFeatureSink(tmp_path / "run", images_per_shard=20)
    for stage in ("projected", "llm"):
        tokens = torch.randn(20, SIDE * SIDE, 12)
        tokens[..., 0] *= 1000
        sink.add(DecoderBatch(tokens=tokens, image_ids=ids, model_id="fake/vlm", stage=stage, layer_index=8, num_layers=8, resolution=32))
    sink.close()
    sink.write_manifest(parent_slug="fake", model_id="fake/vlm", revision="test", prefix_token_ids=[], layer_indices=[8], num_layers=8, resolution=32, dtype="torch.float32")
    np.savez(tmp_path / "val_targets.npz", **{i: np.random.default_rng(n).uniform(1, 9, (32, 32)).astype(np.float32) for n, i in enumerate(ids)})

    def run(name, *flags):
        out = tmp_path / f"{name}.json"
        geometry_run.main(
            ["--run", str(tmp_path / "run"), "--targets", str(tmp_path / "val_targets.npz"), "--out", str(out), "--head", "linear", "--width", "8", "--match-capacity", "--epochs", "1", "--seeds", "1", "--learning-rates", "1e-3", "--resamples", "50", "--device", "cpu", *flags]
        )
        return json.loads(out.read_text())

    raw, scaled = run("raw"), run("scaled", "--standardize-channels")
    assert raw["method"]["id"] == "train-pca-v1"
    assert scaled["method"]["id"] == "train-channel-standardized-pca-v1"
    assert [c["d1"] for c in raw["cells"]] != [c["d1"] for c in scaled["cells"]]


def test_geometry_rejects_standardization_without_matched_capacity(tmp_path):
    with pytest.raises(ValueError, match="matched capacity"):
        geometry_run.main(["--run", str(tmp_path), "--targets", str(tmp_path / "x.npz"), "--out", str(tmp_path / "o.json"), "--standardize-channels"])
