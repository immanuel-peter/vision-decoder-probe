import argparse
import json
import time
from pathlib import Path

import torch
from PIL import Image
from vtb import correspondence_run as vtb_corr
from vtb import probe_run
from vtb.adapters.common import default_device
from vtb.bootstrap import paired_bootstrap, paired_image_bootstrap

from vdp.adapters.qwen3_8 import DEFAULT_PREFIX_TEXT, Qwen38Adapter
from vdp.correspondence_run import _dataset_root, _extract_view_bank, _unique_views
from vdp.hooks import ResidualTap, run_with_early_stop
from vdp.perturbation_run import correctness
from vdp.types import DepthSchedule

PREFIX_VARIANTS = {
    "empty": "",
    "default_user": DEFAULT_PREFIX_TEXT,
    "system_user": "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n",
}


def _extract_pooled_subset(
    adapter: Qwen38Adapter,
    image_paths: list[Path],
    image_ids: list[str],
    layer_indices: list[int],
    *,
    batch_size: int = 8,
    pool: int = 4,
) -> dict[int, torch.Tensor]:
    block_indices = [layer - 1 for layer in layer_indices]
    chunks: dict[int, list[torch.Tensor]] = {layer: [] for layer in layer_indices}

    for offset in range(0, len(image_paths), batch_size):
        slice_paths = image_paths[offset : offset + batch_size]
        slice_ids = image_ids[offset : offset + batch_size]
        actual = len(slice_paths)
        imgs = []
        for p in slice_paths:
            with Image.open(p) as raw:
                imgs.append(raw.convert("RGB"))
        if actual < batch_size:
            pad = batch_size - actual
            imgs = imgs + [imgs[-1]] * pad
            ids_pad = slice_ids + [f"__pad_{i}" for i in range(pad)]
        else:
            ids_pad = slice_ids

        batch = adapter.prepare_inputs(imgs, ids_pad)
        with ResidualTap(
            adapter.decoder_layers(),
            block_indices,
            transform=lambda h, b=batch: b.extract_image_tokens(h, 0),
            early_stop=True,
            to_cpu=True,
        ) as captured:
            run_with_early_stop(adapter.forward_prefill, batch)

        for layer in layer_indices:
            toks = captured[layer - 1][:actual]
            rows, count, dim = toks.shape
            side = int(count**0.5)
            spatial = toks.transpose(1, 2).reshape(rows, dim, side, side)
            pooled = torch.nn.functional.adaptive_avg_pool2d(spatial.float(), pool).to(toks.dtype)
            chunks[layer].append(pooled.flatten(2).transpose(1, 2))

    return {layer: torch.cat(chunks[layer], dim=0) for layer in layer_indices}


def _eval_rec(tokens: torch.Tensor, labels: torch.Tensor, device: str) -> torch.Tensor:
    num_classes = int(labels.max().item()) + 1
    split = probe_run.split_indices(len(labels))
    reducer = probe_run.fit_reducer(tokens.float(), split, 512, standardize_channels=True)
    feat = reducer(tokens.float())
    best_lr, best_val = None, -1.0
    for lr in probe_run.LEARNING_RATES:
        _, val, _ = probe_run.train_once(feat, labels, split, num_classes, "attention", lr, 0, device, 20, 256)
        if val > best_val:
            best_lr, best_val = lr, val
    per_seed = []
    for seed in range(3):
        model, _, _ = probe_run.train_once(feat, labels, split, num_classes, "attention", best_lr, seed, device, 20, 256)
        per_seed.append(correctness(model, feat, labels, split.test, device))
    return torch.stack(per_seed)


def main() -> None:
    ap = argparse.ArgumentParser(description="Prefix ablation on Qwen3.8-27B (NAVI + ImageNet-100 2k).")
    ap.add_argument("--data-root", type=Path, default=Path("/data/vdp/data"))
    ap.add_argument("--out", type=Path, default=Path("results/qwen3_8_prefix_ablation/summary.json"))
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    device = args.device or default_device()
    adapter = Qwen38Adapter(device=device)
    adapter.load()
    layer_indices = DepthSchedule(adapter.spec.num_layers, 4).layer_indices()

    # 2,000-image ImageNet-100 subset
    labels_map = json.loads((args.data_root / "imagenet100" / "validation_labels.json").read_text())["labels"]
    img_paths = sorted((args.data_root / "imagenet100" / "validation").glob("*.jpg"))[:2000]
    img_ids = [p.stem for p in img_paths]
    labels = torch.tensor([labels_map[i] for i in img_ids])

    # NAVI dataset
    navi_ds = vtb_corr.DATASETS["navi"](_dataset_root(args.data_root / "correspondence", "navi"), adapter.resolution)
    navi_views, navi_pair_keys = _unique_views("navi", navi_ds)
    score_args = argparse.Namespace(device=device, resolution=adapter.resolution, evaluation_side=64, num_correspondences=1000)

    rec_correct: dict[str, dict[int, torch.Tensor]] = {}
    navi_scores: dict[str, dict[int, list[float]]] = {}
    prefix_meta: dict[str, dict] = {}

    for name, text in PREFIX_VARIANTS.items():
        t0 = time.perf_counter()
        adapter.prefix_text = text
        adapter._prefix_token_ids = adapter.tokenizer.encode(text, add_special_tokens=False) if text else []
        prefix_meta[name] = {"prefix_text": text, "prefix_token_ids": list(adapter._prefix_token_ids)}
        print(f"\n=== prefix ablation: {name} ({len(adapter._prefix_token_ids)} tokens) ===", flush=True)

        pooled = _extract_pooled_subset(adapter, img_paths, img_ids, layer_indices, batch_size=args.batch_size)
        rec_correct[name] = {}
        for layer in layer_indices:
            corr = _eval_rec(pooled[layer], labels, device)
            rec_correct[name][layer] = corr
            print(f"  IN100-2k L{layer:02d}: top1={corr.mean().item():.4f}", flush=True)

        bank, _ = _extract_view_bank(adapter, navi_views, layer_indices, batch_size=args.batch_size, include_projected=False)
        navi_scores[name] = {layer: [] for layer in layer_indices}
        for idx in range(len(navi_ds)):
            inst = navi_ds[idx]
            k0, k1 = navi_pair_keys[idx]
            pf = {("llm", layer): (bank[k0][("llm", layer)], bank[k1][("llm", layer)]) for layer in layer_indices}
            cells = vtb_corr.score_pair("navi", inst, pf, score_args)
            for layer in layer_indices:
                navi_scores[name][layer].append(cells[f"llm:{layer}"]["recall_2cm"])
        for layer in layer_indices:
            vals = torch.tensor(navi_scores[name][layer])
            print(f"  NAVI     L{layer:02d}: recall_2cm={vals[torch.isfinite(vals)].mean().item():.4f}", flush=True)
        print(f"  variant {name} finished in {time.perf_counter() - t0:.1f}s", flush=True)

    comparison = {"in100_2k": {}, "navi": {}}
    for layer in layer_indices:
        lkey = f"L{layer}"
        comparison["in100_2k"][lkey] = {
            name: round(float(rec_correct[name][layer].mean().item()), 6) for name in PREFIX_VARIANTS
        }
        for other in ("empty", "system_user"):
            boot = paired_image_bootstrap(rec_correct[other][layer], rec_correct["default_user"][layer], resamples=10_000)
            comparison["in100_2k"][lkey][f"{other}_minus_default"] = {
                "delta": round(float(boot["point_estimate"]), 6),
                "ci95": [round(float(boot["lower"]), 6), round(float(boot["upper"]), 6)],
            }

        comparison["navi"][lkey] = {}
        for name in PREFIX_VARIANTS:
            t = torch.tensor(navi_scores[name][layer])
            comparison["navi"][lkey][name] = round(float(t[torch.isfinite(t)].mean().item()), 6)
        base_t = torch.tensor(navi_scores["default_user"][layer])
        for other in ("empty", "system_user"):
            other_t = torch.tensor(navi_scores[other][layer])
            mask = torch.isfinite(other_t) & torch.isfinite(base_t)
            boot = paired_bootstrap(other_t[mask], base_t[mask], resamples=10_000)
            comparison["navi"][lkey][f"{other}_minus_default"] = {
                "delta": round(float(boot["point_estimate"]), 6),
                "ci95": [round(float(boot["lower"]), 6), round(float(boot["upper"]), 6)],
            }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "experiment": "prefix_ablation",
        "parent": "qwen3_8",
        "layers": layer_indices,
        "prefixes": prefix_meta,
        "results": comparison,
    }
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
