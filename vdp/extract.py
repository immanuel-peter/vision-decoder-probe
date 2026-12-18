import argparse
import time
from pathlib import Path

from PIL import Image
from vtb.adapters.common import default_device

from vdp.adapters import get_adapter, list_adapters
from vdp.hooks import ResidualTap, run_with_early_stop
from vdp.sink import DecoderBatch, VtbFeatureSink
from vdp.types import DepthSchedule

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def collect_images(root: Path, limit: int | None = None) -> list[tuple[str, Path]]:
    paths = sorted(
        p for p in Path(root).rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )
    if limit is not None:
        paths = paths[:limit]
    return [(str(p.relative_to(root)), p) for p in paths]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract decoder residual-stream features at image-token positions during prefill."
    )
    parser.add_argument("--parent", required=True, choices=list_adapters())
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("cache"))
    parser.add_argument("--stage", default=None, help="single stage id like llm@0.5 (default: full schedule)")
    parser.add_argument("--depths", type=int, default=8, help="even relative depths when --stage is omitted")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--resolution", type=int, default=None)
    parser.add_argument("--pool", type=int, default=None, metavar="SIDE")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--images-per-shard", type=int, default=512)
    parser.add_argument("--include-projected", action="store_true")
    parser.add_argument("--device", default=None)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    adapter_cls = get_adapter(args.parent)
    device = args.device or default_device()
    adapter = adapter_cls(resolution=args.resolution, device=device)

    schedule = DepthSchedule(adapter.spec.num_layers, args.depths)
    layer_indices = [schedule.resolve_stage(args.stage)] if args.stage else schedule.layer_indices()
    block_indices = [layer - 1 for layer in layer_indices]
    max_layer = max(layer_indices)

    adapter.load(max_layer=max_layer)
    samples = collect_images(args.images, args.limit)
    if not samples:
        raise FileNotFoundError(f"no images found under {args.images}")

    tag = f"pool{args.pool}" if args.pool is not None else "full"
    run_dir = args.out / f"{args.parent}_{adapter.resolution}_{tag}"
    sink = VtbFeatureSink(run_dir, images_per_shard=args.images_per_shard)

    prefix_ids: list[int] = []
    start = time.perf_counter()
    for offset in range(0, len(samples), args.batch_size):
        chunk = samples[offset : offset + args.batch_size]
        image_ids = [img_id for img_id, _ in chunk]
        images = [Image.open(path).convert("RGB") for _, path in chunk]
        batch = adapter.prepare_inputs(images, image_ids)
        if not prefix_ids:
            prefix_ids = batch.prefix_token_ids

        if args.include_projected:
            projected = adapter.extract_projected(batch)
            proj_batch = DecoderBatch(
                tokens=projected,
                image_ids=image_ids,
                model_id=adapter.spec.model_id,
                stage="projected",
                layer_index=adapter.spec.num_layers,
                num_layers=adapter.spec.num_layers,
                resolution=adapter.resolution,
            )
            if args.pool is not None:
                proj_batch = proj_batch.pooled(args.pool)
            sink.add(proj_batch)

        with ResidualTap(
            adapter.decoder_layers(),
            block_indices,
            transform=lambda h, b=batch: b.extract_image_tokens(h, image_index=0),
            early_stop=True,
            to_cpu=True,
        ) as captured:
            run_with_early_stop(adapter.forward_prefill, batch)

        for layer_idx in layer_indices:
            dec_batch = DecoderBatch(
                tokens=captured[layer_idx - 1],
                image_ids=image_ids,
                model_id=adapter.spec.model_id,
                stage="llm",
                layer_index=layer_idx,
                num_layers=adapter.spec.num_layers,
                resolution=adapter.resolution,
            )
            if args.pool is not None:
                dec_batch = dec_batch.pooled(args.pool)
            sink.add(dec_batch)

        done = offset + len(chunk)
        elapsed = time.perf_counter() - start
        print(f"{done}/{len(samples)}  {done / elapsed:5.2f} img/s", flush=True)

    sink.close()
    sink.write_manifest(
        parent_slug=args.parent,
        model_id=adapter.spec.model_id,
        revision=adapter.spec.revision,
        prefix_token_ids=prefix_ids,
        layer_indices=layer_indices,
        num_layers=adapter.spec.num_layers,
        resolution=adapter.resolution,
        dtype=str(adapter.dtype),
        extra={"images": len(samples), "pooled_to": args.pool},
    )


if __name__ == "__main__":
    main()
